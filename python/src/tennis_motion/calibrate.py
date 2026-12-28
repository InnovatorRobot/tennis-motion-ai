"""Clicked court points -> Calibration."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from importlib.resources import files
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

from .court import (
    TENNIS,
    Calibration,
    Court,
    CourtError,
    distort,
    from_unit,
    project,
    to_unit,
)

MIN_POINTS = 4
MIN_POINTS_LENS = 7  # leaves spare equations even when one point is held out
MAX_LENS = 0.5
LENS_GAIN = 0.8  # correct the lens only if that cuts the held-out error by at least 20%
MAX_MISFIT = 0.005  # of the image diagonal: about 11 pixels in full HD

Points = dict[str, tuple[float, float]]


def is_spread(names: list[str], court: Court = TENNIS) -> bool:
    """Whether these points fix the mapping: it needs four, with no three on one line."""
    xy = np.array([court.landmarks[n] for n in names]) / 10
    rows = []
    for x, y in xy:
        rows += [
            [x, y, 1, 0, 0, 0, -x * x, -x * y, -x],
            [0, 0, 0, x, y, 1, -y * x, -y * y, -y],
        ]
    return len(names) >= MIN_POINTS and np.linalg.matrix_rank(np.array(rows), tol=1e-6) == 8


def _fit(points: Points, size: tuple[int, int], lens: bool, kind: Court) -> Calibration:
    """Least squares in pixels, because that is where the clicking error is."""
    court = np.array([kind.landmarks[n] for n in points])
    pixels = np.array(list(points.values()), float)
    unit = to_unit(pixels, size)
    # Tens of metres from the middle of the points, which the camera certainly sees. This keeps
    # every parameter near 1, and lets the last one be fixed at 1.
    mx, my = court.mean(0)
    local = np.array([[0.1, 0, -0.1 * mx], [0, 0.1, -0.1 * my], [0, 0, 1]])
    H, _ = cv2.findHomography(project(local, court), unit)
    if H is None:
        raise CourtError(_wrong(kind))

    def unpack(v: np.ndarray) -> tuple[np.ndarray, float]:
        return np.append(v[:8], 1).reshape(3, 3) @ local, (v[8] if lens else 0.0)

    def residual(v: np.ndarray) -> np.ndarray:
        h, k = unpack(v)
        return np.nan_to_num(
            from_unit(distort(project(h, court), k), size) - pixels, nan=1e4
        ).ravel()

    start = H.ravel()[:8]
    bound = np.full(8, np.inf)
    if lens:
        start, bound = np.append(start, 0.0), np.append(bound, MAX_LENS)
    H, k = unpack(least_squares(residual, start, bounds=(-bound, bound), x_scale="jac").x)
    return Calibration(size, H.tolist(), float(k), points, {}, kind.sport)


def _held_out(points: Points, size: tuple[int, int], lens: bool, court: Court) -> dict[str, float]:
    """Leave out each point in turn, and measure how far off the others place it, in metres."""
    errors = {}
    for name, pixel in points.items():
        rest = {n: p for n, p in points.items() if n != name}
        if is_spread(list(rest), court):
            d = _fit(rest, size, lens, court).to_court(np.array(pixel)) - court.landmarks[name]
            errors[name] = float(np.nan_to_num(np.hypot(*d), nan=np.inf))
    return errors


def misfit(c: Calibration) -> float:
    """Typical distance in pixels between the clicked points and the fitted court."""
    court = np.array([c.court.landmarks[n] for n in c.points])
    d = c.to_image(court) - np.array(list(c.points.values()))
    return float(np.sqrt(np.nan_to_num((d**2).sum(1), nan=np.inf).mean()))


def _wrong(court: Court) -> str:
    return (
        f"These points don't look like a {court.sport} court seen from above. "
        "Check that left and right, and near and far, aren't mixed up."
    )


def _check(points: Points, size: tuple[int, int], court: Court) -> None:
    if unknown := [n for n in points if n not in court.landmarks]:
        raise CourtError(f"Unknown court point '{unknown[0]}'. Use: {', '.join(court.landmarks)}")
    if len(points) < MIN_POINTS:
        raise CourtError(f"Mark at least {MIN_POINTS} court points. You marked {len(points)}.")
    for name, (x, y) in points.items():
        if not (0 <= x <= size[0] and 0 <= y <= size[1]):
            raise CourtError(f"The point '{name}' is outside the picture.")
    if len(set(points.values())) < len(points):
        raise CourtError("Two court points are at the same place in the picture.")
    if not is_spread(list(points), court):
        raise CourtError(
            "Too many of these points are on one line. Mark points on at least two lines across "
            "the court, with two or more on each."
        )


def _faces_up(c: Calibration) -> bool:
    """Whether the court is seen from above and not mirrored, at every clicked point."""
    xy = np.array([c.court.landmarks[n] for n in c.points])
    o, dx, dy = (project(np.array(c.homography), xy + d) for d in ([0, 0], [1e-3, 0], [0, 1e-3]))
    a, b = dx - o, dy - o
    return bool(np.all(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0))  # image y points down


def calibrate(points: Points, size: tuple[int, int], court: Court = TENNIS) -> Calibration:
    """Fit one camera. `points` maps names from `court.landmarks` to pixels."""
    points = {n: (float(x), float(y)) for n, (x, y) in points.items()}
    _check(points, size, court)
    lens, errors = False, _held_out(points, size, False, court)
    if len(points) >= MIN_POINTS_LENS:
        curved = _held_out(points, size, True, court)
        if np.mean(list(curved.values())) < LENS_GAIN * np.mean(list(errors.values())):
            lens, errors = True, curved
    c = _fit(points, size, lens, court)
    if not _faces_up(c):
        raise CourtError(_wrong(court))
    if misfit(c) > MAX_MISFIT * np.hypot(*size):
        raise CourtError(_misfit_message(points, size, lens, court))
    return replace(c, points=points, errors=errors)


def _misfit_message(points: Points, size: tuple[int, int], lens: bool, court: Court) -> str:
    """Name the point whose removal makes the others agree best, if there are enough to tell."""
    if len(points) < 6:
        return f"These points don't fit a {court.sport} court. Check them, or mark more points."
    without = {}
    for name in points:
        rest = {n: p for n, p in points.items() if n != name}
        if is_spread(list(rest), court):
            without[name] = misfit(_fit(rest, size, lens, court))
    suspect = min(without, key=without.__getitem__)
    return f"These points don't fit a {court.sport} court. Check '{suspect}' first."


def read_points(path: Path, size: tuple[int, int]) -> Points:
    """Read the file that the click page saves: {"size": [w, h], "points": {name: [x, y]}}."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        saved = tuple(int(v) for v in d["size"])
        points = {str(n): (float(x), float(y)) for n, (x, y) in d["points"].items()}
    except (ValueError, TypeError, KeyError, AttributeError):
        raise CourtError(f"This isn't a court points file: {path}") from None
    if saved != tuple(size):
        raise CourtError(
            f"The points were marked on a {saved[0]}x{saved[1]} picture, but this video is "
            f"{size[0]}x{size[1]}. Mark them again on this video."
        )
    return points


def describe(court: Court) -> dict[str, Any]:
    """What a web page needs to draw the court from above."""
    return {
        "landmarks": court.landmarks,
        "lines": [*court.lines],
        "posts": court.posts,
        "view": court.view,
    }


def write_click_page(frame: np.ndarray, path: Path, court: Court = TENNIS) -> None:
    """Write a web page for marking the court points. It works offline and sends nothing."""
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Can't save this video frame as a picture.")
    data = {
        "image": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode(),
        **describe(court),
        "min": MIN_POINTS,
    }
    page = files(__package__).joinpath("click_page.html").read_text(encoding="utf-8")
    path.write_text(page.replace("__DATA__", json.dumps(data)), encoding="utf-8")


def draw_court(frame: np.ndarray, c: Calibration) -> np.ndarray:
    """Draw the fitted court lines and the clicked points, in place."""
    thick = max(1, frame.shape[0] // 500)
    limit = 4 * max(c.size)
    for a, b in c.court.lines:
        line = c.to_image(np.linspace(a, b, 60))
        for p, q in pairwise(line):
            if (np.abs([p, q]) < limit).all():  # False for NaN too
                p, q = (tuple(v.round().astype(int).tolist()) for v in (p, q))
                cv2.line(frame, p, q, (0, 200, 255), thick, cv2.LINE_AA)
    for x, y in c.points.values():
        cv2.circle(frame, (round(x), round(y)), 4 * thick, (60, 60, 255), thick, cv2.LINE_AA)
    return frame

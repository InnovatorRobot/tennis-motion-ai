"""Find the court lines in pictures of a fixed camera, so that nobody has to click them.

1. Keep thin, white, straight marks, with their direction.
2. Take the strongest straight lines. Two of them along the court and two across it fix the whole
   court, so try every such choice, and drop the ones that no camera could have seen.
3. Score each by how much of its court is really there, then move the best ones onto the lines.

The result is a set of named points, the same as clicked ones, so it can be checked and corrected.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from .calibrate import Points, is_spread
from .court import (
    TENNIS,
    Court,
    CourtError,
    distort,
    from_unit,
    project,
)

WIDTH = 960  # pixels; the search runs on a smaller picture
TURNS = 12  # directions that marks are sorted into
MOST_LINES = 16
FOCAL = (0.5, 9.0)  # in half diagonals: from a 0.5x phone lens to a television camera
HEIGHT = (0.8, 40.0)  # metres
FAR = 90.0  # metres from the net to the camera
MIN_SEEN = 0.6  # share of the court lines in the picture that must be found

NOT_FOUND = "The court lines couldn't be found in this video. Mark the points yourself."


@dataclass(frozen=True)
class Marks:
    """Thin white marks in a picture. Direction 0 is horizontal, and they turn clockwise."""

    on: np.ndarray  # (h, w) bool
    turn: np.ndarray  # (h, w) direction, 0 to TURNS
    near: np.ndarray  # (TURNS, h, w) bool: a mark in about this direction is close by


def white_marks(picture: np.ndarray, reach: int = 2) -> Marks:
    """White means bright in every colour, so that yellow, sky and coloured ground don't count."""
    white = cv2.GaussianBlur(picture.min(-1), (3, 3), 0).astype(np.float32)
    h, w = white.shape
    best = np.zeros((h, w), np.float32)
    # Brighter than what is on both sides of it, for lines of different widths.
    for d in (3, 6, 10):
        for dx, dy in ((d, 0), (0, d), (d, d), (d, -d)):
            a, b = (
                cv2.warpAffine(
                    white,
                    np.float32([[1, 0, s * dx], [0, 1, s * dy]]),
                    (w, h),
                    borderMode=cv2.BORDER_REPLICATE,
                )
                for s in (1, -1)
            )
            best = np.maximum(best, white - np.maximum(a, b))
    around = cv2.blur(white, (31, 31))
    on = best > np.maximum(8, 0.10 * around)
    soft = cv2.GaussianBlur(best, (0, 0), 1.0)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    xx, yy, xy = (cv2.GaussianBlur(v, (0, 0), 3.0) for v in (gx * gx, gy * gy, gx * gy))
    across = 0.5 * np.arctan2(2 * xy, xx - yy)
    straight = np.hypot(xx - yy, 2 * xy) > 0.6 * (xx + yy)
    on &= straight
    turn = ((across + np.pi / 2) / np.pi * TURNS) % TURNS
    which = np.floor(turn).astype(int) % TURNS
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    each = np.stack([cv2.dilate((on & (which == t)).astype(np.uint8), k) for t in range(TURNS)])
    near = (each | np.roll(each, 1, 0) | np.roll(each, -1, 0)).astype(bool)
    return Marks(on, turn, near)


def strongest_lines(marks: Marks, most: int = MOST_LINES) -> np.ndarray:
    """(N, 3) lines a, b, c with ax + by = c. After each, its marks are taken away."""
    y, x = np.nonzero(marks.on)
    across = (marks.turn[y, x] / TURNS) * np.pi - np.pi / 2  # direction of the normal
    p, size = np.stack([x, y], -1).astype(float), np.hypot(*marks.on.shape)
    steps, bins = 360, int(size) + 1
    out: list[np.ndarray] = []
    free = np.ones(len(p), bool)
    spread = np.deg2rad(np.arange(-8, 8.1, 1.0))
    angle = (across[:, None] + spread) % np.pi
    a = np.round(angle / np.pi * steps).astype(int) % steps
    t = a * np.pi / steps
    r = np.round((p[:, :1] * np.cos(t) + p[:, 1:] * np.sin(t) + size) / 2).astype(int)
    cell = a * bins + r
    votes = np.bincount(cell.ravel(), minlength=steps * bins).astype(float)
    while len(out) < most:
        table = cv2.GaussianBlur(votes.reshape(steps, bins), (3, 3), 0)
        i, j = np.unravel_index(table.argmax(), table.shape)
        if table[i, j] < 0.02 * size:
            break
        n = np.array([np.cos(i * np.pi / steps), np.sin(i * np.pi / steps)])
        c = 2 * j - size
        turned = np.abs((across - i * np.pi / steps + np.pi / 2) % np.pi - np.pi / 2)
        for wide in (4.0, 2.5, 2.0):
            mine = free & (np.abs(p @ n - c) < wide) & (turned < 0.2)
            if mine.sum() < 12:
                break
            q = p[mine]
            m = q.mean(0)
            n = np.linalg.svd(q - m, full_matrices=False)[2][1]
            c = m @ n
        out.append(np.array([*n, c]))
        gone = free & (np.abs(p @ n - c) < 4) & (turned < 0.3)
        if not gone.any():
            votes[max(0, i - 1) * bins : (i + 2) * bins] *= 0.5
            continue
        votes -= np.bincount(cell[gone].ravel(), minlength=steps * bins)
        free &= ~gone
    return np.array(out).reshape(-1, 3)


def _basis(p: np.ndarray) -> np.ndarray:
    """(..., 4, 2) points -> (..., 3, 3): the projective map from the standard frame to them."""
    q = np.concatenate([p, np.ones((*p.shape[:-1], 1))], -1)
    A = np.swapaxes(q[..., :3, :], -1, -2)
    ok = np.abs(np.linalg.det(A)) > 1e-9
    A = np.where(ok[..., None, None], A, np.eye(3))
    k = np.linalg.solve(A, q[..., 3, :, None])[..., 0]
    return np.where(ok[..., None, None], A * k[..., None, :], np.nan)


def _possible(H: np.ndarray) -> np.ndarray:
    """(N, 3, 3) -> which of them a level-headed camera near the court could have made."""
    with np.errstate(all="ignore"):
        a, b, d, e, g, i = H[:, 0, 0], H[:, 0, 1], H[:, 1, 0], H[:, 1, 1], H[:, 2, 0], H[:, 2, 1]
        l0, l1 = g * i, g * g - i * i
        r0, r1 = -(a * b + d * e), -(a * a + d * d - b * b - e * e)
        square = (l0 * r0 + l1 * r1) / (l0 * l0 + l1 * l1)
        f = np.sqrt(square)
        M = H.copy()
        M[:, :2] /= f[:, None, None]
        M *= (
            2
            / (np.linalg.norm(M[:, :, 0], axis=1) + np.linalg.norm(M[:, :, 1], axis=1))[
                :, None, None
            ]
        )
        x, y, move = M[:, :, 0], M[:, :, 1], M[:, :, 2]
        nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
        square_on = (np.abs((x * y).sum(1)) < 0.15 * nx * ny) & (np.abs(nx - ny) < 0.15)
        z = np.cross(x, y)  # up, in camera directions
        at = np.stack([-(x * move).sum(1), -(y * move).sum(1), -(z * move).sum(1)], -1)
        upright = -z[:, 1] > 0.5  # picture y points down; the camera isn't on its side
        return (
            (f > FOCAL[0]) & (f < FOCAL[1]) & square_on & upright
            & (at[:, 2] > HEIGHT[0]) & (at[:, 2] < HEIGHT[1])
            & (at[:, 1] < 0) & (np.hypot(at[:, 0], at[:, 1]) < FAR)
        )  # fmt: skip


def _candidates(lines: np.ndarray, size: tuple[int, int], court: Court) -> np.ndarray:
    """(N, 3, 3) homographies from court metres to the unit picture."""
    half = np.hypot(*size) / 2
    # The same lines in unit coordinates.
    L = np.column_stack([lines[:, :2], (lines[:, 2] - lines[:, :2] @ (np.array(size) / 2)) / half])
    meet = np.full((len(L), len(L), 2), np.nan)
    for i, j in combinations(range(len(L)), 2):
        A = L[[i, j], :2]
        if abs(np.linalg.det(A)) > 0.02:
            meet[i, j] = meet[j, i] = np.linalg.solve(A, L[[i, j], 2])
    pairs = list(combinations(range(len(L)), 2))
    # Every order of the second pair, because left and right or near and far may be swapped.
    quads = np.array(
        [
            [meet[i, k], meet[j, k], meet[j, m], meet[i, m]]
            for i, j in pairs
            for k, m in pairs
            if len({i, j, k, m}) == 4
        ]
    ).reshape(-1, 4, 2)
    quads = quads[np.isfinite(quads).all((1, 2)) & (np.abs(quads) < 20).all((1, 2))]
    if not len(quads):
        return np.empty((0, 3, 3))
    image = _basis(quads)
    out = []
    along = sorted({a[0] for a, b in court.paint if a[0] == b[0]})
    across = sorted({a[1] for a, b in court.paint if a[1] == b[1]})
    for x0, x1 in combinations(along, 2):
        for y0, y1 in combinations(across, 2):
            for left, right, near, far in (
                (x0, x1, y0, y1),
                (x1, x0, y0, y1),
                (x0, x1, y1, y0),
                (x1, x0, y1, y0),
            ):
                corners = np.array([[left, near], [right, near], [right, far], [left, far]])
                H = image @ np.linalg.inv(_basis(corners))
                # Positive depth at the four points, which are all in front of the camera.
                w = H[:, 2] @ np.column_stack([corners, np.ones(4)]).T
                H = H * np.sign(w[:, :1])[:, None]
                H = H[(w * np.sign(w[:, :1]) > 0).all(1)]
                out.append(H[_possible(H)])
    return np.concatenate(out)


def _samples(court: Court, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points along the court lines, and the direction of the line.

    `step` is in metres on a tennis court, and shorter on a smaller one.
    """
    p, d = [], []
    step *= court.half_length / TENNIS.half_length
    for a, b in court.paint:
        a, b = np.array(a), np.array(b)
        length = np.linalg.norm(b - a)
        k = int(length / step)
        p.append(a + (b - a) * ((np.arange(k) + 0.5) / k)[:, None])
        d.append(np.tile((b - a) / length, (k, 1)))
    return np.concatenate(p), np.concatenate(d)


def _look(
    H: np.ndarray, lens: float, marks: Marks, court: Court, step: float
) -> tuple[np.ndarray, ...]:
    """For (N, 3, 3): whether each sample is in the picture, on a mark, and its length in pixels."""
    h, w = marks.on.shape
    p, d = _samples(court, step)
    ends, half = [], d * step / 2 * court.half_length / TENNIS.half_length
    for q in (p - half, p + half):
        v = np.column_stack([q, np.ones(len(q))]) @ np.swapaxes(H, 1, 2)
        with np.errstate(all="ignore"):
            u = np.where(v[..., 2:] > 1e-6, v[..., :2] / v[..., 2:], np.nan)
            ends.append(from_unit(distort(u, lens) if lens else u, (w, h)))
    a, b = ends
    mid, along = (a + b) / 2, b - a
    seen = (np.isfinite(mid) & (mid >= 0) & (mid < [w - 1, h - 1])).all(-1)
    at = np.where(seen[..., None], np.nan_to_num(mid), 0).round().astype(int)
    turn = np.arctan2(along[..., 1], along[..., 0]) / np.pi * TURNS
    which = np.floor(np.nan_to_num(turn)).astype(int) % TURNS
    hit = marks.near[which, at[..., 1], at[..., 0]] & seen
    size = np.where(seen, np.nan_to_num(np.hypot(along[..., 0], along[..., 1])), 0)
    return seen, hit, size


def _scores(
    H: np.ndarray, marks: Marks, court: Court, lens: float = 0.0, step: float = 0.5
) -> np.ndarray:
    """Pixels of court line that are there, less the ones that are missing."""
    out = []
    for part in np.array_split(H, max(1, len(H) // 2000)):
        _, hit, size = _look(part, lens, marks, court, step)
        size = np.minimum(size, 40)
        out.append(((hit * 1.0 - (~hit) * 0.7) * size).sum(1))
    return np.concatenate(out)


def _settle(
    H: np.ndarray, marks: Marks, court: Court, reaches: Sequence[float], lens: float | None
) -> tuple[np.ndarray, float]:
    """Move the court onto the marks near its lines. With `lens` None, find the curvature too."""
    h, w = marks.on.shape
    p, d = _samples(court, 0.25)
    ink = marks.on
    bend = lens or 0.0
    H = H / np.linalg.norm(H)
    local = np.diag([0.1, 0.1, 1.0])  # tens of metres, so that all numbers are about as large
    for reach in reaches:
        pos = from_unit(distort(project(H, p), bend), (w, h))
        ahead = from_unit(distort(project(H, p + d * 0.05), bend), (w, h)) - pos
        with np.errstate(all="ignore"):
            normal = (
                np.stack([-ahead[:, 1], ahead[:, 0]], -1) / np.linalg.norm(ahead, axis=1)[:, None]
            )
        steps = np.arange(-reach, reach + 0.1, 0.5)
        look = pos[:, None] + normal[:, None] * steps[:, None]
        ok = (np.isfinite(look) & (look >= 0) & (look < [w - 1, h - 1])).all((1, 2))
        if ok.sum() < 20:
            return H, bend
        at = look[ok].round().astype(int)
        turn = np.arctan2(ahead[ok, 1], ahead[ok, 0]) / np.pi * TURNS
        off = np.abs(
            (marks.turn[at[..., 1], at[..., 0]] - turn[:, None] + TURNS / 2) % TURNS - TURNS / 2
        )
        on = ink[at[..., 1], at[..., 0]] & (off < 1.2)
        some = on.sum(1) > 0
        if some.sum() < 20:
            return H, bend
        shift = (on * steps).sum(1)[some] / on.sum(1)[some]
        q, n = p[ok][some], normal[ok][some]
        goal = ((pos[ok][some] + n * shift[:, None]) * n).sum(1)

        start = (H @ np.linalg.inv(local)).ravel()
        scale = start[8]
        start = np.append(start[:8] / scale, bend if lens is None else [])

        def unpack(v: np.ndarray, start_bend: float = bend) -> tuple[np.ndarray, float]:
            return np.append(v[:8], 1).reshape(3, 3) @ local, (
                float(v[8]) if lens is None else start_bend
            )

        def miss(v: np.ndarray, q=q, n=n, goal=goal) -> np.ndarray:
            M, k = unpack(v)
            u = from_unit(distort(project(M, q), k), (w, h))
            return np.nan_to_num((u * n).sum(1) - goal, nan=50.0)

        limit = np.append(np.full(8, np.inf), 0.3 if lens is None else [])
        fit = least_squares(
            miss,
            start,
            loss="soft_l1",
            f_scale=0.7,
            bounds=(-limit, limit),
            x_scale="jac",
            max_nfev=30,
        )
        M, bend = unpack(fit.x)
        H = M * np.sign(scale)
    return H, bend


def _resize(picture: np.ndarray, width: int) -> np.ndarray:
    h, w = picture.shape[:2]
    k = min(1.0, width / max(w, h))
    return cv2.resize(picture, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


def find_court(pictures: Sequence[np.ndarray], court: Court = TENNIS) -> Points:
    """Pictures of one fixed camera -> named points in pixels. More pictures hide the players."""
    size = (pictures[0].shape[1], pictures[0].shape[0])
    sharp = [_resize(p, 2 * WIDTH) for p in pictures]
    full = np.median(np.stack(sharp), 0).astype(np.uint8) if len(sharp) > 1 else sharp[0]
    if court.sport == "badminton":  # its lines are often yellow, which is white without the blue
        full = full.copy()
        full[..., 0] = full[..., 1:].min(-1)
    small = _resize(full, WIDTH)
    marks = white_marks(small)
    lines = strongest_lines(marks)
    H = (
        _candidates(lines, (small.shape[1], small.shape[0]), court)
        if len(lines) >= 4
        else np.empty((0, 3, 3))
    )
    if not len(H):
        raise CourtError(NOT_FOUND)
    best = H[np.argsort(-_scores(H, marks, court, step=1.0))[:400]]
    best = best[np.argsort(-_scores(best, marks, court))[:40]]
    settled = np.stack([_settle(h, marks, court, (6, 4), 0.0)[0] for h in best])
    good = settled[np.argsort(-_scores(settled, marks, court))[:6]]
    tries = [_settle(h, marks, court, (6, 5, 4, 3), None) for h in good]
    H1, lens = max(tries, key=lambda t: _scores(t[0][None], marks, court, t[1])[0])
    fine = white_marks(full)
    H1, lens = _settle(H1, fine, court, (6, 4, 3), None)
    _, hit, length = _look(H1[None], lens, fine, court, 0.25)
    if (
        not _possible(H1[None] * np.sign(H1[2, 2]))[0]
        or (hit * length).sum() < MIN_SEEN * length.sum()
    ):
        raise CourtError(NOT_FOUND)
    return _named(H1, lens, size, hit[0], court)


def _named(
    H: np.ndarray, lens: float, size: tuple[int, int], hit: np.ndarray, court: Court
) -> Points:
    """The landmarks inside the picture where a line was really found close by."""
    p, _ = _samples(court, 0.25)
    reach = 1.5 * court.half_length / TENNIS.half_length
    points: Points = {}
    for name, xy in court.landmarks.items():
        x, y = from_unit(distort(project(H, np.array(xy)), lens), size)
        close = np.linalg.norm(p - xy, axis=1) < reach
        if 0 <= x < size[0] and 0 <= y < size[1] and hit[close].mean() > 0.5:
            points[name] = (round(float(x), 1), round(float(y), 1))
    if not is_spread(list(points), court):
        raise CourtError(NOT_FOUND)
    return points

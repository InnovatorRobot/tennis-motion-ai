"""The tennis court, and the mapping between a fixed camera's pixels and court metres.

Court coordinates are metres on the ground, with the origin under the middle of the net. Seen from
behind the near baseline, x points right and y points away. With several cameras, "near" must mean
the same end of the court for all of them, so that they share one coordinate system.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .kinematics import LAN, RAN

ANKLE_HEIGHT = 0.09
HALF_LENGTH, HALF_DOUBLES, HALF_SINGLES, SERVICE = 11.885, 5.485, 4.115, 6.40

# Points that are easy to recognise in a picture. Sizes are measured to the outside of the lines.
LANDMARKS: dict[str, tuple[float, float]] = {
    f"{end}_{name}": (x, sign * y)
    for end, sign in (("near", -1), ("far", 1))
    for name, x, y in (
        ("left_doubles", -HALF_DOUBLES, HALF_LENGTH),
        ("left_singles", -HALF_SINGLES, HALF_LENGTH),
        ("baseline_center", 0.0, HALF_LENGTH),
        ("right_singles", HALF_SINGLES, HALF_LENGTH),
        ("right_doubles", HALF_DOUBLES, HALF_LENGTH),
        ("service_left", -HALF_SINGLES, SERVICE),
        ("service_center", 0.0, SERVICE),
        ("service_right", HALF_SINGLES, SERVICE),
    )
}

LINES: list[tuple[tuple[float, float], tuple[float, float]]] = [
    *(((-HALF_DOUBLES, y), (HALF_DOUBLES, y)) for y in (-HALF_LENGTH, HALF_LENGTH)),
    *(((-HALF_SINGLES, y), (HALF_SINGLES, y)) for y in (-SERVICE, SERVICE)),
    *(
        ((x, -HALF_LENGTH), (x, HALF_LENGTH))
        for x in (-HALF_DOUBLES, -HALF_SINGLES, HALF_SINGLES, HALF_DOUBLES)
    ),
    ((0.0, -SERVICE), (0.0, SERVICE)),
]


class CourtError(ValueError):
    """The court can't be calibrated. The message is written for the end user."""


def project(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Apply a homography to (..., 2) points. Points behind the camera or horizon become NaN."""
    p = np.asarray(xy, float) @ H[:, :2].T + H[:, 2]
    w = p[..., 2:]
    return p[..., :2] / np.where(w > 1e-9, w, np.nan)


def undistort(p: np.ndarray, lens: float) -> np.ndarray:
    """Straighten lens curvature with the one-parameter division model. 0 means no curvature."""
    return p / (1 + lens * (p**2).sum(-1, keepdims=True))


def distort(p: np.ndarray, lens: float) -> np.ndarray:
    """Exact inverse of `undistort`. Points that the lens can't show become NaN."""
    root = 1 - 4 * lens * (p**2).sum(-1, keepdims=True)
    return 2 * p / (1 + np.sqrt(np.where(root >= 0, root, np.nan)))


@dataclass(frozen=True)
class Calibration:
    """One fixed camera. It stays valid until the camera moves or zooms."""

    size: tuple[int, int]  # width, height in pixels
    homography: list[list[float]]  # court metres -> straightened image, in half diagonals
    lens: float  # radial distortion; 0 when no correction was needed
    points: dict[str, tuple[float, float]]  # the clicked pixels
    errors: dict[str, float]  # metres, for each point when it was left out of the fit

    def to_court(self, pixels: np.ndarray) -> np.ndarray:
        """(..., 2) pixels -> metres. Only right for things that touch the ground."""
        p = undistort(to_unit(pixels, self.size), self.lens)
        return project(np.linalg.inv(np.array(self.homography)), p)

    def to_image(self, court: np.ndarray) -> np.ndarray:
        """(..., 2) metres on the ground -> pixels."""
        return from_unit(distort(project(np.array(self.homography), court), self.lens), self.size)

    def pixels_per_metre(self, court: np.ndarray) -> np.ndarray:
        """(...) size in the picture of one metre facing the camera, at (..., 2) ground points."""
        court = np.asarray(court, float)
        a, b = ((self.to_image(court + d) - self.to_image(court - d)) for d in np.eye(2) / 20)
        a, b = a * 10, b * 10
        # The larger singular value: ground directions along the view look shorter than they are.
        s, d = (a**2 + b**2).sum(-1), a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        return np.sqrt((s + np.sqrt(np.maximum(s**2 - 4 * d**2, 0))) / 2)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Calibration:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            w, h = d.pop("size")
            points = {n: (float(x), float(y)) for n, (x, y) in d.pop("points").items()}
            c = cls(size=(int(w), int(h)), points=points, **d)
            if np.array(c.homography, float).shape != (3, 3):
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError):
            raise CourtError(f"This isn't a court calibration file: {path}") from None
        return c


def ground_position(
    keypoints: np.ndarray, boxes: np.ndarray, c: Calibration, min_confidence: float = 0.3
) -> np.ndarray:
    """(..., 17, 3) and (..., 5) -> (..., 2) metres: where each person stands. NaN if unknown.

    Uses the ankles, or the bottom of the box when they are hidden. Someone cut off by the bottom
    of the picture has no known position. If much is missing, that holds even when the model gives
    ankles, because then they are a guess. A jump looks like a step away from the camera.
    """
    ankles = keypoints[..., [LAN, RAN], :]
    ok = ankles[..., 2] > min_confidence
    n = ok.sum(-1)[..., None]
    feet = np.where(ok[..., None], ankles[..., :2], 0).sum(-2) / np.maximum(n, 1)
    # Ankles are above the ground, which would place far players up to half a metre too far away.
    drop = ANKLE_HEIGHT * c.pixels_per_metre(c.to_court(feet))
    feet = feet + np.stack([np.zeros_like(drop), drop], -1)
    bottom = np.stack([(boxes[..., 0] + boxes[..., 2]) / 2, boxes[..., 3]], -1)
    cut = boxes[..., 3:4] >= c.size[1] - 2
    height = boxes[..., 3:4] - boxes[..., 1:2]
    whole = height > 0.75 * 1.75 * c.pixels_per_metre(c.to_court(bottom))[..., None]
    known = np.where(n > 0, ~cut | whole, ~cut)
    return c.to_court(np.where(known, np.where(n > 0, feet, bottom), np.nan))


def to_unit(pixels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Pixels -> origin at the image centre, in units of half the diagonal."""
    return (np.asarray(pixels, float) - np.array(size) / 2) / (np.hypot(*size) / 2)


def from_unit(p: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return p * (np.hypot(*size) / 2) + np.array(size) / 2

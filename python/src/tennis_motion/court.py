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


def to_unit(pixels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Pixels -> origin at the image centre, in units of half the diagonal."""
    return (np.asarray(pixels, float) - np.array(size) / 2) / (np.hypot(*size) / 2)


def from_unit(p: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return p * (np.hypot(*size) / 2) + np.array(size) / 2

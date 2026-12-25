"""Did the camera move while it filmed? Then the marked court no longer fits."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np

from .court import Calibration

WIDTH = 960  # pictures are compared at this width
LIMIT = 0.004  # a smaller shift, as a share of the picture's height, doesn't matter


@dataclass
class Watch:
    """Passes frames on, and compares about one per second with the first one."""

    frames: Iterable[np.ndarray]
    fps: float
    c: Calibration
    shift: list[float] = field(default_factory=list)  # share of the height; NaN when unknown
    metres: list[float] = field(default_factory=list)  # what that means on the court
    _first: np.ndarray | None = None
    _spots: np.ndarray | None = None

    def __iter__(self) -> Iterator[np.ndarray]:
        step = max(1, round(self.fps))
        for i, f in enumerate(self.frames):
            if i % step == 0:
                shift, metres = self._compare(f)
                self.shift.append(shift)
                self.metres.append(metres)
            yield f

    def _compare(self, frame: np.ndarray) -> tuple[float, float]:
        k = WIDTH / frame.shape[1]
        grey = cv2.cvtColor(cv2.resize(frame, None, fx=k, fy=k), cv2.COLOR_BGR2GRAY)
        if self._first is None:
            self._first = grey
            self._spots = cv2.goodFeaturesToTrack(grey, 400, 0.01, 12)
            return 0.0, 0.0
        if self._spots is None or len(self._spots) < 20:
            return np.nan, np.nan
        size = dict(winSize=(31, 31), maxLevel=4)
        there, ok, _ = cv2.calcOpticalFlowPyrLK(self._first, grey, self._spots, None, **size)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(grey, self._first, there, None, **size)
        good = (ok & ok2).ravel().astype(bool)
        good &= np.linalg.norm(back - self._spots, axis=-1).ravel() < 1
        if good.sum() < 20:
            return np.nan, np.nan
        # Players and spectators move too. What most of the picture does is the camera.
        H, fits = cv2.findHomography(self._spots[good], there[good], cv2.RANSAC, 1.5)
        if H is None or fits.sum() < max(20, 0.4 * good.sum()):
            return np.nan, np.nan
        wide, long = self.c.court.half_doubles, self.c.court.half_length
        corners = np.array([[x, y] for x in (-wide, wide) for y in (-long, 0, long)])
        before = self.c.to_image(corners)
        seen = ((before >= 0) & (before < self.c.size)).all(1)
        if not seen.any():
            return np.nan, np.nan
        after = cv2.perspectiveTransform((before[seen] * k)[None].astype(float), H)[0] / k
        pixels = np.linalg.norm(after - before[seen], axis=1)
        metres = np.linalg.norm(self.c.to_court(after) - corners[seen], axis=1)
        return float(np.median(pixels) / self.c.size[1]), float(np.nanmedian(metres))


def moves(shift: np.ndarray, metres: np.ndarray) -> dict[str, float] | None:
    """When the camera first moved, and how far off that puts positions. None if it stood still."""
    known = np.flatnonzero(np.isfinite(shift))
    off = known[shift[known] > LIMIT]
    # One odd picture isn't enough, unless there are only a few.
    if len(off) < min(2, max(1, len(known) - 1)):
        return None
    return {"seconds": float(off[0]), "metres": float(np.nanmax(metres[off]))}

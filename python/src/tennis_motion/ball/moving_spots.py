"""Finds small spots that are brighter than the same place shortly before and after.

This needs a camera that stands still. It has no trained weights, so it doesn't depend on the colour
of the court, and its speed is close to that of reading the video.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np

from .base import BALL_DETECTORS, BallDetector

WORKERS = 4  # pictures searched at the same time


@BALL_DETECTORS.register("moving_spots")
class MovingSpots(BallDetector):
    def __init__(
        self,
        contrast: int = 12,  # how much brighter, out of 255
        seconds: float = 0.067,  # long enough for the ball to leave its own place
        min_area: float = 3,  # pixels in a picture that is 1080 high
        max_area: float = 500,
        most: int = 80,  # keep the clearest spots, so that a waving crowd can't slow things down
    ) -> None:
        self.contrast, self.seconds, self.most = contrast, seconds, most
        self.min_area, self.max_area = min_area, max_area

    def detect(self, frames: Iterable[np.ndarray], fps: float) -> list[np.ndarray]:
        step = max(1, round(self.seconds * fps))
        margin = 2 * step  # a slow ball needs a second look, further away in time
        recent: deque[np.ndarray] = deque(maxlen=2 * margin + 1)
        found, n = [], 0
        waiting: deque[Future] = deque()
        with ThreadPoolExecutor(WORKERS) as pool:
            for f in frames:
                n += 1
                # A yellow or white ball is bright in both green and red.
                light = cv2.min(cv2.extractChannel(f, 1), cv2.extractChannel(f, 2))
                recent.append(cv2.GaussianBlur(light, (3, 3), 0))
                if len(recent) == recent.maxlen:
                    five = [recent[i * step] for i in range(5)]
                    waiting.append(pool.submit(self._spots, *five))
                if len(waiting) > 2 * WORKERS:  # more would only fill the memory
                    found.append(waiting.popleft().result())
            found += [w.result() for w in waiting]
        if n < recent.maxlen:
            return [np.empty((0, 2))] * n
        nothing = [np.empty((0, 2))] * margin
        return nothing + found + nothing

    def _spots(self, *five: np.ndarray) -> np.ndarray:
        """The spots in the middle one of five pictures, which are `seconds` apart."""
        now = five[2]
        before, after = cv2.min(five[0], five[1]), cv2.min(five[3], five[4])
        gain = cv2.min(cv2.subtract(now, before), cv2.subtract(now, after))
        mask = cv2.threshold(gain, self.contrast, 1, cv2.THRESH_BINARY)[1]
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
        scale = (now.shape[0] / 1080) ** 2
        area = stats[:, cv2.CC_STAT_AREA]
        ok = (area >= max(2, self.min_area * scale)) & (area <= self.max_area * scale)
        ok[0] = False  # the background
        xy = centres[ok]
        if len(xy) > self.most:
            i = np.round(xy).astype(int)
            xy = xy[np.argsort(-gain[i[:, 1], i[:, 0]].astype(int))[: self.most]]
        return xy

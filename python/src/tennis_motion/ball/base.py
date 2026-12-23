from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np

from ..registry import Registry


class BallDetector(ABC):
    @abstractmethod
    def detect(self, frames: Iterable[np.ndarray], fps: float) -> list[np.ndarray]:
        """Everything that may be the ball: an (n, 2) array of x, y in pixels for every frame.

        Wrong guesses are fine, because `find_path` keeps only what flies like a ball. A ball that
        is left out here can only be recovered by filling a short gap.
        """


BALL_DETECTORS: Registry[BallDetector] = Registry("ball detector")

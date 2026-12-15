from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..registry import Registry
from ..schema import Detections


class PlayerTracker(ABC):
    @abstractmethod
    def track(self, frames: list[Detections]) -> np.ndarray:
        """Return (T, 17, 3) keypoints of the main player, NaN where the player is lost."""


TRACKERS: Registry[PlayerTracker] = Registry("tracker")

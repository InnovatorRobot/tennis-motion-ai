from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..court import Calibration
from ..registry import Registry
from ..schema import Detections, PlayerTracks


class PlayerTracker(ABC):
    @abstractmethod
    def track(self, frames: list[Detections]) -> np.ndarray:
        """Return (T, 17, 3) keypoints of the main player, NaN where the player is lost."""


TRACKERS: Registry[PlayerTracker] = Registry("tracker")


class CourtTracker(ABC):
    @abstractmethod
    def track(self, frames: list[Detections], court: Calibration, fps: float) -> PlayerTracks:
        """Follow the player at the near end (first) and at the far end (second)."""


COURT_TRACKERS: Registry[CourtTracker] = Registry("court tracker")

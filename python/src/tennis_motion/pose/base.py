from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np

from ..registry import Registry
from ..schema import Detections


class PoseModel(ABC):
    @abstractmethod
    def detect(self, frames: Iterable[np.ndarray]) -> list[Detections]:
        """Return one Detections per BGR frame, in order, with COCO-17 keypoints in pixels."""

    # Matches show many people, but only the players matter. A model that needs extra time for each
    # person's joints can split the work in two steps. In between, others are left out.

    def find(self, frames: Iterable[np.ndarray]) -> list[Detections]:
        """Like `detect`, but the keypoints may still be missing, with confidence 0."""
        return self.detect(frames)

    def add_joints(self, frame: np.ndarray, d: Detections) -> Detections:
        """Fill in what `find` left out."""
        return d


POSE_MODELS: Registry[PoseModel] = Registry("pose model")

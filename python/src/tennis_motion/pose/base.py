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


POSE_MODELS: Registry[PoseModel] = Registry("pose model")

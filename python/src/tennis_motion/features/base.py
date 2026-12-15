from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..registry import Registry
from ..schema import Swing


class FeatureExtractor(ABC):
    @abstractmethod
    def __call__(self, swing: Swing) -> np.ndarray:
        """Return a 1-D vector whose length is the same for every swing."""


FEATURES: Registry[FeatureExtractor] = Registry("feature extractor")

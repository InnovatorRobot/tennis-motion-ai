from __future__ import annotations

from abc import ABC, abstractmethod

from ..registry import Registry
from ..schema import Phases, Swing


class SwingSegmenter(ABC):
    @abstractmethod
    def segment(self, swing: Swing) -> Phases:
        """Find the phases of a forehand. Raise SwingError if there is no whole swing."""


SEGMENTERS: Registry[SwingSegmenter] = Registry("segmenter")

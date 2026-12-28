from __future__ import annotations

from abc import ABC, abstractmethod

from ..config import ExperimentConfig
from ..registry import Registry
from ..schema import Phases, Swing


class SwingSegmenter(ABC):
    @abstractmethod
    def segment(self, swing: Swing) -> Phases:
        """Find the phases of one kind of stroke. Raise SwingError if there is no whole swing."""


def build_segmenters(cfg: ExperimentConfig) -> dict[str, SwingSegmenter]:
    """One for each stroke that can be analysed."""
    specs = {"forehand": cfg.segmenter, **cfg.segmenters}
    return {stroke: SEGMENTERS.build(spec) for stroke, spec in specs.items()}


SEGMENTERS: Registry[SwingSegmenter] = Registry("segmenter")

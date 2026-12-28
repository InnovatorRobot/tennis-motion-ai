from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..kinematics import hips, shoulders
from ..schema import Phases, Swing


@dataclass(frozen=True)
class MetricContext:
    """What a metric function gets: joints in torso lengths (y up) and the phase frames."""

    j: np.ndarray
    fps: float
    start: int
    back_end: int
    peak: int
    end: int

    @property
    def hips(self) -> np.ndarray:
        return hips(self.j)

    @property
    def shoulders(self) -> np.ndarray:
        return shoulders(self.j)


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str
    fn: Callable[[MetricContext], float]
    strokes: tuple[str, ...]


METRICS: dict[str, Metric] = {}


def metric(
    label: str, unit: str, strokes: tuple[str, ...] = ("forehand",)
) -> Callable[[Callable[[MetricContext], float]], Callable]:
    """Register a function as a metric for some strokes, under the function's own name."""

    def add(fn: Callable[[MetricContext], float]) -> Callable:
        if fn.__name__ in METRICS:
            raise ValueError(f"Metric '{fn.__name__}' is already registered")
        METRICS[fn.__name__] = Metric(fn.__name__, label, unit, fn, strokes)
        return fn

    return add


def compute_metrics(swing: Swing, ph: Phases, stroke: str = "forehand") -> dict[str, float]:
    ctx = MetricContext(swing.joints, swing.fps, **ph.as_dict())
    return {k: float(m.fn(ctx)) for k, m in METRICS.items() if stroke in m.strokes}

"""Metrics that only make sense for backhands. The shared ones are in forehand.py."""

from ..kinematics import RWR
from .base import MetricContext, metric


@metric("Backswing reach across the body", "torso", ("backhand",))
def cross_reach(c: MetricContext) -> float:
    return c.j[c.back_end, RWR, 0] - c.hips[c.back_end, 0]

"""Metrics for forehands, most of them for backhands too.

Add one by writing a function here: training and the app pick it up.
"""

import numpy as np

from ..kinematics import (
    LAN,
    LHIP,
    LKN,
    LSH,
    NOSE,
    RAN,
    REL,
    RHIP,
    RKN,
    RSH,
    RWR,
    angle,
    hand_speed,
    turn,
)  # fmt: skip
from .base import MetricContext, metric

GROUND = ("forehand", "backhand")


@metric("Peak hand speed", "torso/s", GROUND)
def peak_speed(c: MetricContext) -> float:
    return hand_speed(c.j, c.fps)[c.peak]


@metric("Backswing time", "s", GROUND)
def back_time(c: MetricContext) -> float:
    return (c.back_end - c.start) / c.fps


@metric("Forward swing time", "s", GROUND)
def fwd_time(c: MetricContext) -> float:
    return (c.peak - c.back_end) / c.fps


@metric("Follow-through time", "s", GROUND)
def follow_time(c: MetricContext) -> float:
    return (c.end - c.peak) / c.fps


@metric("Shoulder turn in backswing", "°", GROUND)
def shoulder_turn(c: MetricContext) -> float:
    return turn(c.j, LSH, RSH)[c.start : c.peak + 1].max()


@metric("Hip turn in backswing", "°", GROUND)
def hip_turn(c: MetricContext) -> float:
    return turn(c.j, LHIP, RHIP)[c.start : c.peak + 1].max()


@metric("Elbow angle at peak speed", "°", GROUND)
def elbow_peak(c: MetricContext) -> float:
    return angle(c.j[c.peak, RSH], c.j[c.peak, REL], c.j[c.peak, RWR])


@metric("Backswing reach to the side", "torso")
def back_reach(c: MetricContext) -> float:
    return -(c.j[c.back_end, RWR, 0] - c.hips[c.back_end, 0])


@metric("Low-to-high hand path", "torso", GROUND)
def low_to_high(c: MetricContext) -> float:
    y = c.j[:, RWR, 1]
    return y[c.peak : c.end + 1].max() - y[c.back_end : c.peak + 1].min()


@metric("Finish height above shoulders", "torso", GROUND)
def finish_height(c: MetricContext) -> float:
    return (c.j[:, RWR, 1] - c.shoulders[:, 1])[c.peak : c.end + 1].max()


@metric("Stance width at peak speed", "torso", GROUND)
def stance(c: MetricContext) -> float:
    return np.linalg.norm(c.j[c.peak, LAN] - c.j[c.peak, RAN])


@metric("Deepest knee angle", "°", GROUND)
def knee_bend(c: MetricContext) -> float:
    right = angle(c.j[:, RHIP], c.j[:, RKN], c.j[:, RAN])
    left = angle(c.j[:, LHIP], c.j[:, LKN], c.j[:, LAN])
    return np.minimum(right, left)[c.start : c.peak + 1].min()


@metric("Sideways trunk lean at peak speed", "°", GROUND)
def trunk_lean(c: MetricContext) -> float:
    x, y = c.shoulders[c.peak] - c.hips[c.peak]
    return np.degrees(np.arctan2(abs(x), y))


@metric("Head movement in forward swing", "torso", GROUND)
def head_move(c: MetricContext) -> float:
    return np.ptp(c.j[c.back_end : c.peak + 1, NOSE], axis=0).max()

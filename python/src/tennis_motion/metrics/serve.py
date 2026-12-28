"""Serve metrics. `back_end` is the trophy position and `peak` is the contact."""

import numpy as np

from ..kinematics import (
    LAN,
    LHIP,
    LKN,
    LSH,
    LWR,
    RAN,
    REL,
    RHIP,
    RKN,
    RSH,
    RWR,
    angle,
    hand_speed,
)  # fmt: skip
from .base import MetricContext, metric

SERVE = ("serve",)


@metric("Peak hand speed", "torso/s", SERVE)
def serve_speed(c: MetricContext) -> float:
    return hand_speed(c.j, c.fps)[c.back_end : c.end + 1].max()


@metric("Toss time", "s", SERVE)
def toss_time(c: MetricContext) -> float:
    return (c.back_end - c.start) / c.fps


@metric("Trophy position to contact", "s", SERVE)
def upward_time(c: MetricContext) -> float:
    return (c.peak - c.back_end) / c.fps


@metric("Height of the tossing hand above shoulders", "torso", SERVE)
def toss_height(c: MetricContext) -> float:
    return c.j[c.back_end, LWR, 1] - c.shoulders[c.back_end, 1]


@metric("Shoulder tilt in trophy position", "°", SERVE)
def shoulder_tilt(c: MetricContext) -> float:
    d = c.j[c.back_end, LSH] - c.j[c.back_end, RSH]
    return np.degrees(np.arctan2(d[1], abs(d[0]) + 1e-9))


@metric("Deepest knee angle before contact", "°", SERVE)
def serve_knee_bend(c: MetricContext) -> float:
    right = angle(c.j[:, RHIP], c.j[:, RKN], c.j[:, RAN])
    left = angle(c.j[:, LHIP], c.j[:, LKN], c.j[:, LAN])
    return np.minimum(right, left)[c.start : c.peak + 1].min()


@metric("Rise of the hips into contact", "torso", SERVE)
def leg_drive(c: MetricContext) -> float:
    y = c.hips[:, 1]
    return y[c.peak] - y[c.start : c.peak + 1].min()


@metric("Contact height above shoulders", "torso", SERVE)
def contact_height(c: MetricContext) -> float:
    return c.j[c.peak, RWR, 1] - c.shoulders[c.peak, 1]


@metric("Elbow angle at contact", "°", SERVE)
def contact_elbow(c: MetricContext) -> float:
    return angle(c.j[c.peak, RSH], c.j[c.peak, REL], c.j[c.peak, RWR])


@metric("Sideways trunk lean at contact", "°", SERVE)
def contact_lean(c: MetricContext) -> float:
    x, y = c.shoulders[c.peak] - c.hips[c.peak]
    return np.degrees(np.arctan2(abs(x), y))

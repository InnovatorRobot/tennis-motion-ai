from __future__ import annotations

import numpy as np

from ..kinematics import RWR, hand_speed, hips
from ..schema import Phases, Swing, SwingError
from .base import SEGMENTERS, SwingSegmenter


@SEGMENTERS.register("sweep")
class SweepSegmenter(SwingSegmenter):
    """Finds the hand's biggest sideways sweep across the body, seen from the front.

    It uses position rather than speed alone, because a wrist hidden behind the body makes
    speed spike. All times are in seconds.
    """

    way = -1  # the side of the backswing, as the sign of x

    def __init__(
        self,
        half_window: float = 0.2,
        max_forward: float = 1.0,
        max_backswing: float = 1.5,
        max_follow: float = 1.0,
        start_level: float = 0.15,
        end_level: float = 0.1,
    ) -> None:
        self.half_window, self.max_forward = half_window, max_forward
        self.max_backswing, self.max_follow = max_backswing, max_follow
        self.start_level, self.end_level = start_level, end_level

    def segment(self, swing: Swing) -> Phases:
        j, fps, T = swing.joints, swing.fps, len(swing.joints)
        # A right-hander facing the camera has the racket side on image left (smaller x).
        side = self.way * (j[:, RWR, 0] - hips(j)[:, 0])
        k = max(1, int(self.half_window * fps))
        if 4 * k > T:
            raise SwingError("The clip is too short to contain a whole swing.")
        middle = k + int(np.argmax(side[: T - 2 * k] - side[2 * k :]))
        lo, hi = max(1, middle - k), min(T - 2, middle + k)
        peak = lo + int(np.argmax(hand_speed(j, fps)[lo : hi + 1]))

        a = max(0, peak - int(self.max_forward * fps))
        back_end = min(peak - 1, a + int(np.argmax(side[a : peak + 1])))

        a = max(0, back_end - int(self.max_backswing * fps))
        low = side[a : back_end + 1].min()
        level = low + self.start_level * (side[back_end] - low)
        start = a + int(np.flatnonzero(side[a : back_end + 1] <= level)[-1])

        b = min(T - 1, peak + int(self.max_follow * fps))
        low = side[peak : b + 1].min()
        level = low + self.end_level * max(side[peak] - low, 0)
        end = max(peak + 1, peak + int(np.flatnonzero(side[peak : b + 1] <= level)[0]))
        return Phases(start, back_end, peak, min(end, T - 1))


@SEGMENTERS.register("sweep_backhand")
class BackhandSweep(SweepSegmenter):
    """The same sweep the other way. Works for one and two hands, which move together."""

    way = 1

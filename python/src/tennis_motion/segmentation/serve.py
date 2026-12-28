from __future__ import annotations

import numpy as np

from ..kinematics import LWR, RWR, hips
from ..schema import Phases, Swing, SwingError
from .base import SEGMENTERS, SwingSegmenter


@SEGMENTERS.register("serve")
class ServeSegmenter(SwingSegmenter):
    """The racket hand is highest at contact, and the other hand is highest after the toss.

    `back_end` is the trophy position and `peak` is the contact. All times are in seconds.
    """

    def __init__(
        self,
        max_upward: float = 1.5,
        max_toss: float = 1.5,
        max_follow: float = 1.0,
        start_level: float = 0.15,
        end_level: float = 0.1,
    ) -> None:
        self.max_upward, self.max_toss, self.max_follow = max_upward, max_toss, max_follow
        self.start_level, self.end_level = start_level, end_level

    def segment(self, swing: Swing) -> Phases:
        j, fps, T = swing.joints, swing.fps, len(swing.joints)
        middle = hips(j)[:, 1]
        racket, toss = j[:, RWR, 1] - middle, j[:, LWR, 1] - middle
        # Someone may stand with a raised racket, so look for a high hand that comes down after.
        ahead = max(2, int(0.4 * fps))
        if 3 * ahead > T:
            raise SwingError("The clip is too short to contain a whole serve.")
        drop = np.array([racket[i] - racket[i : i + ahead + 1].min() for i in range(T)])
        peak = 2 + int(np.argmax((racket + 0.5 * drop)[2 : T - 2]))

        a = max(0, peak - int(self.max_upward * fps))
        back_end = min(peak - 1, a + int(np.argmax(toss[a : peak + 1])))

        a = max(0, back_end - int(self.max_toss * fps))
        low = toss[a : back_end + 1].min()
        level = low + self.start_level * (toss[back_end] - low)
        start = a + int(np.flatnonzero(toss[a : back_end + 1] <= level)[-1])

        b = min(T - 1, peak + int(self.max_follow * fps))
        low = racket[peak : b + 1].min()
        level = low + self.end_level * max(racket[peak] - low, 0)
        end = max(peak + 1, peak + int(np.flatnonzero(racket[peak : b + 1] <= level)[0]))
        return Phases(start, back_end, peak, min(end, T - 1))

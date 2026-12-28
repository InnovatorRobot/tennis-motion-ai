from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from ..court import HALF_LENGTH, Calibration
from ..schema import BallPath


def near_play(
    ball: BallPath, c: Calibration, travel: float = 0.4, around: float = 2.0
) -> np.ndarray:
    """(T,) True from `around` seconds before the ball goes up or down the court until after it.

    In play it covers at least `travel` of the court's length within two seconds. A ball bounced
    before a serve doesn't, and neither does a shoe that was mistaken for one. All True when that
    hardly ever happens, because then the ball wasn't found well enough to tell.
    """
    ends = c.to_image(np.array([[0.0, -HALF_LENGTH], [0.0, HALF_LENGTH]]))
    way = ends[1] - ends[0]
    along = (ball.xy - ends[0]) @ way / (way @ way)  # 0 at one baseline and 1 at the other
    known, size = np.isfinite(along), 2 * round(ball.fps) + 1
    top = maximum_filter1d(np.where(known, along, -np.inf), size, mode="nearest")
    low = minimum_filter1d(np.where(known, along, np.inf), size, mode="nearest")
    flies = known & (top - low > travel)
    if flies.sum() <= 0.03 * len(flies):
        return np.ones(len(flies), bool)
    return maximum_filter1d(flies, 2 * round(around * ball.fps) + 1, mode="constant", cval=False)

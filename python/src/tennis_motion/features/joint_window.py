from __future__ import annotations

import numpy as np

from ..kinematics import NOSE, hips, peak_frame
from ..schema import Swing
from .base import FEATURES, FeatureExtractor


@FEATURES.register("joint_window")
class JointWindow(FeatureExtractor):
    """Joint positions relative to the hips, sampled around peak hand speed.

    With velocity=True, the change between samples is appended.
    """

    def __init__(
        self, steps: int = 24, before: float = 0.9, after: float = 0.6, velocity: bool = False
    ) -> None:
        self.steps, self.before, self.after, self.velocity = steps, before, after, velocity

    def __call__(self, swing: Swing) -> np.ndarray:
        j, fps = swing.joints, swing.fps
        peak = peak_frame(j, fps)
        t = np.linspace(peak - self.before * fps, peak + self.after * fps, self.steps)
        rel = (j[:, [NOSE, *range(5, 17)]] - hips(j)[:, None]).reshape(len(j), -1)
        idx = np.arange(len(j))
        x = np.stack([np.interp(t, idx, rel[:, k]) for k in range(rel.shape[1])], 1)
        return (
            np.concatenate([x.ravel(), np.diff(x, axis=0).ravel()]) if self.velocity else x.ravel()
        )

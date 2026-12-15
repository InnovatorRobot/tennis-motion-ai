"""Rewrite shared/golden/swings.json. Only run this after changing the algorithms on purpose."""

import json
import sys
from pathlib import Path

import numpy as np

from tennis_motion.config import PreprocessConfig, find_root
from tennis_motion.features import JointWindow
from tennis_motion.metrics import compute_metrics
from tennis_motion.preprocess import to_swing
from tennis_motion.schema import PoseSequence
from tennis_motion.segmentation import SweepSegmenter

sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
from synthetic import SIZE, make_keypoints

cases = []
for name, seed, frames, fps, hand in [
    ("plain", 0, 75, 30.0, "right"),
    ("resampled_18fps", 1, 45, 18.0, "right"),
    ("left_hand_input", 2, 75, 30.0, "left"),
    ("gap", 3, 75, 30.0, "right"),
]:
    kp = np.round(make_keypoints("forehand", seed, frames, fps).astype(float), 3)
    if name == "left_hand_input":
        from tennis_motion.kinematics import MIRROR

        kp = kp[:, MIRROR]
        kp[..., 0] = np.round(SIZE[0] - kp[..., 0], 3)
    if name == "gap":
        kp[30:34, 10, 2] = 0.0  # the racket wrist is lost for four frames
    swing = to_swing(PoseSequence(kp, fps, SIZE), PreprocessConfig(), hand)
    phases = SweepSegmenter().segment(swing)
    cases.append(
        {
            "name": name,
            "fps": fps,
            "size": SIZE,
            "hand": hand,
            "keypoints": kp.tolist(),
            "expected": {
                "phases": phases.as_dict(),
                "metrics": {k: round(v, 6) for k, v in compute_metrics(swing, phases).items()},
                "joint_window": np.round(JointWindow()(swing), 6).tolist(),
            },
        }
    )
out = find_root() / "shared" / "golden" / "swings.json"
out.write_text(json.dumps({"version": 1, "cases": cases}, separators=(",", ":")) + "\n")
print(f"Wrote {len(cases)} cases to {out}")

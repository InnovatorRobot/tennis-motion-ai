"""Keeps Python in step with shared/golden, which the C++ version must reproduce too."""

import json

import numpy as np

from tennis_motion.config import PreprocessConfig, find_root
from tennis_motion.features import JointWindow
from tennis_motion.metrics import compute_metrics
from tennis_motion.preprocess import to_swing
from tennis_motion.schema import PoseSequence
from tennis_motion.segmentation import SweepSegmenter


def test_golden():
    for case in json.loads((find_root() / "shared/golden/swings.json").read_text())["cases"]:
        seq = PoseSequence(np.array(case["keypoints"]), case["fps"], tuple(case["size"]))
        swing = to_swing(seq, PreprocessConfig(), case["hand"])
        phases = SweepSegmenter().segment(swing)
        want = case["expected"]
        assert phases.as_dict() == want["phases"]
        got = compute_metrics(swing, phases)
        for k, v in want["metrics"].items():
            np.testing.assert_allclose(got[k], v, atol=1e-4, err_msg=f"{case['name']} {k}")
        np.testing.assert_allclose(JointWindow()(swing), want["joint_window"], atol=1e-4)

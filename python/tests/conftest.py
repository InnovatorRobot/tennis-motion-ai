"""Tests use made-up skeletons and a fake pose model, so they need no data, weights or network."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from synthetic import SIZE, make_keypoints

from tennis_motion import experiment as ex
from tennis_motion.config import load_config
from tennis_motion.datasets import DATASETS, Dataset
from tennis_motion.pose import POSE_MODELS, PoseModel
from tennis_motion.schema import Clip, Detections

VIDEOS: dict[str, tuple[str, int]] = {}  # file stem -> (stroke, seed)


@POSE_MODELS.register("fake")
class FakePose(PoseModel):
    """Reads stroke and seed from the first pixel of each clip instead of looking at it."""

    def detect(self, frames):
        frames = list(frames)
        stroke, seed = list(VIDEOS.values())[round(frames[0][8, 8].mean() / 8)]
        kp = make_keypoints(stroke, seed, frames=len(frames))
        out = []
        for k in kp:
            x, y = k[:, 0], k[:, 1]
            box = np.array([[x.min(), y.min(), x.max(), y.max(), 0.9]])
            out.append(Detections(box, k[None]))
        return out


@DATASETS.register("fake")
class FakeDataset(Dataset):
    def __init__(self, root: str) -> None:
        self.root = Path(root)

    def clips(self):
        out = []
        for stem, (stroke, seed) in VIDEOS.items():
            path = self.root / f"{stem}.avi"
            out.append(Clip(stem, path, stroke, f"p{seed}", seed % 2 == 0, stroke))
        return out


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty project folder with six made-up players."""
    monkeypatch.setenv("TMOTION_HOME", str(tmp_path))
    VIDEOS.clear()
    i = 0
    for seed in range(6):
        for stroke in ("forehand", "backhand", "serve"):
            for rep in range(2 if stroke == "forehand" else 1):
                VIDEOS[f"{stroke}_{seed}_{rep}"] = (stroke, seed)
                frame = np.full((SIZE[1], SIZE[0], 3), i * 8, np.uint8)
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                w = cv2.VideoWriter(str(tmp_path / f"{stroke}_{seed}_{rep}.avi"), fourcc, 30, SIZE)
                for _ in range(75):
                    w.write(frame)
                w.release()
                i += 1
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "baseline.yaml").write_text(f"""
name: fake
dataset: {{name: fake, params: {{root: '{tmp_path.as_posix()}'}}}}
pose: {{name: fake}}
tracker: {{name: largest_iou}}
segmenter: {{name: sweep}}
classifier: {{name: svm}}
evaluation: {{folds: 3, repeats: 2, bootstrap: 100}}
""")
    return tmp_path


@pytest.fixture
def trained(home, tmp_path_factory):
    """`home` with a trained model. Every home has the same players, so train only once."""
    kept = tmp_path_factory.getbasetemp() / "trained"
    if not kept.exists():
        cfg = load_config(home / "configs" / "baseline.yaml")
        ex.extract(cfg)
        ex.promote(ex.run(cfg))
        shutil.copytree(home / "artifacts", kept)
    shutil.copytree(kept, home / "artifacts", dirs_exist_ok=True)

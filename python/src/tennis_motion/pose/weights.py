"""Download known weights once, and check that they are the expected files."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from ..config import find_root

_YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
_GOOGLE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker"
WEIGHTS = {  # name -> (url, sha256)
    "yolo11n-pose": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.onnx",
        "93e2866b0ce678f99b4dd88af0c12e9ea2edf079a361dc2ecbc6226b77ff6408",
    ),
    "yolox_tiny": (
        f"{_YOLOX}/yolox_tiny.onnx",
        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    ),
    "yolox_s": (
        f"{_YOLOX}/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
    "pose_landmarker_full": (
        f"{_GOOGLE}/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    ),
    "pose_landmarker_heavy": (
        f"{_GOOGLE}/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
    ),
}


def fetch_weights(name: str) -> Path:
    """Local path of known weights, downloading and verifying them once."""
    if name not in WEIGHTS:
        raise KeyError(f"Unknown weights '{name}'. Known: {', '.join(WEIGHTS)}, or pass a path.")
    url, sha = WEIGHTS[name]
    path = find_root() / "artifacts" / "weights" / f"{name}{Path(url).suffix}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, part)
        if hashlib.sha256(part.read_bytes()).hexdigest() != sha:
            part.unlink()
            raise RuntimeError(f"The download of {name} is damaged or has changed. Try again.")
        part.replace(path)
    return path

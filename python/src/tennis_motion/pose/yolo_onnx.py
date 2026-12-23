"""Ultralytics YOLO-pose exported to ONNX.

Runs on OpenVINO when installed (about 5x faster on our test CPU), otherwise ONNX Runtime.
Set TMOTION_RUNTIME=onnxruntime to force the latter.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from ..config import find_root
from ..schema import Detections
from .base import POSE_MODELS, PoseModel

SIZE = 640
WEIGHTS = {  # name -> (url, sha256)
    "yolo11n-pose": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.onnx",
        "93e2866b0ce678f99b4dd88af0c12e9ea2edf079a361dc2ecbc6226b77ff6408",
    ),
}


def fetch_weights(name: str) -> Path:
    """Local path of known weights, downloading and verifying them once."""
    if name not in WEIGHTS:
        raise KeyError(f"Unknown weights '{name}'. Known: {', '.join(WEIGHTS)}, or pass a path.")
    url, sha = WEIGHTS[name]
    path = find_root() / "artifacts" / "weights" / f"{name}.onnx"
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


def letterbox(frame: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int]]:
    h, w = frame.shape[:2]
    s = SIZE / max(h, w)
    nw, nh = round(w * s), round(h * s)
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[py : py + nh, px : px + nw] = cv2.resize(frame, (nw, nh))
    return cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True), (s, px, py)


def decode(
    out: np.ndarray, meta: tuple[float, int, int], confidence: float, iou: float
) -> Detections:
    s, px, py = meta
    p = out[0].T
    p = p[p[:, 4] > confidence]
    if not len(p):
        return Detections.empty()
    xy, wh = p[:, :2], p[:, 2:4]
    boxes = np.hstack([xy - wh / 2, xy + wh / 2, p[:, 4:5]])
    tlwh = np.hstack([xy - wh / 2, wh]).tolist()
    keep = np.array(cv2.dnn.NMSBoxes(tlwh, p[:, 4].tolist(), confidence, iou)).reshape(-1)
    boxes, kp = boxes[keep], p[keep, 5:].reshape(-1, 17, 3).copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / s
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / s
    kp[..., 0] = (kp[..., 0] - px) / s
    kp[..., 1] = (kp[..., 1] - py) / s
    return Detections(boxes, kp)


@POSE_MODELS.register("yolo_onnx")
class YoloOnnxPose(PoseModel):
    def __init__(
        self, weights: str = "yolo11n-pose", confidence: float = 0.3, iou: float = 0.6
    ) -> None:
        self.confidence, self.iou = confidence, iou
        path = Path(weights) if weights.endswith(".onnx") else fetch_weights(weights)
        self.ov = None
        if os.environ.get("TMOTION_RUNTIME") != "onnxruntime":
            # OpenVINO reports every import to its makers unless this is set.
            os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
            try:
                import openvino

                self.ov = openvino
            except ImportError:
                pass
        if self.ov:
            core = self.ov.Core()
            hint = {"PERFORMANCE_HINT": "THROUGHPUT"}
            self.net = core.compile_model(core.read_model(str(path)), "CPU", hint)
        else:
            import onnxruntime

            self.net = onnxruntime.InferenceSession(
                str(path), providers=onnxruntime.get_available_providers()
            )
            self.input = self.net.get_inputs()[0].name

    def detect(self, frames: Iterable[np.ndarray]) -> list[Detections]:
        if not self.ov:
            out = []
            for f in frames:
                x, meta = letterbox(f)
                y = self.net.run(None, {self.input: x})[0]
                out.append(decode(y, meta, self.confidence, self.iou))
            return out

        found: dict[int, Detections] = {}

        def done(request, info) -> None:
            i, meta = info
            y = request.get_output_tensor(0).data
            found[i] = decode(y, meta, self.confidence, self.iou)

        queue = self.ov.AsyncInferQueue(self.net)
        queue.set_callback(done)
        try:
            for i, f in enumerate(frames):
                x, meta = letterbox(f)
                queue.start_async({0: x}, (i, meta))
        finally:  # `frames` may raise to cancel, and dropping a busy queue crashes Python
            queue.wait_all()
        return [found[i] for i in range(len(found))]

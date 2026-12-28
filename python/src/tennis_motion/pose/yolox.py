"""YOLOX finds people, and a MediaPipe model places the joints of those who matter.

Both have an Apache-2.0 licence. YOLOX: https://github.com/Megvii-BaseDetection/YOLOX
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from ..schema import Detections
from .base import POSE_MODELS, PoseModel
from .mediapipe import MediaPipePose
from .weights import fetch_weights

PERSON = 0  # COCO class
REACH = 0.55  # hips to the edge of the circle around the body, in heights of the box


def grid(size: int) -> np.ndarray:
    """(N, 3) column, row and stride of every output cell."""
    out = []
    for stride in (8, 16, 32):
        n = size // stride
        y, x = np.mgrid[0:n, 0:n]
        out.append(np.stack([x, y, np.full_like(x, stride)], -1).reshape(-1, 3))
    return np.concatenate(out).astype(np.float32)


def shrink(frame: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """The frame in the top left corner of a grey square, and by how much it shrank."""
    h, w = frame.shape[:2]
    s = min(size / h, size / w)
    canvas = np.full((size, size, 3), 114, np.uint8)
    small = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))))
    canvas[: small.shape[0], : small.shape[1]] = small
    return canvas.transpose(2, 0, 1)[None].astype(np.float32), s


def decode(
    out: np.ndarray, cells: np.ndarray, scale: float, confidence: float, iou: float
) -> np.ndarray:
    """-> (N, 5) boxes of people in pixels of the frame, with scores."""
    p = out[0]
    score = p[:, 4] * p[:, 5 + PERSON]
    good = score > confidence
    p, score, cells = p[good], score[good], cells[good]
    if not len(p):
        return np.zeros((0, 5), np.float32)
    center = (p[:, :2] + cells[:, :2]) * cells[:, 2:]
    size = np.exp(p[:, 2:4]) * cells[:, 2:]
    low = (center - size / 2) / scale
    tlwh = np.hstack([low, size / scale])
    keep = np.array(cv2.dnn.NMSBoxes(tlwh.tolist(), score.tolist(), confidence, iou)).reshape(-1)
    return np.hstack([low, low + size / scale, score[:, None]])[keep].astype(np.float32)


@POSE_MODELS.register("yolox_mediapipe")
class YoloxMediaPipe(PoseModel):
    def __init__(
        self,
        weights: str = "yolox_tiny",
        joints: str = "pose_landmarker_full",
        confidence: float = 0.3,
        iou: float = 0.6,
    ) -> None:
        self.confidence, self.iou = confidence, iou
        self.joints = MediaPipePose(joints, hint="THROUGHPUT")  # says so if OpenVINO is missing
        self.threads = ThreadPoolExecutor(os.cpu_count())
        os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
        import openvino

        path = Path(weights) if weights.endswith(".onnx") else fetch_weights(weights)
        core = openvino.Core()
        self.net = core.compile_model(
            core.read_model(str(path)), "CPU", {"PERFORMANCE_HINT": "THROUGHPUT"}
        )
        self.size = self.net.input(0).shape[-1]
        self.cells = grid(self.size)
        self.queue_type = openvino.AsyncInferQueue

    def find(self, frames: Iterable[np.ndarray]) -> list[Detections]:
        found: dict[int, Detections] = {}

        def done(request, info) -> None:
            i, scale = info
            out = request.get_output_tensor(0).data
            boxes = decode(out, self.cells, scale, self.confidence, self.iou)
            found[i] = Detections(boxes, np.zeros((len(boxes), 17, 3), np.float32))

        queue = self.queue_type(self.net)
        queue.set_callback(done)
        try:
            for i, f in enumerate(frames):
                x, scale = shrink(f, self.size)
                queue.start_async({0: x}, (i, scale))
        finally:  # `frames` may raise to cancel, and dropping a busy queue crashes Python
            queue.wait_all()
        return [found[i] for i in range(len(found))]

    def add_joints(self, frame: np.ndarray, d: Detections) -> Detections:
        keypoints = d.keypoints.copy()

        def joints(i: int) -> np.ndarray | None:
            x1, y1, x2, y2 = d.boxes[i, :4]
            center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            return self.joints.around(frame, center, center - [0, REACH * (y2 - y1)])

        size = frame.shape[1::-1]
        for i, kp in enumerate(self.threads.map(joints, range(len(d.boxes)))):
            if kp is not None:
                # The model also guesses where joints beyond the edge of the picture are.
                kp[((kp[:, :2] < 0) | (kp[:, :2] >= size)).any(1), 2] = 0
                keypoints[i] = kp
        return Detections(d.boxes, keypoints)

    def detect(self, frames: Iterable[np.ndarray]) -> list[Detections]:
        out, frames = [], iter(frames)
        while some := list(islice(frames, 16)):  # a whole video may not fit in memory
            for f, d in zip(some, self.find(some), strict=True):
                out.append(self.add_joints(f, d))
        return out

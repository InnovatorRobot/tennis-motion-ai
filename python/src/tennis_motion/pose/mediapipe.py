"""Google's MediaPipe Pose (BlazePose) models, for one person close to the camera.

Runs the model files on OpenVINO and doesn't use the `mediapipe` package: that one can send usage
reports to Google, and brings a second OpenCV. One model finds a person, the other one places 33
points on them. The points also tell where to look in the next frame.
"""

from __future__ import annotations

import os
import threading
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import numpy as np

from ..schema import Detections
from .base import POSE_MODELS, PoseModel
from .weights import fetch_weights

FIND, READ = 224, 256  # input sizes of the two models, in pixels
COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]  # among the 33 points
CENTER, EDGE = 33, 34  # two extra points: the hips, and the edge of a circle around the body
MARGIN = 1.25
FITS = 0.2  # a crop may be this far off, as a share of the circle, before looking again


def anchors() -> np.ndarray:
    """(2254, 2) centres of the detector's grid cells, from 0 to 1."""
    out = []
    for stride, per_cell in ((8, 2), (16, 2), (32, 6)):
        n = FIND // stride
        y, x = np.mgrid[0:n, 0:n]
        cells = (np.stack([x, y], -1).reshape(-1, 2) + 0.5) / n
        out.append(np.repeat(cells, per_cell, axis=0))
    return np.concatenate(out)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def crop_matrix(center: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Maps the frame to the second model's input, with the body upright in a square."""
    up = edge - center
    right = np.array([-up[1], up[0]])
    corners = [center + MARGIN * (up - right), center + MARGIN * (up + right)]
    corners.append(center - MARGIN * (up + right))
    target = np.array([[0, 0], [READ, 0], [0, READ]], np.float32)
    return cv2.getAffineTransform(np.array(corners, np.float32), target)


def refine(points: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """Move each point to the middle of the heat around it, if the heat is clear enough."""
    out, size, r = points.copy(), heat.shape[0], 3
    for k, (x, y) in enumerate(points * size / READ):
        col, row = int(x), int(y)
        if not (0 <= col < size and 0 <= row < size):
            continue
        y0, x0 = max(0, row - r), max(0, col - r)
        w = sigmoid(heat[y0 : row + r + 1, x0 : col + r + 1, k])
        if w.max() >= 0.5:
            rows, cols = np.mgrid[y0 : y0 + w.shape[0], x0 : x0 + w.shape[1]]
            out[k] = np.array([(cols * w).sum(), (rows * w).sum()]) / w.sum() * READ / size
    return out


@POSE_MODELS.register("mediapipe")
class MediaPipePose(PoseModel):
    """Returns at most one person per frame: the biggest one at first, then the same one."""

    def __init__(
        self,
        weights: str = "pose_landmarker_full",
        confidence: float = 0.5,
        hint: str = "LATENCY",  # or THROUGHPUT, when several threads call it at once
    ) -> None:
        self.confidence, self.anchors = confidence, anchors()
        self.search, self.read = self.load(weights, hint)

    @staticmethod
    def load(weights: str, hint: str) -> list[Callable]:
        # OpenVINO reports every import to its makers unless this is set.
        os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
        try:
            import openvino
        except ImportError:
            raise RuntimeError(
                "The MediaPipe pose model needs OpenVINO. Install it with: uv sync"
            ) from None
        bundle = Path(weights) if weights.endswith(".task") else fetch_weights(weights)
        folder = bundle.with_suffix("")
        core, nets = openvino.Core(), []
        for name in ("pose_detector.tflite", "pose_landmarks_detector.tflite"):
            if not (folder / name).exists():
                with zipfile.ZipFile(bundle) as z:
                    z.extract(name, folder)
            model = core.read_model(str(folder / name))
            nets.append(core.compile_model(model, "CPU", {"PERFORMANCE_HINT": hint}))

        def per_thread(net) -> Callable:
            """A request can't be used by two threads at once."""
            own = threading.local()

            def run(inputs):
                if not hasattr(own, "request"):
                    own.request = net.create_infer_request()
                return own.request.infer(inputs)

            return run

        return [per_thread(n) for n in nets]

    def detect(self, frames: Iterable[np.ndarray]) -> list[Detections]:
        out, body = [], None
        for frame in frames:
            points = None
            if body is not None:
                points = self.points(frame, *body)
            if points is None:  # the first frame, or the person was lost
                body = self.person(frame)
                points = self.points(frame, *body) if body is not None else None
            if points is None:
                out.append(Detections.empty())
                body = None
                continue
            body = points[CENTER, :2], points[EDGE, :2]
            kp = points[COCO].astype(np.float32)
            low, high = kp[:, :2].min(0), kp[:, :2].max(0)
            box = np.array([[*low, *high, kp[:, 2].mean()]], np.float32)
            out.append(Detections(box, kp[None]))
        return out

    def person(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """-> hips and circle edge of the biggest person, in pixels."""
        h, w = frame.shape[:2]
        s = FIND / max(h, w)
        size = max(1, round(w * s)), max(1, round(h * s))
        # Averaging keeps details visible when a 4K picture shrinks this much.
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        left, top = (FIND - size[0]) // 2, (FIND - size[1]) // 2
        canvas = np.zeros((FIND, FIND, 3), np.uint8)
        canvas[top : top + size[1], left : left + size[0]] = small
        x = canvas[None, ..., ::-1].astype(np.float32) / 127.5 - 1
        result = self.search([x])
        raw, score = result[0][0], sigmoid(result[1][0, :, 0])
        good = np.flatnonzero(score > self.confidence)
        if not len(good):
            return None
        at = (raw[good, 4:8].reshape(-1, 2, 2) / FIND + self.anchors[good, None]) * FIND
        reach = np.linalg.norm(at[:, 1] - at[:, 0], axis=1)
        best = int(np.argmax(reach * score[good]))
        # Several cells see the same person. Their average is steadier than one of them.
        same = np.linalg.norm(at[:, 0] - at[best, 0], axis=1) < 0.3 * reach[best]
        same &= np.abs(reach - reach[best]) < 0.3 * reach[best]
        hips, edge = np.average(at[same], axis=0, weights=score[good][same])
        return (hips - [left, top]) / s, (edge - [left, top]) / s

    def around(self, frame: np.ndarray, center: np.ndarray, edge: np.ndarray) -> np.ndarray | None:
        """-> (17, 3) joints of the person at a rough place. None if nobody is seen there."""
        points = self.points(frame, center, edge)
        if points is None:
            return None
        # Now the hips are known, so look again with a crop that fits, unless the first one did.
        off = np.linalg.norm(points[[CENTER, EDGE], :2] - [center, edge], axis=1).max()
        if off < FITS * np.linalg.norm(edge - center):
            return points[COCO].astype(np.float32)
        better = self.points(frame, points[CENTER, :2], points[EDGE, :2])
        return (points if better is None else better)[COCO].astype(np.float32)

    def points(self, frame: np.ndarray, center: np.ndarray, edge: np.ndarray) -> np.ndarray | None:
        """-> (35, 3) x, y in pixels and visibility, or None if nobody is there."""
        if np.linalg.norm(edge - center) < 2:
            return None
        m = crop_matrix(center, edge)
        x = cv2.warpAffine(frame, m, (READ, READ), flags=cv2.INTER_LINEAR)
        result = self.read([x[None, ..., ::-1].astype(np.float32) / 255])
        if result[1].item() < self.confidence:
            return None
        raw = result[0].reshape(39, 5)[:35]
        xy = refine(raw[:, :2].astype(float), result[3][0])
        back = cv2.invertAffineTransform(m)
        return np.column_stack([xy @ back[:, :2].T + back[:, 2], sigmoid(raw[:, 3])])

from __future__ import annotations

import numpy as np

from ..schema import Detections
from .base import TRACKERS, PlayerTracker


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w = np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])
    h = np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-6)


@TRACKERS.register("largest_iou")
class LargestIouTracker(PlayerTracker):
    """Start from the biggest person in the clip, then follow box overlap both ways in time."""

    def __init__(self, min_iou: float = 0.2) -> None:
        self.min_iou = min_iou

    def track(self, frames: list[Detections]) -> np.ndarray:
        T = len(frames)
        out = np.full((T, 17, 3), np.nan, np.float32)
        sizes = [
            (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * b[:, 4] if len(b) else np.zeros(1)
            for b in (f.boxes for f in frames)
        ]
        if not T or max(s.max() for s in sizes) == 0:
            return out
        start = int(np.argmax([s.max() for s in sizes]))
        first = int(sizes[start].argmax())
        out[start] = frames[start].keypoints[first]
        for order in (range(start + 1, T), range(start - 1, -1, -1)):
            last = frames[start].boxes[first]
            for t in order:
                if not len(frames[t].boxes):
                    continue
                overlap = iou(last, frames[t].boxes)
                j = int(overlap.argmax())
                if overlap[j] > self.min_iou:
                    out[t], last = frames[t].keypoints[j], frames[t].boxes[j]
        return out

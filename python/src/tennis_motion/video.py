"""Reading, drawing and writing video."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .kinematics import BONES
from .pose import PoseModel
from .schema import PoseSequence
from .tracking import PlayerTracker

if TYPE_CHECKING:
    from .analyzer import Analysis


def read_frames(path: Path) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def frame_at(path: Path, seconds: float = 0) -> np.ndarray:
    """One picture from the video."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Can't open this video: {path}")
        if seconds:
            cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"This video has no picture at {seconds:g} seconds: {path}")
    return frame


def extract_pose(path: Path, model: PoseModel, tracker: PlayerTracker) -> PoseSequence:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Can't open this video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    detections = model.detect(read_frames(path))
    if not detections:
        raise ValueError(f"This video has no frames: {path}")
    return PoseSequence(tracker.track(detections), float(fps), size)


def draw(frame: np.ndarray, a: Analysis, i: int) -> np.ndarray:
    """Draw skeleton, racket-hand trail and phase name for swing frame i, in place."""
    i = min(i, len(a.swing.pixels) - 1)
    pts = a.swing.pixels[i].astype(int).tolist()
    thick = max(2, frame.shape[0] // 200)
    arm = {10, 8, 6} if a.swing.hand == "right" else {9, 7, 5}
    for p, q in BONES:
        racket = {p, q} <= arm
        color = (0, 200, 255) if racket else (120, 230, 120)
        cv2.line(frame, pts[p], pts[q], color, thick + racket, cv2.LINE_AA)
    trail = a.swing.pixels[max(0, i - 12) : i + 1, max(arm)].astype(int)
    cv2.polylines(frame, [trail.reshape(-1, 1, 2)], False, (60, 60, 255), thick, cv2.LINE_AA)
    text = a.phases.name_at(i) if a.phases else a.stroke.title()
    scale = frame.shape[0] / 500
    at = (int(14 * scale), int(36 * scale))
    for color, t in (((0, 0, 0), thick + 3), ((255, 255, 255), thick)):
        cv2.putText(frame, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, color, t, cv2.LINE_AA)
    return frame


def write_overlay(src: Path, a: Analysis, dst: Path, slow: float = 2) -> None:
    """Write an mp4 that plays in browsers, slowed down by `slow`."""
    import imageio_ffmpeg

    w, h = (d // 2 * 2 for d in a.size)
    out = imageio_ffmpeg.write_frames(
        str(dst), (w, h), fps=a.fps / slow, pix_fmt_in="bgr24", macro_block_size=2, quality=7
    )
    out.send(None)
    for t, f in enumerate(read_frames(src)):
        f = draw(f, a, round(t / a.fps * a.swing.fps))
        out.send(np.ascontiguousarray(f[:h, :w]))
    out.close()


def key_frames(src: Path, a: Analysis) -> list[tuple[str, np.ndarray]]:
    """One annotated picture per phase boundary."""
    if not a.phases:
        return []
    names = {
        "start": "Start",
        "back_end": "End of backswing",
        "peak": "Peak speed",
        "end": "Finish",
    }
    marks = [(round(i / a.swing.fps * a.fps), i, names[k]) for k, i in a.phases.as_dict().items()]
    frames = list(read_frames(src))
    return [(name, draw(frames[min(t, len(frames) - 1)].copy(), a, i)) for t, i, name in marks]

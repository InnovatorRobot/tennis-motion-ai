"""Reading, drawing and writing video."""

from __future__ import annotations

import re
import subprocess
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .kinematics import BONES
from .pose import PoseModel
from .schema import MOMENTS, PoseSequence
from .tracking import PlayerTracker

if TYPE_CHECKING:
    from .analyzer import Analysis


@dataclass(frozen=True)
class VideoInfo:
    fps: float  # of the frames that `read_frames` gives
    size: tuple[int, int]  # width, height
    seconds: float


def video_info(path: Path) -> VideoInfo:
    info = path.stat() if path.exists() else None
    if info is None:
        raise ValueError(f"Can't open this video: {path}")
    return _video_info(path, info.st_size, info.st_mtime_ns)


@lru_cache(maxsize=256)
def _video_info(path: Path, size: int, changed: int) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Can't open this video: {path}")
        average = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = max(0.0, cap.get(cv2.CAP_PROP_FRAME_COUNT))
        shape = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        # Phones save fewer frames per second when it gets dark. Then the average fits no part of
        # the video, so look at a few places and use the highest rate.
        rates = []
        for place in (0.0, 0.25, 0.5, 0.75):
            if place:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(place * frames))
            times = []
            while len(times) < 16 and cap.grab():
                times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
            step = float(np.median(np.diff(times))) if len(times) > 4 else 0.0
            if step > 0:
                rates.append(1000 / step)
    finally:
        cap.release()
    top = max(rates, default=average)
    fps = round(top, 3) if top > 1.03 * average else average
    return VideoInfo(fps, shape, frames / average)


def read_frames(
    path: Path, progress: Callable[[float], None] | None = None
) -> Iterator[np.ndarray]:
    """Frames at the steady rate of `video_info(path).fps`, so frame i is at i / fps seconds.

    A frame is given again when the next one comes late, and left out when two come at once.
    `progress` gets the share that was read. It may raise an exception to stop.
    """
    return ahead(_read(path, progress))


def ahead(frames: Iterable[np.ndarray], most: int = 4) -> Iterator[np.ndarray]:
    """The same frames, but the next ones are read while the caller works on this one."""
    frames, end = iter(frames), object()
    pool = ThreadPoolExecutor(1, "read")
    waiting: deque = deque()
    try:
        while True:
            while len(waiting) < most:
                waiting.append(pool.submit(next, frames, end))
            f = waiting.popleft().result()
            if f is end:
                return
            yield f
    finally:
        pool.shutdown(cancel_futures=True)


def _read(path: Path, progress: Callable[[float], None] | None) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    total, done, given = cap.get(cv2.CAP_PROP_FRAME_COUNT), 0, 0
    fps = video_info(path).fps if cap.isOpened() else 0.0
    first, before, held = 0.0, -1.0, None
    try:
        while True:
            if progress and total > 0:
                progress(min(done / total, 1.0))
            ok, frame = cap.read()
            if not ok:
                break
            time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not done:
                first = time
            elif time <= before:  # this format has no useful times
                time = before + 1 / fps
            # `held` stays in the picture until this frame starts.
            while held is not None and given + 0.5 <= (time - first) * fps:
                yield held
                given += 1
            held, before = frame, time
            done += 1
        if held is not None:
            yield held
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


def spread_frames(path: Path, count: int = 7) -> list[np.ndarray]:
    """Pictures from all over the video. Together they show the ground behind moving people."""
    seconds = video_info(path).seconds
    out = [frame_at(path)]
    for i in range(1, count):
        try:
            out.append(frame_at(path, seconds * i / count))
        except ValueError:  # a damaged or shorter video than it says
            break
    return out


def extract_pose(
    path: Path,
    model: PoseModel,
    tracker: PlayerTracker,
    progress: Callable[[float], None] | None = None,
) -> PoseSequence:
    info = video_info(path)
    detections = model.detect(read_frames(path, progress))
    if not detections:
        raise ValueError(f"This video has no frames: {path}")
    return PoseSequence(tracker.track(detections), info.fps, info.size)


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
    text = a.phases.name_at(i, a.stroke) if a.phases else a.stroke.title()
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


def plays_anywhere(path: Path) -> bool:
    """Can every browser play this file as it is, jump around in it quickly, and agree on the time?

    Looks at the full pictures (key frames) in the first 20 seconds. When in doubt, it says no.
    """
    import imageio_ffmpeg

    if path.suffix.lower() not in (".mp4", ".m4v", ".mov"):
        return False
    look = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-copyts", "-skip_frame", "nokey"]
    look += ["-t", "20", "-i", str(path), "-map", "0:v:0", "-vf", "showinfo"]
    look += ["-fps_mode", "passthrough", "-f", "null", "-"]
    said = subprocess.run(look, capture_output=True, stdin=subprocess.DEVNULL).stderr
    said = said.decode(errors="replace")
    row = r"pts_time:\s*(\S+).*? fmt:(\w+).*? s:(\d+)x(\d+)"
    shown = [m.groups() for m in re.finditer(row, said)]
    if "Video: h264" not in said or not shown:
        return False
    if any(fmt not in ("yuv420p", "yuvj420p") for _, fmt, _, _ in shown):
        return False
    if max(int(x) for *_, w, h in shown for x in (w, h)) > 1920:  # hard work for a browser
        return False
    at = [float(t) for t, *_ in shown]
    end = max(at[-1], min(20.0, video_info(path).seconds))
    return bool(abs(at[0]) < 0.02 and max(np.diff([*at, end])) <= 3)


def write_preview(
    src: Path,
    dst: Path,
    height: int = 1080,
    progress: Callable[[float], None] | None = None,
    frames: Iterable[np.ndarray] | None = None,
) -> None:
    """An mp4 that every browser can play, with the same frame timing as the analysis.

    `frames` are those of `read_frames(src)`, if someone reads them already.
    """
    import imageio_ffmpeg

    fps = video_info(src).fps
    out = None
    try:
        for f in read_frames(src, progress) if frames is None else frames:
            if out is None:
                k = min(1.0, height / f.shape[0])
                size = (round(f.shape[1] * k / 2) * 2, round(f.shape[0] * k / 2) * 2)
                # A key frame every second and the index first, so that seeking is quick.
                options = ["-g", str(max(1, round(fps))), "-movflags", "+faststart"]
                options += ["-preset", "veryfast"]  # half the time, and the same size and quality
                out = imageio_ffmpeg.write_frames(
                    str(dst), size, fps=fps, pix_fmt_in="bgr24", macro_block_size=2, quality=6,
                    output_params=options,
                )  # fmt: skip
                out.send(None)
            if (f.shape[1], f.shape[0]) != size:
                f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
            out.send(np.ascontiguousarray(f))
    finally:
        if out:
            out.close()
    if out is None:
        raise ValueError(f"This video has no frames: {src}")


def key_frames(src: Path, a: Analysis) -> list[tuple[str, np.ndarray]]:
    """One annotated picture per phase boundary."""
    if not a.phases:
        return []
    at = a.phases.as_dict().values()
    names = zip(at, MOMENTS[a.stroke], strict=True)
    marks = [(round(i / a.swing.fps * a.fps), i, name) for i, name in names]
    frames = list(read_frames(src))
    return [(name, draw(frames[min(t, len(frames) - 1)].copy(), a, i)) for t, i, name in marks]

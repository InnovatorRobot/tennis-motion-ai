"""One court video in: both players' positions, statistics and map, and the ball's path out."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields
from itertools import islice
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .ball import BALL_DETECTORS, Distinct, find_path
from .config import ComponentSpec, CourtConfig, DetectionConfig
from .court import HALF_DOUBLES, HALF_LENGTH, Calibration, CourtError
from .court_map import heatmap, write_map_video
from .movement import Movement, summarize, to_paths
from .pose import POSE_MODELS, PoseModel
from .rally import Bounce, Shot, find_events, find_shots
from .schema import BallPath, CourtPaths, Detections, PlayerTracks
from .steady import Watch, moves
from .tracking import COURT_TRACKERS
from .video import read_frames, video_info
from .viewpoint import Viewpoint, viewpoint

# Share of the expected height. Players bending down were at least 0.54, and a head alone 0.25.
SMALLEST = 0.45
TOGETHER = 8  # frames in memory at once, which can be 4K
Progress = Callable[[float], None]  # gets the share that is done; may raise to stop the work
Box = tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass(frozen=True)
class Match:
    paths: CourtPaths
    stats: list[Movement]
    ball: BallPath | None
    camera: Viewpoint | None
    files: list[Path]
    shots: list[Shot] = field(default_factory=list)
    bounces: list[Bounce] = field(default_factory=list)
    moved: dict[str, float] | None = None  # when the camera first moved, and what it does


def zoom_areas(c: Calibration, cfg: DetectionConfig) -> list[Box]:
    """Square parts of the picture that, with the whole picture, show players large enough.

    Pose models shrink every picture to a fixed size, which can leave too little of a player. So
    this covers the places where players stand with as few areas as it can, smallest player first.
    """
    size = np.array(c.size)
    x = np.linspace(-HALF_DOUBLES - 2.5, HALF_DOUBLES + 2.5, 27)
    y = np.linspace(-HALF_LENGTH - 4, HALF_LENGTH + 4, 65)
    ground = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    feet, height = c.to_image(ground), 1.75 * c.pixels_per_metre(ground)
    needed = height * cfg.model_size / cfg.player_pixels  # largest area that is good enough
    ok = ((feet >= 0) & (feet < size)).all(1) & (needed < max(size))
    feet, height, needed = feet[ok], height[ok], needed[ok]
    # Room for a stride to each side and a raised arm.
    low = np.maximum(feet - height[:, None] * [0.5, 1.35], 0)
    high = np.minimum(feet + height[:, None] * [0.5, 0.15], size)
    areas, left = [], np.ones(len(feet), bool)
    while left.any():
        i = int(np.argmin(np.where(left, needed, np.inf)))
        side = np.minimum(np.ceil(needed[i]), size)
        first, last = np.maximum(high[i] - side, 0), np.minimum(low[i], size - side)
        options = [
            np.floor(first + (last - first) * [u, v])
            for u in np.linspace(0, 1, 11)
            for v in np.linspace(0, 1, 11)
        ]
        inside = [left & (low >= o - 1).all(1) & (high <= o + side + 1).all(1) for o in options]
        best = int(np.argmax([k.sum() for k in inside]))
        left &= ~inside[best]
        left[i] = False
        areas.append(
            (*options[best].astype(int).tolist(), *(options[best] + side).astype(int).tolist())
        )
    return areas


def merge(parts: list[Detections], areas: list[Box], size: tuple[int, int]) -> Detections:
    """Combine what was found in the whole picture and in each area, without duplicates."""
    boxes, keypoints = [parts[0].boxes], [parts[0].keypoints]
    for d, (x1, y1, x2, y2) in zip(parts[1:], areas, strict=True):
        b, k = d.boxes.copy(), d.keypoints.copy()
        b[:, [0, 2]] += x1
        b[:, [1, 3]] += y1
        k[..., 0] += x1
        k[..., 1] += y1
        # Someone cut off by the edge of an area, but not of the picture, isn't whole.
        cut = (
            ((x1 > 0) & (b[:, 0] < x1 + 2))
            | ((y1 > 0) & (b[:, 1] < y1 + 2))
            | ((x2 < size[0]) & (b[:, 2] > x2 - 2))
            | ((y2 < size[1]) & (b[:, 3] > y2 - 2))
        )
        boxes.append(b[~cut])
        keypoints.append(k[~cut])
    b, k = np.concatenate(boxes), np.concatenate(keypoints)
    if not len(b):
        return Detections.empty()
    tlwh = np.hstack([b[:, :2], b[:, 2:4] - b[:, :2]]).tolist()
    keep = np.array(cv2.dnn.NMSBoxes(tlwh, b[:, 4].tolist(), 0.0, 0.5)).reshape(-1).astype(int)
    return Detections(b[keep], k[keep])


def detect_people(
    frames: Iterable[np.ndarray], model: PoseModel, c: Calibration, cfg: DetectionConfig
) -> list[Detections]:
    areas = zoom_areas(c, cfg)
    n, out, frames = 1 + len(areas), [], iter(frames)
    while some := list(islice(frames, TOGETHER)):
        found = model.find(v for f in some for v in views(f, areas))
        for k, f in enumerate(some):
            d = merge(found[k * n : (k + 1) * n], areas, c.size)
            near = may_play(d.boxes, c)
            d = Detections(d.boxes[near], d.keypoints[near])
            out.append(model.add_joints(f, d))
    return out


def views(frame: np.ndarray, areas: list[Box]) -> Iterator[np.ndarray]:
    yield frame
    for x1, y1, x2, y2 in areas:
        yield frame[y1:y2, x1:x2]


def may_play(boxes: np.ndarray, c: Calibration) -> np.ndarray:
    """Who may be a player, judging by the box. Generous, because that is rough.

    Someone far too small for their place is only partly visible, so the feet are somewhere else.
    """
    feet = c.to_court(np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], -1))
    limit = [HALF_DOUBLES + 5, HALF_LENGTH + 8]
    near = (np.abs(np.nan_to_num(feet, nan=np.inf)) <= limit).all(1)
    near[near] = (boxes[near, 3] - boxes[near, 1]) > (
        SMALLEST * 1.75 * c.pixels_per_metre(feet[near])
    )
    return near


def _key(video: Path, *settings: object) -> str:
    """Changes when the video or the settings do, so that a cache never gives old results."""
    info = video.stat()
    spec = [*settings, info.st_size, info.st_mtime_ns]
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def _people(
    video: Path, cfg: CourtConfig, c: Calibration, every: int, progress: Progress | None
) -> tuple[list[Detections], dict[str, float] | None]:
    """Detections, and whether the camera moved.

    Cached beside the video, because finding people is by far the slowest part.
    """
    key = _key(video, cfg.pose.model_dump(), zoom_areas(c, cfg.detection), every, "moves")
    cache = video.with_suffix(".court.npz")
    if cache.exists():
        with np.load(cache) as d:
            if str(d["key"]) == key:
                at = np.cumsum(d["count"])[:-1]
                pairs = zip(np.split(d["boxes"], at), np.split(d["keypoints"], at), strict=True)
                return [Detections(b, k) for b, k in pairs], moves(d["shift"], d["metres"])
    frames = Watch(read_frames(video, progress), video_info(video).fps, c)
    model = POSE_MODELS.build(cfg.pose)
    found = detect_people(islice(frames, 0, None, every), model, c, cfg.detection)
    if not found:
        raise ValueError(f"This video has no frames: {video}")
    np.savez_compressed(
        cache,
        key=key,
        count=[len(d.boxes) for d in found],
        boxes=np.concatenate([d.boxes for d in found]),
        keypoints=np.concatenate([d.keypoints for d in found]),
        shift=frames.shift,
        metres=frames.metres,
    )
    return found, moves(np.array(frames.shift), np.array(frames.metres))


def _ball(video: Path, spec: ComponentSpec, fps: float, progress: Progress | None) -> BallPath:
    """The spots are cached beside the video. Linking them into a path is quick."""
    key, cache = _key(video, spec.model_dump()), video.with_suffix(".court.ball.npz")
    spots = None
    if cache.exists():
        with np.load(cache) as d:
            if str(d["key"]) == key:
                index, height = d["index"], int(d["height"])
                spots = np.split(d["xy"], np.cumsum(d["count"])[:-1])
    if spots is None:
        frames = Distinct(read_frames(video, progress))
        spots = BALL_DETECTORS.build(spec).detect(frames, fps)
        index, height = np.array(frames.index), frames.height
        count = [len(s) for s in spots]
        xy = np.concatenate(spots)
        np.savez_compressed(cache, key=key, index=index, height=height, count=count, xy=xy)
    path = find_path(spots, fps * len(spots) / len(index), height)
    return BallPath(path.xy[index], path.seen[index], fps)


def _part(progress: Progress | None, start: float, end: float) -> Progress | None:
    """The progress of one step as a share of the whole."""
    return progress and (lambda share: progress(start + share * (end - start)))


def analyze_match(
    video: Path,
    cfg: CourtConfig,
    calibration: Path | None = None,
    change_ends: list[float] | None = None,
    map_video: bool = True,
    hands: tuple[str, str] = ("right", "right"),
    progress: Progress | None = None,
) -> Match:
    """Results are written beside the video, as <video>.court.*

    `progress` follows the search for people, which takes nearly all of the time, and for the ball.
    """
    calibration = calibration or video.with_suffix(".court.json")
    if not calibration.exists():
        raise CourtError(f"This camera isn't calibrated yet. Run: tmotion calibrate {video}")
    c = Calibration.load(calibration)
    info = video_info(video)
    video_fps, size = info.fps, info.size
    if size != c.size:
        raise CourtError(
            f"The calibration is for {c.size[0]}x{c.size[1]} video, but this one is "
            f"{size[0]}x{size[1]}. Calibrate this video."
        )
    every = max(1, round(video_fps / cfg.detection.fps))
    fps = video_fps / every
    people_end = 0.9 if cfg.ball else 1.0
    people, moved = _people(video, cfg, c, every, _part(progress, 0, people_end))
    by_end = COURT_TRACKERS.build(cfg.tracker).track(people, c, fps)
    tracks = swap_ends(by_end, fps, change_ends or [])
    paths = to_paths(tracks, c, fps, cfg.positions)
    stats = summarize(paths, cfg.movement)
    shots, bounces = [], []
    ball = _ball(video, cfg.ball, video_fps, _part(progress, people_end, 1)) if cfg.ball else None

    out = {k: video.with_suffix(f".court.{k}") for k in ("csv", "stats.json", "heatmap.png", "mp4")}
    camera = viewpoint(c)
    write_positions(paths, camera, out["csv"])
    out["stats.json"].write_text(json.dumps([asdict(s) for s in stats], indent=2) + "\n")
    if not cv2.imwrite(str(out["heatmap.png"]), heatmap(paths)):
        raise ValueError(f"Can't write {out['heatmap.png']}")
    if ball:
        out["ball.csv"] = video.with_suffix(".court.ball.csv")
        write_ball(ball, out["ball.csv"])
        events = find_events(ball, by_end, fps, c, cfg.rallies)
        shots, bounces = find_shots(events, by_end, paths, c, cfg.rallies, hands, change_ends)
        for name, rows, kind in (("shots", shots, Shot), ("bounces", bounces, Bounce)):
            out[f"{name}.csv"] = video.with_suffix(f".court.{name}.csv")
            write_rows(rows, kind, out[f"{name}.csv"])
    if map_video:
        write_map_video(video, tracks, paths, out["mp4"], every, ball)
    else:
        del out["mp4"]
    return Match(paths, stats, ball, camera, list(out.values()), shots, bounces, moved)


def swap_ends(tracks: PlayerTracks, fps: float, times: list[float]) -> PlayerTracks:
    """Tracks belong to an end of the court. Make them belong to a player instead."""
    t = np.arange(tracks.boxes.shape[1]) / fps
    odd = (np.searchsorted(sorted(times), t, "right") % 2 == 1)[None, :, None]
    return PlayerTracks(
        np.where(odd[..., None], tracks.keypoints[::-1], tracks.keypoints),
        np.where(odd, tracks.boxes[::-1], tracks.boxes),
    )


def write_positions(paths: CourtPaths, camera: Viewpoint | None, dst: Path) -> None:
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seconds", "player", "x_m", "y_m", "status", "error_m"])
        for t in range(paths.xy.shape[1]):
            for i, (x, y) in enumerate(paths.xy[:, t]):
                known = np.isfinite(x)
                status = ("seen" if paths.seen[i, t] else "filled") if known else "unknown"
                cells = [f"{x:.2f}", f"{y:.2f}"] if known else ["", ""]
                error = f"{camera.error([x, y]):.2f}" if known and camera else ""
                w.writerow([f"{t / paths.fps:.3f}", i + 1, *cells, status, error])


def write_rows(rows: list[Any], kind: type, dst: Path) -> None:
    """Shots or bounces. Players and rallies count from 1, as in the other files."""
    names = [f.name for f in fields(kind)]
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(names)
        for r in rows:
            cells = []
            for n in names:
                v = getattr(r, n)
                if n in ("player", "rally", "shot") and v is not None:
                    v += 1
                cells.append("" if v is None else f"{v:.3f}" if isinstance(v, float) else v)
            w.writerow(cells)


def write_ball(ball: BallPath, dst: Path) -> None:
    """In pixels, because one camera can't tell where above the court a flying ball is."""
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seconds", "x_px", "y_px", "status"])
        for t, ((x, y), seen) in enumerate(zip(ball.xy, ball.seen, strict=True)):
            known = np.isfinite(x)
            status = ("seen" if seen else "filled") if known else "unknown"
            cells = [f"{x:.1f}", f"{y:.1f}"] if known else ["", ""]
            w.writerow([f"{t / ball.fps:.3f}", *cells, status])

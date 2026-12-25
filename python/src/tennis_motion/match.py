"""One court video in: both players' positions, statistics and map, and the ball's path out."""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cache
from itertools import chain, islice, pairwise
from pathlib import Path
from queue import Full, Queue
from typing import Any

import cv2
import numpy as np

from .accuracy import Checked, Counts, checked_rallies, compare
from .ball import BALL_DETECTORS, Distinct, find_path, near_play
from .config import ComponentSpec, CourtConfig, DetectionConfig
from .corrections import Steps as Fixes
from .corrections import apply_fixes, load_fixes
from .court import Calibration, CourtError, ground_position
from .court_map import heatmap, write_map_video
from .kpis import Kpis, measure
from .movement import Movement, summarize, to_paths
from .pose import POSE_MODELS, PoseModel
from .rally import BallEvent, Bounce, Shot, find_events, find_shots
from .schema import BallPath, CourtPaths, Detections, PlayerTracks
from .steady import Watch, moves
from .tracking import COURT_TRACKERS
from .video import read_frames, video_info
from .viewpoint import Viewpoint, viewpoint

# Share of the expected height. Players bending down were at least 0.54, and a head alone 0.25.
SMALLEST = 0.45
# Shares of the time after which the steps end. Measured on clips of 30 and 60 frames per second.
FIND, PATH, JOINTS = 0.62, 0.72, 0.95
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
    kpis: Kpis | None = None  # None when the ball was left out
    moved: dict[str, float] | None = None  # when the camera first moved, and what it does
    checked: list[Checked] = field(default_factory=list)  # rallies that the user put right
    accuracy: Counts | None = None  # in these rallies


def zoom_areas(c: Calibration, cfg: DetectionConfig) -> list[Box]:
    """Square parts of the picture that, with the whole picture, show players large enough.

    Pose models shrink every picture to a fixed size, which can leave too little of a player. So
    this covers the places where players stand with as few areas as it can, smallest player first.
    """
    size = np.array(c.size)
    wide, long = np.add([c.court.half_doubles, c.court.half_length], c.court.room)
    x, y = np.linspace(-wide, wide, 27), np.linspace(-long, long, 65)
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
    """Everyone who may be a player. Models that place joints separately leave them out here."""
    areas = zoom_areas(c, cfg)
    n, out, frames = 1 + len(areas), [], iter(frames)
    while some := list(islice(frames, TOGETHER)):
        found = model.find(v for f in some for v in views(f, areas))
        for k, f in enumerate(some):
            d = merge(found[k * n : (k + 1) * n], areas, c.size)
            near = may_play(d.boxes, c)
            d = Detections(d.boxes[near], d.keypoints[near])
            # The box doesn't tell where someone stands when it ends at the edge of the picture.
            cut = d.boxes[:, 3] >= c.size[1] - 2
            if cut.any():
                d.keypoints[cut] = model.add_joints(
                    f, Detections(d.boxes[cut], d.keypoints[cut])
                ).keypoints
            out.append(d)
    return out


def no_joints(tracks: PlayerTracks) -> np.ndarray:
    """(P, T) True where a player was found, but none of the joints."""
    known = (tracks.keypoints[..., 2] > 0).any(-1)
    return np.isfinite(tracks.boxes[..., 0]) & ~known


def fill_boxes(tracks: PlayerTracks, wanted: np.ndarray, longest: int) -> None:
    """Guess the missing boxes in `wanted` pictures, from the ones before and after.

    Guesses have a score of 0. Gaps of more than `longest` pictures stay empty.
    """
    for boxes, keypoints in zip(tracks.boxes, tracks.keypoints, strict=True):
        at = np.flatnonzero(np.isfinite(boxes[:, 0]))
        for a, b in pairwise(at.tolist()):
            if 1 < b - a <= longest:
                t = a + 1 + np.flatnonzero(wanted[a + 1 : b])
                boxes[t] = boxes[a] + (t[:, None] - a) / (b - a) * (boxes[b] - boxes[a])
                boxes[t, 4] = keypoints[t] = 0


def add_joints(
    frames: Iterable[np.ndarray], model: PoseModel, tracks: PlayerTracks, every: int
) -> None:
    """Fills in the joints of the players in `tracks`, for several pictures at once."""
    missing = no_joints(tracks)

    def place(f: np.ndarray, t: int) -> None:
        p = missing[:, t]
        d = model.add_joints(f, Detections(tracks.boxes[p, t], tracks.keypoints[p, t]))
        tracks.keypoints[p, t] = d.keypoints

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        waiting: deque[Future] = deque()
        for t, f in enumerate(islice(frames, 0, None, every)):
            if t < missing.shape[1] and missing[:, t].any():
                waiting.append(pool.submit(place, f, t))
            if len(waiting) > TOGETHER:  # more would only fill the memory
                waiting.popleft().result()
        for w in waiting:
            w.result()


def views(frame: np.ndarray, areas: list[Box]) -> Iterator[np.ndarray]:
    yield frame
    for x1, y1, x2, y2 in areas:
        yield frame[y1:y2, x1:x2]


def may_play(boxes: np.ndarray, c: Calibration) -> np.ndarray:
    """Who may be a player, judging by the box. Generous, because that is rough.

    Someone far too small for their place is only partly visible, so the feet are somewhere else.
    """
    feet = c.to_court(np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], -1))
    limit = np.add([c.court.half_doubles, c.court.half_length], 2 * np.array(c.court.room))
    near = (np.abs(np.nan_to_num(feet, nan=np.inf)) <= limit).all(1)
    near[near] = (boxes[near, 3] - boxes[near, 1]) > (
        SMALLEST * 1.75 * c.pixels_per_metre(feet[near])
    )
    return near


class Saved:
    """What one step found, in a file beside the video. It is used again while nothing changed."""

    def __init__(self, video: Path, name: str, *settings: object) -> None:
        info = video.stat()
        spec = [name, *settings, info.st_size, info.st_mtime_ns]
        self.key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        self.path = video.with_suffix(f".court.{name}")

    def load(self) -> dict[str, np.ndarray] | None:
        if not self.path.exists():
            return None
        with np.load(self.path) as d:
            return dict(d) if str(d["key"]) == self.key else None

    def exists(self) -> bool:
        if not self.path.exists():
            return False
        with np.load(self.path) as d:
            return str(d["key"]) == self.key

    def write(self, **arrays: Any) -> None:
        part = self.path.with_name("part." + self.path.name)  # stopping can't leave half a file
        np.savez_compressed(part, key=self.key, **arrays)
        part.replace(self.path)


def _code(*parts: Any) -> str:
    """Changes with the source files of these functions or classes, so new code runs again."""
    files = sorted({inspect.getfile(p) for p in parts})
    return hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()


@dataclass(frozen=True)
class Steps:
    """The saved results of the slow steps, in order. Each one depends on those before it."""

    people: Saved
    tracks: Saved
    spots: Saved
    ball: Saved
    events: Saved

    @classmethod
    def of(cls, video: Path, cfg: CourtConfig, c: Calibration, every: int) -> Steps:
        spec = [cfg.pose.model_dump(), cfg.detection.model_dump(), asdict(c), every]
        found = cfg.ball.model_dump() if cfg.ball else None
        spots = Saved(video, "ball.npz", found)
        ball = Saved(video, "path.npz", spots.key, _code(find_path))
        people = Saved(video, "npz", *spec)
        play = [ball.key, _code(near_play)] if cfg.ball else []
        code = _code(COURT_TRACKERS.get(cfg.tracker.name), ground_position)
        tracks = Saved(video, "tracks.npz", people.key, cfg.tracker.model_dump(), code, *play)
        rules = cfg.rallies.model_dump(), _code(find_events, ground_position, near_play)
        events = Saved(video, "events.npz", tracks.key, ball.key, *rules)
        return cls(people, tracks, spots, ball, events)


def is_quick(video: Path, cfg: CourtConfig) -> bool:
    """Is everything slow done already? Then only the players or their hands can have changed."""
    path = video.with_suffix(".court.json")
    if not path.exists():
        return False
    steps = Steps.of(video, cfg, Calibration.load(path), _every(video, cfg))
    needed = [steps.tracks, *([steps.spots, steps.ball, steps.events] if cfg.ball else [])]
    return all(s.exists() for s in needed)


def _every(video: Path, cfg: CourtConfig) -> int:
    return max(1, round(video_info(video).fps / cfg.detection.fps))


def _split(d: dict[str, np.ndarray], *names: str) -> Iterator[tuple[np.ndarray, ...]]:
    """The arrays per frame, from arrays of all frames together."""
    at = np.cumsum(d["count"])[:-1]
    return zip(*(np.split(d[n], at) for n in names), strict=True)


def _people(
    frames: Iterable[np.ndarray],
    video_fps: float,
    cfg: CourtConfig,
    c: Calibration,
    every: int,
    saved: Saved,
    model: Callable[[], PoseModel],
) -> None:
    """Finds and saves everyone in the video, and how far the camera moved in every second."""
    frames = Watch(frames, video_fps, c)
    each = search_every(cfg.detection, video_fps / every)
    some: list[int] = []  # the pictures in which people were searched

    def chosen() -> Iterator[np.ndarray]:
        t, f = 0, None
        for t, f in enumerate(islice(frames, 0, None, every)):
            if t % each == 0:
                some.append(t)
                yield f
        if t % each:  # the last one too, because joints are only placed between two searches
            some.append(t)
            yield f

    people = detect_people(chosen(), model(), c, cfg.detection)
    if not people:
        raise ValueError("This video has no frames")
    found = [Detections.empty()] * (some[-1] + 1)
    for t, d in zip(some, people, strict=True):
        found[t] = d
    saved.write(
        count=[len(d.boxes) for d in found],
        boxes=np.concatenate([d.boxes for d in found]),
        keypoints=np.concatenate([d.keypoints for d in found]),
        shift=frames.shift,
        metres=frames.metres,
    )


def alongside(
    frames: Iterable[np.ndarray], work: Callable[[Iterator[np.ndarray]], None], pool: Executor
) -> Iterator[np.ndarray]:
    """Passes frames on, while `work` gets the same ones in another thread.

    It ends when both are done. What goes wrong on one side also stops the other one.
    """
    queue: Queue = Queue(TOGETHER // 2)

    def given() -> Iterator[np.ndarray]:
        while (f := queue.get()) is not None:
            if isinstance(f, BaseException):
                raise f
            yield f

    job = pool.submit(work, given())

    def give(f: object) -> None:
        while not job.done():
            try:
                return queue.put(f, timeout=0.2)
            except Full:
                pass

    try:
        for f in frames:
            give(f)
            if job.done():
                break
            yield f
    except BaseException as e:
        give(e)
        raise
    give(None)
    job.result()


def share(
    frames: Iterator[np.ndarray],
    first: Callable[[Iterator[np.ndarray]], None],
    *others: Callable[[Iterator[np.ndarray]], None],
) -> None:
    """Gives the same frames to several functions, which work at the same time."""
    if not others:
        return first(frames)
    # Closing tells the others to stop when the first one fails.
    with ThreadPoolExecutor(1) as pool, closing(alongside(frames, others[0], pool)) as same:
        share(same, first, *others[1:])


def search_every(cfg: DetectionConfig, fps: float) -> int:
    """People are searched in every how many pictures?"""
    return 1 if cfg.search_fps is None else max(1, round(fps / cfg.search_fps))


def in_play(ball: BallPath | None, every: int, count: int, c: Calibration) -> np.ndarray:
    """(count,) In which of the pictures, `every` frames apart, may a rally be going on?"""
    if ball is None:
        return np.ones(count, bool)
    play = near_play(ball, c)
    return np.array([play[i * every : (i + 1) * every].any() for i in range(count)], bool)


def _spots(frames: Iterable[np.ndarray], spec: ComponentSpec, fps: float, saved: Saved) -> None:
    distinct = Distinct(frames)
    spots = BALL_DETECTORS.build(spec).detect(distinct, fps)
    saved.write(
        index=np.array(distinct.index),
        height=distinct.height,
        count=np.array([len(s) for s in spots]),
        xy=np.concatenate(spots),
    )


def _ball(d: dict[str, Any], fps: float, saved: Saved, progress: Progress | None) -> BallPath:
    if old := saved.load():
        return BallPath(old["xy"], old["seen"], fps)
    spots, index = [x for (x,) in _split(d, "xy")], d["index"]
    path = find_path(spots, fps * len(spots) / len(index), int(d["height"]), progress=progress)
    saved.write(xy=path.xy[index], seen=path.seen[index])
    return BallPath(path.xy[index], path.seen[index], fps)


def _events(
    ball: BallPath,
    tracks: PlayerTracks,
    fps: float,
    c: Calibration,
    cfg: CourtConfig,
    saved: Saved,
    progress: Progress | None,
) -> list[BallEvent]:
    if d := saved.load():
        rows = zip(d["kind"], d["seconds"], d["end"], d["xy"], strict=True)
        return [BallEvent(str(k), float(s), int(e), xy) for k, s, e, xy in rows]
    # Between rallies, what looks like the ball is often a shoe, and few pictures show the players.
    flying = replace(ball, xy=np.where(near_play(ball, c)[:, None], ball.xy, np.nan))
    events = find_events(flying, tracks, fps, c, cfg.rallies, progress)
    saved.write(
        kind=np.array([e.kind for e in events], dtype=str),
        seconds=np.array([e.seconds for e in events], float),
        end=np.array([e.end for e in events], int),
        xy=np.array([e.xy for e in events], float).reshape(-1, 2),
    )
    return events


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
    step: Callable[[str], None] = lambda _: None,
    copy: Callable[[Iterable[np.ndarray]], None] | None = None,
) -> Match:
    """Results are written beside the video, as <video>.court.*

    `progress` gets the share of the whole work, without the pictures, and `step` what comes next.
    `copy` gets all frames of the video, to make a copy without reading it once more.
    """
    calibration = calibration or video.with_suffix(".court.json")
    if not calibration.exists():
        raise CourtError(f"This camera isn't calibrated yet. Run: tmotion calibrate {video}")
    c = Calibration.load(calibration)
    if cfg.ball and c.sport != "tennis":
        raise ValueError(
            f"Following the ball only works in tennis so far. Use configs/{c.sport}.yaml."
        )
    info = video_info(video)
    video_fps, size = info.fps, info.size
    if size != c.size:
        raise CourtError(
            f"The calibration is for {c.size[0]}x{c.size[1]} video, but this one is "
            f"{size[0]}x{size[1]}. Calibrate this video."
        )
    every = _every(video, cfg)
    fps = video_fps / every
    saved = Steps.of(video, cfg, c, every)
    model = cache(lambda: POSE_MODELS.build(cfg.pose))

    search = not (saved.tracks.exists() or saved.people.exists())
    look = cfg.ball is not None and not saved.spots.exists()

    def people(frames: Iterable[np.ndarray]) -> None:
        _people(frames, video_fps, cfg, c, every, saved.people, model)

    def spots(frames: Iterable[np.ndarray]) -> None:
        _spots(frames, cfg.ball, video_fps, saved.spots)

    # Each of these needs the whole video, so they share the work of reading it.
    if work := [w for w, ok in ((spots, look), (people, search), (copy, copy)) if ok]:
        names = [n for n, ok in (("ball", look), ("players", search)) if ok]
        step(f"Finding the {' and the '.join(names)}" if names else "Preparing the video")
        share(read_frames(video, _part(progress, 0, FIND)), *work)
    ball = None
    if cfg.ball:
        ball = _ball(saved.spots.load(), video_fps, saved.ball, _part(progress, FIND, PATH))
    if d := saved.tracks.load():
        by_end, shift, metres = PlayerTracks(d["keypoints"], d["boxes"]), d["shift"], d["metres"]
    else:
        p = saved.people.load()
        people_at = [Detections(*x) for x in _split(p, "boxes", "keypoints")]
        shift, metres = p["shift"], p["metres"]
        by_end = COURT_TRACKERS.build(cfg.tracker).track(people_at, c, fps)
        # Between two searches, only the joints of both players are needed, and only in a rally.
        each = search_every(cfg.detection, fps)
        fill_boxes(by_end, in_play(ball, every, len(people_at), c), 2 * each)
        if no_joints(by_end).any():
            step("Following the players")
            frames = read_frames(video, _part(progress, PATH, JOINTS))
            add_joints(frames, model(), by_end, every)
        arrays = {"keypoints": by_end.keypoints, "boxes": by_end.boxes}
        saved.tracks.write(**arrays, shift=shift, metres=metres)
    moved = moves(shift, metres)
    tracks = swap_ends(by_end, fps, change_ends or [])
    paths = to_paths(tracks, c, fps, cfg.positions)
    stats = summarize(paths, cfg.movement, c.court)
    found = Found([], [], None)

    out = {k: video.with_suffix(f".court.{k}") for k in ("csv", "stats.json", "heatmap.png", "mp4")}
    camera = viewpoint(c)
    write_positions(paths, camera, out["csv"])
    out["stats.json"].write_text(json.dumps([asdict(s) for s in stats], indent=2) + "\n")
    if not cv2.imwrite(str(out["heatmap.png"]), heatmap(paths, court=c.court)):
        raise ValueError(f"Can't write {out['heatmap.png']}")
    if ball:
        out["ball.csv"] = video.with_suffix(".court.ball.csv")
        write_ball(ball, out["ball.csv"])
        step("Finding hits and bounces")
        part = _part(progress, JOINTS, 1)
        events = _events(ball, by_end, fps, c, cfg, saved.events, part)
        found = _shots(
            video, cfg, c, events, ball, by_end, paths, hands, change_ends or [], load_fixes(video)
        )
        out |= {k: video.with_suffix(f".court.{k}") for k in SHOT_FILES}
    if map_video:
        write_map_video(video, tracks, paths, out["mp4"], every, ball, court=c.court)
    else:
        del out["mp4"]
    return Match(
        paths,
        stats,
        ball,
        camera,
        list(out.values()),
        found.shots,
        found.bounces,
        found.kpis,
        moved,
        found.checked,
        found.accuracy,
    )


@dataclass(frozen=True)
class Found:
    """What the ball tells, with the corrections by the user."""

    shots: list[Shot]
    bounces: list[Bounce]
    kpis: Kpis | None
    checked: list[Checked] = field(default_factory=list)
    accuracy: Counts | None = None


def accuracy_file(video: Path) -> Path:
    return video.with_suffix(".court.accuracy.json")


SHOT_FILES = ("kpis.json", "shots.csv", "bounces.csv")


def _shots(
    video: Path,
    cfg: CourtConfig,
    c: Calibration,
    events: list[BallEvent],
    ball: BallPath,
    by_end: PlayerTracks,
    paths: CourtPaths,
    hands: tuple[str, str],
    change_ends: list[float],
    steps: Fixes,
) -> Found:
    """Names and counts the shots, and writes them beside the video."""

    def named(events: list[BallEvent]) -> tuple[list[Shot], list[Bounce]]:
        return find_shots(events, by_end, paths, c, cfg.rallies, hands, change_ends)

    fixes = list(chain.from_iterable(steps))
    shots, bounces = named(apply_fixes(events, fixes, ball, c.size, change_ends))
    checked, accuracy = checked_rallies(fixes), None
    accuracy_file(video).unlink(missing_ok=True)
    if checked:
        accuracy = compare((shots, bounces), named(events), checked)
        counts = {"rallies": len(checked), "counts": accuracy}
        accuracy_file(video).write_text(json.dumps(counts, indent=2) + "\n")
    kpis = measure(shots, bounces, paths, cfg.kpis)
    files = {k: video.with_suffix(f".court.{k}") for k in SHOT_FILES}
    files["kpis.json"].write_text(json.dumps(asdict(kpis), indent=2) + "\n")
    write_rows(shots, Shot, files["shots.csv"])
    write_rows(bounces, Bounce, files["bounces.csv"])
    return Found(shots, bounces, kpis, checked, accuracy)


def correct_shots(
    video: Path,
    cfg: CourtConfig,
    fixes: Fixes,
    change_ends: list[float] | None = None,
    hands: tuple[str, str] = ("right", "right"),
) -> Found:
    """Shots, bounces and numbers with these corrections, from what an analysis has saved."""
    if not cfg.ball or not is_quick(video, cfg):
        raise ValueError(
            "Analyse this match again first. It was analysed by an earlier version of the program."
        )
    c, info = Calibration.load(video.with_suffix(".court.json")), video_info(video)
    every = _every(video, cfg)
    saved, fps = Steps.of(video, cfg, c, every), info.fps / every
    t, b = saved.tracks.load(), saved.ball.load()
    ball = BallPath(b["xy"], b["seen"], info.fps)
    by_end = PlayerTracks(t["keypoints"], t["boxes"])
    paths = to_paths(swap_ends(by_end, fps, change_ends or []), c, fps, cfg.positions)
    events = _events(ball, by_end, fps, c, cfg, saved.events, None)
    return _shots(video, cfg, c, events, ball, by_end, paths, hands, change_ends or [], fixes)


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
                if isinstance(v, bool):
                    v = "yes" if v else "no"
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

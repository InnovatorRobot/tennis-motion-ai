"""Player tracks -> positions on the court -> movement statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .config import MovementConfig, PositionConfig
from .court import HALF_LENGTH, SERVICE, Calibration, ground_position
from .schema import CourtPaths, PlayerTracks

ZONES = {  # metres from the net
    "net to service line": (0.0, SERVICE),
    "service line to baseline": (SERVICE, HALF_LENGTH),
    "behind the baseline": (HALF_LENGTH, np.inf),
}


@dataclass(frozen=True)
class Movement:
    player: str
    known: float  # share of the video with a position, including short filled gaps
    seen: float  # share of the video in which the player was detected
    distance: float  # metres, only where the position is known
    average_speed: float  # metres per second
    top_speed: float  # held for `speed_window` seconds
    sprints: int
    zones: dict[str, float]  # share of the known time


def runs(ok: np.ndarray) -> list[tuple[int, int]]:
    """Start and end of every stretch of True."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist(), strict=True))


def to_paths(
    tracks: PlayerTracks,
    court: Calibration,
    fps: float,
    cfg: PositionConfig,
) -> CourtPaths:
    """Smoothed positions on the court."""
    raw = ground_position(tracks.keypoints, tracks.boxes, court)
    # A box that was only guessed, and in which nobody was recognized, isn't a sighting.
    raw[(tracks.boxes[..., 4] == 0) & (tracks.keypoints[..., 2] <= 0.3).all(-1)] = np.nan
    xy = np.array([_smooth(p, fps, cfg) for p in raw])
    return CourtPaths(xy, np.isfinite(raw).all(-1) & np.isfinite(xy).all(-1), fps)


def _smooth(raw: np.ndarray, fps: float, cfg: PositionConfig) -> np.ndarray:
    out = np.full_like(raw, np.nan)
    t = np.flatnonzero(np.isfinite(raw).all(1))
    if not len(t):
        return out
    gap = np.diff(t)
    step = np.linalg.norm(np.diff(raw[t], axis=0), axis=1)
    split = (gap > cfg.max_gap * fps + 1) | (step > cfg.max_speed * gap / fps + 1.5)
    for part in np.split(t, np.flatnonzero(split) + 1):
        if len(part) < 0.2 * fps:  # too short to trust
            continue
        # The first frame stays empty, so that parts never touch and no jump counts as running.
        frames = np.arange(part[0], part[-1] + 1)
        p = np.column_stack([np.interp(frames, part, raw[part, a]) for a in range(2)])
        p = median_filter(p, (max(1, round(cfg.median * fps)), 1), mode="nearest")
        out[frames[1:]] = gaussian_filter1d(p, cfg.smooth * fps, axis=0, mode="nearest")[1:]
    return out


def own_side(xy: np.ndarray) -> np.ndarray:
    """Turn positions so that every player's own side is y < 0, as seen by that player."""
    return np.where(xy[..., 1:] > 0, -xy, xy)


def held_speed(xy: np.ndarray, fps: float, window: float) -> np.ndarray:
    """Speed over every `window` seconds, in a straight line, so that shaking feet don't add up."""
    n = max(1, round(window * fps))
    if len(xy) <= n:
        return np.zeros(0)
    return np.linalg.norm(xy[n:] - xy[:-n], axis=1) * fps / n


def summarize(paths: CourtPaths, cfg: MovementConfig) -> list[Movement]:
    out = []
    for i, (xy, seen) in enumerate(zip(paths.xy, paths.seen, strict=True)):
        ok = np.isfinite(xy).all(1)
        distance, top, time, sprints = 0.0, 0.0, 0.0, 0
        for a, b in runs(ok):
            speed = np.linalg.norm(np.diff(xy[a:b], axis=0), axis=1) * paths.fps
            if not len(speed):
                continue
            distance += speed[speed > cfg.min_speed].sum() / paths.fps
            time += len(speed) / paths.fps
            held = held_speed(xy[a:b], paths.fps, cfg.speed_window)
            if len(held):
                top = max(top, float(held.max()))
                fast = np.flatnonzero(held > cfg.sprint)
                # Slowing down for a moment doesn't start a new sprint.
                sprints += bool(len(fast)) + int((np.diff(fast) > paths.fps).sum())
        depth = np.abs(xy[ok, 1])
        zones = {
            k: float(np.mean((depth >= a) & (depth < b))) if ok.any() else 0.0
            for k, (a, b) in ZONES.items()
        }
        out.append(
            Movement(
                f"Player {i + 1}",
                float(ok.mean()) if len(ok) else 0.0,
                float(seen.mean()) if len(seen) else 0.0,
                float(distance),
                float(distance / time) if time else 0.0,
                top,
                sprints,
                zones,
            )
        )
    return out

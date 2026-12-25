"""Drawing the court from above: the map video and the heatmaps."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .court import TENNIS, Court
from .movement import own_side
from .schema import BallPath, CourtPaths, PlayerTracks
from .video import read_frames

COLORS = [(40, 150, 255), (255, 190, 70)]  # BGR: orange and blue
BALL = (90, 255, 230)
BALL_TRAIL = 0.5  # seconds


def to_map(xy: np.ndarray, scale: float, court: Court = TENNIS) -> np.ndarray:
    """Court metres -> map pixels, with the far end at the top."""
    return (np.asarray(xy) * [1, -1] + court.view) * scale


def draw_lines(img: np.ndarray, scale: float, court: Court) -> None:
    net = ((-court.posts, 0.0), (court.posts, 0.0))
    for line in (*court.lines, net):
        a, b = to_map(np.array(line), scale, court).round().astype(int).tolist()
        color = (190, 190, 190) if line is net else (255, 255, 255)
        cv2.line(img, a, b, color, max(1, round(scale / 12)), cv2.LINE_AA)


def court_picture(scale: float, court: Court) -> np.ndarray:
    size = (round(2 * court.view[1] * scale), round(2 * court.view[0] * scale), 3)
    img = np.full(size, (76, 98, 52), np.uint8)
    draw_lines(img, scale, court)
    return img


def draw_players(
    img: np.ndarray, paths: CourtPaths, t: int, scale: float, court: Court = TENNIS
) -> None:
    """Position now, and the path of the last two seconds. A ring marks a filled-in position."""
    for i, color in enumerate(COLORS[: len(paths.xy)]):
        trail = paths.xy[i, max(0, t - round(2 * paths.fps)) : t + 1]
        points = to_map(trail, scale, court)
        for p, q in pairwise(points):
            if np.isfinite([p, q]).all():
                p, q = (v.round().astype(int).tolist() for v in (p, q))
                cv2.line(img, p, q, color, max(1, round(scale / 8)), cv2.LINE_AA)
        if len(points) and np.isfinite(points[-1]).all():
            at, r = points[-1].round().astype(int).tolist(), max(3, round(0.4 * scale))
            cv2.circle(img, at, r, color, -1 if paths.seen[i, t] else 2, cv2.LINE_AA)
            label = (at[0] + r + 3, at[1] + r // 2)
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(img, str(i + 1), label, font, scale / 35, (255, 255, 255), 1, cv2.LINE_AA)


def draw_ball(img: np.ndarray, trail: np.ndarray) -> None:
    """`trail` ends with the position now. Nothing marks the ball while it is unknown."""
    for p, q in pairwise(trail):
        if np.isfinite([p, q]).all():
            a, b = np.round([p, q]).astype(int).tolist()
            cv2.line(img, a, b, BALL, 2, cv2.LINE_AA)
    if np.isfinite(trail[-1]).all():
        cv2.circle(img, trail[-1].round().astype(int).tolist(), 7, BALL, 2, cv2.LINE_AA)


def write_map_video(
    src: Path,
    tracks: PlayerTracks,
    paths: CourtPaths,
    dst: Path,
    every: int = 1,
    ball: BallPath | None = None,
    height: int = 720,
    court: Court = TENNIS,
) -> None:
    """The video beside the map. `tracks` must be in the same player order as `paths`.

    Positions are known for one in `every` frames, and are shown until the next one.
    """
    import imageio_ffmpeg

    scale = height / (2 * court.view[1])
    empty = court_picture(scale, court)
    out = None
    for i, f in enumerate(read_frames(src)):
        t = i // every
        if t >= paths.xy.shape[1]:
            break
        k = height / f.shape[0]
        f = cv2.resize(f, (round(f.shape[1] * k), height), interpolation=cv2.INTER_AREA)
        for box, color in zip(tracks.boxes[:, t], COLORS, strict=False):
            if np.isfinite(box).all():
                x1, y1, x2, y2 = (box[:4] * k).round().astype(int).tolist()
                cv2.rectangle(f, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        if ball and i < len(ball.xy):
            draw_ball(f, ball.xy[max(0, i - round(BALL_TRAIL * ball.fps)) : i + 1] * k)
        m = empty.copy()
        draw_players(m, paths, t, scale, court)
        both = np.hstack([f, m[:height]])
        both = np.ascontiguousarray(both[: height // 2 * 2, : both.shape[1] // 2 * 2])
        if out is None:
            size = (both.shape[1], both.shape[0])
            out = imageio_ffmpeg.write_frames(
                str(dst),
                size,
                fps=paths.fps * every,
                pix_fmt_in="bgr24",
                macro_block_size=2,
                quality=7,
            )
            out.send(None)
        out.send(both)
    if out:
        out.close()


def heatmap(paths: CourtPaths, scale: float = 24, court: Court = TENNIS) -> np.ndarray:
    """One half court per player, seen from behind that player. Brighter means more time there."""
    panels = []
    for i, xy in enumerate(own_side(paths.xy)):
        img = court_picture(scale, court)
        h, w = img.shape[:2]
        x, y = to_map(xy[np.isfinite(xy).all(1)], scale, court).T
        heat, _, _ = np.histogram2d(y, x, bins=(h, w), range=((0, h), (0, w)))
        heat = gaussian_filter(heat, 0.5 * scale)
        heat = np.sqrt(heat / heat.max()) if heat.max() else heat
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        alpha = np.clip(heat * 1.6, 0, 0.9)[..., None]
        img = (img * (1 - alpha) + color * alpha).astype(np.uint8)
        draw_lines(img, scale, court)
        half = img[round((court.view[1] - 1) * scale) :]
        text = f"Player {i + 1}"
        cv2.putText(
            half,
            text,
            (10, len(half) - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255,) * 3,
            2,
            cv2.LINE_AA,
        )
        panels += [half, np.zeros((len(half), 8, 3), np.uint8)]
    return np.hstack(panels[:-1])

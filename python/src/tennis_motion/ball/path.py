"""Links spots into the path of one ball.

First it grows pieces: spots in successive frames that follow one smooth curve, as a ball does
between two hits or bounces. Arms and rackets rarely do so for long. Then it picks the series of
pieces that explains the most frames without the ball having to jump.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np

from ..schema import BallPath


@dataclass(frozen=True)
class Piece:
    t: np.ndarray  # frames, increasing
    xy: np.ndarray
    score: float


@lru_cache(maxsize=4096)
def _weights(offsets: tuple[int, ...]) -> np.ndarray:
    """How much each point counts for the value at 0 of the best line or parabola through them."""
    a = np.vander(np.array(offsets, float), 3 if len(offsets) >= 5 else 2)
    return np.linalg.pinv(a)[-1]


def far(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,) distances. Much quicker than np.linalg.norm for a few points."""
    x, y = (a - b).T
    return np.hypot(x, y)


def predict(t: list[int], xy: list[np.ndarray], at: int) -> np.ndarray:
    """Where a smooth curve through the nearest points continues. Expects `t` in order."""
    n = 6 if len(t) >= 5 else 3
    if at > t[-1]:
        t, xy = t[: -n - 1 : -1], xy[: -n - 1 : -1]
    elif at < t[0]:
        t, xy = t[:n], xy[:n]
    else:
        near = sorted(range(len(t)), key=lambda i: abs(t[i] - at))[:n]
        t, xy = [t[i] for i in near], [xy[i] for i in near]
    return _weights(tuple([x - at for x in t])) @ np.array(xy)


def grow(spots: list[np.ndarray], start: int, three: list[int], slack: float) -> dict[int, int]:
    """Extend three spots both ways until none is where the curve continues. -> {frame: spot}"""
    t = [start, start + 1, start + 2]
    index = dict(zip(t, three, strict=True))
    xy = [spots[f][i] for f, i in index.items()]
    for way in (1, -1):
        missed = 0
        while missed < 3:
            at = (t[-1] if way == 1 else t[0]) + way * (missed + 1)
            if not 0 <= at < len(spots):
                break
            i, j = (-1, -2) if way == 1 else (0, 1)
            speed = math.dist(xy[i], xy[j]) / abs(t[i] - t[j])
            miss = far(spots[at], predict(t, xy, at))
            if len(miss) and miss.min() < slack * (1 + missed) + 0.15 * speed:
                index[at] = int(miss.argmin())
                where = len(t) if way == 1 else 0
                t.insert(where, at)
                xy.insert(where, spots[at][index[at]])
                missed = 0
            else:
                missed += 1
    return dict(sorted(index.items()))


def rate(t: list[int], xy: np.ndarray, crowd: np.ndarray, slack: float, brisk: float) -> float:
    """At most the number of frames. A ball flies smoothly, gets somewhere, and is alone."""
    others = [[*t[:i], *t[i + 1 :]] for i in range(len(t))]
    points = list(xy)
    off = [
        math.dist(predict(o, [*points[:i], *points[i + 1 :]], t[i]), xy[i])
        for i, o in enumerate(others)
    ]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(t)
    steady = np.clip(1 - np.array(off) / (slack + 0.1 * np.median(step)), -1, 1)
    if np.quantile(step, 0.9) < 0.9 * brisk:
        return 0.0  # a ball may slow down at the top of its flight, but not everywhere
    speed = np.append(step, step[-1])
    alone = 1 / (1 + crowd)
    reach = np.linalg.norm(xy[-1] - xy[0]) / (step * np.diff(t)).sum()
    return float((steady * np.minimum(1, speed / brisk) * alone).sum()) * reach


def pieces(
    spots: list[np.ndarray],
    fps: float,
    height: int,
    progress: Callable[[float], None] | None = None,
) -> list[Piece]:
    slack = 0.004 * height  # 4 pixels in a picture that is 1080 high
    frame = height * 30 / fps  # speeds are in pixels per frame
    slowest, brisk, fastest = 0.0015 * frame, 0.007 * frame, 0.12 * frame
    crowd = [
        (np.linalg.norm(s[:, None] - s[None], axis=-1) < 0.05 * height).sum(1) - 1 for s in spots
    ]
    out: list[Piece] = []
    used: set[tuple[int, int, int]] = set()  # frame, and the spots in it and in the next
    for t in range(len(spots) - 2):
        if progress and t % 30 == 0:
            progress(t / len(spots))
        a, b, c = spots[t : t + 3]
        if not (len(a) and len(b) and len(c)):
            continue
        v = b[None] - a[:, None]
        speed = np.linalg.norm(v, axis=-1)
        # Start only from places that aren't full of other spots. Growing may enter them.
        ok = (speed > slowest) & (speed < fastest) & (crowd[t + 1] <= 4)
        i, j = np.nonzero(ok)
        gap = (b[j] + v[i, j])[:, None] - c
        miss = np.hypot(gap[..., 0], gap[..., 1])
        go = miss.min(1) <= slack + 0.15 * speed[i, j]
        for three in zip(i[go].tolist(), j[go].tolist(), miss[go].argmin(1).tolist(), strict=True):
            if (t, *three[:2]) in used:
                continue
            index = grow(spots, t, list(three), slack)
            f = list(index)
            used.update((x, index[x], index[x + 1]) for x in f if x + 1 in index)
            if len(f) < 5:
                continue
            xy = np.array([spots[x][index[x]] for x in f])
            busy = np.array([crowd[x][index[x]] for x in f])
            score = rate(f, xy, busy, slack, brisk)
            if score > 1:
                out.append(Piece(np.array(f), xy, score))
    return out


def join(q: Piece, p: Piece, fps: float, height: int) -> tuple[float, int]:
    """What it costs to go from `q` to `p`, and the frame at which `p` takes over.

    A curve may run on for a few frames after the hit or bounce that ended it, or start too early on
    the racket. So up to 4 frames of each may be dropped.
    """
    fastest = 0.12 * height * 30 / fps
    best = (np.inf, 0)
    for skip in range(min(5, len(p.t) - 3)):
        cut = int(p.t[skip])
        last = int(np.searchsorted(q.t, cut)) - 1
        over = len(q.t) - 1 - last
        if over > 4 or last < 3:
            continue
        gap = cut - int(q.t[last])
        jump = float(np.linalg.norm(p.xy[skip] - q.xy[last]))
        if jump > fastest * gap:
            continue
        # A hit or bounce connects two pieces closely. Anything else needs a reason to change.
        cost = 1 + 4 * min(1.0, jump / (0.3 * height)) + 2 * min(1.0, gap / fps) + over + skip
        best = min(best, (cost, cut))
    return best


def chain(found: list[Piece], fps: float, height: int) -> list[Piece]:
    """The best series of pieces, in time order."""
    found = sorted(found, key=lambda p: (p.t[0], p.t[-1]))
    total, before = [], []  # for each piece: the best score up to it, and (piece before it, cut)
    recent: list[int] = []
    old, old_total = -1, 0.0  # the best that ended over a second ago; the ball can be anywhere now
    for i, p in enumerate(found):
        start = int(p.t[0])
        for j in recent:
            if found[j].t[-1] < start - fps and total[j] > old_total:
                old, old_total = j, total[j]
        recent = [j for j in recent if found[j].t[-1] >= start - fps]
        top, link = max((0.0, (-1, start)), (old_total - 5, (old, start)))
        for j in recent:
            if total[j] - 1 > top:
                cost, cut = join(found[j], p, fps, height)
                if total[j] - cost > top:
                    top, link = total[j] - cost, (j, cut)
        total.append(top + p.score)
        before.append(link)
        recent.append(i)
    out, i, end = [], int(np.argmax(total)) if total else -1, np.inf
    while i >= 0:
        j, cut = before[i]
        keep = (found[i].t >= cut) & (found[i].t < end)
        out.append(Piece(found[i].t[keep], found[i].xy[keep], found[i].score))
        i, end = j, cut
    return out[::-1]


def find_path(
    spots: list[np.ndarray],
    fps: float,
    height: int,
    max_gap: float = 0.2,
    progress: Callable[[float], None] | None = None,
) -> BallPath:
    """`max_gap` is in seconds. Longer gaps stay empty instead of being guessed.

    `progress` gets the share that is done. It may raise an exception to stop.
    """
    n = len(spots)
    xy, seen = np.full((n, 2), np.nan), np.zeros(n, bool)
    for p in chain(pieces(spots, fps, height, progress), fps, height):
        xy[p.t], seen[p.t] = p.xy, True
    at = np.flatnonzero(seen)
    for a, b in pairwise(at.tolist()):
        if not 1 < b - a <= max_gap * fps + 1:
            continue
        way = (xy[b] - xy[a]) / (b - a)
        for t in range(a + 1, b):
            xy[t] = xy[a] + (t - a) * way
            # The line is a guess, so prefer a spot that is close to it.
            miss = np.linalg.norm(spots[t] - xy[t], axis=1)
            if len(miss) and miss.min() < 0.004 * height + 0.6 * np.linalg.norm(way):
                xy[t], seen[t] = spots[t][miss.argmin()], True
    return BallPath(xy, seen, fps)

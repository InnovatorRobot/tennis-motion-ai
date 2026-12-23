"""Shots, bounces and paths -> the numbers that say how a match was played.

Everything here comes from what was found, and some shots and bounces are always missing. So every
share is kept with the number of shots it is based on.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median

import numpy as np

from .config import KpiConfig
from .court import HALF_LENGTH, HALF_SINGLES
from .rally import Bounce, Shot
from .schema import CourtPaths

DIRECTIONS = ("cross-court", "down the line", "middle")


@dataclass
class Landed:
    """Where the shots of one kind landed. The rest wasn't seen."""

    shots: int = 0
    inside: int = 0
    out: int = 0
    unclear: int = 0


@dataclass
class Play:
    """One player. None means that there was nothing to measure."""

    player: str
    shots: int = 0
    strokes: dict[str, Landed] = field(default_factory=dict)
    # Without serves, because those must land in a smaller box, which isn't checked.
    landed: Landed = field(default_factory=Landed)
    depth: float | None = None  # metres before the baseline where the middle shot landed
    deep: int = 0  # landed close to the baseline
    depth_of: int = 0  # shots that these two are based on
    directions: dict[str, int] = field(default_factory=lambda: dict.fromkeys(DIRECTIONS, 0))
    recovered: int = 0  # times back near the middle when the opponent hit
    recovered_of: int = 0
    contact: float | None = None  # metres behind the baseline, negative inside the court
    rally_distance: float | None = None  # metres run in the middle rally


@dataclass
class Rallies:
    count: int
    shots: float | None  # in the middle rally
    longest: int
    seconds: float | None  # of the middle rally
    play: float  # seconds of the whole video in which a rally went on
    shots_per_minute: float | None  # of play


@dataclass
class Kpis:
    rallies: Rallies
    players: list[Play]


def direction(from_x: float, to_x: float, cfg: KpiConfig) -> str | None:
    """None when someone in the middle hits to a side, which is neither of the usual names."""
    if abs(to_x) < HALF_SINGLES / 3:
        return "middle"
    if abs(from_x) < cfg.centre:
        return None
    return "down the line" if (from_x > 0) == (to_x > 0) else "cross-court"


def measure(shots: list[Shot], bounces: list[Bounce], paths: CourtPaths, cfg: KpiConfig) -> Kpis:
    players = [Play(f"Player {i + 1}") for i in range(len(paths.xy))]
    landing = {b.shot: b for b in bounces if b.shot is not None}
    depths: dict[int, list[float]] = defaultdict(list)
    contacts: dict[int, list[float]] = defaultdict(list)
    for i, s in enumerate(shots):
        p, b = players[s.player], landing.get(i)
        p.shots += 1
        serve = s.stroke == "serve"
        for row in (p.strokes.setdefault(s.stroke, Landed()), *([] if serve else [p.landed])):
            row.shots += 1
            if b and not serve:
                row.inside += b.call == "in"
                row.out += b.call == "out"
                row.unclear += b.call == "unclear"
        if serve:
            continue
        if s.y is not None:
            contacts[s.player].append(abs(s.y) - HALF_LENGTH)
        if b and b.call != "out":
            depths[s.player].append(HALF_LENGTH - abs(b.y))
            if s.x is not None and (d := direction(s.x, b.x, cfg)):
                p.directions[d] += 1
    for i, p in enumerate(players):
        p.depth = median(depths[i]) if depths[i] else None
        p.deep, p.depth_of = sum(d <= cfg.deep for d in depths[i]), len(depths[i])
        p.contact = median(contacts[i]) if contacts[i] else None

    for a, b in pairwise(shots):
        if a.rally != b.rally or a.player == b.player:
            continue  # the shot in between wasn't found
        x = paths.xy[a.player, _frame(paths, b.seconds), 0]
        if np.isfinite(x):
            players[a.player].recovered_of += 1
            players[a.player].recovered += bool(abs(x) <= cfg.recovered)

    times, hits = defaultdict(list), defaultdict(int)
    for e in (*shots, *bounces):
        times[e.rally].append(e.seconds)
        hits[e.rally] += isinstance(e, Shot)
    spans = [(min(t), max(t)) for t in times.values()]
    for i, p in enumerate(players):
        ran = [d for a, b in spans if (d := _distance(paths, i, a, b, cfg)) is not None]
        p.rally_distance = median(ran) if ran else None
    play = sum(b - a for a, b in spans)
    return Kpis(
        Rallies(
            count=len(spans),
            shots=float(median(hits.values())) if hits else None,
            longest=max(hits.values(), default=0),
            seconds=median(b - a for a, b in spans) if spans else None,
            play=play,
            shots_per_minute=60 * len(shots) / play if play >= cfg.enough_play else None,
        ),
        players,
    )


def _frame(paths: CourtPaths, seconds: float) -> int:
    return min(int(seconds * paths.fps + 0.5), paths.xy.shape[1] - 1)


def _distance(
    paths: CourtPaths, player: int, start: float, end: float, cfg: KpiConfig
) -> float | None:
    """None when the player was out of sight for too much of the rally."""
    xy = paths.xy[player, _frame(paths, start) : _frame(paths, end) + 1]
    if len(xy) < 2 or np.isfinite(xy[:, 0]).mean() < cfg.enough_seen:
        return None
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return float(np.nansum(step[step * paths.fps > cfg.min_speed]))

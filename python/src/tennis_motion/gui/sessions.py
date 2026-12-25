"""Match sessions.

data/sessions/<id>/session.json         name, players, and when they changed ends
                   video.<ext>          the imported video
                   video.court.*        what `tmotion calibrate` and `tmotion court` write
                   video.court.fixes.json  corrections by the user, kept in every new analysis
                   preview.mp4          the video in a format that browsers can play
                   results.json         written last, so it exists only for a complete analysis
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..accuracy import table, total
from ..config import CourtConfig, Sport, court_file, load_court_config
from ..corrections import Fix, load_fixes, save_fixes
from ..court import COURTS, Calibration, Court
from ..match import Found, Match, analyze_match, correct_shots, is_quick
from ..schema import BallPath
from ..viewpoint import FOOT_ERROR
from .items import Item, write_json
from .jobs import Job, has_preview, make_preview


class Player(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=60)
    hand: Literal["right", "left"] = "right"


class Info(BaseModel):
    """What the user can edit. The first player starts at the end near the camera."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=100)
    players: list[Player] = Field(min_length=2, max_length=2)
    sport: Sport = "tennis"  # stays the same, because the marked court belongs to it
    change_ends: list[float] = []


class Session(Item):
    file, results_name, schema = "session.json", "results.json", Info

    @property
    def court(self) -> Court:
        return COURTS[self.info.sport]

    @property
    def calibration_file(self) -> Path:
        return self.folder / "video.court.json"

    @property
    def calibration(self) -> Calibration | None:
        f = self.calibration_file
        return Calibration.load(f) if f.exists() else None

    def missing(self) -> str:
        return super().missing() or ("" if self.calibration_file.exists() else "needs court")

    def set_calibration(self, c: Calibration) -> None:
        """Results from an earlier calibration would no longer be right."""
        self.clear_results()
        c.save(self.calibration_file)

    def quick(self) -> bool:
        """Will the next analysis take only seconds, because the slow steps are saved?"""
        return self.preview.exists() and is_quick(self.video, court_config(self.info.sport))

    def clear_results(self) -> None:
        super().clear_results()
        for name in (
            "csv",
            "stats.json",
            "heatmap.png",
            "ball.csv",
            "shots.csv",
            "bounces.csv",
            "kpis.json",
            "accuracy.json",
        ):
            (self.folder / f"video.court.{name}").unlink(missing_ok=True)


def correct_session(session: Session, step: list[Fix] | None) -> dict[str, Any]:
    """Add a step of corrections, or take back the last one with None. -> what changes on the page.

    Nothing is saved when the new numbers can't be worked out.
    """
    if not session.results.exists():
        raise ValueError("Analyse the match first.")
    cfg = court_config(session.info.sport)
    if not cfg.ball:
        raise ValueError("Shots can only be corrected in tennis so far.")
    steps = load_fixes(session.video)
    if step is None and not steps:
        raise ValueError("There is nothing to undo.")
    length = session.video_facts()["seconds"]
    if step and any(max(f.seconds, f.until or 0) > length for f in step):
        raise ValueError("This moment is after the end of the video.")
    old = json.loads(session.results.read_text(encoding="utf-8"))
    if step is None:
        steps = steps[:-1]
    else:
        size, pause = session.video_facts()["size"], cfg.rallies.pause
        steps = [*steps, [x for f in step for x in with_content(f, old, size, pause)]]
    hands = tuple(p.hand for p in session.info.players)
    found = correct_shots(session.video, cfg, steps, session.info.change_ends, hands)
    new = {**shots_json(found), "corrections": len(steps)}
    save_fixes(session.video, steps)
    write_json(session.results, {**old, **new})
    return new


def with_content(fix: Fix, shown: dict[str, Any], size: list[int], pause: float) -> list[Fix]:
    """A rally that the user calls right, with the shots and landings that the page shows in it."""
    if fix.kind != "rally" or fix.remove:
        return [fix]
    # Other rallies are more than a pause away, so this reaches none of their shots.
    start, end = max(0.0, fix.seconds - pause / 2), fix.until + pause / 2
    out = [Fix(kind="rally", seconds=start, until=end)]
    for s in shown["shots"]:
        if start <= s["seconds"] <= end:
            out.append(Fix(kind="hit", **{k: s[k] for k in ("seconds", "player", "stroke")}))
    if len(out) == 1:
        raise ValueError("There are no shots in this rally.")
    for b in shown["bounces"]:
        if start <= b["seconds"] <= end:
            x, y = (
                min(1.0, max(0.0, b[k] / n)) for k, n in zip(("x_px", "y_px"), size, strict=True)
            )
            out.append(Fix(kind="bounce", seconds=b["seconds"], x=x, y=y, call=b["call"]))
    return out


def shots_json(m: Match | Found) -> dict[str, Any]:
    return {
        "shots": [asdict(s) for s in m.shots],
        "bounces": [asdict(b) for b in m.bounces],
        "kpis": asdict(m.kpis) if m.kpis else None,
        "checked": [asdict(c) for c in m.checked],
        "accuracy": table(m.accuracy) if m.accuracy else None,
    }


def all_accuracy(sessions: Iterable[Session]) -> dict[str, Any]:
    """In the checked rallies of all matches together."""
    files = [s.folder / "video.court.accuracy.json" for s in sessions]
    parts = [json.loads(f.read_text(encoding="utf-8")) for f in files if f.exists()]
    return {
        "matches": len(parts),
        "rallies": sum(p["rallies"] for p in parts),
        "table": table(total(p["counts"] for p in parts)),
    }


def court_config(sport: str) -> CourtConfig:
    return load_court_config(court_file(sport))


def analyze_session(session: Session, job: Job) -> None:
    session.clear_results()
    cfg = court_config(session.info.sport)
    found = "the ball and the players" if cfg.ball else "the players"
    progress = job.progress(f"Finding {found}", 0, 0.99)
    m = analyze_match(
        session.video,
        cfg,
        change_ends=session.info.change_ends,
        map_video=False,
        hands=tuple(p.hand for p in session.info.players),
        progress=progress,
        step=job.say,
        copy=None if has_preview(session) else partial(make_preview, session),
    )
    progress(1.0)  # last chance to cancel
    done = {**as_json(m, session.calibration.size), "corrections": len(load_fixes(session.video))}
    write_json(session.results, done)


def as_json(m: Match, size: tuple[int, int]) -> dict[str, Any]:
    players = []
    for s, xy, seen in zip(m.stats, m.paths.xy, m.paths.seen, strict=True):
        known = np.isfinite(xy).all(1)
        error = float(np.median(m.camera.error(xy[known]))) if m.camera and known.any() else None
        players.append(
            {
                "xy": [p if k else None for p, k in zip(xy.round(2).tolist(), known, strict=True)],
                "seen": seen.astype(int).tolist(),
                "stats": {
                    "known": s.known,
                    "distance": s.distance,
                    "average_speed": s.average_speed,
                    "top_speed": s.top_speed,
                    "sprints": s.sprints,
                    "zones": s.zones,
                    "error": error,
                },
            }
        )
    return {
        "fps": m.paths.fps,
        "players": players,
        "ball": ball_json(m.ball, size),
        **shots_json(m),
        "moved": m.moved,
        # The page draws how far off a position can be, in the direction of the camera.
        "camera": asdict(m.camera) if m.camera else None,
        "foot_error": FOOT_ERROR,
    }


def ball_json(ball: BallPath | None, size: tuple[int, int]) -> dict[str, Any] | None:
    """As a share of the picture's width and height, because the preview can be smaller."""
    if ball is None:
        return None
    known = np.isfinite(ball.xy[:, 0])
    xy = (ball.xy / size).round(4).tolist()
    return {
        "fps": ball.fps,
        "xy": [p if k else None for p, k in zip(xy, known, strict=True)],
        "found": float(known.mean()),
    }

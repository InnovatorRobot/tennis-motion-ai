"""What the user says about hits and bounces. It goes before what the program found.

Corrections are kept in <video>.court.fixes.json, apart from the results, so a new analysis uses
them again. The file is a list of steps, and undoing takes the last step away. Each correction is a
full statement, such as "player 1 hit a forehand here", so it still holds when a later analysis
misses what was corrected.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from .schema import BallEvent, BallPath

SAME = 0.2  # seconds; two hits, or two bounces, are never this close together
Share = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Fix(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["hit", "bounce"]
    seconds: float = Field(ge=0, allow_inf_nan=False)
    remove: bool = False  # nothing of this kind happened here
    player: Literal[0, 1] | None = None  # who hit it
    stroke: Literal["serve", "overhead", "forehand", "backhand", "unknown"] | None = None
    # Where the ball landed, as a share of the picture's width and height.
    x: Share | None = None
    y: Share | None = None
    call: Literal["in", "out", "unclear"] | None = None  # None leaves it to the program

    @model_validator(mode="after")
    def _complete(self) -> Fix:
        if not self.remove and self.kind == "hit" and self.player is None:
            raise ValueError("Choose who hit the ball.")
        if not self.remove and self.kind == "bounce" and (self.x is None or self.y is None):
            raise ValueError("Click where the ball landed.")
        return self


Steps = list[list[Fix]]
_STEPS = TypeAdapter(Steps)


def fixes_file(video: Path) -> Path:
    return video.with_suffix(".court.fixes.json")


def load_fixes(video: Path) -> Steps:
    path = fixes_file(video)
    if not path.exists():
        return []
    try:
        return _STEPS.validate_json(path.read_bytes())
    except ValidationError:
        raise ValueError(f"The file with your corrections is damaged: {path}") from None


def save_fixes(video: Path, steps: Steps) -> None:
    path = fixes_file(video)
    if not steps:
        path.unlink(missing_ok=True)
        return
    part = path.with_suffix(".part")  # a crash can't leave half of it
    part.write_text(
        json.dumps([[f.model_dump(exclude_defaults=True) for f in s] for s in steps], indent=1),
        encoding="utf-8",
    )
    part.replace(path)


def apply_fixes(
    events: list[BallEvent],
    fixes: Iterable[Fix],
    ball: BallPath,
    size: tuple[int, int],
    change_ends: list[float],
) -> list[BallEvent]:
    """Later corrections go before earlier ones."""
    events = list(events)
    for f in fixes:
        near = [e for e in events if e.kind == f.kind and abs(e.seconds - f.seconds) <= SAME]
        old = min(near, key=lambda e: abs(e.seconds - f.seconds), default=None)
        events = [e for e in events if e is not old]
        if f.remove:
            continue
        if f.kind == "bounce":
            place = np.array([f.x, f.y]) * size
            new = BallEvent("bounce", f.seconds, -1, place, call=f.call)
        else:
            k = min(int(f.seconds * ball.fps + 0.5), len(ball.xy) - 1)
            end = (f.player + int(np.searchsorted(sorted(change_ends), f.seconds, "right"))) % 2
            at = old.xy if old else ball.xy[k]
            new = BallEvent("hit", f.seconds, end, at, stroke=f.stroke)
        events.append(replace(new, corrected=True))
    return sorted(events, key=lambda e: e.seconds)

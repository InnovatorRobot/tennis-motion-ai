"""Sessions on disk. A session is one folder with one video, its calibration and its results.

data/sessions/<id>/session.json         name, players, and when they changed ends
                   video.<ext>          the imported video
                   video.court.*        what `tmotion calibrate` and `tmotion court` write
                   preview.mp4          the video in a format that browsers can play
                   results.json         written last, so it exists only for a complete analysis
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import cv2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..court import Calibration, CourtError

VIDEO_TYPES = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
RESULTS = ("results.json", "video.court.csv", "video.court.stats.json", "video.court.heatmap.png")


class Player(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=60)
    hand: Literal["right", "left"] = "right"


class Info(BaseModel):
    """What the user can edit. The first player starts at the end near the camera."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=100)
    players: list[Player] = Field(min_length=2, max_length=2)
    change_ends: list[float] = []


class Session:
    def __init__(self, folder: Path) -> None:
        self.folder, self.id = folder, folder.name

    @property
    def info(self) -> Info:
        return Info.model_validate(self._read()["info"])

    @property
    def created(self) -> str:
        return self._read()["created"]

    def _read(self) -> dict[str, Any]:
        return json.loads((self.folder / "session.json").read_text(encoding="utf-8"))

    def write(self, info: Info, created: str | None = None) -> None:
        data = {"created": created or self.created, "info": info.model_dump()}
        write_json(self.folder / "session.json", data)

    @property
    def video(self) -> Path | None:
        return next((p for t in VIDEO_TYPES if (p := self.folder / f"video{t}").exists()), None)

    @property
    def calibration_file(self) -> Path:
        return self.folder / "video.court.json"

    @property
    def calibration(self) -> Calibration | None:
        f = self.calibration_file
        return Calibration.load(f) if f.exists() else None

    @property
    def results(self) -> Path:
        return self.folder / "results.json"

    @property
    def preview(self) -> Path:
        return self.folder / "preview.mp4"

    def video_facts(self) -> dict[str, Any] | None:
        if not self.video:
            return None
        cap = cv2.VideoCapture(str(self.video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            size = [cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)]
        finally:
            cap.release()
        return {"seconds": max(frames, 0) / fps, "fps": fps, "size": [int(v) for v in size]}

    def set_calibration(self, c: Calibration) -> None:
        """Results from an earlier calibration would no longer be right."""
        self.clear_results()
        c.save(self.calibration_file)

    def clear_results(self) -> None:
        for name in RESULTS:
            (self.folder / name).unlink(missing_ok=True)


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def all(self) -> list[Session]:
        """Newest first. Damaged sessions are left out instead of breaking the list."""
        out = []
        for f in self.root.glob("*/session.json"):
            s = Session(f.parent)
            try:
                out.append((s.created, s.info and s))
            except (ValueError, KeyError, ValidationError):
                continue
        return [s for _, s in sorted(out, key=lambda x: x[0], reverse=True)]

    def get(self, id_: str) -> Session:
        if (
            not re.fullmatch(r"[0-9a-f]{12}", id_)
            or not (self.root / id_ / "session.json").exists()
        ):
            raise KeyError("This session doesn't exist any more.")
        return Session(self.root / id_)

    def create(self, info: Info) -> Session:
        s = Session(self.root / secrets.token_hex(6))
        s.folder.mkdir()
        s.write(info, datetime.now().astimezone().isoformat(timespec="seconds"))
        return s

    def delete(self, id_: str) -> None:
        shutil.rmtree(self.get(id_).folder)


def write_json(path: Path, data: Any) -> None:
    """Replace the file in one step, so that a crash can't leave half of it."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    part.replace(path)


def video_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise CourtError(f"Choose a video file: {', '.join(t[1:] for t in VIDEO_TYPES)}.")
    return suffix

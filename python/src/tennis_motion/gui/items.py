"""Folders on disk that each hold one video and what was found in it."""

from __future__ import annotations

import json
import re
import secrets
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

import cv2
from pydantic import BaseModel, ValidationError

VIDEO_TYPES = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")


class Item:
    """One folder: `file` with what the user entered, video.<ext>, preview.mp4 and results.

    `results` is written last, so it exists only for a complete analysis.
    """

    file: ClassVar[str]
    results_name: ClassVar[str]
    schema: ClassVar[type[BaseModel]]

    def __init__(self, folder: Path) -> None:
        self.folder, self.id = folder, folder.name

    @property
    def info(self) -> Any:
        return self.schema.model_validate(self._read()["info"])

    @property
    def created(self) -> str:
        return self._read()["created"]

    def _read(self) -> dict[str, Any]:
        return json.loads((self.folder / self.file).read_text(encoding="utf-8"))

    def write(self, info: BaseModel, created: str | None = None) -> None:
        data = {"created": created or self.created, "info": info.model_dump(mode="json")}
        write_json(self.folder / self.file, data)

    @property
    def video(self) -> Path | None:
        return next((p for t in VIDEO_TYPES if (p := self.folder / f"video{t}").exists()), None)

    @property
    def preview(self) -> Path:
        return self.folder / "preview.mp4"

    @property
    def results(self) -> Path:
        return self.folder / self.results_name

    def clear_results(self) -> None:
        self.results.unlink(missing_ok=True)

    def missing(self) -> str:
        """What the user still has to do before an analysis, as a status. Empty when ready."""
        return "" if self.video else "no video"

    def video_facts(self) -> dict[str, Any] | None:
        return video_facts(self.video) if self.video else None


def video_facts(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        size = [cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)]
    finally:
        cap.release()
    return {"seconds": max(frames, 0) / fps, "fps": fps, "size": [int(v) for v in size]}


T = TypeVar("T", bound=Item)


class Store(Generic[T]):
    def __init__(self, root: Path, kind: type[T]) -> None:
        self.root, self.kind = root, kind
        root.mkdir(parents=True, exist_ok=True)

    def all(self) -> list[T]:
        """Newest first. Damaged items are left out instead of breaking the list."""
        out = []
        for f in self.root.glob(f"*/{self.kind.file}"):
            s = self.kind(f.parent)
            try:
                out.append((s.created, s.info and s))
            except (ValueError, KeyError, ValidationError):
                continue
        return [s for _, s in sorted(out, key=lambda x: x[0], reverse=True)]

    def get(self, id_: str) -> T:
        found = re.fullmatch(r"[0-9a-f]{12}", id_) and (self.root / id_ / self.kind.file).exists()
        if not found:
            raise KeyError("This doesn't exist any more.")
        return self.kind(self.root / id_)

    def create(self, info: BaseModel) -> T:
        s = self.kind(self.root / secrets.token_hex(6))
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
        raise ValueError(f"Choose a video file: {', '.join(t[1:] for t in VIDEO_TYPES)}.")
    return suffix

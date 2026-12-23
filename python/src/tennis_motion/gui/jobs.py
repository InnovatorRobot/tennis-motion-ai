"""Analyses in the background, one at a time, because each one uses the whole computer."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any
from urllib.error import URLError

import numpy as np

from ..config import find_root, load_court_config
from ..match import Match, analyze_match
from ..video import write_preview
from .sessions import Session, write_json


class Cancelled(Exception):
    pass


@dataclass
class Job:
    state: str = "waiting"  # waiting, running, failed or cancelled; finished jobs are forgotten
    step: str = "Waiting for another analysis"
    share: float = 0.0
    error: str = ""
    started: float | None = None
    stop: threading.Event = field(default_factory=threading.Event)

    @property
    def active(self) -> bool:
        return self.state in ("waiting", "running")

    def as_dict(self) -> dict[str, Any]:
        elapsed = time.monotonic() - self.started if self.started else 0
        # An early estimate would jump around.
        left = elapsed * (1 - self.share) / self.share if self.share > 0.03 else None
        return {
            "state": self.state,
            "step": self.step,
            "share": self.share,
            "seconds_left": left if self.state == "running" else None,
            "error": self.error,
        }

    def progress(self, step: str) -> Callable[[float], None]:
        self.step, self.share, self.started = step, 0.0, time.monotonic()

        def update(share: float) -> None:
            if self.stop.is_set():
                raise Cancelled
            self.share = share

        return update


class Jobs:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._pool = ThreadPoolExecutor(1, "analysis")
        self._lock = threading.Lock()

    def get(self, id_: str) -> Job | None:
        return self._jobs.get(id_)

    def active(self, id_: str) -> bool:
        job = self.get(id_)
        return bool(job and job.active)

    def start(self, session: Session) -> None:
        with self._lock:
            if self.active(session.id):
                return
            job = self._jobs[session.id] = Job()
        self._pool.submit(self._run, session, job)

    def cancel(self, id_: str) -> None:
        if job := self.get(id_):
            job.stop.set()
            if job.state == "waiting":
                job.state = "cancelled"

    def forget(self, id_: str) -> None:
        self._jobs.pop(id_, None)

    def stop(self) -> None:
        for job in list(self._jobs.values()):
            job.stop.set()
        self._pool.shutdown(cancel_futures=True)

    def _run(self, session: Session, job: Job) -> None:
        if job.stop.is_set():
            job.state = "cancelled"
            return
        job.state = "running"
        try:
            analyze(session, job)
        except Cancelled:
            job.state = "cancelled"
        except URLError:
            job.state = "failed"
            job.error = "The pose model couldn't be downloaded. Check the internet connection."
        except ValueError as e:  # includes CourtError: written for users
            job.state, job.error = "failed", str(e)
        except Exception as e:
            logging.exception("Analysis of session %s failed", session.id)
            job.state, job.error = "failed", f"The analysis stopped unexpectedly: {e}"
        else:
            self.forget(session.id)


def analyze(session: Session, job: Job) -> None:
    video = session.video
    if not video:
        raise ValueError("This session has no video.")
    session.clear_results()
    if not session.preview.exists():
        part = session.folder / "preview.part.mp4"
        try:
            write_preview(video, part, progress=job.progress("Preparing the video"))
            part.replace(session.preview)
        finally:
            part.unlink(missing_ok=True)
    cfg = load_court_config(find_root() / "configs" / "court.yaml")
    progress = job.progress("Finding the players")
    m = analyze_match(
        video,
        cfg,
        change_ends=session.info.change_ends,
        map_video=False,
        progress=progress,
    )
    progress(1.0)  # last chance to cancel
    write_json(session.results, as_json(m))


def as_json(m: Match) -> dict[str, Any]:
    players = []
    for s, xy, seen in zip(m.stats, m.paths.xy, m.paths.seen, strict=True):
        known = np.isfinite(xy).all(1)
        players.append(
            {
                "xy": [p if k else None for p, k in zip(xy.round(2).tolist(), known, strict=True)],
                "seen": seen.astype(int).tolist(),
                "stats": {
                    "known": s.known,
                    "distance": s.distance,
                    "average_speed": s.average_speed,
                    "top_speed": s.top_speed,
                    "zones": s.zones,
                },
            }
        )
    return {"fps": m.paths.fps, "players": players}

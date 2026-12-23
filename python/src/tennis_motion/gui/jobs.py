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

from ..video import write_preview
from .items import Item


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

    def say(self, step: str) -> None:
        self.step = step

    def progress(self, step: str, start: float = 0.0, end: float = 1.0) -> Callable[[float], None]:
        """For a part of the job, from `start` to `end`, so that the whole job has one bar."""
        self.step, self.share = step, start
        self.started = self.started or time.monotonic()

        def update(share: float) -> None:
            if self.stop.is_set():
                raise Cancelled
            self.share = start + share * (end - start)

        return update


Work = Callable[[Any, Job], None]


class Jobs:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._pool = ThreadPoolExecutor(1, "analysis")
        self._quick = ThreadPoolExecutor(1, "quick")  # what takes seconds shouldn't wait for hours
        self._lock = threading.Lock()

    def get(self, id_: str) -> Job | None:
        return self._jobs.get(id_)

    def active(self, id_: str) -> bool:
        job = self.get(id_)
        return bool(job and job.active)

    def start(self, item: Item, work: Work, quick: bool = False) -> None:
        with self._lock:
            if self.active(item.id):
                return
            job = self._jobs[item.id] = Job()
        (self._quick if quick else self._pool).submit(self._run, item, job, work)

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
        self._quick.shutdown(cancel_futures=True)

    def _run(self, item: Item, job: Job, work: Work) -> None:
        if job.stop.is_set():
            job.state = "cancelled"
            return
        job.state = "running"
        try:
            work(item, job)
        except Cancelled:
            job.state = "cancelled"
        except URLError:
            job.state = "failed"
            job.error = "The pose model couldn't be downloaded. Check the internet connection."
        except ValueError as e:  # includes CourtError and SwingError: written for users
            job.state, job.error = "failed", str(e)
        except Exception as e:
            logging.exception("Analysis of %s failed", item.folder)
            job.state, job.error = "failed", f"The analysis stopped unexpectedly: {e}"
        else:
            self.forget(item.id)


def prepare_preview(item: Item, job: Job, share: float) -> float:
    """It is about `share` of the whole job. -> how much of the job is done, 0 if it was there."""
    if item.preview.exists():
        return 0.0
    part = item.folder / "preview.part.mp4"
    try:
        write_preview(item.video, part, progress=job.progress("Preparing the video", 0, share))
        part.replace(item.preview)
    finally:
        part.unlink(missing_ok=True)
    return share

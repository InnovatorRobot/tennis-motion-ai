"""HTTP interface between the pages in static/ and the analysis code."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from ..calibrate import MIN_POINTS, calibrate
from ..court import LANDMARKS, LINES, Calibration, CourtError
from ..video import frame_at
from .jobs import Jobs
from .sessions import Info, Session, Store, video_suffix

STATIC = Path(__file__).with_name("static")
DOWNLOADS = {
    "positions.csv": "video.court.csv",
    "stats.json": "video.court.stats.json",
    "heatmap.png": "video.court.heatmap.png",
}


class Busy(Exception):
    """The session can't be changed while it is being analysed."""


class PointsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    points: dict[str, tuple[float, float]]
    save: bool = False


class SameOrigin:
    """Refuse changes that another website asks this browser to make."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] not in ("GET", "HEAD"):
            headers = dict(scope["headers"])
            origin, host = headers.get(b"origin", b"").decode(), headers.get(b"host", b"").decode()
            if origin and urlsplit(origin).netloc != host:
                await JSONResponse({"error": "Not allowed."}, 403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def court_lines(c: Calibration) -> list[list[list[float]]]:
    """The fitted court lines in pixels, as short pieces because a lens can bend them."""
    out = []
    limit = 4 * max(c.size)
    for a, b in LINES:
        piece: list[list[float]] = []
        for p in c.to_image(np.linspace(a, b, 30)):
            if np.isfinite(p).all() and np.abs(p).max() < limit:
                piece.append(p.round(1).tolist())
            elif piece:
                out.append(piece)
                piece = []
        if piece:
            out.append(piece)
    return out


def describe_calibration(c: Calibration) -> dict[str, Any]:
    errors = {n: e for n, e in c.errors.items() if np.isfinite(e)}
    worst = max(errors, key=errors.__getitem__) if errors else None
    return {
        "points": c.points,
        "lines": court_lines(c),
        "error": sum(errors.values()) / len(errors) if errors else None,
        "worst": {"name": worst, "error": errors[worst]} if worst else None,
        "lens": bool(c.lens),
    }


class Api:
    def __init__(self, store: Store, jobs: Jobs) -> None:
        self.store, self.jobs = store, jobs

    def session(self, request: Request, change: bool = False) -> Session:
        s = self.store.get(request.path_params["id"])
        if change and self.jobs.active(s.id):
            raise Busy("Wait until the analysis is finished, or cancel it first.")
        return s

    def summary(self, s: Session) -> dict[str, Any]:
        """`status` comes from the files, so it is right after a restart too."""
        job = self.jobs.get(s.id)
        if job and job.active:
            status = "analysing"
        elif not s.video:
            status = "no video"
        elif not s.calibration_file.exists():
            status = "needs court"
        else:
            status = "ready" if s.results.exists() else "needs analysis"
        info = s.info.model_dump()
        return {"id": s.id, "created": s.created, "status": status, **info}

    def court(self, request: Request) -> Response:
        return JSONResponse({"landmarks": LANDMARKS, "lines": LINES, "min_points": MIN_POINTS})

    def list(self, request: Request) -> Response:
        return JSONResponse([self.summary(s) for s in self.store.all()])

    async def create(self, request: Request) -> Response:
        s = self.store.create(Info.model_validate(await request.json()))
        return JSONResponse(self.summary(s), 201)

    def details(self, request: Request) -> Response:
        s = self.session(request)
        job, c, video = self.jobs.get(s.id), s.calibration, s.video_facts()
        others = [
            {"id": o.id, "name": o.info.name}
            for o in self.store.all()
            if o.id != s.id and video and (k := o.calibration) and [*k.size] == video["size"]
        ]
        return JSONResponse(
            {
                **self.summary(s),
                "video": video,
                "calibration": describe_calibration(c) if c else None,
                "same_size": others,
                "job": job.as_dict() if job else None,
            }
        )

    async def edit(self, request: Request) -> Response:
        s = self.session(request, change=True)
        s.write(Info.model_validate({**s.info.model_dump(), **await request.json()}))
        return JSONResponse(self.summary(s))

    def delete(self, request: Request) -> Response:
        s = self.session(request, change=True)
        self.store.delete(s.id)
        self.jobs.forget(s.id)
        return JSONResponse({})

    async def upload(self, request: Request) -> Response:
        s = self.session(request, change=True)
        if s.video:
            raise CourtError("This session already has a video. Make a new session.")
        suffix = video_suffix(request.query_params.get("name", ""))
        part = s.folder / f"upload{suffix}"
        try:
            with part.open("wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
            try:
                await run_in_threadpool(frame_at, part)
            except ValueError:
                raise CourtError("This video can't be opened. Try exporting it as mp4.") from None
            part.replace(s.folder / f"video{suffix}")
        finally:
            part.unlink(missing_ok=True)
        return JSONResponse(self.summary(s))

    def frame(self, request: Request) -> Response:
        s = self.session(request)
        if not s.video:
            raise CourtError("This session has no video.")
        frame = frame_at(s.video, max(0.0, float(request.query_params.get("at", 0))))
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise CourtError("This picture can't be shown.")
        return Response(jpg.tobytes(), media_type="image/jpeg")

    async def fit(self, request: Request) -> Response:
        """Fit the clicked points, and keep the result only when asked to."""
        s = self.session(request, change=True)
        body = PointsBody.model_validate(await request.json())
        video = await run_in_threadpool(s.video_facts)
        if not video:
            raise CourtError("This session has no video.")
        c = await run_in_threadpool(calibrate, body.points, tuple(video["size"]))
        if body.save:
            s.set_calibration(c)
        return JSONResponse(describe_calibration(c))

    async def copy_calibration(self, request: Request) -> Response:
        s = self.session(request, change=True)
        c = self.store.get(str((await request.json()).get("from"))).calibration
        video = s.video_facts()
        if not c or not video or [*c.size] != video["size"]:
            raise CourtError("That court doesn't fit this video. Mark the court instead.")
        s.set_calibration(c)
        return JSONResponse(describe_calibration(c))

    def analyse(self, request: Request) -> Response:
        s = self.session(request, change=True)
        if not s.calibration_file.exists():
            raise CourtError("Mark the court first.")
        self.jobs.start(s)
        return JSONResponse(self.summary(s), 202)

    def cancel(self, request: Request) -> Response:
        self.jobs.cancel(self.session(request).id)
        return JSONResponse({})

    def results(self, request: Request) -> Response:
        s = self.session(request)
        if not s.results.exists():
            raise KeyError("This session has no results yet.")
        return FileResponse(s.results, media_type="application/json")

    def preview(self, request: Request) -> Response:
        s = self.session(request)
        if not s.preview.exists():
            raise KeyError("This session has no results yet.")
        return FileResponse(s.preview, media_type="video/mp4")

    def download(self, request: Request) -> Response:
        s, name = self.session(request), request.path_params["name"]
        if name not in DOWNLOADS or not (s.folder / DOWNLOADS[name]).exists():
            raise KeyError("This file doesn't exist.")
        title = re.sub(r"[^\w-]+", "-", s.info.name).strip("-") or "session"
        return FileResponse(s.folder / DOWNLOADS[name], filename=f"{title}-{name}")


def _error(status: int):
    def handle(request: Request, e: Exception) -> Response:
        message = e.args[0] if e.args else "This doesn't work."
        return JSONResponse({"error": str(message)}, status)

    return handle


def _invalid(request: Request, e: Exception) -> Response:
    first = e.errors()[0]
    where = " ".join(str(p) for p in first["loc"])
    return JSONResponse({"error": f"Check {where or 'the form'}: {first['msg']}."}, 400)


def create_app(folder: Path) -> Starlette:
    api = Api(Store(folder), Jobs())
    one = "/api/sessions/{id}"
    app = Starlette(
        routes=[
            Route("/", lambda _: FileResponse(STATIC / "index.html")),
            Route("/api/court", api.court),
            Route("/api/sessions", api.list),
            Route("/api/sessions", api.create, methods=["POST"]),
            Route(one, api.details),
            Route(one, api.edit, methods=["PATCH"]),
            Route(one, api.delete, methods=["DELETE"]),
            Route(one + "/video", api.upload, methods=["PUT"]),
            Route(one + "/frame", api.frame),
            Route(one + "/calibration", api.fit, methods=["POST"]),
            Route(one + "/calibration/copy", api.copy_calibration, methods=["POST"]),
            Route(one + "/analysis", api.analyse, methods=["POST"]),
            Route(one + "/analysis", api.cancel, methods=["DELETE"]),
            Route(one + "/results", api.results),
            Route(one + "/preview.mp4", api.preview),
            Route(one + "/files/{name}", api.download),
            Mount("/static", StaticFiles(directory=STATIC)),
        ],
        middleware=[
            # Together these keep other websites and computers away from the user's videos.
            Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]),
            Middleware(SameOrigin),
        ],
        exception_handlers={
            ValidationError: _invalid,
            KeyError: _error(404),
            Busy: _error(409),
            ValueError: _error(400),
        },
    )
    app.state.jobs = api.jobs
    return app

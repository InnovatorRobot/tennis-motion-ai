"""HTTP interface between the pages in static/ and the analysis code."""

from __future__ import annotations

import re
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..calibrate import MIN_POINTS, calibrate, describe
from ..corrections import Fix
from ..court import COURTS, Calibration
from ..find_court import find_court
from ..video import frame_at, spread_frames
from ..viewpoint import advice, viewpoint
from .items import Store, video_facts, video_suffix
from .jobs import Jobs
from .sessions import Session, all_accuracy, analyze_session, correct_session
from .swings import MAX_SECONDS, SwingItem, analyze_swing, model, pose_key, tips, trained

STATIC = Path(__file__).with_name("static")
DOWNLOADS = {
    "positions.csv": "video.court.csv",
    "ball.csv": "video.court.ball.csv",
    "stats.json": "video.court.stats.json",
    "kpis.json": "video.court.kpis.json",
    "heatmap.png": "video.court.heatmap.png",
    "shots.csv": "video.court.shots.csv",
    "bounces.csv": "video.court.bounces.csv",
    "corrections.json": "video.court.fixes.json",
    "accuracy.json": "video.court.accuracy.json",
}


class Busy(Exception):
    """It can't be changed while it is being analysed."""


class PointsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    points: dict[str, tuple[float, float]]
    save: bool = False


class FixesBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fixes: list[Fix] = Field(min_length=1, max_length=10)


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


class Fresh:
    """Make browsers ask for the newest version. Otherwise they may show results from before a new
    analysis."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def with_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [*message.get("headers", []), (b"cache-control", b"no-cache")]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, with_header)


def court_lines(c: Calibration) -> list[list[list[float]]]:
    """The fitted court lines in pixels, as short pieces because a lens can bend them."""
    out = []
    limit = 4 * max(c.size)
    for a, b in c.court.lines:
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
    v = viewpoint(c)
    return {
        "points": c.points,
        "lines": court_lines(c),
        "error": sum(errors.values()) / len(errors) if errors else None,
        "worst": {"name": worst, "error": errors[worst]} if worst else None,
        "lens": bool(c.lens),
        "height": v.height if v else None,
        "advice": advice(c),
    }


class Items:
    """What sessions and swings have in common. Subclasses add their own details and routes."""

    prefix: str
    work: Any  # the analysis; see jobs.Work

    def __init__(self, store: Store, jobs: Jobs) -> None:
        self.store, self.jobs = store, jobs

    def item(self, request: Request, change: bool = False) -> Any:
        s = self.store.get(request.path_params["id"])
        if change and self.jobs.active(s.id):
            raise Busy("Wait until the analysis is finished, or cancel it first.")
        return s

    def summary(self, s: Any) -> dict[str, Any]:
        """`status` comes from the files, so it is right after a restart too."""
        ready = "ready" if s.results.exists() else "needs analysis"
        status = "analysing" if self.jobs.active(s.id) else s.missing() or ready
        info = s.info.model_dump(mode="json")
        return {"id": s.id, "created": s.created, "status": status, **info}

    def details_of(self, s: Any) -> dict[str, Any]:
        job = self.jobs.get(s.id)
        return {
            **self.summary(s),
            "video": s.video_facts(),
            "job": job.as_dict() if job else None,
        }

    def list(self, request: Request) -> Response:
        return JSONResponse([self.summary(s) for s in self.store.all()])

    async def create(self, request: Request) -> Response:
        info = self.store.kind.schema.model_validate(await request.json())
        return JSONResponse(self.summary(self.store.create(info)), 201)

    def details(self, request: Request) -> Response:
        return JSONResponse(self.details_of(self.item(request)))

    async def edit(self, request: Request) -> Response:
        s = self.item(request, change=True)
        old = s.info.model_dump(mode="json")
        s.write(self.store.kind.schema.model_validate({**old, **await request.json()}))
        return JSONResponse(self.summary(s))

    def delete(self, request: Request) -> Response:
        s = self.item(request, change=True)
        self.store.delete(s.id)
        self.jobs.forget(s.id)
        return JSONResponse({})

    def check_video(self, path: Path) -> None:
        try:
            frame_at(path)
        except ValueError:
            raise ValueError("This video can't be opened. Try exporting it as mp4.") from None

    async def upload(self, request: Request) -> Response:
        s = self.item(request, change=True)
        if s.video:
            raise ValueError("This already has a video. Make a new one instead.")
        suffix = video_suffix(request.query_params.get("name", ""))
        part = s.folder / f"upload{suffix}"
        try:
            with part.open("wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
            await run_in_threadpool(self.check_video, part)
            part.replace(s.folder / f"video{suffix}")
        finally:
            part.unlink(missing_ok=True)
        return JSONResponse(self.summary(s))

    def frame(self, request: Request) -> Response:
        s = self.item(request)
        if not s.video:
            raise KeyError("There's no video yet.")
        frame = frame_at(s.video, max(0.0, float(request.query_params.get("at", 0))))
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("This picture can't be shown.")
        return Response(jpg.tobytes(), media_type="image/jpeg")

    def analyse(self, request: Request) -> Response:
        s = self.item(request, change=True)
        if missing := s.missing():
            messages = {"no video": "Add a video first.", "needs court": "Mark the court first."}
            raise ValueError(messages[missing])
        self.jobs.start(s, type(self).work, s.quick())
        return JSONResponse(self.summary(s), 202)

    def cancel(self, request: Request) -> Response:
        self.jobs.cancel(self.item(request).id)
        return JSONResponse({})

    def results(self, request: Request) -> Response:
        s = self.item(request)
        if not s.results.exists():
            raise KeyError("There are no results yet.")
        return FileResponse(s.results, media_type="application/json")

    def preview(self, request: Request) -> Response:
        s = self.item(request)
        if not s.preview.exists():
            raise KeyError("There are no results yet.")
        return FileResponse(s.preview, media_type="video/mp4")

    def routes(self) -> list[Route]:
        one = self.prefix + "/{id}"
        return [
            Route(self.prefix, self.list),
            Route(self.prefix, self.create, methods=["POST"]),
            Route(one, self.details),
            Route(one, self.edit, methods=["PATCH"]),
            Route(one, self.delete, methods=["DELETE"]),
            Route(one + "/video", self.upload, methods=["PUT"]),
            Route(one + "/frame", self.frame),
            Route(one + "/analysis", self.analyse, methods=["POST"]),
            Route(one + "/analysis", self.cancel, methods=["DELETE"]),
            Route(one + "/results", self.results),
            Route(one + "/preview.mp4", self.preview),
        ]


class Sessions(Items):
    prefix, work = "/api/sessions", analyze_session
    correcting = Lock()

    async def edit(self, request: Request) -> Response:
        """The marked court belongs to the sport, so that can't change."""
        sport = self.item(request).info.sport
        if (await request.json()).get("sport", sport) != sport:
            raise ValueError("The sport can't be changed. Import the video as a new match instead.")
        return await super().edit(request)

    def court(self, request: Request) -> Response:
        kind = COURTS.get(request.query_params.get("sport", "tennis"))
        if not kind:
            raise KeyError("This sport isn't known.")
        return JSONResponse({**describe(kind), "min_points": MIN_POINTS})

    def details_of(self, s: Session) -> dict[str, Any]:
        out, c = super().details_of(s), s.calibration
        video = out["video"]
        others = [
            {"id": o.id, "name": o.info.name}
            for o in self.store.all()
            if o.id != s.id and video and (k := o.calibration)
            if [*k.size] == video["size"] and k.sport == s.info.sport
        ]
        return {**out, "calibration": describe_calibration(c) if c else None, "same_size": others}

    async def fit(self, request: Request) -> Response:
        """Fit the clicked points, and keep the result only when asked to."""
        s = self.item(request, change=True)
        body = PointsBody.model_validate(await request.json())
        video = await run_in_threadpool(s.video_facts)
        if not video:
            raise ValueError("Add a video first.")
        c = await run_in_threadpool(calibrate, body.points, tuple(video["size"]), s.court)
        if body.save:
            s.set_calibration(c)
        return JSONResponse(describe_calibration(c))

    def find(self, request: Request) -> Response:
        """Look for the court lines. The result is a proposal, so nothing is saved."""
        s = self.item(request)
        if not s.video:
            raise ValueError("Add a video first.")
        frames = spread_frames(s.video)
        size = (frames[0].shape[1], frames[0].shape[0])
        c = calibrate(find_court(frames, s.court), size, s.court)
        return JSONResponse(describe_calibration(c))

    async def copy_calibration(self, request: Request) -> Response:
        s = self.item(request, change=True)
        c = self.store.get(str((await request.json()).get("from"))).calibration
        video = s.video_facts()
        if not c or not video or [*c.size] != video["size"] or c.sport != s.info.sport:
            raise ValueError("That court doesn't fit this video. Mark the court instead.")
        s.set_calibration(c)
        return JSONResponse(describe_calibration(c))

    def accuracy(self, request: Request) -> Response:
        return JSONResponse(all_accuracy(self.store.all()))

    async def correct(self, request: Request) -> Response:
        """POST adds corrections as one step, and DELETE takes the last step back."""
        s, step = self.item(request, change=True), None
        if request.method == "POST":
            step = FixesBody.model_validate(await request.json()).fixes
        return JSONResponse(await run_in_threadpool(self._correct, s, step))

    def _correct(self, s: Session, step: list[Fix] | None) -> dict[str, Any]:
        with self.correcting:  # two at once would lose one of them
            if self.jobs.active(s.id):
                raise Busy("Wait until the analysis is finished, or cancel it first.")
            return correct_session(s, step)

    def download(self, request: Request) -> Response:
        s, name = self.item(request), request.path_params["name"]
        if name not in DOWNLOADS or not (s.folder / DOWNLOADS[name]).exists():
            raise KeyError("This file doesn't exist.")
        title = re.sub(r"[^\w-]+", "-", s.info.name).strip("-") or "session"
        return FileResponse(s.folder / DOWNLOADS[name], filename=f"{title}-{name}")

    def routes(self) -> list[Route]:
        one = self.prefix + "/{id}"
        return [
            *super().routes(),
            Route("/api/court", self.court),
            Route("/api/accuracy", self.accuracy),
            Route(one + "/calibration", self.fit, methods=["POST"]),
            Route(one + "/calibration/found", self.find),
            Route(one + "/calibration/copy", self.copy_calibration, methods=["POST"]),
            Route(one + "/corrections", self.correct, methods=["POST", "DELETE"]),
            Route(one + "/files/{name}", self.download),
        ]


class Swings(Items):
    prefix, work = "/api/swings", analyze_swing

    def summary(self, s: SwingItem) -> dict[str, Any]:
        """Includes the measurements, so that the progress page needs only the list."""
        out, a = super().summary(s), s.analysis()
        found = {
            "found": None,
            "kind": None,
            "values": {},
            "arm_found": None,
            "arm_sure": True,
            "pose": None,
        }
        if a:
            found.update(found=a["stroke"], kind=a["stroke"])
            found.update({k: a[k] for k in found if k in a})
        return {**out, **found}

    def details_of(self, s: SwingItem) -> dict[str, Any]:
        out = super().details_of(s)
        # Expert ranges only fit measurements from the same pose model.
        fits = not trained() or out["pose"] in (None, pose_key())
        return {**out, "tips": tips(out["values"], out["kind"]) if fits else []}

    def check_video(self, path: Path) -> None:
        super().check_video(path)
        if video_facts(path)["seconds"] > MAX_SECONDS:
            raise ValueError(
                f"This video is longer than {MAX_SECONDS} seconds. Cut out one swing first, or "
                "import the video as a match."
            )

    async def edit(self, request: Request) -> Response:
        """Another arm or stroke needs a new analysis. Another name or date doesn't."""
        s = self.item(request, change=True)
        before = s.info
        response = await super().edit(request)
        if before.settings == s.info.settings:
            return response
        s.clear_results()
        return JSONResponse(self.summary(s))

    def model(self, request: Request) -> Response:
        return JSONResponse(model())

    def moment(self, request: Request) -> Response:
        path = self.item(request).folder / f"moment-{request.path_params['n']}.jpg"
        if not path.exists():
            raise KeyError("This picture doesn't exist.")
        return FileResponse(path)

    def routes(self) -> list[Route]:
        one = self.prefix + "/{id}"
        extra = [Route("/api/model", self.model), Route(one + "/moments/{n:int}", self.moment)]
        return [*super().routes(), *extra]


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
    """`folder` holds everything the user imports, in sessions/ and swings/."""
    jobs = Jobs()
    app = Starlette(
        routes=[
            Route("/", lambda _: FileResponse(STATIC / "index.html")),
            *Sessions(Store(folder / "sessions", Session), jobs).routes(),
            *Swings(Store(folder / "swings", SwingItem), jobs).routes(),
            Mount("/static", StaticFiles(directory=STATIC)),
        ],
        middleware=[
            # Together these keep other websites and computers away from the user's videos.
            Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]),
            Middleware(SameOrigin),
            Middleware(Fresh),
        ],
        exception_handlers={
            ValidationError: _invalid,
            KeyError: _error(404),
            Busy: _error(409),
            ValueError: _error(400),
        },
    )
    app.state.jobs = jobs
    return app

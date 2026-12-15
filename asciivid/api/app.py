"""FastAPI application: JSON API, live updates, media files and the built web page."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from sqlmodel import col, select

from ..config import ROOT, get_config
from ..db import Job, Video, session
from ..errors import StudioError
from . import insights, system, videos
from .schemas import video_out

app = FastAPI(title="ASCII Lyric Studio", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.include_router(videos.router, prefix="/api")
app.include_router(insights.router, prefix="/api")
app.include_router(system.router, prefix="/api")

DIST = ROOT / "frontend" / "dist"


def _allowed_hosts() -> set[str]:
    cfg = get_config()
    extra = {h.strip() for h in os.environ.get("ASCIIVID_ALLOWED_HOSTS", "").split(",") if h.strip()}
    own = {cfg.server.host} if cfg.server.host != "0.0.0.0" else set()
    return {"localhost", "127.0.0.1", "[::1]"} | own | extra


@app.middleware("http")
async def only_local(request: Request, call_next: Any) -> Response:
    """The app has no login, so other websites open in the same browser must not be able to use it."""
    allowed = _allowed_hosts()
    host = request.headers.get("host", "").rsplit(":", 1)[0]
    origin = request.headers.get("origin")
    if host not in allowed or (origin and (urlparse(origin).hostname or "") not in allowed):
        return JSONResponse({"detail": "This address is not allowed. See ASCIIVID_ALLOWED_HOSTS in the README."}, 403)
    return await call_next(request)


@app.exception_handler(StudioError)
async def studio_error(_: Request, e: StudioError) -> JSONResponse:
    return JSONResponse({"detail": str(e)}, 422)


def _state() -> tuple[dict[str, str], dict[str, str]]:
    with session() as s:
        shown = s.exec(select(Video)).all()
        jobs = s.exec(select(Job).order_by(col(Job.id).desc()).limit(40)).all()
        return ({str(v.id): json.dumps(video_out(v)) for v in shown},
                {str(j.id): j.model_dump_json() for j in jobs})


@app.get("/api/events")
async def events(request: Request) -> StreamingResponse:
    """Server-sent events: every video and job once, then whatever changes."""

    async def stream() -> AsyncIterator[str]:
        known: tuple[dict[str, str], dict[str, str]] = ({}, {})
        idle, first = 0, True
        yield "retry: 1500\n\n"
        while not await request.is_disconnected():
            state = await asyncio.to_thread(_state)
            sent = False
            for kind, old, new in zip(("video", "job"), known, state, strict=True):
                for key, text in new.items():
                    if old.get(key) != text:
                        yield f"event: {kind}\ndata: {text}\n\n"
                        sent = True
            for key in known[0].keys() - state[0].keys():
                yield f"event: deleted\ndata: {key}\n\n"
                sent = True
            if first:
                yield "event: ready\ndata: 1\n\n"  # everything so far has been sent, even if that was nothing
                first = False
            known = state
            idle = 0 if sent else idle + 1
            if idle >= 20:
                yield ": still here\n\n"
                idle = 0
            await asyncio.sleep(0.7)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/{path:path}", include_in_schema=False)
def page(path: str) -> Response:
    """The web page; unknown paths fall back to index.html for client-side routes."""
    if path.startswith("api/"):
        return JSONResponse({"detail": "Not found"}, 404)
    file = (DIST / path).resolve()
    if path and file.is_file() and file.is_relative_to(DIST.resolve()):
        return FileResponse(file)
    index = DIST / "index.html"
    if not index.exists():
        return Response("The web page is not built yet. Run: cd frontend && npm install && npm run build", 503,
                        media_type="text/plain")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})

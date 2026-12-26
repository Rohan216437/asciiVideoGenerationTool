"""Connections, dashboard numbers and export."""

from __future__ import annotations

import secrets
import time
from datetime import timedelta
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, Response
from sqlmodel import select

from ..config import get_config
from ..db import Connection, Video, now
from ..errors import StudioError
from ..insights import instagram, service, stats, youtube
from .schemas import CodeIn, TokenIn, iso
from .videos import Db

router = APIRouter(tags=["insights"])
_states: dict[str, tuple[str, float]] = {}  # OAuth state -> (platform, created)


def _connection(s: Db, platform: str) -> dict[str, Any]:
    c, cfg = s.get(Connection, platform), get_config().insights
    out: dict[str, Any] = {
        "platform": platform, "configured": service.configured(platform), "connected": bool(c),
        "redirect_uri": cfg.youtube_redirect_uri if platform == "youtube" else cfg.instagram_redirect_uri,
    }
    if c:
        ends = c.expires_at if platform == "instagram" else None  # YouTube renews by itself
        out |= {"account": c.account_name, "status": c.status, "error": c.error, "expires_at": iso(ends),
                "expiring": bool(ends and ends - now() < timedelta(days=7)), "connected_at": iso(c.connected_at),
                "retry_at": iso(c.retry_at) if c.retry_at and c.retry_at > now() else None}
    return out


@router.get("/connections")
def connections(s: Db) -> list[dict[str, Any]]:
    return [_connection(s, p) for p in service.PLATFORMS]


def _check_platform(platform: str) -> None:
    if platform not in service.PLATFORMS:
        raise HTTPException(404, "Unknown platform")


@router.post("/connections/{platform}/login")
def login(platform: str) -> dict[str, str]:
    """The address to send the browser to."""
    _check_platform(platform)
    if not service.configured(platform):
        raise HTTPException(422, "Add the app id and secret to .env first, then restart. The README shows how.")
    for key in [k for k, (_, t) in _states.items() if time.time() - t > 900]:
        del _states[key]
    state = secrets.token_urlsafe(24)
    _states[state] = (platform, time.time())
    cfg, (client, _) = get_config().insights, service.credentials(platform)
    if platform == "youtube":
        return {"url": youtube.auth_url(client, cfg.youtube_redirect_uri, state)}
    return {"url": instagram.auth_url(client, cfg.instagram_redirect_uri, state)}


def _take_state(platform: str, state: str) -> None:
    known = _states.pop(state, None)
    if not known or known[0] != platform or time.time() - known[1] > 900:
        raise StudioError("This login attempt has expired. Start again from the Connections page.")


_PAGE = """<!doctype html><meta charset=utf-8><title>{title}</title>
<body style="background:#0b0d10;color:#d5dae2;font:16px/1.5 system-ui;display:grid;place-items:center;height:95vh">
<p>{title}<br><a style="color:#7fb2ff" href="/connections">Back to the app</a></p>{script}"""


@router.get("/connections/{platform}/callback", response_class=HTMLResponse)
def callback(platform: str, s: Db, code: str = "", state: str = "", error: str = "") -> HTMLResponse:
    from html import escape

    _check_platform(platform)
    try:
        if error or not code:
            failed = f"The login failed: {error or 'no code'}"
            raise StudioError("The login was cancelled." if "denied" in error else failed)
        _take_state(platform, state)
        if platform == "youtube":
            service.connect_youtube(s, code)
        else:
            service.connect_instagram(s, code=instagram.code_from(code)[0])
    except StudioError as e:
        return HTMLResponse(_PAGE.format(title=escape(str(e)), script=""), 400)
    return HTMLResponse(_PAGE.format(title="Connected.", script="<script>location.replace('/connections')</script>"))


@router.post("/connections/instagram/code")
def instagram_code(s: Db, body: CodeIn) -> dict[str, Any]:
    """For the https://localhost redirect: the page does not load, so its address is pasted here."""
    code, state = instagram.code_from(body.code)
    if not state:
        raise StudioError("Paste the whole address from the browser, starting with https://.")
    _take_state("instagram", state)
    service.connect_instagram(s, code=code)
    return _connection(s, "instagram")


@router.post("/connections/instagram/token")
def instagram_token(s: Db, body: TokenIn) -> dict[str, Any]:
    service.connect_instagram(s, token=body.token, account=body.account)
    return _connection(s, "instagram")


@router.delete("/connections/{platform}")
def disconnect(platform: str, s: Db) -> dict[str, bool]:
    """Forget the login. Numbers collected so far stay."""
    _check_platform(platform)
    if c := s.get(Connection, platform):
        s.delete(c)
        s.commit()
    return {"ok": True}


@router.get("/summary")
def summary(s: Db) -> dict[str, Any]:
    return stats.summary(s)


@router.get("/channel")
def channel(s: Db) -> dict[str, Any]:
    """Every short on the YouTube channel, with advice on what to make more of."""
    return service.channel(s)


@router.post("/channel/ideas")
def song_ideas(s: Db) -> dict[str, Any]:
    """New songs to make, from how the published shorts did (asks Gemini)."""
    return {"ideas": service.song_ideas(s)}


@router.get("/leaderboard")
def leaderboard(s: Db) -> dict[str, Any]:
    return stats.leaderboard(s)


@router.post("/uploads/find")
def find_uploads(s: Db) -> dict[str, Any]:
    if not s.exec(select(Connection)).first():
        raise StudioError("Connect YouTube or Instagram first.")
    return service.find_uploads(s)


@router.post("/refresh")
def refresh_all(s: Db) -> dict[str, Any]:
    problems: list[str] = []
    videos = s.exec(select(Video).where(Video.status == "published")).all()
    for v in videos:
        for p in service.refresh_video(s, v, force=not problems):
            if p not in problems:
                problems.append(p)
    return {"videos": len(videos), "problems": problems}


@router.get("/export.csv")
def export(s: Db) -> Response:
    return Response(stats.export_csv(s), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="ascii-lyric-studio.csv"'})

"""Connects accounts, links videos to their uploads, and records metric snapshots."""

from __future__ import annotations

import logging
import os
import random
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any, TypeVar

import httpx
from rapidfuzz import fuzz
from sqlmodel import Session, col, select

from .. import gemini
from ..config import get_config
from ..db import Connection, MetricSeries, MetricSnapshot, Video, now
from ..errors import RateLimited, StudioError, TokenExpired
from ..text import norm_line
from . import crypto, instagram, stats, youtube
from .links import instagram_code, youtube_id

log = logging.getLogger(__name__)
T = TypeVar("T")
PLATFORMS = ("youtube", "instagram")


def http() -> httpx.Client:
    """Replaced in tests."""
    return httpx.Client(timeout=30)


def credentials(platform: str) -> tuple[str, str]:
    names = {"youtube": ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET"),
             "instagram": ("INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET")}[platform]
    return os.environ.get(names[0], "").strip(), os.environ.get(names[1], "").strip()


def configured(platform: str) -> bool:
    return all(credentials(platform))


# -- connections ---------------------------------------------------------------------------------


def _store(s: Session, platform: str, tokens: dict[str, Any], account: dict[str, str]) -> Connection:
    c = s.get(Connection, platform) or Connection(platform=platform)
    expires = tokens.pop("expires")
    c.token = crypto.encrypt(tokens | {k: v for k, v in account.items() if k == "uploads"})
    c.expires_at = expires
    c.account_id, c.account_name = account["id"], account["name"]
    c.status, c.error, c.failures, c.retry_at = "ok", "", 0, None
    c.connected_at = c.refreshed_at = now()
    s.add(c)
    s.commit()
    return c


def connect_youtube(s: Session, code: str) -> Connection:
    cid, secret = credentials("youtube")
    with http() as h:
        tokens = youtube.exchange_code(h, cid, secret, get_config().insights.youtube_redirect_uri, code)
        return _store(s, "youtube", tokens, youtube.YouTube(h, tokens["access"]).channel())


def connect_instagram(s: Session, code: str = "", token: str = "", account: str = "") -> Connection:
    """From an OAuth code, or from a long-lived token generated in the Meta app dashboard."""
    app_id, secret = credentials("instagram")
    cfg = get_config().insights
    with http() as h:
        if token:
            tokens: dict[str, Any] = {"access": token.strip(), "expires": now() + timedelta(days=59)}
        else:
            tokens = instagram.exchange_code(h, app_id, secret, cfg.instagram_redirect_uri, code)
        found = instagram.Instagram(h, tokens["access"], cfg.instagram_api_version, account.strip()).account()
        return _store(s, "instagram", tokens, found)


def _expired(s: Session, c: Connection, message: str) -> None:
    c.status, c.error = "expired", message
    s.add(c)
    s.commit()


def _tokens(s: Session, c: Connection, h: httpx.Client) -> dict[str, Any]:
    """Working tokens, refreshed ahead of time."""
    tokens = crypto.decrypt(c.token)
    left = (c.expires_at or now()) - now()
    fresh = None
    if c.platform == "youtube" and left < timedelta(minutes=5):
        fresh = youtube.refresh(h, *credentials("youtube"), tokens["refresh"])
    elif c.platform == "instagram" and left < timedelta(days=30):
        if left <= timedelta(0):
            raise TokenExpired("The Instagram connection has expired. Connect Instagram again.")
        # shortcut: EAA tokens are not renewed (that needs the app secret); paste a new one when it runs out
        due = not c.refreshed_at or now() - c.refreshed_at > timedelta(hours=25)
        if due and not tokens["access"].startswith("EAA"):
            try:
                fresh = instagram.refresh(h, tokens["access"])
            except StudioError as e:
                if isinstance(e, TokenExpired):
                    raise
                log.warning("instagram token refresh postponed: %s", e)
    if fresh:
        c.expires_at, c.refreshed_at = fresh.pop("expires"), now()
        tokens |= fresh
        c.token = crypto.encrypt(tokens)
        s.add(c)
        s.commit()
    return tokens


def with_client(s: Session, platform: str, use: Callable[[Any], T], force: bool = False) -> T:
    """Run `use(client)` with token refresh, expiry tracking and rate-limit backoff."""
    c = s.get(Connection, platform)
    name = platform.capitalize().replace("tube", "Tube")
    if not c:
        raise StudioError(f"{name} is not connected.")
    if c.status == "expired":
        raise TokenExpired(c.error)
    if c.retry_at and c.retry_at > now() and not force:
        raise RateLimited(f"{name} is limiting requests. Next try at {c.retry_at:%H:%M} UTC.")
    try:
        with http() as h:
            tokens = _tokens(s, c, h)
            if platform == "youtube":
                client: Any = youtube.YouTube(h, tokens["access"], tokens.get("uploads", ""))
            else:
                client = instagram.Instagram(h, tokens["access"], get_config().insights.instagram_api_version,
                                             c.account_id)
            out = use(client)
    except TokenExpired as e:
        _expired(s, c, str(e))
        raise
    except RateLimited as e:
        c.failures += 1
        wait = e.retry_after or min(6 * 3600, 60 * 2**c.failures) * random.uniform(0.8, 1.2)
        c.retry_at, c.error = now() + timedelta(seconds=wait), str(e)
        s.add(c)
        s.commit()
        raise
    except httpx.HTTPError as e:
        raise StudioError(f"{name} could not be reached: {type(e).__name__}. Check your internet connection.") from None
    if c.failures or c.error:
        c.failures, c.retry_at, c.error = 0, None, ""
        s.add(c)
        s.commit()
    return out


def keep_alive(s: Session) -> None:
    """Refresh the Instagram token in good time, even when no video needs new numbers."""
    for c in s.exec(select(Connection).where(Connection.status == "ok", Connection.platform == "instagram")):
        try:
            with http() as h:
                _tokens(s, c, h)
        except TokenExpired as e:
            _expired(s, c, str(e))
        except httpx.HTTPError as e:
            log.warning("token refresh failed: %s", type(e).__name__)


def _usable(s: Session, platform: str) -> bool:
    c = s.get(Connection, platform)
    return bool(c and c.status == "ok")


# -- linking ---------------------------------------------------------------------------------------


def link(s: Session, video: Video, youtube_url: str, instagram_url: str) -> list[str]:
    """Attach pasted links. Verifies them where an account is connected. Returns notes for the user."""
    notes = []
    if youtube_url.strip():
        vid = youtube_id(youtube_url)
        if not vid:
            raise StudioError("That is not a YouTube video link.")
        _unique(s, video, Video.youtube_id, vid, "YouTube")
        if vid != video.youtube_id and _usable(s, "youtube"):
            owner = s.get(Connection, "youtube")
            try:
                found = with_client(s, "youtube", lambda c: c.video(vid))
            except (RateLimited, TokenExpired) as e:
                notes.append(f"The YouTube link was saved without checking it: {e}")
            else:
                if not found:
                    raise StudioError("YouTube does not know this video. Is the upload finished and not private?")
                if owner and found["channel"] != owner.account_id:
                    raise StudioError(f"This video belongs to another channel, not to {owner.account_name}.")
                _published(video, found["published"])
        elif vid != video.youtube_id:
            notes.append("YouTube is not connected, so the link was not checked.")
        video.youtube_id, video.youtube_url = vid, f"https://www.youtube.com/shorts/{vid}"
    if instagram_url.strip():
        code = instagram_code(instagram_url)
        if not code:
            raise StudioError("That is not an Instagram reel or post link.")
        _unique(s, video, Video.instagram_code, code, "Instagram")
        if code != video.instagram_code:
            video.instagram_id = ""
        video.instagram_code, video.instagram_url = code, f"https://www.instagram.com/reel/{code}/"
        if not video.instagram_id:
            if _usable(s, "instagram"):
                try:
                    if not resolve_instagram(s, video):
                        raise StudioError("This post was not found on the connected Instagram account.")
                except (RateLimited, TokenExpired) as e:
                    notes.append(f"The Instagram link was saved without checking it: {e}")
            else:
                notes.append("Instagram is not connected, so the link was not checked.")
    return notes


def _unique(s: Session, video: Video, column: Any, value: str, name: str) -> None:
    other = s.exec(select(Video).where(column == value, Video.id != video.id)).first()
    if other:
        raise StudioError(f"This {name} link is already used by “{other.title}”.")


def _published(video: Video, when: datetime | None) -> None:
    if when and (not video.published_at or when < video.published_at):
        video.published_at = when


def resolve_instagram(s: Session, video: Video) -> bool:
    media = with_client(s, "instagram", lambda c: c.find(video.instagram_code))
    if not media:
        return False
    video.instagram_id = media["id"]
    if media.get("permalink"):
        video.instagram_url = media["permalink"]
    _published(video, youtube.timestamp(media.get("timestamp", "")))
    return True


def match_score(video: Video, upload: dict[str, Any]) -> float:
    """0..1: does this upload look like this video? Title in the text, uploaded after the render."""
    if not video.rendered_at or not upload["published"]:
        return 0.0
    hours = (upload["published"] - video.rendered_at).total_seconds() / 3600
    if hours < -0.1:
        return 0.0
    text, title = norm_line(upload["text"]), norm_line(video.title)
    name = fuzz.partial_ratio(title, text) / 100 if title and text else 0.0
    if name < 0.75:
        return 0.0
    return round(0.7 * name + 0.3 * max(0.0, 1 - hours / (24 * 21)), 3)


def _recent_youtube(c: youtube.YouTube) -> list[dict[str, Any]]:
    return c.recent(c.uploads)


def _every_short(c: youtube.YouTube) -> list[dict[str, Any]]:
    found = c.videos([u["id"] for u in c.recent(c.uploads, 500)])
    try:
        more = c.by_video()
    except (RateLimited, TokenExpired):
        raise
    except StudioError as e:  # watch time and subscribers are a bonus; the public counts still come
        log.info("youtube analytics by video unavailable: %s", e)
        more = {}
    for f in found:
        f["metrics"] = more.get(f["id"], {}) | f["metrics"]  # the live public counts are newer than Analytics
    return found


def channel(s: Session) -> dict[str, Any]:
    """Every short on the connected channel, what the app knows of the ones it made, and advice. Without YouTube,
    the numbers stored for the app's own shorts."""
    try:
        found, error = with_client(s, "youtube", _every_short), ""
    except StudioError as e:
        found, error = [], str(e)
    return stats.channel(s, found) | {"error": error}


def song_ideas(s: Session) -> list[dict[str, str]]:
    """New songs to make, chosen by Gemini from how the channel's shorts did on both platforms."""
    rows = [r for r in stats.channel(s, [])["shorts"] if r["made"]]  # the stored numbers: no YouTube quota

    def n(x: float | None) -> str:
        return "?" if x is None else f"{x:,.0f}"

    lines = []
    for r in rows:
        m, ig = r["made"], r["ig"] or {}
        lines.append(f"- {m['song']} by {m['artist'] or '?'} ({m['layout']}, {m['picture']}, {m['part']}): YouTube "
                     f"{n(r['views'])} views, {n(r['likes'])} likes, {n(r['subscribers'])} new subscribers, "
                     f"{n(r['watched'])} % watched; Instagram {n(ig.get('views'))} views, {n(ig.get('likes'))} likes,"
                     f" {n(ig.get('saved'))} saves, {n(ig.get('shares'))} shares")
    if not lines:
        raise StudioError("Publish a few videos and link them first: the ideas come from how they did.")
    try:
        answer = gemini.ask(
            "I make 30 to 60 second vertical videos (YouTube Shorts and Instagram Reels) of a song's best part, with "
            "the picture redrawn as ASCII art and the lyrics typed as code comments. These are my videos so far and "
            "how they did:\n\n" + "\n".join(lines) + "\n\nSuggest 8 real, released songs I have not made yet that "
            "are most likely to bring more views, likes and new subscribers. Base them on what worked best for me on "
            "each platform: similar mood, genre, era and audience to my best videos, and songs people look for now. "
            "For each give the song, the artist, one sentence on why (name the video of mine it is close to), the "
            "platform it fits best and the layout to use.",
            {"type": "OBJECT", "required": ["ideas"], "properties": {"ideas": {"type": "ARRAY", "items": {
                "type": "OBJECT", "required": ["song", "artist", "why", "platform", "layout"], "properties": {
                    "song": {"type": "STRING"}, "artist": {"type": "STRING"}, "why": {"type": "STRING"},
                    "platform": {"type": "STRING", "enum": ["youtube", "instagram", "both"]},
                    "layout": {"type": "STRING", "enum": ["lyrics as code", "full-screen ASCII"]}}}}}},
            get_config().insights.ideas_models, timeout=30)
    except (httpx.HTTPError, ValueError, KeyError) as e:
        raise StudioError(f"Gemini could not suggest songs right now: {e}") from None
    made = {r["made"]["song"].lower() for r in rows}
    return [i for i in answer["ideas"] if not any(i["song"].lower() in m or m in i["song"].lower() for m in made)]


def _recent_instagram(c: instagram.Instagram) -> list[dict[str, Any]]:
    return c.recent()


def find_uploads(s: Session) -> dict[str, Any]:
    """Recent uploads on both platforms, with suggested matches for videos without links."""
    out: dict[str, Any] = {"suggestions": [], "errors": [], "uploads": {}}
    videos = s.exec(select(Video).where(col(Video.status).in_(["ready", "published"]))).all()
    for platform in PLATFORMS:
        if not s.get(Connection, platform):
            continue
        try:
            uploads = with_client(s, platform, _recent_youtube if platform == "youtube" else _recent_instagram)
        except StudioError as e:
            out["errors"].append(str(e))
            continue
        used = {v.youtube_id if platform == "youtube" else v.instagram_id for v in videos}
        codes = {v.instagram_code for v in videos if v.instagram_code}
        free = [u for u in uploads if u["id"] not in used and instagram_code(u["url"]) not in codes]
        out["uploads"][platform] = len(uploads)
        pairs = [(match_score(v, u), v, u) for v in videos
                 if not (v.youtube_url if platform == "youtube" else v.instagram_url) for u in free]
        taken: set[Any] = set()
        for score, v, u in sorted(pairs, key=lambda x: -x[0]):
            if score > 0 and v.id not in taken and u["id"] not in taken:
                taken |= {v.id, u["id"]}
                out["suggestions"].append({
                    "video_id": v.id, "title": v.title, "platform": platform, "url": u["url"], "text": u["text"][:120],
                    "thumbnail": u["thumbnail"], "published": u["published"].isoformat() + "Z", "score": score})
    return out


# -- snapshots ------------------------------------------------------------------------------------


def _snapshot(s: Session, video: Video, platform: str, metrics: dict[str, float]) -> None:
    at = now()
    for name, value in metrics.items():
        s.add(MetricSnapshot(video_id=video.id or 0, platform=platform, metric=name, value=value, captured_at=at))


def _series(s: Session, video: Video, platform: str, kind: str, data: list[dict[str, Any]]) -> None:
    if data:
        s.merge(MetricSeries(video_id=video.id or 0, platform=platform, kind=kind, data=data, captured_at=now()))


def _youtube(s: Session, video: Video, c: youtube.YouTube) -> None:
    found = c.video(video.youtube_id)
    if not found:
        raise StudioError("YouTube no longer finds this video. Was it deleted or made private?")
    _published(video, found["published"])
    metrics = dict(found["metrics"])
    since = (found["published"] or video.published_at or now()).date() - timedelta(days=1)
    since = min(since, date.today())
    try:
        metrics |= c.totals(video.youtube_id, since)
        _series(s, video, "youtube", "daily", c.daily(video.youtube_id, since))
        _series(s, video, "youtube", "retention", c.retention(video.youtube_id, since))
    except (RateLimited, TokenExpired):
        raise
    except StudioError as e:  # analytics lag behind; the public counts are still worth keeping
        log.info("youtube analytics for video %s unavailable: %s", video.id, e)
    _snapshot(s, video, "youtube", metrics)


def _instagram(s: Session, video: Video, c: instagram.Instagram) -> None:
    metrics = c.insights(video.instagram_id)
    length = (video.clip_end or 0) - (video.clip_start or 0)
    if length > 0 and "ig_reels_avg_watch_time" in metrics:  # milliseconds
        metrics["avg_watch_percentage"] = round(metrics["ig_reels_avg_watch_time"] / 10 / length, 2)
    _snapshot(s, video, "instagram", metrics)


def refresh_video(s: Session, video: Video, force: bool = False) -> list[str]:
    """New numbers for one video from every linked platform. Returns the problems."""
    problems = []
    for platform, linked in (("youtube", video.youtube_id), ("instagram", video.instagram_code)):
        if not linked or not s.get(Connection, platform):
            continue
        try:
            if platform == "youtube":
                with_client(s, platform, lambda c: _youtube(s, video, c), force)
            else:
                if not video.instagram_id and not resolve_instagram(s, video):
                    raise StudioError("This post was not found on the connected Instagram account.")
                with_client(s, platform, lambda c: _instagram(s, video, c), force)
        except StudioError as e:
            problems.append(str(e))
    video.insights_error = " ".join(problems)
    video.insights_at = now()
    s.add(video)
    s.commit()
    return problems


def due(video: Video, at: datetime) -> bool:
    """Every few hours while a video is young, daily afterwards."""
    cfg = get_config().insights
    if not video.insights_at:
        return True
    age = at - (video.published_at or at)
    every = timedelta(hours=cfg.young_hours) if age < timedelta(days=cfg.young_days) else timedelta(days=1)
    return at - video.insights_at >= every - timedelta(minutes=5)


def refresh_due(s: Session) -> int:
    count = 0
    for video in s.exec(select(Video).where(Video.status == "published")).all():
        linked = [p for p, x in (("youtube", video.youtube_id), ("instagram", video.instagram_code)) if x]
        waiting = all(not _usable(s, p) or ((c := s.get(Connection, p)) and c.retry_at and c.retry_at > now())
                      for p in linked)
        if linked and not waiting and due(video, now()):
            refresh_video(s, video)
            count += 1
    return count

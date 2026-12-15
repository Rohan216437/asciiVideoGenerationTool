"""Reads video ids out of pasted links."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_CODE = re.compile(r"^[A-Za-z0-9_-]{5,40}$")


def _split(url: str) -> tuple[str, list[str], dict[str, list[str]]]:
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    p = urlparse(url)
    host = (p.hostname or "").lower()
    for prefix in ("www.", "m.", "music."):
        host = host.removeprefix(prefix)
    return host, [x for x in p.path.split("/") if x], parse_qs(p.query)


def youtube_id(url: str) -> str | None:
    """Video id from watch?v=, youtu.be, /shorts/, /embed/ and /live/ links."""
    host, path, query = _split(url)
    found = None
    if host == "youtu.be" and path:
        found = path[0]
    elif host in ("youtube.com", "youtube-nocookie.com"):
        if path[:1] == ["watch"]:
            found = query.get("v", [None])[0]
        elif len(path) >= 2 and path[0] in ("shorts", "embed", "live", "v"):
            found = path[1]
    return found if found and _ID.match(found) else None


def instagram_code(url: str) -> str | None:
    """Shortcode from /reel/, /reels/, /p/ and /tv/ permalinks, with or without the user name."""
    host, path, _ = _split(url)
    if host not in ("instagram.com", "instagr.am"):
        return None
    for i, part in enumerate(path[:-1]):
        if part in ("reel", "reels", "p", "tv") and i <= 1:
            return path[i + 1] if _CODE.match(path[i + 1]) else None
    return None

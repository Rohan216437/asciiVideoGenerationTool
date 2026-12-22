"""Instagram API, read-only: with Instagram Login (IG… tokens), or Meta's unified login (EAA… tokens from the
dashboard, read through graph.facebook.com with the account's id)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from ..errors import RateLimited, StudioError, TokenExpired
from .links import instagram_code
from .youtube import timestamp

log = logging.getLogger(__name__)

AUTH = "https://www.instagram.com/oauth/authorize"
TOKEN = "https://api.instagram.com/oauth/access_token"
GRAPH = "https://graph.instagram.com"
FACEBOOK = "https://graph.facebook.com"
SCOPES = "instagram_business_basic,instagram_business_manage_insights"

# Names checked against Meta's media insights reference (plays, impressions and video_views are gone).
# Asked for in groups: if a group is refused, its metrics are tried one by one and bad ones dropped.
GROUPS = [
    ["views", "reach", "likes", "comments", "shares", "saved", "total_interactions"],
    ["ig_reels_avg_watch_time", "ig_reels_video_view_total_time"],
    ["reels_skip_rate"],
]
RATE_CODES = {4, 17, 32, 613, 80002}
PERMISSION_CODES = {10, 200}


def auth_url(app_id: str, redirect: str, state: str) -> str:
    return AUTH + "?" + urlencode({"client_id": app_id, "redirect_uri": redirect, "response_type": "code",
                                   "scope": SCOPES, "state": state})


def code_from(text: str) -> tuple[str, str]:
    """(code, state) from a pasted redirect address, or from a bare code. Meta appends '#_'."""
    text = text.strip()
    if "code=" in text:
        q = parse_qs(urlparse(text).query)
        return q.get("code", [""])[0].removesuffix("#_"), q.get("state", [""])[0]
    return text.removesuffix("#_"), ""


def _check(r: httpx.Response) -> dict[str, Any]:
    try:
        body = r.json()
    except ValueError:
        body = {}
    if r.status_code == 200 and "error" not in body:
        return body
    err = body.get("error") if isinstance(body.get("error"), dict) else {}
    code = err.get("code")
    message = err.get("message") or body.get("error_message") or f"HTTP {r.status_code}"
    if code == 190 or r.status_code == 401:
        raise TokenExpired("The Instagram connection has expired. Connect Instagram again.")
    if code in PERMISSION_CODES:  # every number would be dropped without a word: the connection must be redone
        raise TokenExpired(f"Instagram refused: {message}. Give the Meta app the permission "
                           "instagram_manage_insights, then connect again with a new token.")
    if r.status_code == 429 or code in RATE_CODES or r.status_code >= 500:
        raise RateLimited("Instagram is limiting requests. The app will try again later.")
    raise StudioError(f"Instagram: {message}")


def _expiry(seconds: int) -> datetime:
    return datetime.now(UTC).replace(tzinfo=None, microsecond=0) + timedelta(seconds=seconds)


def exchange_code(http: httpx.Client, app_id: str, secret: str, redirect: str, code: str) -> dict[str, Any]:
    """One-time code -> short-lived token -> token that lasts about 60 days."""
    body = _check(http.post(TOKEN, data={"client_id": app_id, "client_secret": secret, "redirect_uri": redirect,
                                         "code": code, "grant_type": "authorization_code"}))
    short = (body.get("data") or [body])[0]
    long = _check(http.get(f"{GRAPH}/access_token", params={
        "grant_type": "ig_exchange_token", "client_secret": secret, "access_token": short["access_token"]}))
    return {"access": long["access_token"], "expires": _expiry(int(long.get("expires_in", 5184000)))}


def refresh(http: httpx.Client, access: str) -> dict[str, Any]:
    """Extend a long-lived token by another 60 days. It must be at least a day old."""
    body = _check(http.get(f"{GRAPH}/refresh_access_token",
                           params={"grant_type": "ig_refresh_token", "access_token": access}))
    return {"access": body["access_token"], "expires": _expiry(int(body.get("expires_in", 5184000)))}


class Instagram:
    def __init__(self, http: httpx.Client, access: str, version: str = "v23.0", account: str = "") -> None:
        facebook = access.startswith("EAA")
        if facebook and not account:
            raise StudioError("A token that starts with EAA also needs the Instagram account ID, the number shown "
                              "next to the account on the Meta page.")
        self.http, self.access = http, access
        self.base, self.me = (f"{FACEBOOK}/{version}", account) if facebook else (f"{GRAPH}/{version}", "me")

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        return _check(self.http.get(f"{self.base}/{path}", params={**params, "access_token": self.access}))

    def account(self) -> dict[str, str]:
        if self.me != "me":
            me = self._get(self.me, fields="id,username")
            return {"id": me["id"], "name": me.get("username", "")}
        me = self._get("me", fields="user_id,username,account_type")
        return {"id": str(me.get("user_id") or me.get("id", "")), "name": me.get("username", "")}

    def media(self, limit: int = 1000) -> Iterator[dict[str, Any]]:
        """All media, newest first."""
        params: dict[str, Any] = {
            "fields": "id,permalink,shortcode,timestamp,media_product_type,caption,thumbnail_url", "limit": 50}
        seen = 0
        while True:
            page = self._get(f"{self.me}/media", **params)
            for m in page.get("data", []):
                yield m
                seen += 1
                if seen >= limit:
                    return
            after = page.get("paging", {}).get("cursors", {}).get("after")
            if not after or not page.get("paging", {}).get("next"):
                return
            params["after"] = after

    def find(self, shortcode: str) -> dict[str, Any] | None:
        for m in self.media():
            if shortcode in (m.get("shortcode"), instagram_code(m.get("permalink", ""))):
                return m
        return None

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return [{"id": m["id"], "text": m.get("caption", ""), "published": timestamp(m.get("timestamp", "")),
                 "url": m.get("permalink", ""), "thumbnail": m.get("thumbnail_url", "")} for m in self.media(limit)]

    def insights(self, media_id: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for group in GROUPS:
            try:
                out |= parse_insights(self._get(f"{media_id}/insights", metric=",".join(group)))
            except (RateLimited, TokenExpired):
                raise
            except StudioError as e:
                if len(group) == 1:
                    log.info("instagram metric %s dropped: %s", group[0], e)
                    continue
                for metric in group:
                    try:
                        out |= parse_insights(self._get(f"{media_id}/insights", metric=metric))
                    except (RateLimited, TokenExpired):
                        raise
                    except StudioError as why:
                        log.info("instagram metric %s dropped: %s", metric, why)
        return out


def parse_insights(body: dict[str, Any]) -> dict[str, float]:
    """Both answer shapes: values[0].value and total_value.value. Missing data is left out, not zero."""
    out = {}
    for item in body.get("data", []):
        value = item.get("total_value", {}).get("value")
        if value is None and item.get("values"):
            value = item["values"][-1].get("value")
        if isinstance(value, int | float):
            out[item["name"]] = float(value)
    return out

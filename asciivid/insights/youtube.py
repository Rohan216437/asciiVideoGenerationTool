"""YouTube Data API v3 and YouTube Analytics API, read-only."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import httpx

from ..errors import RateLimited, StudioError, TokenExpired

AUTH = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN = "https://oauth2.googleapis.com/token"
DATA = "https://www.googleapis.com/youtube/v3"
ANALYTICS = "https://youtubeanalytics.googleapis.com/v2/reports"
SCOPES = "https://www.googleapis.com/auth/youtube.readonly https://www.googleapis.com/auth/yt-analytics.readonly"

REPORT = ["views", "estimatedMinutesWatched", "averageViewDuration", "averageViewPercentage", "likes", "shares",
          "subscribersGained"]


def auth_url(client_id: str, redirect: str, state: str) -> str:
    return AUTH + "?" + urlencode({
        "client_id": client_id, "redirect_uri": redirect, "response_type": "code", "scope": SCOPES, "state": state,
        "access_type": "offline", "prompt": "consent", "include_granted_scopes": "true",
    })


def _expiry(payload: dict[str, Any]) -> datetime:
    lifetime = timedelta(seconds=int(payload.get("expires_in", 3600)))
    return datetime.now(UTC).replace(tzinfo=None, microsecond=0) + lifetime


def _token(http: httpx.Client, form: dict[str, str]) -> dict[str, Any]:
    r = http.post(TOKEN, data=form)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 200:
        if body.get("error") == "invalid_grant":
            raise TokenExpired("The YouTube connection has expired. Connect YouTube again.")
        why = body.get("error_description") or body.get("error") or r.status_code
        raise StudioError(f"Google rejected the login: {why}")
    return body


def exchange_code(http: httpx.Client, client_id: str, secret: str, redirect: str, code: str) -> dict[str, Any]:
    body = _token(http, {"client_id": client_id, "client_secret": secret, "redirect_uri": redirect, "code": code,
                         "grant_type": "authorization_code"})
    if not body.get("refresh_token"):
        raise StudioError("Google did not return a refresh token. Remove the app at myaccount.google.com/permissions "
                          "and connect again.")
    return {"access": body["access_token"], "refresh": body["refresh_token"], "expires": _expiry(body)}


def refresh(http: httpx.Client, client_id: str, secret: str, token: str) -> dict[str, Any]:
    body = _token(http, {"client_id": client_id, "client_secret": secret, "refresh_token": token,
                         "grant_type": "refresh_token"})
    return {"access": body["access_token"], "refresh": body.get("refresh_token", token), "expires": _expiry(body)}


def seconds(iso: str) -> int:
    """ISO 8601 duration such as PT1M5S -> 65."""
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", iso or "")
    d, h, mi, s = (int(x or 0) for x in m.groups()) if m else (0, 0, 0, 0)
    return d * 86400 + h * 3600 + mi * 60 + s


def timestamp(text: str) -> datetime | None:
    """API timestamps ('2026-01-02T03:04:05Z' or '+0000') -> naive UTC."""
    try:
        t = datetime.fromisoformat(re.sub(r"([+-]\d\d)(\d\d)$", r"\1:\2", text.replace("Z", "+00:00")))
    except ValueError:
        return None
    return t.astimezone(UTC).replace(tzinfo=None)


class YouTube:
    def __init__(self, http: httpx.Client, access: str, uploads: str = "") -> None:
        self.http, self.access, self.uploads = http, access, uploads

    def _get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        r = self.http.get(url, params=params, headers={"Authorization": f"Bearer {self.access}"})
        if r.status_code == 200:
            return r.json()
        try:
            err = r.json().get("error", {})
        except ValueError:
            err = {}
        reason = next((e.get("reason", "") for e in err.get("errors", [])), "") if isinstance(err, dict) else ""
        if r.status_code == 401:
            raise TokenExpired("The YouTube connection has expired. Connect YouTube again.")
        if r.status_code == 429 or r.status_code >= 500 or reason in (
            "quotaExceeded", "rateLimitExceeded", "userRateLimitExceeded", "dailyLimitExceeded"):
            wait = r.headers.get("Retry-After", "")
            raise RateLimited("YouTube is limiting requests. The app will try again later.",
                              float(wait) if wait.isdigit() else None)
        message = err.get("message", r.status_code) if isinstance(err, dict) else r.status_code
        raise StudioError(f"YouTube: {message}")

    def channel(self) -> dict[str, str]:
        items = self._get(f"{DATA}/channels", {"part": "snippet,contentDetails", "mine": "true"}).get("items", [])
        if not items:
            raise StudioError("This Google account has no YouTube channel. Connect the account you upload with.")
        c = items[0]
        return {"id": c["id"], "name": c["snippet"]["title"],
                "uploads": c["contentDetails"]["relatedPlaylists"]["uploads"]}

    def video(self, video_id: str) -> dict[str, Any] | None:
        found = self.videos([video_id])
        return found[0] if found else None

    def videos(self, ids: list[str]) -> list[dict[str, Any]]:
        """Numbers and content of many videos, 50 to a request."""
        out = []
        for i in range(0, len(ids), 50):
            found = self._get(f"{DATA}/videos", {"part": "statistics,snippet,contentDetails",
                                                 "id": ",".join(ids[i : i + 50])})
            out += [_video(v) for v in found.get("items", [])]
        return out

    def by_video(self) -> dict[str, dict[str, float]]:
        """Lifetime Analytics metrics of the channel's 200 most viewed videos, in one request."""
        report = self._get(ANALYTICS, {"ids": "channel==MINE", "startDate": "2005-04-23",
                                       "endDate": date.today().isoformat(), "metrics": ",".join(REPORT),
                                       "dimensions": "video", "sort": "-views", "maxResults": 200})
        return {r.pop("video"): {k: float(v) for k, v in r.items() if v is not None} for r in parse_rows(report)}

    def recent(self, uploads: str, limit: int = 20) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        params: dict[str, Any] = {"part": "snippet,contentDetails", "playlistId": uploads, "maxResults": min(50, limit)}
        while len(items) < limit:
            page = self._get(f"{DATA}/playlistItems", params)
            items += page.get("items", [])
            if not page.get("nextPageToken"):
                break
            params["pageToken"] = page["nextPageToken"]
        out = []
        for i in items:
            vid = i["contentDetails"]["videoId"]
            when = i["contentDetails"].get("videoPublishedAt") or i["snippet"]["publishedAt"]
            out.append({"id": vid, "text": i["snippet"]["title"], "published": timestamp(when),
                        "url": f"https://www.youtube.com/shorts/{vid}",
                        "thumbnail": i["snippet"].get("thumbnails", {}).get("default", {}).get("url", "")})
        return out

    def _report(self, video_id: str, since: date, metrics: str, dimensions: str = "", **extra: str) -> dict[str, Any]:
        params = {"ids": "channel==MINE", "startDate": since.isoformat(), "endDate": date.today().isoformat(),
                  "metrics": metrics, "filters": f"video=={video_id}", **extra}
        if dimensions:
            params["dimensions"] = dimensions
        return self._get(ANALYTICS, params)

    def totals(self, video_id: str, since: date) -> dict[str, float]:
        """Lifetime Analytics metrics. Empty while YouTube is still processing a new upload."""
        return parse_totals(self._report(video_id, since, ",".join(REPORT)))

    def daily(self, video_id: str, since: date) -> list[dict[str, Any]]:
        return parse_rows(self._report(video_id, since, "views,estimatedMinutesWatched,averageViewPercentage", "day",
                                       sort="day"))

    def retention(self, video_id: str, since: date) -> list[dict[str, Any]]:
        rows = parse_rows(self._report(video_id, since, "audienceWatchRatio", "elapsedVideoTimeRatio"))
        return [{"at": r["elapsedVideoTimeRatio"], "watching": r["audienceWatchRatio"]} for r in rows]


def _video(v: dict[str, Any]) -> dict[str, Any]:
    stats, snippet = v.get("statistics", {}), v["snippet"]
    thumbs = snippet.get("thumbnails", {})
    return {
        "id": v["id"], "channel": snippet["channelId"], "title": snippet["title"],
        "description": snippet.get("description", ""), "tags": snippet.get("tags", []),
        "thumbnail": (thumbs.get("medium") or thumbs.get("default") or {}).get("url", ""),
        "published": timestamp(snippet["publishedAt"]),
        "seconds": seconds(v.get("contentDetails", {}).get("duration", "")),
        # a hidden count is missing from the answer and must not be stored as zero
        "metrics": {ours: float(stats[theirs]) for ours, theirs in
                    (("views", "viewCount"), ("likes", "likeCount"), ("comments", "commentCount"))
                    if theirs in stats},
    }


def parse_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    names = [h["name"] for h in report.get("columnHeaders", [])]
    return [dict(zip(names, row, strict=False)) for row in report.get("rows") or []]


def parse_totals(report: dict[str, Any]) -> dict[str, float]:
    rows = parse_rows(report)
    # the Data API's live counts win for views and likes; keep the Analytics view count apart
    rename = {"views": "analytics_views", "likes": "analytics_likes"}
    return {rename.get(k, k): float(v) for k, v in rows[0].items() if v is not None} if rows else {}

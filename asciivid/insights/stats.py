"""Numbers for the dashboard, computed from the stored snapshots."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import func
from sqlmodel import Session, col, select

from ..db import MetricSnapshot, Video, now

Points = list[tuple[datetime, float]]


def latest(s: Session, video_ids: Sequence[int] | None = None) -> dict[int, dict[str, dict[str, float]]]:
    """video id -> platform -> metric -> newest value."""
    newest = select(func.max(MetricSnapshot.id)).group_by(
        MetricSnapshot.video_id, MetricSnapshot.platform, MetricSnapshot.metric)
    q = select(MetricSnapshot).where(col(MetricSnapshot.id).in_(newest))
    if video_ids is not None:
        q = q.where(col(MetricSnapshot.video_id).in_(video_ids))
    out: dict[int, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for m in s.exec(q):
        out[m.video_id][m.platform][m.metric] = m.value
    return {k: dict(v) for k, v in out.items()}


def history(s: Session, video_id: int, metric: str = "views") -> dict[str, Points]:
    q = (select(MetricSnapshot).where(MetricSnapshot.video_id == video_id, MetricSnapshot.metric == metric)
         .order_by(col(MetricSnapshot.captured_at)))
    out: dict[str, Points] = defaultdict(list)
    for m in s.exec(q):
        out[m.platform].append((m.captured_at, m.value))
    return dict(out)


def value_at(points: Points, start: datetime, age: timedelta) -> float | None:
    """Views at a given age, interpolated between snapshots. None if the video is not that old yet."""
    target = start + age
    before: tuple[datetime, float] = (start, 0.0)
    for at, value in points:
        if at >= target:
            span = (at - before[0]).total_seconds()
            # snapshots too far apart say nothing about the moment in between
            if span > max(age.total_seconds() * 1.5, 36 * 3600):
                return None
            f = (target - before[0]).total_seconds() / span if span > 0 else 1.0
            return before[1] + (value - before[1]) * f
        before = (at, value)
    return None


def _views_at(s: Session, video: Video, age: timedelta) -> float | None:
    """Views on all platforms together at that age."""
    if not video.published_at:
        return None
    values = [value_at(p, video.published_at, age) for p in history(s, video.id or 0).values()]
    known = [v for v in values if v is not None]
    return sum(known) if known and len(known) == len(values) else None


def average_views_by_style(s: Session) -> dict[str, float]:
    """Mean views after 7 days (24 h for newer videos, scaled by how the others grew)."""
    week, day = defaultdict(list), defaultdict(list)
    growth = []
    for v in s.exec(select(Video).where(Video.status == "published")):
        d, w = _views_at(s, v, timedelta(days=1)), _views_at(s, v, timedelta(days=7))
        if w is not None:
            week[v.style].append(w)
            if d:
                growth.append(w / d)
        elif d is not None:
            day[v.style].append(d)
    factor = sorted(growth)[len(growth) // 2] if growth else 1.0
    out = {}
    for style in set(week) | set(day):
        values = week[style] + [d * factor for d in day[style]]
        out[style] = sum(values) / len(values)
    return out


def leaderboard(s: Session) -> dict[str, list[dict[str, Any]]]:
    """Average views at 24 h and 7 days by style, clip type, beat effect and lyrics mode."""
    groups: dict[str, dict[str, list[tuple[float | None, float | None]]]] = {
        k: defaultdict(list) for k in ("style", "clip_type", "effect", "lyrics_mode")}
    for v in s.exec(select(Video).where(Video.status == "published")):
        pair = _views_at(s, v, timedelta(days=1)), _views_at(s, v, timedelta(days=7))
        groups["style"][v.style].append(pair)
        groups["clip_type"][v.clip_type or "other"].append(pair)
        groups["lyrics_mode"][v.lyrics_mode].append(pair)
        for effect in (v.style_params or {}).get("effects", {}):
            groups["effect"][effect].append(pair)

    def mean(values: list[float | None]) -> float | None:
        known = [x for x in values if x is not None]
        return round(sum(known) / len(known), 1) if known else None

    out = {}
    for name, members in groups.items():
        rows = [{"name": k, "videos": len(p), "views_24h": mean([x[0] for x in p]), "views_7d": mean([x[1] for x in p])}
                for k, p in members.items()]
        out[name] = sorted(rows, key=lambda r: (-(r["views_7d"] or -1), -(r["views_24h"] or -1), r["name"]))
    return out


def watch_percent(metrics: dict[str, dict[str, float]]) -> float | None:
    """Average share of the video people watch; YouTube's own number, else Instagram's estimate."""
    value = metrics.get("youtube", {}).get("averageViewPercentage")
    return value if value is not None else metrics.get("instagram", {}).get("avg_watch_percentage")


def summary(s: Session) -> dict[str, Any]:
    videos = s.exec(select(Video).where(Video.status == "published")).all()
    metrics = latest(s, [v.id for v in videos if v.id])
    watch = [w for m in metrics.values() if (w := watch_percent(m)) is not None]
    return {
        "published": len(videos),
        "youtube_views": sum(m.get("youtube", {}).get("views", 0) for m in metrics.values()),
        "instagram_views": sum(m.get("instagram", {}).get("views", 0) for m in metrics.values()),
        "watch_percent": round(sum(watch) / len(watch), 1) if watch else None,
    }


# -- the channel page ---------------------------------------------------------------------------

LAYOUTS = {"in_code": "lyrics as code", "code_only": "code without lyrics", "full_ascii": "full-screen ASCII"}
GROUPS = [("layout", "Layout"), ("picture", "Picture"), ("style", "Style"), ("artist", "Artist"),
          ("part", "Part of the song")]
YOUNG = timedelta(days=3)  # still collecting most of its views: left out of the comparisons


def _picture(v: Video) -> str:
    if v.editor:
        return "3D code editor"
    return "word art" if v.word_art else "generated object" if v.object_text or v.object_image else "music video"


def _row(found: dict[str, Any], v: Video | None, stored: dict[int, dict[str, dict[str, float]]]) -> dict[str, Any]:
    m, published = found["metrics"], found.get("published")
    ig = stored.get(v.id or 0, {}).get("instagram") if v else None
    return {
        "id": found["id"], "url": f"https://www.youtube.com/shorts/{found['id']}", "title": found["title"],
        "description": found.get("description", "")[:300], "tags": found.get("tags", [])[:8],
        "thumbnail": found.get("thumbnail", ""), "seconds": found.get("seconds"),
        "published": published.isoformat() + "Z" if published else None,
        "age_days": (now() - published).days if published else None,
        "views": m.get("views"), "likes": m.get("likes"), "comments": m.get("comments"), "shares": m.get("shares"),
        "subscribers": m.get("subscribersGained"), "watched": m.get("averageViewPercentage"),
        "ig": ig and v and {"url": v.instagram_url, "views": ig.get("views"), "likes": ig.get("likes"),
                            "comments": ig.get("comments"), "shares": ig.get("shares"), "saved": ig.get("saved"),
                            "watched": ig.get("avg_watch_percentage")},
        "made": v and {
            "video_id": v.id, "song": v.title, "artist": v.artist.strip(), "style": v.style,
            "layout": "lyrics as code" if v.editor else LAYOUTS.get(v.lyrics_mode, v.lyrics_mode),
            "picture": _picture(v),
            "object": v.object_text, "part": "chorus" if v.clip_type == "chorus" else "other part"},
    }


def channel(s: Session, found: list[dict[str, Any]]) -> dict[str, Any]:
    """Every short with its numbers on both platforms and, for the app's own, what is in it. Without `found`
    (YouTube unreachable), the app's own shorts with their stored numbers.
    shortcut: a reel only on Instagram, with no YouTube short, is not listed; list app videos first if that happens."""
    ours = {v.youtube_id: v for v in s.exec(select(Video).where(Video.youtube_id != ""))}
    stored = latest(s, [v.id for v in ours.values() if v.id])
    if not found:
        found = [{"id": k, "title": v.title, "published": v.published_at,
                  "metrics": stored.get(v.id or 0, {}).get("youtube", {})} for k, v in ours.items()]
    rows = sorted((_row(f, ours.get(f["id"]), stored) for f in found), key=lambda r: -(r["views"] or 0))
    on_instagram = [r | {"views": r["ig"]["views"], "likes": r["ig"]["likes"], "subscribers": None,
                         "watched": r["ig"]["watched"]} for r in rows if r["ig"] and r["ig"]["views"] is not None]
    return {"shorts": rows, "advice": {"youtube": advice(rows), "instagram": advice(on_instagram, "Instagram")}}


def advice(rows: list[dict[str, Any]], where: str = "YouTube") -> list[dict[str, str]]:
    """What to make more and less of: groups of shorts held against the channel's average views, then the
    stand-outs. Groups of one short say nothing and are left out."""
    done = [r for r in rows if r["views"] is not None and (r["age_days"] is None or r["age_days"] >= YOUNG.days)]
    if len(done) < 3:
        return [{"kind": "note", "text": "Advice needs at least three shorts that are a few days old."}]
    average = sum(r["views"] for r in done) / len(done)
    groups = []
    for key, label in GROUPS:
        members: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in done:
            if r["made"] and r["made"][key]:
                members[r["made"][key]].append(r)
        for name, rs in members.items():
            if len(rs) >= 2:
                mean = sum(r["views"] for r in rs) / len(rs)
                groups.append((mean / average, label, name, len(rs), mean))
    out = []
    for lift, label, name, n, mean in sorted(groups, reverse=True):
        if lift >= 1.15 and sum(o["kind"] == "more" for o in out) < 4:
            out.append({"kind": "more", "text": f"{label} “{name}”: {mean:,.0f} views on average over {n} shorts, "
                                                f"{lift:.1f}× your average of {average:,.0f}."})
    for lift, label, name, n, mean in sorted(groups):
        if lift <= 0.8 and sum(o["kind"] == "less" for o in out) < 3:
            out.append({"kind": "less", "text": f"{label} “{name}”: {mean:,.0f} views on average over {n} shorts, "
                                                f"{lift:.1f}× your average."})

    def what(r: dict[str, Any]) -> str:
        m = r["made"]
        return f"{m['song']} by {m['artist']}, {m['layout']}, {m['picture']}" if m and m["artist"] else r["title"]

    best = max(done, key=lambda r: r["views"])
    out.append({"kind": "best", "text": f"Most views: “{what(best)}” with {best['views']:,.0f}. Songs with the same "
                                        "mood are your safest next videos."})
    if (subs := max(done, key=lambda r: r["subscribers"] or 0))["subscribers"]:
        out.append({"kind": "best",
                    "text": f"Most new subscribers: “{what(subs)}” brought {subs['subscribers']:,.0f}."})
    watched = [r for r in done if r["watched"] is not None and r["views"] >= 100]
    if watched:
        w = max(watched, key=lambda r: r["watched"])
        out.append({"kind": "best", "text": f"Watched the longest: people see {w['watched']:.0f} % of “{what(w)}” on "
                                            f"average. Clips like it keep people to the end, which {where} rewards."})
    if liked := [r for r in done if r["likes"] is not None and r["views"] >= 100]:
        k = max(liked, key=lambda r: r["likes"] / r["views"])
        out.append({"kind": "best", "text": f"Most liked for its views: “{what(k)}”, "
                                            f"{1000 * k['likes'] / k['views']:.0f} likes per 1,000 views."})
    out.append({"kind": "note", "text": f"Based on {len(done)} shorts at least {YOUNG.days} days old; newer ones are "
                                        "still growing. Groups with a single short are left out."})
    return out


def export_csv(s: Session) -> str:
    videos = s.exec(select(Video).order_by(col(Video.id))).all()
    metrics = latest(s)
    names = sorted({(p, k) for m in metrics.values() for p, x in m.items() for k in x})
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "title", "artist", "status", "style", "style_seed", "clip_start", "clip_end", "clip_type",
                "lyrics_mode", "rendered_at", "published_at", "youtube_url", "instagram_url",
                *(f"{p}_{k}" for p, k in names)])
    for v in videos:
        m = metrics.get(v.id or 0, {})
        w.writerow([_safe(x) for x in (
            v.id, v.title, v.artist, v.status, v.style, v.style_seed, v.clip_start, v.clip_end, v.clip_type,
            v.lyrics_mode, v.rendered_at, v.published_at, v.youtube_url, v.instagram_url,
            *(m.get(p, {}).get(k, "") for p, k in names))])
    return out.getvalue()


def _safe(value: Any) -> Any:
    """Spreadsheets run cells that start like a formula; titles come from the internet."""
    return "'" + value if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t") else value

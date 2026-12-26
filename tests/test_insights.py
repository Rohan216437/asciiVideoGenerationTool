from datetime import datetime, timedelta

import httpx
import pytest

from asciivid.db import Connection, MetricSnapshot, Video, now, session
from asciivid.errors import RateLimited, StudioError, TokenExpired
from asciivid.insights import crypto, instagram, service, stats, youtube
from asciivid.insights.links import instagram_code, youtube_id

YT = "dQw4w9WgXcQ"


@pytest.mark.parametrize("url", [
    f"https://www.youtube.com/watch?v={YT}", f"https://youtube.com/watch?feature=share&v={YT}&t=3s",
    f"https://youtu.be/{YT}?si=abc", f"https://www.youtube.com/shorts/{YT}?feature=share",
    f"youtube.com/shorts/{YT}/", f"https://m.youtube.com/watch?v={YT}", f"  https://www.youtube.com/embed/{YT} ",
    f"https://www.youtube.com/live/{YT}",
])
def test_youtube_links(url):
    assert youtube_id(url) == YT


@pytest.mark.parametrize("url", ["", "https://vimeo.com/123", "https://youtube.com/@someone", "https://youtu.be/short",
                                 f"https://evil.com/watch?v={YT}", "https://www.youtube.com/watch?v=bad id here"])
def test_not_youtube_links(url):
    assert youtube_id(url) is None


@pytest.mark.parametrize("url", [
    "https://www.instagram.com/reel/C8abc_D-12/", "https://instagram.com/reels/C8abc_D-12?igsh=xyz",
    "https://www.instagram.com/p/C8abc_D-12/", "instagram.com/someone/reel/C8abc_D-12/",
])
def test_instagram_links(url):
    assert instagram_code(url) == "C8abc_D-12"


@pytest.mark.parametrize("url", ["https://www.instagram.com/someone/", "https://www.instagram.com/reel/",
                                 "https://notinstagram.com/reel/C8abc_D-12/", ""])
def test_not_instagram_links(url):
    assert instagram_code(url) is None


def test_pasted_instagram_redirect():
    url = "https://localhost:8000/api/connections/instagram/callback?code=AQB123&state=s1#_"
    assert instagram.code_from(url) == ("AQB123", "s1")
    assert instagram.code_from("AQB123#_") == ("AQB123", "")


def test_youtube_report_parsing():
    report = {"columnHeaders": [{"name": n} for n in ("views", "averageViewPercentage", "likes", "shares")],
              "rows": [[120, 81.5, 9, None]]}
    assert youtube.parse_totals(report) == {"analytics_views": 120.0, "averageViewPercentage": 81.5,
                                            "analytics_likes": 9.0}
    assert youtube.parse_totals({"columnHeaders": [], "rows": []}) == {}
    assert youtube.seconds("PT1M5S") == 65 and youtube.seconds("PT45S") == 45
    assert youtube.timestamp("2026-01-02T03:04:05+0000") == datetime(2026, 1, 2, 3, 4, 5)


def test_instagram_parsing_both_shapes_and_missing_values():
    body = {"data": [{"name": "views", "values": [{"value": 321}]}, {"name": "reach", "total_value": {"value": 200}},
                     {"name": "likes", "values": []}]}
    assert instagram.parse_insights(body) == {"views": 321.0, "reach": 200.0}


def test_rejected_instagram_metrics_are_dropped_one_by_one():
    asked = []

    def handler(r):
        names = r.url.params["metric"].split(",")
        asked.append(names)
        if "total_interactions" in names:
            return httpx.Response(400, json={"error": {"code": 100, "message": "invalid metric"}})
        return httpx.Response(200, json={"data": [{"name": n, "values": [{"value": 5}]} for n in names]})

    out = instagram.Instagram(httpx.Client(transport=httpx.MockTransport(handler)), "t").insights("1")
    assert "total_interactions" not in out and {"views", "reach", "saved", "reels_skip_rate"} <= set(out)
    assert not {"plays", "impressions", "video_views"} & {n for names in asked for n in names}


def test_instagram_finds_media_across_pages():
    def handler(r):
        if "after" not in r.url.params:
            return httpx.Response(200, json={"data": [{"id": "1", "shortcode": "AAAAA"}],
                                             "paging": {"cursors": {"after": "x"}, "next": "https://..."}})
        return httpx.Response(200, json={"data": [{"id": "2", "permalink": "https://www.instagram.com/reel/BBBBB/"}]})

    ig = instagram.Instagram(httpx.Client(transport=httpx.MockTransport(handler)), "t")
    assert ig.find("BBBBB")["id"] == "2" and ig.find("CCCCC") is None


def test_instagram_unified_login_token_reads_by_account_id():
    asked = []

    def handler(r):
        asked.append(str(r.url))
        if r.url.path.endswith("/insights"):
            return httpx.Response(400, json={"error": {"code": 10, "message": "no permission"}})
        if r.url.path.endswith("/media"):
            return httpx.Response(200, json={"data": [{"id": "9", "shortcode": "AAAAA"}]})
        return httpx.Response(200, json={"id": "178", "username": "me_on_ig"})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(StudioError, match="account ID"):
        instagram.Instagram(http, "EAAtoken")
    ig = instagram.Instagram(http, "EAAtoken", account="178")
    assert ig.account() == {"id": "178", "name": "me_on_ig"} and ig.find("AAAAA")["id"] == "9"
    assert all(u.startswith("https://graph.facebook.com/") for u in asked) and "/178/media" in asked[1]
    with pytest.raises(TokenExpired, match="instagram_manage_insights"):  # said out loud, not dropped
        ig.insights("9")


@pytest.mark.parametrize("status,body,error", [
    (401, {"error": {"code": 401}}, TokenExpired),
    (403, {"error": {"errors": [{"reason": "quotaExceeded"}], "message": "quota"}}, RateLimited),
    (503, {}, RateLimited), (400, {"error": {"message": "bad"}}, StudioError),
])
def test_youtube_errors(status, body, error):
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)))
    with pytest.raises(error):
        youtube.YouTube(http, "t").video(YT)


def test_tokens_are_encrypted():
    text = crypto.encrypt({"access": "secret-token"})
    assert "secret-token" not in text and crypto.decrypt(text) == {"access": "secret-token"}
    with pytest.raises(TokenExpired):
        crypto.decrypt("garbage")


@pytest.fixture
def api(data, monkeypatch):
    """Fake YouTube and Instagram. Tests change `state` to simulate problems."""
    state = {"channel": "UC1", "limited": False, "views": 1000, "calls": []}

    def handler(r):
        path = r.url.path
        state["calls"].append(path)
        if state["limited"]:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        if path == "/token":
            return httpx.Response(200, json={"access_token": "new", "expires_in": 3600})
        if path.endswith("/videos"):
            return httpx.Response(200, json={"items": [{
                "id": r.url.params["id"], "contentDetails": {"duration": "PT45S"},
                "snippet": {"channelId": state["channel"], "title": "Song", "publishedAt": "2026-01-01T00:00:00Z"},
                "statistics": {"viewCount": str(state["views"]), "likeCount": "50"}}]})
        if path.endswith("/reports"):
            dims = r.url.params.get("dimensions")
            if dims == "elapsedVideoTimeRatio":
                return httpx.Response(200, json={"columnHeaders": [{"name": dims}, {"name": "audienceWatchRatio"}],
                                                 "rows": [[0.01, 1.1], [0.5, 0.7]]})
            return httpx.Response(200, json={"columnHeaders": [{"name": "averageViewPercentage"}], "rows": [[77.0]]})
        if path.endswith("/me/media"):
            return httpx.Response(200, json={"data": [{"id": "m1", "shortcode": "ABCDE", "caption": "My Song - live",
                                                       "permalink": "https://www.instagram.com/reel/ABCDE/",
                                                       "timestamp": "2026-01-02T00:00:00+0000"}]})
        if path.endswith("/insights"):
            values = {"views": 400, "ig_reels_avg_watch_time": 22500}
            names = r.url.params["metric"].split(",")
            rows = [{"name": n, "values": [{"value": values.get(n, 1)}]} for n in names]
            return httpx.Response(200, json={"data": rows})
        raise AssertionError(path)

    monkeypatch.setattr(service, "http", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    with session() as s:
        for name, account in (("youtube", "UC1"), ("instagram", "ig1")):
            s.add(Connection(platform=name, account_id=account, account_name="me", refreshed_at=now(),
                             token=crypto.encrypt({"access": "a", "refresh": "r", "uploads": "UU1"}),
                             expires_at=now() + timedelta(days=50)))
        s.commit()
        yield s, state


def make_video(s, **kw) -> Video:
    v = Video(**({"title": "My Song", "status": "ready", "clip_start": 10, "clip_end": 55, "style": "ice"} | kw))
    s.add(v)
    s.commit()
    return v


def test_linking_checks_the_channel_and_finds_the_reel(api):
    s, state = api
    v = make_video(s)
    assert service.link(s, v, f"https://youtu.be/{YT}", "https://www.instagram.com/reel/ABCDE/") == []
    assert v.youtube_id == YT and v.instagram_id == "m1" and v.published_at == datetime(2026, 1, 1)
    state["channel"] = "SOMEONE-ELSE"
    with pytest.raises(StudioError, match="another channel"):
        service.link(s, make_video(s), "https://youtu.be/aaaaaaaaaaa", "")
    with pytest.raises(StudioError, match="already used"):
        service.link(s, make_video(s), f"https://youtu.be/{YT}", "")
    with pytest.raises(StudioError, match="not found on the connected"):
        service.link(s, make_video(s), "", "https://www.instagram.com/reel/ZZZZZ/")


def test_refresh_stores_snapshots_and_curves(api):
    s, _ = api
    v = make_video(s, status="published", youtube_id=YT, instagram_code="ABCDE")
    assert service.refresh_video(s, v) == []
    m = stats.latest(s)[v.id]
    assert m["youtube"]["views"] == 1000 and m["youtube"]["averageViewPercentage"] == 77
    assert "comments" not in m["youtube"]  # hidden, so not stored as zero
    assert m["instagram"]["views"] == 400 and m["instagram"]["avg_watch_percentage"] == 50.0
    assert stats.summary(s)["watch_percent"] == 77


def test_rate_limits_back_off_exponentially(api):
    s, state = api
    v = make_video(s, status="published", youtube_id=YT)
    state["limited"] = True
    assert "limiting" in service.refresh_video(s, v)[0]
    c = s.get(Connection, "youtube")
    first = c.retry_at - now()
    calls = len(state["calls"])
    service.refresh_video(s, v)  # still waiting: no request goes out
    assert len(state["calls"]) == calls
    service.refresh_video(s, v, force=True)
    s.refresh(c)
    assert c.failures == 2 and c.retry_at - now() > first
    state["limited"] = False
    assert service.refresh_video(s, v, force=True) == []
    s.refresh(c)
    assert c.failures == 0 and c.retry_at is None


def test_expired_login_is_remembered(api, monkeypatch):
    s, _ = api
    dead = httpx.MockTransport(lambda r: httpx.Response(400, json={"error": {"code": 190, "message": "expired"}}))
    monkeypatch.setattr(service, "http", lambda: httpx.Client(transport=dead))
    with pytest.raises(TokenExpired):
        service.with_client(s, "instagram", lambda c: c.account())
    assert s.get(Connection, "instagram").status == "expired"


def test_youtube_access_token_renews_itself(api):
    s, state = api
    c = s.get(Connection, "youtube")
    c.expires_at = now() - timedelta(hours=1)
    s.add(c)
    s.commit()
    service.with_client(s, "youtube", lambda y: y.video(YT))
    assert state["calls"][0] == "/token" and c.expires_at > now()
    assert crypto.decrypt(c.token) == {"access": "new", "refresh": "r", "uploads": "UU1"}


def test_upload_matching():
    v = Video(title="My Song", rendered_at=datetime(2026, 1, 1))
    near = {"text": "my song!! in letters #ascii", "published": datetime(2026, 1, 1, 5)}
    assert service.match_score(v, near) > 0.9
    assert service.match_score(v, near | {"published": datetime(2025, 12, 1)}) == 0
    assert service.match_score(v, near | {"text": "holiday vlog"}) == 0


def test_refresh_schedule(data):
    at = datetime(2026, 1, 20)
    young = Video(published_at=at - timedelta(days=2), insights_at=at - timedelta(hours=4))
    old = Video(published_at=at - timedelta(days=12), insights_at=at - timedelta(hours=4))
    assert service.due(young, at) and not service.due(old, at)
    assert service.due(old, at + timedelta(hours=21)) and service.due(Video(published_at=at), at)


def test_views_at_an_age():
    t = datetime(2026, 1, 1)
    points = [(t + timedelta(hours=h), v) for h, v in ((3, 30.0), (21, 210.0), (27, 270.0))]
    assert stats.value_at(points, t, timedelta(hours=24)) == pytest.approx(240)
    assert stats.value_at(points, t, timedelta(days=7)) is None
    far = [(t + timedelta(days=30), 9000.0)]  # first snapshot a month later: 24 h is unknowable
    assert stats.value_at(far, t, timedelta(hours=24)) is None


def test_leaderboard_and_learning(data):
    t = datetime(2026, 1, 1)
    with session() as s:
        for style, views, mode in (("ice", 100, "in_code"), ("blocks", 900, "in_code"), ("ice", 300, "code_only")):
            v = make_video(s, status="published", published_at=t, style=style, lyrics_mode=mode, clip_type="chorus",
                           style_params={"effects": {"pulse": {}}})
            for hours in (12, 24, 24 * 6, 24 * 7):
                s.add(MetricSnapshot(video_id=v.id, platform="youtube", metric="views", value=views * hours / 24,
                                     captured_at=t + timedelta(hours=hours)))
        s.commit()
        board = stats.leaderboard(s)
        assert [(r["name"], r["views_24h"]) for r in board["style"]] == [("blocks", 900.0), ("ice", 200.0)]
        assert board["clip_type"][0]["videos"] == 3 and board["effect"][0]["name"] == "pulse"
        assert {r["name"] for r in board["lyrics_mode"]} == {"in_code", "code_only"}
        assert stats.average_views_by_style(s) == {"blocks": 6300.0, "ice": 1400.0}


def test_csv_cannot_smuggle_formulas(data):
    with session() as s:
        make_video(s, title="=HYPERLINK(1)")
        assert "'=HYPERLINK(1)" in stats.export_csv(s)


def _short(views, layout="lyrics as code", artist="A", age=10, **kw):
    made = {"video_id": 1, "song": "S", "artist": artist, "style": "ice", "layout": layout, "picture": "music video",
            "object": "", "part": "chorus"}
    return {"title": "t", "views": views, "likes": views / 20, "subscribers": 1, "watched": 40.0, "age_days": age,
            "made": made} | kw


def test_advice_compares_groups_with_the_channel_average():
    rows = [_short(3000, artist="Radiohead"), _short(2600, artist="Radiohead"), _short(900, "full-screen ASCII"),
            _short(800, "full-screen ASCII"), _short(1000), _short(50_000, age=1)]  # the last is too young to count
    advice = stats.advice(rows)
    text = " ".join(a["text"] for a in advice)
    more = [a["text"] for a in advice if a["kind"] == "more"]
    less = [a["text"] for a in advice if a["kind"] == "less"]
    assert any("Radiohead" in t for t in more) and any("full-screen ASCII" in t for t in less)
    assert "50,000" not in text and "Based on 5 shorts" in text
    assert stats.advice(rows[:2])[0]["kind"] == "note"  # too few to say anything


def test_youtube_videos_in_batches_and_analytics_by_video():
    asked = []

    def handler(r):
        asked.append(r.url.params.get("id", ""))
        if "reports" in r.url.path:
            assert r.url.params["dimensions"] == "video" and r.url.params["sort"] == "-views"
            return httpx.Response(200, json={"columnHeaders": [{"name": "video"}, {"name": "subscribersGained"}],
                                             "rows": [["v1", 4]]})
        ids = r.url.params["id"].split(",")
        return httpx.Response(200, json={"items": [{"id": i, "snippet": {
            "channelId": "c", "title": i, "publishedAt": "2026-12-01T00:00:00Z", "tags": ["ascii"]},
            "statistics": {"viewCount": "10"}} for i in ids]})

    yt = youtube.YouTube(httpx.Client(transport=httpx.MockTransport(handler)), "t")
    found = yt.videos([f"v{i}" for i in range(120)])
    assert len(found) == 120 and len(asked) == 3 and found[0]["tags"] == ["ascii"]
    assert found[0]["metrics"] == {"views": 10.0} and yt.by_video() == {"v1": {"subscribersGained": 4.0}}


def test_channel_from_stored_numbers_with_instagram_and_song_ideas(data, monkeypatch):
    t = now() - timedelta(days=10)
    with session() as s:
        for i, (artist, yt, ig) in enumerate((("Tame Impala", 900, 8000), ("Tame Impala", 800, 6000),
                                               ("Radiohead", 3000, 200), ("Radiohead", 2600, 250), ("Djo", 700, 900))):
            v = make_video(s, status="published", published_at=t, title=f"Song {i}", artist=artist,
                           youtube_id=f"yt{i}", instagram_code=f"ig{i}", instagram_url=f"https://www.instagram.com/reel/ig{i}/")
            for platform, views in (("youtube", yt), ("instagram", ig)):
                s.add(MetricSnapshot(video_id=v.id, platform=platform, metric="views", value=views, captured_at=t))
        s.commit()
        out = stats.channel(s, [])
        assert len(out["shorts"]) == 5 and out["shorts"][0]["ig"]["views"] == 200
        more = {p: " ".join(a["text"] for a in out["advice"][p] if a["kind"] == "more")
                for p in ("youtube", "instagram")}
        assert "Radiohead" in more["youtube"] and "Tame Impala" in more["instagram"]

        asked = []

        def fake(prompt, schema, models, timeout):
            asked.append(prompt)
            return {"ideas": [{"song": "Song 1", "artist": "Tame Impala", "why": "made already", "platform": "both",
                               "layout": "lyrics as code"},
                              {"song": "Heat Waves", "artist": "Glass Animals", "why": "like Song 0",
                               "platform": "instagram", "layout": "lyrics as code"}]}

        monkeypatch.setattr(service.gemini, "ask", fake)
        assert [i["song"] for i in service.song_ideas(s)] == ["Heat Waves"]  # songs already made are dropped
        assert "Song 3 by Radiohead" in asked[0] and "Instagram 250 views" in asked[0]


def test_gemini_moves_on_when_a_model_is_busy_or_silent(monkeypatch):
    from asciivid import gemini
    tried = []

    def post(url, **kw):
        tried.append(url.split("/")[-1].split(":")[0])
        if len(tried) == 1:
            raise httpx.ReadTimeout("silent")
        if len(tried) == 2:
            return httpx.Response(503, request=httpx.Request("POST", url))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"ok": 1}'}]}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(gemini.httpx, "post", post)
    assert gemini.ask("q", {}, ["a", "b", "c"]) == {"ok": 1} and tried == ["a", "b", "c"]
    tried.clear()
    with pytest.raises(httpx.ReadTimeout):  # the last one is not skipped
        gemini.ask("q", {}, ["a"])

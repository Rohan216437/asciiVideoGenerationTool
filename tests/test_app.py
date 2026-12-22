"""The whole path through the API, with jobs run in-process instead of by the worker."""

import json
import subprocess

import pytest
from fastapi.testclient import TestClient
from sqlmodel import select

from asciivid.api.app import app
from asciivid.db import Job, Video, session, videos_dir, work_dir
from asciivid.jobs import Runner, claim
from asciivid.media import probe


@pytest.fixture
def client(data):
    return TestClient(app)


def work(kind=None):
    """Run queued jobs like the worker would."""
    ran = []
    with session() as s:
        while job := claim(s):
            Runner(job.id).run()
            ran.append(job.kind)
            if job.kind == kind:
                break
    return ran


def upload(client, song, **form):
    with song.video.open("rb") as f:
        r = client.post("/api/videos", files={"file": ("Demo Band - Letters (Official Video).mp4", f, "video/mp4")},
                        data={"lyrics": song.lrc(), "style": "ice"} | form)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_upload_to_published(client, song):
    vid = upload(client, song)
    assert client.get(f"/api/videos/{vid}").json()["status"] == "queued"
    assert work() == ["prepare", "styles"]

    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "awaiting_clip" and (v["artist"], v["title"]) == ("Demo Band", "Letters")
    assert len(v["suggestions"]) == 3 and v["suggestions"][0]["style"] == "ice"
    for x in v["suggestions"]:
        assert client.get(f"/api/videos/{vid}/{x['file']}").headers["content-type"] == "video/mp4"

    clip = client.get(f"/api/videos/{vid}/clip").json()
    assert len(clip["candidates"]) == 3 and len(clip["peaks"]) == 1600 and clip["has_audio"]
    assert clip["has_video"] and clip["panel"]["in_code"] == 1.08  # what the crop frame on the page needs
    c = clip["candidates"][0]
    choice = {"start": c["start"], "end": c["end"], "style": "ice", "seed": v["suggestions"][0]["seed"],
              "lyrics_mode": "in_code"}

    made = client.post(f"/api/videos/{vid}/script", json=choice).json()
    assert "def letters()" in made["script"] and not made["edited"]
    edited = made["script"].replace("import math", "import math  # hello")
    assert client.put(f"/api/videos/{vid}/script", json={"script": edited}).json()["note"] == ""
    assert client.post(f"/api/videos/{vid}/script", json=choice).json() == made | {"script": edited, "edited": True}

    job = client.post(f"/api/videos/{vid}/preview", json=choice).json()["job"]
    work()
    with session() as s:
        name = s.get(Job, job).result["file"]
    assert client.get(f"/api/videos/{vid}/{name}").status_code == 200
    assert client.post(f"/api/videos/{vid}/preview", json=choice).json()["file"] == name  # cached
    assert client.post(f"/api/videos/{vid}/preview", json=choice | {"crop": [0, 1, 2]}).json()["job"]  # new picture
    assert work() == ["preview"]
    assert client.post(f"/api/videos/{vid}/approve", json=choice | {"crop": [0, 1, 0.5]}).status_code == 422

    too_short = choice | {"end": c["start"] + 12}
    assert client.post(f"/api/videos/{vid}/approve", json=too_short).status_code == 422
    approved = client.post(f"/api/videos/{vid}/approve", json=choice | {"crop": [0.25, 1, 2]}).json()
    assert approved["status"] == "rendering" and approved["crop"] == [0.25, 1, 2]
    with session() as s:  # a shorter clip keeps the test quick
        row = s.get(Video, vid)
        row.clip_end = row.clip_start + 8
        s.add(row)
        s.commit()
    assert work() == ["render"]

    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "ready", v["error"]
    assert v["output"].startswith("demo-band-letters-ice-20") and v["style_params"]["seed"] == choice["seed"]
    left = {p.name for p in work_dir(vid).iterdir()}
    assert {"words.json", "analysis.json", "code_panel.py", "style.json", "cover.jpg"} <= left
    assert not {p for p in left if p.startswith(("source", "upload", "audio", "vocals", "drums", "previews"))}
    assert client.get(f"/api/videos/{vid}/cover.jpg").status_code == 200
    got = client.get(f"/api/videos/{vid}/video.mp4?download=true")
    assert v["output"] in got.headers["content-disposition"]
    assert "@yourhandle" in client.get(f"/api/videos/{vid}/caption").json()["caption"]
    assert client.post(f"/api/videos/{vid}/reopen").status_code == 409  # upload is gone, must be sent again

    local = videos_dir() / v["output"]
    links = {"youtube_url": "https://youtu.be/dQw4w9WgXcQ"}
    assert client.post(f"/api/videos/{vid}/publish", json=links).status_code == 422 and local.exists()
    links["instagram_url"] = "https://www.instagram.com/reel/ABCDE/"
    done = client.post(f"/api/videos/{vid}/publish", json=links).json()
    assert done["status"] == "published" and done["output"] == "" and not local.exists()
    assert client.get(f"/api/videos/{vid}/video.mp4").status_code == 404
    assert client.get("/api/summary").json()["published"] == 1
    assert "dQw4w9WgXcQ" in client.get("/api/export.csv").text
    assert client.get(f"/api/videos/{vid}/insights").json()["metrics"] == {}


def test_words_can_be_edited_and_rendered_without_realigning(client, song):
    vid = upload(client, song)
    work("prepare")
    words = client.get(f"/api/videos/{vid}/clip").json()["words"]
    words["lines"][0]["words"][0]["start"] += 0.2
    words["lines"][0]["words"][0]["text"] = "Paper"
    saved = client.put(f"/api/videos/{vid}/words", json={"lines": words["lines"]}).json()
    assert saved["method"] == "edited" and saved["lines"][0]["text"].startswith("Paper boats")
    words["lines"][0]["words"][0]["start"] = 70
    assert client.put(f"/api/videos/{vid}/words", json={"lines": words["lines"]}).status_code == 422


def test_failures_keep_files_and_retry_continues(client, song, monkeypatch):
    from asciivid import compose
    from asciivid.errors import MediaError

    vid = upload(client, song)
    work()
    v = client.get(f"/api/videos/{vid}").json()
    start = v["clip_start"]
    client.post(f"/api/videos/{vid}/approve", json={"start": start, "end": start + 30, "style": "ice", "seed": 1})
    real = compose.render

    def broken(*a, **k):
        raise MediaError("disk full")

    monkeypatch.setattr(compose, "render", broken)
    work()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "failed" and v["error"] == "disk full"
    assert list(work_dir(vid).glob("source.*")) and (work_dir(vid) / "audio.wav").exists()
    monkeypatch.setattr(compose, "render", real)
    assert client.post(f"/api/videos/{vid}/retry").status_code == 200
    with session() as s:
        queued = s.exec(select(Job).where(Job.status == "queued")).all()
    assert [j.kind for j in queued] == ["render"]


def test_bad_input_gives_clear_messages(client, tmp_path):
    assert "either" in client.post("/api/videos", data={}).json()["detail"]
    assert "link" in client.post("/api/videos", data={"url": "file:///etc/passwd"}).json()["detail"]
    r = client.post("/api/videos", files={"file": ("x.txt", b"hello")})
    assert r.status_code == 422 and "not a supported" in r.json()["detail"]
    silent = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=d=6:s=64x64:r=10", str(silent)], check=True)
    vid = client.post("/api/videos", files={"file": ("silent.mp4", silent.read_bytes())}).json()["id"]
    work()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "failed" and "no sound" in v["error"]


def test_delete_removes_everything(client, song):
    vid = upload(client, song)
    assert client.delete(f"/api/videos/{vid}").json() == {"ok": True}
    assert not work_dir(vid).exists() and client.get(f"/api/videos/{vid}").status_code == 404
    with session() as s:
        assert claim(s) is None


def test_other_websites_cannot_use_the_api(client):
    assert client.get("/api/settings", headers={"host": "evil.example"}).status_code == 403
    r = client.put("/api/settings", json={}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    assert client.get("/api/settings", headers={"origin": "http://localhost:5173"}).status_code == 200


def test_files_outside_the_preview_folder_are_not_served(client, song):
    vid = upload(client, song)
    for name in ("..%2Fwords.json", "%2e%2e%2f%2e%2e%2fstudio.db"):
        assert client.get(f"/api/videos/{vid}/previews/{name}").status_code == 404


def test_settings_are_validated_and_saved(client):
    out = client.put("/api/settings", json={"brand": {"handle": "@me.and_you"}}).json()
    assert out["brand"]["handle"] == "me.and_you"
    assert client.get("/api/settings").json()["brand"]["handle"] == "me.and_you"
    assert client.put("/api/settings", json={"server": {"port": 1}}).status_code == 422
    bad = client.put("/api/settings", json={"clip": {"target_length": 90}})
    assert bad.status_code == 422 and "longest length" in bad.json()["detail"]
    assert client.get("/api/settings").json()["clip"]["target_length"] == 45


def test_connections_without_credentials(client, monkeypatch):
    for name in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET"):
        monkeypatch.setenv(name, "")
    assert [c["connected"] for c in client.get("/api/connections").json()] == [False, False]
    assert client.post("/api/connections/youtube/login").status_code == 422
    r = client.get("/api/connections/youtube/callback?code=x&state=forged")
    assert r.status_code == 400 and "expired" in r.text


def test_system_and_styles(client):
    assert client.get("/api/system").json()["tools"]["ffmpeg"]
    assert len(client.get("/api/styles").json()) >= 10


def test_end_to_end_ten_second_clip(tmp_path, data):
    """Generated video in, finished 1080x1920 short out, straight through the pipeline."""
    from asciivid import styles
    from asciivid.config import get_config, save_overrides
    from asciivid.demo import make_song
    from asciivid.pipeline import Project, Request

    save_overrides({"clip": {"min_length": 5, "target_length": 10, "max_length": 12}})
    song = make_song(tmp_path / "in", 10, 120, (320, 180), 12)
    copy = tmp_path / "upload.mp4"
    copy.write_bytes(song.video.read_bytes())
    project = Project(tmp_path / "work", get_config(), Request(str(copy), False, "Ten Seconds", "Test", song.lrc()))
    best = project.prepare()[0]
    out = tmp_path / "out.mp4"
    info = project.render(best.start, best.end, styles.resolve("lyric-letters", 5), "in_code", out)
    assert info["missing_lyrics"] == []
    video = probe(out)
    assert (video.width, video.height) == (1080, 1920) and video.has_audio
    assert video.duration == pytest.approx(best.length, abs=0.12)
    streams = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)], capture_output=True, check=True).stdout)
    kinds = {s["codec_type"]: s for s in streams["streams"]}
    assert kinds["video"]["codec_name"] == "h264" and kinds["video"]["pix_fmt"] == "yuv420p"
    assert kinds["audio"]["codec_name"] == "aac"
    head = out.read_bytes()[:2_000_000]
    assert head.index(b"moov") < head.index(b"mdat")  # faststart
    assert project.path("cover.jpg").stat().st_size > 10_000

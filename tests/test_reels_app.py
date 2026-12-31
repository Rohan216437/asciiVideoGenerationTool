"""Reels through the web API, with the job run in-process."""

import wave

import pytest
from fastapi.testclient import TestClient
from sqlmodel import select

from asciivid.api.app import app
from asciivid.db import Job, session
from asciivid.jobs import Runner, claim
from asciivid.media import probe_sound
from asciivid.reels import REELS


@pytest.fixture
def client(data):
    return TestClient(app)


def work():
    with session() as s:
        while job := claim(s):
            Runner(job.id).run()
        return [(j.kind, j.status, j.error) for j in s.exec(select(Job))]


def test_reel_from_the_page(client, tmp_path, monkeypatch):
    listed = client.get("/api/videos/reels").json()
    assert {r["name"] for r in listed} == set(REELS) and all(r["looks"] for r in listed)
    assert client.get("/api/videos/reels/koi/gold.jpg").headers["content-type"] == "image/jpeg"
    assert client.get("/api/videos/reels/koi/nope.jpg").status_code == 404
    assert client.post("/api/videos/reels", data={"name": "nope", "look": "gold"}).status_code == 404

    monkeypatch.setattr(REELS["koi"], "length", 0.4)
    monkeypatch.setattr(REELS["koi"], "cover", 0.1)
    v = client.post("/api/videos/reels", data={"name": "koi", "look": "gold", "fps": "60", "url": ""}).json()
    assert v["status"] == "queued" and v["reel_song"] is False and v["reel_options"]["fps"] == 60
    assert work() == [("reel", "done", "")]
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "ready" and v["title"] == "Koi, gold", v["error"]
    assert client.get(f"/api/videos/{v['id']}/video.mp4").status_code == 200
    assert client.get(f"/api/videos/{v['id']}/cover.jpg").status_code == 200
    assert "koi" in client.get(f"/api/videos/{v['id']}/caption").json()["caption"]
    assert client.post(f"/api/videos/{v['id']}/reopen").status_code == 409

    song = tmp_path / "tone.wav"
    with wave.open(str(song), "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(b"\x00\x20\x00\xe0" * 12000)
    for start, status in ((1, "ready"), (30, "failed")):
        with song.open("rb") as f:
            v = client.post("/api/videos/reels", data={"name": "koi", "look": "moon", "song_start": start},
                            files={"file": ("tone.wav", f, "audio/wav")}).json()
        assert v["reel_song"]
        work()
        v = client.get(f"/api/videos/{v['id']}").json()
        assert v["status"] == status, v["error"]
        if status == "ready":
            (tmp_path / "out.mp4").write_bytes(client.get(f"/api/videos/{v['id']}/video.mp4").content)
            assert probe_sound(tmp_path / "out.mp4").duration > 0.3
        else:
            assert "earlier start" in v["error"]

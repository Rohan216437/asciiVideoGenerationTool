"""A video with a song from somewhere else, and the full-screen layout."""

import sqlite3
import subprocess

import numpy as np
import pytest
from sqlmodel import Session, select

from asciivid import compose, db, ingest
from asciivid.config import Config, get_config, save_overrides
from asciivid.db import Video, session, work_dir
from asciivid.errors import DownloadError
from asciivid.media import probe
from asciivid.sync import find_cuts
from tests.test_app import client, work  # noqa: F401


@pytest.fixture
def silent(tmp_path):
    """Six seconds without sound: red for three, then blue."""
    out = tmp_path / "Loop.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x180:r=12:d=3", "-f", "lavfi", "-i",
                    "color=blue:s=320x180:r=12:d=3", "-filter_complex", "[0][1]concat", str(out)], check=True)
    return out


@pytest.fixture
def mp3(song, tmp_path):
    out = tmp_path / "Other Band - Other Song.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(song.video), "-vn", "-c:a", "libmp3lame", str(out)], check=True)
    return out


def create(client, video, song_file, **form):  # noqa: F811
    r = client.post("/api/videos", data={"style": "line-flow", "lyrics_mode": "full_ascii"} | form, files={
        "file": (video.name, video.read_bytes()), "song_file": (song_file.name, song_file.read_bytes())})
    assert r.status_code == 200, r.text
    return r.json()


def test_short_silent_video_with_another_song(client, silent, mp3, song):  # noqa: F811
    v = create(client, silent, mp3, lyrics=song.lrc())
    vid = v["id"]
    assert (v["artist"], v["title"]) == ("Other Band", "Other Song") and v["own_song"]
    assert v["lyrics_mode"] == "full_ascii"
    work()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "awaiting_clip", v["error"]
    assert v["duration"] == pytest.approx(song.duration, abs=0.2)  # the song counts, not the six second video
    assert v["lyrics_mode"] == "full_ascii"
    clip = client.get(f"/api/videos/{vid}/clip").json()
    assert clip["video_duration"] == pytest.approx(6, abs=0.2) and clip["words"]["lines"]
    # what the sync editor needs
    assert clip["has_video"] and clip["cuts"] == [pytest.approx(3, abs=0.1)]
    assert clip["beats"] and len(clip["vocals"]) * clip["hop"] == pytest.approx(song.duration, abs=0.5)
    r = client.get(f"/api/videos/{vid}/sync.mp4", headers={"Range": "bytes=0-9"})
    assert (r.status_code, r.headers["content-type"]) == (206, "video/mp4")
    light = probe(work_dir(vid) / "sync.mp4")
    assert light.height == 180 and not light.has_audio and light.duration == pytest.approx(6, abs=0.1)

    save_overrides({"clip": {"min_length": 8}})
    c = clip["candidates"][0]
    choice = {"start": c["start"], "end": c["start"] + 8, "style": "line-flow", "seed": 1, "lyrics_mode": "full_ascii",
              "video_start": 2}
    assert client.post(f"/api/videos/{vid}/script", json=choice).status_code == 409
    assert client.post(f"/api/videos/{vid}/approve", json=choice).status_code == 200
    work()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "ready", v["error"]
    assert v["video_start"] == 2
    out = probe(get_config().data / "videos" / v["output"])
    assert (out.width, out.height) == (1080, 1920) and out.has_audio and out.duration == pytest.approx(8, abs=0.15)
    folder = work_dir(vid)
    assert not (folder / "code_panel.py").exists()
    assert (folder / "song.mka").exists() and not list(folder.glob("source.*"))  # the song stays for another render

    r = client.post(f"/api/videos/{vid}/source", files={"file": (silent.name, silent.read_bytes())})
    assert r.status_code == 200, r.text  # a video of any length fits
    work()
    assert client.get(f"/api/videos/{vid}").json()["status"] == "awaiting_clip"
    assert client.get(f"/api/videos/{vid}/clip").json()["has_video"]  # made again for another round


def test_cuts_are_found_but_movement_and_flashes_are_not(tmp_path):
    def clip(name, frame):
        out, size = tmp_path / name, "160x90"
        raw = b"".join(frame(i).astype(np.uint8).tobytes() for i in range(120))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", size, "-r", "24",
                        "-i", "-", "-pix_fmt", "yuv420p", str(out)], input=raw, check=True)
        return find_cuts(out)

    x = np.tile(np.arange(160), (90, 1))
    y = np.tile(np.arange(90)[:, None], (1, 160))
    cuts = clip("cuts.mp4", lambda i: x if i < 30 else 255 - x if i < 77 else y * 2.8)
    assert cuts == pytest.approx([30 / 24, 77 / 24], abs=0.01)
    assert clip("pan.mp4", lambda i: 127 + 120 * np.sin((x + i * 6) / 12)) == []
    for frames in (1, 2, 3, 4):
        assert clip("strobe.mp4", lambda i, n=frames: x * (i // n % 2)) == [], frames
    assert clip("flash.mp4", lambda i: x if i != 60 else 255 - x * 0) == []


def test_picture_starts_where_chosen_and_plays_back_and_forth(silent):
    clip = compose.Clip(source=silent, source_size=(320, 180), fps=12, audio=None, start=40, end=50, words=None,
                        analysis=None, style=None, script="", title="", video_start=2.0)
    frames = list(compose.read_frames(clip, Config(), (32, 18), 120))
    blue = [int(np.argmax(f.mean((0, 1))) == 2) for f in frames]
    assert len(frames) == 120
    # from 2 s: 1 s red, 3 s blue; backwards: 3 s blue, 1 s red; forwards again: 1 s red, 3 s blue
    for at, want in ((0.5, 0), (2.5, 1), (5.5, 1), (7.6, 0), (8.4, 0), (9.5, 1)):
        assert blue[int(at * 12)] == want, at
    changes = [i for i in range(1, 120) if blue[i] != blue[i - 1]]
    assert len(changes) == 3 and changes[0] == pytest.approx(12, abs=1)  # red-blue, blue-red, red-blue: no jumps
    clip.video_start = 5.999  # nothing left after this point
    assert len(list(compose.read_frames(clip, Config(), (32, 18), 24))) == 24
    clip.video_start, clip.video_end = 0.0, 2.5  # cut off before the blue part: it never shows
    frames = list(compose.read_frames(clip, Config(), (32, 18), 120))
    assert len(frames) == 120 and not any(np.argmax(f.mean((0, 1))) == 2 for f in frames)


def test_song_link_is_only_downloaded_as_sound_and_can_be_replaced(client, silent, mp3, song, monkeypatch):  # noqa: F811
    asked = []

    def download(url, folder, progress, formats, name="download"):
        asked.append((url, formats))
        if "song" in url:
            raise DownloadError("blocked")
        target = folder / f"{name}.mp4"
        target.write_bytes(silent.read_bytes())
        return target, {"title": "Some Band - Some Clip"}

    monkeypatch.setattr(ingest, "download", download)
    vid = client.post("/api/videos", data={"url": "https://a.example/video", "song_url": "https://a.example/song",
                                           "lyrics": song.lrc()}).json()["id"]
    work()
    assert asked == [("https://a.example/video", ingest.PICTURE_ONLY), ("https://a.example/song", ingest.SOUND_ONLY)]
    v = client.get(f"/api/videos/{vid}").json()
    assert (v["status"], v["stage"], v["error"]) == ("failed", "song", "blocked")
    r = client.post(f"/api/videos/{vid}/song", files={"file": (mp3.name, mp3.read_bytes())})
    assert r.status_code == 200, r.text
    work()
    assert client.get(f"/api/videos/{vid}").json()["status"] == "awaiting_clip"
    assert len(asked) == 2  # the video was not downloaded a second time


def test_bad_songs_give_clear_messages(client, silent):  # noqa: F811
    files = {"file": (silent.name, silent.read_bytes())}
    r = client.post("/api/videos", files=files | {"song_file": ("notes.txt", b"la la")})
    assert r.status_code == 422 and "song type" in r.json()["detail"]
    r = client.post("/api/videos", files=files, data={"song_url": "nonsense"})
    assert r.status_code == 422 and "link" in r.json()["detail"]
    assert client.get("/api/videos").json() == []  # nothing half-made stays behind


def test_full_screen_has_no_panels():
    cfg = Config()
    full = compose.canvas(cfg, "full_ascii")
    assert compose.crop_box((1920, 1080), full) == (656, 0, 1264, 1080)
    assert cfg.layout.ascii_height == 1000  # the original stays untouched


def test_crop_frame_is_placed_and_zoomed():
    cfg = Config()  # panel 1080 x 1000
    assert compose.crop_box((1920, 1080), cfg) == (376, 0, 1542, 1080)
    assert compose.crop_box((1920, 1080), cfg, (0, 0, 1)) == (0, 0, 1166, 1080)
    assert compose.crop_box((1920, 1080), cfg, (1, 1, 2)) == (1338, 540, 1920, 1080)  # half as wide, bottom right
    cfg.ascii.fit = "contain"
    assert compose.crop_box((1920, 1080), cfg) == (0, 0, 1920, 1080)
    assert compose.crop_box((1920, 1080), cfg, (0.5, 0.5, 1)) == (376, 0, 1542, 1080)  # a chosen frame always crops


def test_database_from_before_this_version_is_upgraded(tmp_path, data):
    path = tmp_path / "old.db"
    with Session(db._engine(str(path))) as s:
        s.add(Video(title="Old one", source="https://a.example/x", is_url=True))
        s.commit()
    db._engine.cache_clear()
    with sqlite3.connect(path) as raw:
        for name in ("song_source", "song_is_url", "video_start"):
            raw.execute(f"ALTER TABLE video DROP COLUMN {name}")
    with Session(db._engine(str(path))) as s:
        v = s.exec(select(Video)).one()
        assert (v.title, v.song_source, v.song_is_url, v.video_start) == ("Old one", "", False, 0)
    with session() as s:
        assert s.exec(select(Video)).all() == []

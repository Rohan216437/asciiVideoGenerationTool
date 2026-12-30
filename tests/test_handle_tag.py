"""The @handle that can be moved over the picture and the code."""

import subprocess

import numpy as np
import pytest

from asciivid import compose, layout, styles
from asciivid.config import Config, get_config, save_overrides
from asciivid.db import Job, Video, session
from asciivid.jobs import project_for
from asciivid.render.hud import HandleTag
from tests.test_app import client, upload, work  # noqa: F401
from tests.test_ascii import frame


def ink(tag, cfg, t=0.0):
    """Bounding box (left, top, right, bottom) of the text on a grey full-size screen."""
    L = layout.build(cfg)
    img = np.full((L.H, L.W, 3), 60, np.uint8)
    tag.draw(img, frame(styles.presets()["line-flow"], t=t))
    ys, xs = np.nonzero(img.max(-1) > 90)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


def place(cfg, at, gone=None):
    return HandleTag(cfg, layout.build(cfg), at, gone)


@pytest.mark.parametrize("handle", ["me", "a.rather_long_handle_for_a_tag"])
def test_corners_stay_inside_the_margins(handle):
    cfg = Config()
    cfg.brand.handle = handle
    left, top, *_ = ink(place(cfg, (0, 0)), cfg)
    *_, right, bottom = ink(place(cfg, (1, 1)), cfg)
    assert 30 <= left <= 44 and 30 <= top <= 50
    assert 1036 <= right <= 1050 and 1870 <= bottom <= 1890
    a, b, c, d = ink(place(cfg, (0.5, 0.5)), cfg)
    assert (a + c) / 2 == pytest.approx(540, abs=4) and (b + d) / 2 == pytest.approx(960, abs=8)


def test_usual_place_is_the_first_line_above_the_title():
    cfg = Config()
    # 1000 px picture, 34 px margin, four lines of 32 px
    assert place(cfg, None).y == pytest.approx(1000 - 34 - 4 * 32, abs=1) and place(cfg, None).x == 34
    full = compose.canvas(cfg, "full_ascii")
    assert place(full, None).y == pytest.approx(1920 - 360 - 4 * 32, abs=1)


def test_own_text_keeps_its_lines_and_fits_the_screen():
    cfg = Config()
    short = HandleTag(cfg, layout.build(cfg), (0.5, 0.5), None, "made by me\n  with love ", 54, "Bold")
    assert short.lines == ["made by me", "with love"] and short.size == 54
    left, top, right, bottom = ink(short, cfg)
    assert (left + right) / 2 == pytest.approx(540, abs=6) and bottom - top > 54  # centred, two rows
    long = HandleTag(cfg, layout.build(cfg), (1, 0), None, "a caption that is much too long for one row", 54, "Bold")
    left, _, right, _ = ink(long, cfg)
    assert long.size < 54 and left >= 30 and right <= 1050


def test_a_moved_tag_makes_way_for_the_end_card():
    cfg = Config()
    tag = place(cfg, (0.5, 0.2), gone=10)
    assert ink(tag, cfg, 9.9) and ink(tag, cfg, 10.5) is None


def test_position_is_rendered_and_previews_come_without_it(client, song):  # noqa: F811
    vid = upload(client, song, lyrics_mode="full_ascii")
    work()
    save_overrides({"clip": {"min_length": 5}})
    info = client.get(f"/api/videos/{vid}/clip").json()
    assert info["tag"]["text"] == "@yourhandle"
    assert set(info["tag"]["default"]) == {"in_code", "code_only", "full_ascii"}
    start = info["candidates"][0]["start"]
    choice = {"start": start, "end": start + 6, "style": "mono-paper", "seed": 1, "lyrics_mode": "full_ascii"}

    job = client.post(f"/api/videos/{vid}/preview", json=choice).json()["job"]
    work()
    with session() as s:
        name = s.get(Job, job).result["file"]
    # the usual places the page's sliders start from are where the video draws them when nothing is moved
    with session() as s:
        clip = project_for(s.get(Video, vid)).clip(start, start + 6, styles.resolve("mono-paper", 1), "full_ascii",
                                                   save_script=False)
    assert (clip.video_start, clip.video_end) == (None, None)  # the video's own sound: the picture follows it
    with session() as s:
        part = project_for(s.get(Video, vid)).clip(start, start + 6, styles.resolve("mono-paper", 1), "full_ascii",
                                                   1.0, False, video_end=3.0)
    assert (part.video_start, part.video_end) == (1.0, 3.0)  # unless a part of the picture is chosen
    usual = compose.Composer(clip, get_config())
    clip.places = {"subtitles": info["places"]["subtitles"], "hud": info["places"]["hud"]["full_ascii"]}
    same = compose.Composer(clip, get_config())
    assert same.caption.bottom == pytest.approx(usual.caption.bottom, abs=1)
    assert (same.hud.left, same.hud.bottom) == (usual.hud.left, pytest.approx(usual.hud.bottom, abs=1))
    clip.places = {"subtitles": [0.5, 0.1], "hud": [1, 0]}
    moved_away = compose.Composer(clip, get_config())
    assert moved_away.caption.bottom < 600 and moved_away.hud.left > 500 and moved_away.hud.bottom < 100
    assert usual.note is None
    clip.note = "my text"
    assert compose.Composer(clip, get_config()).note.lines == ["my text"]
    clip.show_tag = False  # previews: the page draws it
    assert compose.Composer(clip, get_config()).note is None

    moved = choice | {"tag_x": 1, "tag_y": 0}
    assert client.post(f"/api/videos/{vid}/preview", json=moved).json()["file"] == name  # the same preview still fits

    assert client.post(f"/api/videos/{vid}/approve", json=choice | {"tag_x": 0.5}).status_code == 422
    assert client.post(f"/api/videos/{vid}/approve", json=choice | {"tag_x": 2, "tag_y": 0}).status_code == 422
    assert client.post(f"/api/videos/{vid}/approve", json=moved | {"places": {"hud": [2, 0]}}).status_code == 422
    moved |= {"places": {"subtitles": [0.5, 0.1], "note": [0.5, 0.9]}, "note": " hello \n there "}
    assert client.post(f"/api/videos/{vid}/approve", json=moved).status_code == 200
    work()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "ready", v["error"]
    assert (v["tag_x"], v["tag_y"]) == (1, 0) and v["places"] == {"subtitles": [0.5, 0.1], "note": [0.5, 0.9]}
    assert v["note"] == "hello \n there"

    def corner(path, width):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", str(path), "-frames:v", "1", "-vf",
                              f"scale={width}:-2", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                             capture_output=True, check=True).stdout
        img = np.frombuffer(raw, np.uint8).reshape(-1, width)
        return img[20:35, -100:-20].mean(), img[20:35, 20:100].mean()

    right, left = corner(get_config().data / "videos" / v["output"], 540)
    assert right < left * 0.85  # the shade behind the tag darkens the paper in the top right corner

"""The @handle that can be moved over the picture and the code."""

import subprocess

import numpy as np
import pytest

from asciivid import compose, layout, styles
from asciivid.config import Config, get_config, save_overrides
from asciivid.db import Job, session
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
    moved = choice | {"tag_x": 1, "tag_y": 0}
    assert client.post(f"/api/videos/{vid}/preview", json=moved).json()["file"] == name  # the same preview still fits

    assert client.post(f"/api/videos/{vid}/approve", json=choice | {"tag_x": 0.5}).status_code == 422
    assert client.post(f"/api/videos/{vid}/approve", json=choice | {"tag_x": 2, "tag_y": 0}).status_code == 422
    assert client.post(f"/api/videos/{vid}/approve", json=moved).status_code == 200
    work()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "ready", v["error"]
    assert (v["tag_x"], v["tag_y"]) == (1, 0)

    def corner(path, width):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", str(path), "-frames:v", "1", "-vf",
                              f"scale={width}:-2", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                             capture_output=True, check=True).stdout
        img = np.frombuffer(raw, np.uint8).reshape(-1, width)
        return img[20:35, -100:-20].mean(), img[20:35, 20:100].mean()

    right, left = corner(get_config().data / "videos" / v["output"], 540)
    assert right < left * 0.85  # the shade behind the tag darkens the paper in the top right corner

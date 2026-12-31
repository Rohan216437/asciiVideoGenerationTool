"""Generated objects: looking them up, building them step by step, and a video made of one."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from asciivid import objects, styles
from asciivid.config import get_config, save_overrides
from asciivid.db import work_dir
from asciivid.errors import MediaError
from asciivid.media import probe
from asciivid.objects import Wanted, find, look_up
from asciivid.render.ascii import AsciiRenderer
from asciivid.render.scene import NAMES, RAMPS, Scene
from tests.test_app import client, work  # noqa: F401
from tests.test_ascii import frame

RAMPS_INDEX = {n: i for i, n in enumerate(NAMES)}


@pytest.mark.parametrize("text, label, kind", [
    ("Christmas tree", "Christmas tree", "recipe"), ("a big XMAS TREE", "Christmas tree", "recipe"),
    ("guitar", "Guitar", "emoji"), ("my red cars", "Car", "emoji"), ("elephants", "Elephant", "emoji")])
def test_look_up(text, label, kind):
    assert look_up(text) == {"label": label, "kind": kind}


def test_objects_stand_together():
    assert look_up("rose, tulips and lily") == {"label": "Rose, Tulips and Lily", "kind": "group"}
    assert look_up("guitar & blorbo") is None and look_up("a, b, c, d, e") is None
    group = find(Wanted("rose + christmas tree"))
    assert group.steps[0].startswith("rose ") and group.steps[-1].startswith("christmas tree ") and group.credit
    s, alone = scene("rose and christmas tree"), scene("christmas tree")
    assert s.snow and s.counter == alone.counter  # the tree's lights and snow still come with it
    with pytest.raises(MediaError, match="At most"):
        find(Wanted("guitar, pizza, car, rose, tree"))


def test_a_prompt_after_the_colon_asks_for_a_scene(monkeypatch):
    text = "spaceship : moving into the space universe"
    assert look_up(text) == {"label": "Rocket", "kind": "recipe", "prompt": "moving into the space universe"}
    assert find(Wanted(text, scene="flight")).scene == "flight" and find(Wanted(text)).label == "Rocket"

    def offline(prompt, model):
        raise ConnectionError("no network in tests")

    monkeypatch.setattr(objects, "_ask_gemini", offline)  # keywords stand in
    assert objects.pick_scene("moving into the space universe") == "flight"
    assert objects.pick_scene("standing in a quiet garden") == "" == objects.pick_scene("")
    monkeypatch.setattr(objects, "_ask_gemini", lambda prompt, model: "flight")
    assert objects.pick_scene("zooming off to the andromeda") == "flight"


def test_flight_through_space():
    s, still = scene("rocket", scene="flight"), scene("rocket")
    style = styles.presets()["starlight"]
    before = s.draw(frame(style, t=s.done - 1)).ramp
    assert (before == still.draw(frame(style, t=s.done - 1)).ramp).all()  # the build is the same
    after = s.draw(frame(style, t=s.done + 4)).ramp
    assert not (after == RAMPS_INDEX["ground"]).any() and (after == RAMPS_INDEX["ray"]).sum() > 40
    assert (after > RAMPS_INDEX["ground"]).sum() > 200 and "warp" in s.stats(s.done + 4)


def test_unknown_words_are_refused():
    assert look_up("blorbo") is None and look_up("  ") is None
    with pytest.raises(MediaError, match="blorbo"):
        find(Wanted("blorbo"))


def scene(text="christmas tree", seconds=20.0, **kw):
    return Scene(find(Wanted(text, **kw)), 80, 44, 1.75, seconds, np.arange(0, 20, 0.5), 120, 1, 2, 36)


@pytest.mark.parametrize("text", [r["words"][0] for r in objects.recipes().values()] + ["guitar"]
                         + sorted({p.stem.replace("-", " ") for p in objects.models().values()})
                         + ["rose, tulips and lily", "guitar and pizza"])
def test_every_object_grows_and_stays_in_its_place(text):
    s = scene(text)
    style = styles.presets()["starlight"]

    def cells(t):
        ramp = s.draw(frame(style, t=t)).ramp
        ramp[s.caption_row - 1 :] = -1
        return ramp >= 2  # no sky, no ground

    counts = [cells(t).sum() for t in (0, s.done * 0.3, s.done + 1)]
    assert counts[0] == 0 < counts[1] < counts[2]
    for t in np.linspace(s.done + 1, s.done + 14, 6):
        rows, cols = np.nonzero(cells(t))
        assert 0 <= rows.min() and rows.max() <= 38 and cols.min() > 1 and cols.max() < 78


def test_tree_steps_lights_and_caption():
    s = scene()
    assert s.names == ["trunk", "branches", "garland", "lights", "baubles", "presents", "star"]
    assert all(min(abs(e % 0.5), 0.5 - abs(e % 0.5)) < 1e-6 for e in s.edges[1:-1])  # on the beat
    assert "lights   0" in s.stats(0) and "lights 170" in s.stats(s.done)
    f = frame(styles.presets()["starlight"], t=19.5)
    typed = s.draw(f).fixed[s.caption_row]
    assert "".join(s.caption_glyphs[i] for i in typed if i >= 0).startswith("MERRYCHRISTMAS20")
    assert (s.draw(f).level == s.draw(f).level).all() and (scene().draw(f).ramp == s.draw(f).ramp).all()


@pytest.mark.parametrize("name", list(styles.presets()))
def test_every_style_can_draw_an_object(name):
    style = styles.resolve(name, 1)
    extra = "".join(dict.fromkeys("".join(RAMPS.values()) + "HI"))
    r = AsciiRenderer(style, 320, 300, letters="some words", extra=extra)
    s = Scene(find(Wanted("christmas tree", caption="hi")), r.grid.cols, r.grid.rows, r.grid.aspect, 10, np.array([]),
              120, 1, 2, r.grid.rows - 8)
    cells = r.scene_cells(s, frame(style, t=9))
    img = r.compose(cells)
    assert img.shape == (300, 320, 3) and img.std() > 8 and cells.chars.max() < len(r.atlas.masks)


def test_image_is_cut_out(tmp_path):
    im = Image.new("RGB", (200, 160), "#dddddd")
    ImageDraw.Draw(im).ellipse((50, 30, 150, 130), fill="#d02020")
    im.save(tmp_path / "a.png")
    objects.save_image(tmp_path / "a.png", tmp_path / "out.png")
    px = np.asarray(Image.open(tmp_path / "out.png"))
    assert px.shape[:2] == pytest.approx((101, 101), abs=4)
    assert px[2, 2, 3] == 0 and px[50, 50, 3] == 255
    (tmp_path / "b.png").write_text("no image")
    with pytest.raises(MediaError, match="could not be read"):
        objects.save_image(tmp_path / "b.png", tmp_path / "out.png")


def test_object_video_from_start_to_finish(client, song, tmp_path):  # noqa: F811
    def create(**form):
        return client.post("/api/videos", data={"lyrics": song.lrc(), "title": "Letters"} | form,
                           files={"file": ("demo.mp4", song.video.read_bytes())})

    assert create(object_text="blorbo").status_code == 422
    assert create(object_text="guitar", song_url="https://a.example/x").status_code == 422
    assert client.get("/api/videos/objects", params={"q": "guitar"}).json()["found"]["label"] == "Guitar"

    v = create(object_text="christmas tree").json()
    vid = v["id"]
    assert v["has_object"] and not v["own_song"]
    work()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "awaiting_clip", v["error"]
    assert v["suggestions"][0]["style"] == "starlight" and all(x["file"] for x in v["suggestions"])
    assert not list(work_dir(vid).glob("source.*"))  # the video was only heard
    clip = client.get(f"/api/videos/{vid}/clip").json()
    assert clip["words"]["lines"] and not clip["has_video"]

    save_overrides({"clip": {"min_length": 8}})
    start = clip["candidates"][0]["start"]
    choice = {"start": start, "end": start + 8, "style": "starlight", "seed": 1, "lyrics_mode": "in_code"}
    script = client.post(f"/api/videos/{vid}/script", json=choice).json()["script"]
    assert 'scene.add("garland")' in script and "CROP" not in script
    assert client.put(f"/api/videos/{vid}/code", json={"real": True}).json()["real_code"]
    real = client.post(f"/api/videos/{vid}/script", json=choice).json()["script"]
    assert "def _object(" in real and 'scene.add("garland")' not in real
    assert not client.put(f"/api/videos/{vid}/code", json={"real": False}).json()["real_code"]
    first = client.post(f"/api/videos/{vid}/preview", json=choice).json()["job"]
    work()
    assert client.put(f"/api/videos/{vid}/fly-in", json={"on": True}).json()["fly_in"]
    assert "job" in client.post(f"/api/videos/{vid}/preview", json=choice).json()  # a new picture, not the old file
    work()
    assert not client.put(f"/api/videos/{vid}/fly-in", json={"on": False}).json()["fly_in"]
    r = client.put(f"/api/videos/{vid}/object", json={"text": "guitar : flying through space", "caption": "hello"})
    assert r.status_code == 200 and r.json()["object_scene"] == "flight"
    r = client.put(f"/api/videos/{vid}/object", json={"text": "guitar", "caption": "hello"})
    assert r.status_code == 200 and r.json()["object_text"] == "guitar" and r.json()["object_scene"] == ""
    work()
    again = client.post(f"/api/videos/{vid}/preview", json=choice).json()
    assert again["file"] is None and again["job"] != first  # another object, another preview
    assert client.put(f"/api/videos/{vid}/object", json={"text": "blorbo"}).status_code == 422

    assert client.post(f"/api/videos/{vid}/approve", json=choice).status_code == 200
    work()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "ready", v["error"]
    out = probe(get_config().data / "videos" / v["output"])
    assert (out.width, out.height) == (1080, 1920) and out.has_audio and out.duration == pytest.approx(8, abs=0.15)
    assert client.post(f"/api/videos/{vid}/reopen").status_code == 200  # the song is still there
    work()
    assert client.get(f"/api/videos/{vid}").json()["status"] == "awaiting_clip"


def test_object_video_from_an_image_and_a_plain_song(client, song, tmp_path):  # noqa: F811
    Image.new("RGBA", (60, 60), "#40a0ff").save(tmp_path / "x.png")
    wav = song.video.parent / "demo.wav"
    r = client.post("/api/videos", data={"lyrics": song.lrc()}, files={
        "file": ("Band - Song.wav", wav.read_bytes()), "object_image": ("x.png", (tmp_path / "x.png").read_bytes())})
    assert r.status_code == 200, r.text
    assert (r.json()["title"], r.json()["object_image"]) == ("Song", "object.png")
    work()
    assert client.get(f"/api/videos/{r.json()['id']}").json()["status"] == "awaiting_clip"

"""Word art: a generated object written with phrases, and a video made of one."""

import numpy as np
import pytest

from asciivid import styles
from asciivid.config import get_config, save_overrides
from asciivid.media import probe
from asciivid.objects import Wanted, find
from asciivid.render import wordart
from asciivid.render.ascii import AsciiRenderer
from asciivid.render.scene import RAMPS, Scene
from tests.test_app import client, work  # noqa: F401
from tests.test_ascii import frame


def test_phrases():
    lines = ["Love me (Love me)", "Oh baby, love me", "one two three four five six seven"]
    assert wordart.phrases("lyrics", "", lines, "Song") == [
        "Love me", "Oh baby", "one two three", "four five six", "seven"]
    assert wordart.phrases("lyrics", "", [], "Song") == ["Song"]
    assert wordart.phrases("own", "  je t'aime \n\nI love you\nje t'aime", [], "") == ["je t'aime", "I love you"]
    assert len(wordart.phrases("love", "", [], "")) > 100


def test_stream():
    for hard in ("أحبك", "ฉันรักคุณ", "我爱你", "사랑해요"):  # joined, stacked or twice as wide as a cell
        assert wordart.drawable(hard) is None
    assert wordart.drawable("אני") == "ינא"  # right to left
    assert wordart.stream(["I love you", "我爱你", "Te amo"]) == "I love you · Te amo · "
    assert wordart.stream([]) == "love · "


def test_object_is_written_with_the_words():
    style = styles.resolve("starlight", 1)
    words = wordart.stream(["I love you", "Te amo"])
    r = AsciiRenderer(style, 400, 600, wordart.WORD_COLUMNS, extra="".join(RAMPS.values()), words=words)
    s = Scene(find(Wanted("flower")), r.grid.cols, r.grid.rows, r.grid.aspect, 10, np.array([]), 120, 1, 2,
              r.grid.rows - 8)
    assert s.found.kind == "model"
    written = {r.extra[c] for c in words}
    first, later = (r.scene_cells(s, frame(style, t=t)).chars for t in (12.0, 12.5))
    on = s.draw(frame(style, t=12.0)).ramp >= 2  # the object, without sky and ground
    assert on.sum() > 200 and set(np.unique(first[on])) <= written
    assert (first[on] != later[on]).any()  # the text drifts


def test_word_art_video(client, song):  # noqa: F811
    def create(**form):
        return client.post("/api/videos", data={"lyrics": song.lrc(), "title": "Letters"} | form,
                           files={"file": ("demo.mp4", song.video.read_bytes())})

    assert create(word_art="love").status_code == 422  # no object to write on
    assert create(object_text="flower", word_art="own").status_code == 422  # no words
    v = create(object_text="flower", word_art="lyrics").json()
    assert (v["word_art"], v["lyrics_mode"]) == ("lyrics", "full_ascii")
    work()
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "awaiting_clip", v["error"]
    assert len(v["suggestions"]) == 1 and v["suggestions"][0]["file"]

    save_overrides({"clip": {"min_length": 8}})
    start = client.get(f"/api/videos/{v['id']}/clip").json()["candidates"][0]["start"]
    choice = {"start": start, "end": start + 8, "style": "starlight", "seed": 1, "lyrics_mode": "full_ascii"}
    assert client.post(f"/api/videos/{v['id']}/approve", json=choice).status_code == 200
    work()
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "ready", v["error"]
    out = probe(get_config().data / "videos" / v["output"])
    assert (out.width, out.height) == (1080, 1920) and out.duration == pytest.approx(8, abs=0.15)
    assert '"Rose" by vinish.dev' in client.get(f"/api/videos/{v['id']}/caption").json()["caption"]  # CC BY credit


def test_sung_line_as_a_subtitle():
    from asciivid.data import Line, Word
    line = Line("hello there", [Word("hello", 1.0, 1.4), Word("there", 1.5, 2.0)])
    cap = wordart.Caption([line], 540, 26, 800, shade=True)
    bright = np.full((960, 540, 3), 200, np.uint8)
    before, during = bright.copy(), bright.copy()
    cap.draw(before, 0.2)
    cap.draw(during, 1.6)
    band = during[800 - cap.lh : 800]
    assert (before == 200).all() and (band < 120).any() and (band > 240).any()  # dark band, white letters
    cap.x, cap.pad = 0.0, 20  # moved to the left edge
    cap.draw(left := bright.copy(), 1.6)
    xs = np.nonzero((left[800 - cap.lh : 800] > 240).any(axis=(0, 2)))[0]
    assert 20 <= xs.min() < 40 and xs.max() < 300

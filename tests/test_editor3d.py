"""The lyrics typed in a 3D code editor: the code rules, the picture, and the way through the web API."""

import json
import random
import subprocess
from fractions import Fraction

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlmodel import select

from asciivid import align, editor_code, lyrics, separate, styles
from asciivid.api.app import app
from asciivid.compose import Clip
from asciivid.config import get_config
from asciivid.data import Analysis, Line, SongWords, Word, write_json
from asciivid.db import Job, Video, session
from asciivid.jobs import Runner, claim, project_for
from asciivid.render.editor3d import Editor3D

LINES = ["We were running, running out of time", "I'm still awake", "Hold on", 'she said "no" to me', "तुम ही हो अब",
         "24 hours"]


def sung(texts, start=1.0, gap=0.5, pace=0.3):
    out, t = [], start
    for text in texts:
        words = [Word(w, t + pace * k, t + pace * (k + 0.85)) for k, w in enumerate(text.split())]
        out.append(Line(text, words))
        t = words[-1].end + gap
    return out


def editor(look="editor-midnight", seed=1, frames=None, texts=LINES, scale=0.25, pace=0.3, **extra):
    lines = sung(texts, pace=pace)
    length = lines[-1].end + 4
    an = Analysis(length, 120, list(np.arange(0, length, 0.5)), list(np.arange(0, length, 2)), 0.1, [], [], [], [])
    clip = Clip(None, (2, 2), Fraction(30), None, 0, length, SongWords(lines), an, styles.resolve(look, seed), "",
                "Out of Time", editor=True, **extra)
    return Editor3D(clip, get_config(), scale, frames)


@pytest.mark.parametrize("text", LINES)
def test_every_sung_word_is_in_the_code(text):
    words = sung([text])[0].words
    for seed in range(12):
        pieces = editor_code.line_of(words, random.Random(seed))
        assert [p.word for p in pieces if p.word] == words
        code = "".join(p.text for p in pieces)
        assert code.count("(") == code.count(")") and code.count('"') % 2 == 0 and code.endswith(";")


def test_breaks_and_the_end_get_their_own_lines():
    lines = sung(["Hold on"], start=9.0)
    code = [x.text for x in editor_code.write(lines, "Don't Stop", "me", 1, 12.0)]
    assert code == ["async function dontStop() {", "  await music(9);", "  Hold.on();", "}", 'follow("@me");']
    assert editor_code.camel("तुम ही हो").isidentifier() and editor_code.camel("99 !!").isidentifier()


def test_a_frame_depends_only_on_its_number():
    whole, part = editor(), editor(frames=60)
    a = whole.paint(None, whole.frame(45))
    whole.paint(None, whole.frame(200))
    assert a.shape == (480, 270, 3) and np.array_equal(a, part.paint(None, part.frame(45)))


def test_words_appear_when_they_are_sung():
    e = editor(show_tag=False)
    line = e.text[1]
    start, _, x0, x1 = line.words[3]
    assert line.cursor(start - 0.05) <= x0 + 1
    assert line.cursor(start + 0.35) >= x1 - 1
    strip, box = e._typed(line, start - 0.05)
    assert not strip[:, round(x0) + e.pad + 3 :, 3].any()
    _, box = e._typed(line, start + 0.15)
    assert box and box[0] == x0


@pytest.mark.parametrize("pace", [0.17, 0.3, 0.6])
def test_the_sung_word_stays_in_the_picture(pace):
    e = editor(texts=["We were running out of time and nobody noticed", "So leave the window open for the rain"] * 3,
               pace=pace)
    for k, line in enumerate(e.text):
        for start, _, _, x1 in line.words if line.line.typed and line.line.end < e.clip.length - 3 else []:
            for wait in (0.1, 0.2):
                x, y = e._at(e.matrix(round((start + wait) * 30)), [(x1 / e.size, (k + 0.5) * 1.72)])[0]
                assert 0.2 < x / e.L.W < 0.85 and 0.3 < y / e.L.H < 0.7, (line.line.text, start, x / e.L.W)


def test_looks_differ_and_are_only_for_the_editor():
    pictures = {n: editor(n).paint(None, editor(n).frame(60)).tobytes() for n in styles.editor_looks()}
    assert len(set(pictures.values())) == len(pictures) >= 5
    assert not set(styles.editor_looks()) & set(styles.presets())
    cfg = get_config().styles
    assert set(styles.choose(cfg, [], count=3, editor=True)) <= set(styles.editor_looks())
    e = editor()
    assert 0 < e.cover_time() < e.clip.length


def work():
    with session() as s:
        while job := claim(s):
            Runner(job.id).run()
        return [(j.kind, j.status, j.error) for j in s.exec(select(Job))]


def test_from_a_song_to_a_video_without_any_model(data, song, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("a model was used")

    for module, name in ((separate, "_demucs"), (align, "forced"), (lyrics, "transcribe")):
        monkeypatch.setattr(module, name, forbidden)
    from asciivid.config import save_overrides

    save_overrides({"separate": {"enabled": True}, "align": {"enabled": True}, "lyrics": {"use_lrclib": False},
                    "styles": {"preview_scale": 0.15, "preview_seconds": 0.5}, "output": {"fps": 12}})
    client = TestClient(app)
    folder = song.video.parent
    assert client.get("/api/videos/editor/editor-rose.jpg").headers["content-type"] == "image/jpeg"
    assert client.get("/api/videos/editor/ice.jpg").status_code == 404
    assert {s["name"] for s in client.get("/api/styles?editor=true").json()} == set(styles.editor_looks())

    form = {"editor": "true", "no_ai": "true", "style": "editor-rose", "title": "Letters", "lyrics": song.lrc()}
    with (folder / "demo.wav").open("rb") as f:
        wrong = client.post("/api/videos", data=form | {"style": "ice"}, files={"file": ("a.wav", f, "audio/wav")})
    assert wrong.status_code == 422
    with (folder / "demo.wav").open("rb") as f:
        v = client.post("/api/videos", data=form, files={"file": ("a.wav", f, "audio/wav")}).json()
    assert v["editor"] and v["no_ai"] and v["only_song"]
    assert all(status == "done" for _, status, _ in work()), work()
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "awaiting_clip" and v["warnings"] == []
    assert not json.loads((data / "work" / str(v["id"]) / "lyrics.json").read_text())["words"]
    assert v["suggestions"][0]["style"] == "editor-rose" and all(s["file"] for s in v["suggestions"])

    pick = {"start": 20, "end": 50, "style": "editor-rose", "seed": 3, "lyrics_mode": "full_ascii"}
    assert client.post(f"/api/videos/{v['id']}/preview", json=pick).json()["job"]
    assert client.post(f"/api/videos/{v['id']}/approve", json=pick | {"style": "ice"}).status_code == 422
    assert client.post(f"/api/videos/{v['id']}/approve", json=pick).status_code == 200
    work()
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "ready", v["error"]
    out = data / "videos" / v["output"]
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height", "-of",
                            "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout
    assert "1080,1920" in probe and "audio" in probe
    assert client.get(f"/api/videos/{v['id']}/cover.jpg").status_code == 200
    assert "typed as code" in client.get(f"/api/videos/{v['id']}/caption").json()["caption"]
    assert client.post(f"/api/videos/{v['id']}/reopen").status_code == 200


def test_a_song_prepared_without_ai_can_be_timed_by_listening(data):
    with session() as s:
        v = Video(source="song.mp3", editor=True, no_ai=True, status="awaiting_clip")
        s.add(v)
        s.commit()
        path = f"/api/videos/{v.id}/listen"
        project = project_for(v)
    write_json(project.path("stages.json"), {k: {} for k in ("song", "audio", "separate", "align")})
    client = TestClient(app)
    out = client.put(path).json()
    assert out["no_ai"] is False and out["status"] == "queued"
    assert set(project.stages) == {"song", "audio"}
    assert client.put(path).status_code == 409

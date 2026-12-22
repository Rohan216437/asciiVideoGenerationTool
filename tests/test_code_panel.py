import ast

import numpy as np
import pytest

from asciivid import codegen, script, styles, timeline
from asciivid.codegen import ScriptSpec, build_script, wrap
from asciivid.config import Config
from asciivid.data import Line, Word
from asciivid.text import norm_word, snake


def lyric(text: str, start: float, step: float = 0.35) -> Line:
    return Line(text, [Word(w, start + i * step, start + i * step + step * 0.9) for i, w in enumerate(text.split())])


LINES = [
    lyric("light me up in letters", 0.3), lyric("line by line we glow", 2.6),
    lyric("a very long line that can not possibly fit next to any code and has to wrap twice over", 5.0, 0.3),
    lyric("light me up in letters", 14.0),  # repeated, after an instrumental gap
    lyric("don't stop, it's \"quoted\" # and odd", 17.0), lyric("the last one", 20.2),
]


def spec(**kw) -> ScriptSpec:
    base = dict(title="No Surprises", artist="X", lines=LINES, style=styles.resolve("neon-pink-blue", 3), seed=3,
                clip=(62.4, 92.4), crop=(140, 0, 1060, 803), columns=140, tempo=120.0,
                beats=[0.5 * i for i in range(60)], fps=30, endcard=3.0, max_cols=58)
    return ScriptSpec(**(base | kw))


def compact(text: str) -> str:
    return " ".join(norm_word(w) for w in text.split() if norm_word(w))


@pytest.mark.parametrize("preset", list(styles.presets()))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_script_is_valid_python_and_holds_every_lyric(preset, seed):
    text = build_script(spec(style=styles.resolve(preset, seed), seed=seed))
    tree = ast.parse(text)
    names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert names[0] == "no_surprises"
    assert {"sample", "smooth", "setup", "frame"} <= set(names)
    rows, missing = script.map_lyrics(script.parse(text), LINES)
    assert missing == []
    for i, line in enumerate(LINES):
        found = [w.text for r in rows if r.lyric == i for w, _, _ in r.words]
        assert compact(" ".join(found)) == compact(line.text)


def test_constants_come_from_the_job():
    text = build_script(spec())
    for part in ("DURATION = 30.0", "CROP = (140, 0, 1060, 803)", "BPM = 120.0", "COLS = 140",
                 'PALETTE = "neon-pink-blue"', "CLIP = (62.4, 92.4)", "from asciivid import Frame, layout as L"):
        assert part in text


def test_lines_fit_the_panel():
    for seed in range(6):
        text = build_script(spec(seed=seed, title="A title that is much longer than most song titles ever are"))
        assert max(map(len, text.splitlines())) <= 58


def test_same_seed_same_script_different_seed_different_script():
    assert build_script(spec()) == build_script(spec())
    assert build_script(spec(seed=1)) != build_script(spec(seed=2))


@pytest.mark.parametrize("obj", [None, "christmas tree", "lily", "guitar, rose"])
def test_real_code_holds_every_lyric_and_fits(obj):
    from asciivid.objects import Wanted, find
    code = codegen.real_script(spec(object=find(Wanted(obj)) if obj else None))
    lines = script.parse(code)
    assert max(len(c.text) for c in lines) <= 58
    assert script.map_lyrics(lines, LINES)[1] == []  # every lyric is found
    assert "def " in code and ("scene_cells" in code) == bool(obj)


def test_code_only_has_no_lyrics():
    text = build_script(spec(lyrics_mode="code_only"))
    assert "letters" not in text.split("def sample")[0].split("def no_surprises")[1].replace("through=letters", "")
    assert "light me up" not in text


@pytest.mark.parametrize("title,expected", [
    ("No Surprises", "no_surprises"), ("99 Problems!", "song_99_problems"), ("Don't Stop", "dont_stop"),
    ("class", "song_class"), ("Beyoncé – Déjà Vu", "beyonce_deja_vu"), ("???", "song"),
])
def test_function_names(title, expected):
    name = snake(title)
    assert name == expected and name.isidentifier()


def test_non_latin_titles_still_give_a_name():
    assert snake("तुम ही हो").isidentifier() and snake("夜に駆ける").isascii()


def built(lines=LINES, tempo=120.0, length=30.0, endcard=3.0, **kw):
    beats = np.arange(0, length, 60 / tempo)
    text = build_script(spec(lines=lines, tempo=tempo, beats=list(beats), clip=(62.4, 62.4 + length),
                             endcard=endcard, **kw))
    code = script.parse(text)
    rows, missing = script.map_lyrics(code, lines)
    assert not missing
    tl = timeline.build(code, rows, beats, tempo, length, endcard, script.lyric_function_range(code)[0])
    return code, rows, tl


@pytest.mark.parametrize("tempo", [64, 89, 120, 174])
@pytest.mark.parametrize("seed", [1, 5, 9])
def test_bar_is_on_the_lyric_line_at_every_word_start(tempo, seed):
    _, rows, tl = built(tempo=tempo, seed=seed)
    for r in rows:
        for word, _, _ in r.words:
            assert tl.line_at(word.start) == r.line, word
            assert tl.position(np.array([word.start]))[0] == pytest.approx(r.line, abs=1e-6)


@pytest.mark.parametrize("tempo", [64, 120, 174])
def test_bar_never_moves_backwards_before_the_end_card(tempo):
    _, _, tl = built(tempo=tempo)
    pos = tl.position(np.arange(0, 27.0, 1 / 60))
    assert np.all(np.diff(pos) >= -1e-9)


def test_bar_starts_at_the_imports_and_reaches_the_end_card_line():
    code, _, tl = built()
    assert tl.line_at(0) == 0 and code[0].text.startswith("import")
    assert tl.line_at(27.0 + 0.2) == len(code) + 1


def test_bar_walks_through_code_during_gaps():
    """Between 10 s and 14 s nobody sings: the bar should step roughly once per beat."""
    code, rows, tl = built()
    lyric_lines = {r.line for r in rows}
    visited = {tl.line_at(t) for t in np.arange(10.6, 13.2, 0.05)}
    assert len(visited - lyric_lines) >= 4
    assert all(code[i].text.strip() for i in visited)  # never rests on an empty line


def test_bar_arrives_about_one_beat_early():
    _, rows, tl = built()
    fourth = next(r for r in rows if r.lyric == 3)
    arrival = next(s.t for s in tl.steps if s.line == fourth.line)
    assert 13.4 <= arrival <= 13.6


def test_slow_songs_step_on_half_beats():
    assert len(timeline.step_times(np.arange(0, 10, 0.75), 80, 10)) > 1.8 * len(np.arange(0, 10, 0.75))
    assert len(timeline.step_times(np.arange(0, 10, 0.5), 120, 10)) == 20


def test_moves_are_eased_not_jumps():
    _, rows, tl = built()
    i, step = next((i, s) for i, s in enumerate(tl.steps) if s.kind == "lyric" and s.ease > 0.1)
    before = tl.steps[i - 1].line
    x = tl.position(np.array([step.t - step.ease, step.t - step.ease / 2, step.t]))
    assert list(x) == pytest.approx([before, (before + step.line) / 2, step.line])


def test_overlapping_singers_do_not_break_the_order():
    lines = [lyric("one two three", 1.0, 0.5), lyric("four five", 2.2, 0.3), lyric("six", 2.85)]
    _, rows, tl = built(lines=lines)
    for r in rows:
        assert tl.line_at(r.words[0][0].start) == r.line


def test_code_only_steps_through_the_file():
    text = build_script(spec(lyrics_mode="code_only"))
    code = script.parse(text)
    tl = timeline.build(code, [], np.arange(0, 30, 0.5), 120, 30, 3, script.lyric_function_range(code)[0])
    pos = tl.position(np.arange(0, 27, 0.1))
    assert np.all(np.diff(pos) >= 0) and pos[-1] > len(code) * 0.8


def test_an_edited_script_still_finds_its_lyrics():
    text = build_script(spec()).replace("# line by line we glow", "# line by line we grow!")
    text = text.replace("def no_surprises", "x = 1\n\n\ndef renamed")
    rows, missing = script.map_lyrics(script.parse(text), LINES)
    assert missing == []
    gone = "\n".join(x for x in text.splitlines() if "the last one" not in x)
    rows, missing = script.map_lyrics(script.parse(gone), LINES)
    assert missing == ["the last one"] and {r.lyric for r in rows} == {0, 1, 2, 3, 4}


def test_wrap_counts_wide_characters_double():
    assert wrap("夜に 駆ける 夜に", 8) == ["夜に", "駆ける", "夜に"]
    assert codegen.width("दिल") <= 3


def test_panel_renders_and_lights_words(tmp_path):
    from asciivid import layout
    from asciivid.render.codepanel import CodePanel
    from tests.test_ascii import frame

    cfg = Config()
    style = styles.resolve("neon-pink-blue", 3)
    code, rows, tl = built()
    panel = CodePanel(cfg.code_panel, layout.build(cfg, 0.5), style, code, rows, tl, 30, 900, "me.and_you")

    def shot(t):
        return panel.render(frame(style, index=int(t * 30), t=t))

    dark, lit = (panel._lyrics(rows[1].line, t, np.array([255.0, 90, 170], np.float32))[0] for t in (2.0, 4.5))
    assert lit.sum() > dark.sum() * 1.5
    assert shot(3).shape == (430, 540, 3)
    early, late = shot(27.1).astype(int), shot(29.5).astype(int)
    green = (late[..., 1] > 150) & (late[..., 0] < 120)
    assert green.sum() > 50 and ((early[..., 1] > 150) & (early[..., 0] < 120)).sum() < green.sum() / 4


@pytest.fixture
def claude(monkeypatch):
    """A stand-in for the Claude API on localhost. Yields (requests seen, reply to send)."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen, reply = [], {"text": "", "status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(reply["status"])
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            message = {"id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
                       "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}
            for event in (
                {"type": "message_start", "message": message},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": reply["text"]}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                 "usage": {"output_tokens": 5}},
                {"type": "message_stop"},
            ):
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    yield seen, reply
    server.shutdown()


def test_llm_statements_are_checked_before_use(claude):
    import json

    pytest.importorskip("anthropic")
    seen, reply = claude
    given = ["lamp.spell(names)", "rows.glow(", "import os; os.system('x')\n", "a" * 60, "ok.fine()", "end.come(soon)"]
    reply["text"] = json.dumps({"statements": given})
    s = spec()
    s.statements = codegen.llm_statements(s, Config().code_panel)
    assert s.statements[0] == "lamp.spell(names)" and s.statements[1] == "" and s.statements[3] == ""
    assert seen[0]["model"] == "claude-opus-5-5" and "light me up in letters" in seen[0]["messages"][0]["content"]
    text = build_script(s)
    assert "lamp.spell(names)" in text and "rows.glow(" not in text
    assert script.map_lyrics(script.parse(text), LINES)[1] == []


def test_llm_problems_fall_back_to_templates(claude):
    pytest.importorskip("anthropic")
    _, reply = claude
    reply["text"] = "sorry, no"
    assert codegen.llm_statements(spec(), Config().code_panel) == []
    reply["status"] = 400
    assert codegen.llm_statements(spec(), Config().code_panel) == []

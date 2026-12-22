"""Writes the Python-looking script shown in the code panel. It is displayed, never executed."""

from __future__ import annotations

import ast
import inspect
import io
import logging
import random
import textwrap
import tokenize
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from . import timeline
from .config import ROOT, CodePanelCfg
from .data import Line
from .objects import Found
from .styles import Style
from .text import snake

log = logging.getLogger(__name__)
TEMPLATES = ROOT / "templates"


@dataclass
class ScriptSpec:
    title: str
    artist: str
    lines: list[Line]  # the clip's lyric lines, times relative to the clip start
    style: Style
    seed: int
    clip: tuple[float, float]
    crop: tuple[int, int, int, int]
    columns: int
    tempo: float
    beats: list[float]  # relative to the clip start
    fps: float
    endcard: float
    max_cols: int = 58
    lyrics_mode: str = "in_code"
    object: Found | None = None  # the picture is this, built up step by step, and the code says so
    statements: list[str] = field(default_factory=list)  # one per lyric line, from the LLM


def width(text: str) -> int:
    """Columns a text takes up; wide scripts count double, combining marks not at all."""
    return sum(
        0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text
    )


def wrap(text: str, limit: int) -> list[str]:
    out: list[str] = []
    for word in text.split():
        if out and width(out[-1]) + 1 + width(word) <= limit:
            out[-1] += " " + word
        else:
            out.append(word)
    return out


def with_note(code: str, note: str, max_cols: int) -> str:
    """`code  # note`, wrapping a long note onto aligned comment lines."""
    if not note:
        return code
    room = max_cols - width(code) - 4
    if room < 14:  # no space beside it: put the note above
        pad = code[: len(code) - len(code.lstrip())]
        return "\n".join([*(f"{pad}# {p}" for p in wrap(note, max_cols - len(pad) - 2)), code])
    parts = wrap(note, room)
    col = " " * (len(code) + 2)
    return "\n".join([f"{code}  # {parts[0]}", *(f"{col}# {p}" for p in parts[1:])])


class _Deck:
    """Deals from a shuffled list and only repeats once everything has been used."""

    def __init__(self, items: list, rng: random.Random) -> None:
        self.items, self.rng, self.pile = items, rng, []

    def draw(self, fits=lambda _: True):
        if not self.pile:
            self.pile = self.rng.sample(self.items, len(self.items))
        for i, item in enumerate(self.pile):
            if fits(item):
                return self.pile.pop(i)
        return None  # what is left does not fit here; keep it for a longer gap


def lyric_function(spec: ScriptSpec) -> str:
    bank = yaml.safe_load((TEMPLATES / "verbs" / f"{spec.style.verbs}.yaml").read_text("utf-8"))
    rng = random.Random(f"code:{spec.title}:{spec.seed}")
    loops, openers = _Deck(bank["loops"], rng), _Deck(bank["openers"], rng)
    statements, blocks = _Deck(bank["statements"], rng), _Deck(bank["blocks"], rng)
    pad = " " * 8
    body: list[str] = []

    def fill(n: int) -> None:
        """Exactly n code lines of pseudo-code."""
        while n > 0:
            if n >= 3 and rng.random() < 0.65:
                block = blocks.draw(lambda b, room=n: len(b) <= room)
                if block:
                    body.extend(pad + s for s in block)
                    n -= len(block)
                    continue
            if n >= 2 and rng.random() < 0.35:
                body.extend([pad + openers.draw(), pad + "    " + statements.draw()])
                n -= 2
                continue
            body.append(pad + statements.draw())
            n -= 1

    lines = spec.lines if spec.lyrics_mode == "in_code" else []
    steps = timeline.step_times(spec.beats, spec.tempo, spec.clip[1] - spec.clip[0] - spec.endcard)
    beat = 60 / max(spec.tempo, 40)
    prev = timeline.intro_time(lines[0].start) if lines else 0.0
    for n, line in enumerate(lines):
        fill(min(60, timeline.gap_steps(prev, line.start, steps, beat)))
        prev = line.end
        stmt = None
        if n < len(spec.statements) and spec.statements[n]:
            stmt = spec.statements[n]
        elif not body or rng.random() < 0.4:
            stmt = statements.draw()
        if stmt and len(pad) + width(stmt) + 4 + width(line.text) <= spec.max_cols:
            body.append(f"{pad}{stmt}  # {line.text}")
            continue
        if stmt and (not body or n < len(spec.statements)):
            body.append(pad + stmt)
        body.extend(f"{pad}# {part}" for part in wrap(line.text, spec.max_cols - len(pad) - 2))
    if not lines:
        fill(18)
    head = f"def {snake(spec.title)}():"
    note = "what the code panel reads (never run)"
    head = with_note(head, note if width(head) + 4 + width(note) <= spec.max_cols else "never run", spec.max_cols)
    return "\n".join([head, "    " + loops.draw(), *body])


def _effect_lines(style: Style) -> list[str]:
    """The ASCII mapping, matching the effects this style really uses."""
    out = [f"lum = np.clip(lum, 0, 1) ** {style.gamma:g}"]
    for name, text in {
        "pulse": "lum *= 1 + {a:g} * hit  # brighter on the beat",
        "density": "lum += {a:g} * hit  # denser letters",
        "shockwave": "lum += {a:g} * ctx.ring(t)  # rings on the bar",
        "rain": "lum += {a:g} * ctx.rain(t)  # falling light",
        "scanlines": "lum[::2] *= 1 - {a:g}  # old screen rows",
        "glitch": "rgb = ctx.tear(rgb, t)  # rows slip sideways",
        "chroma": "rgb = ctx.fringe(rgb, t)  # worn tape",
    }.items():
        if name in style.effects:
            out.append(text.format(a=round(style.effects[name].get("amount", 0.2), 2)))
    return out


def build_script(spec: ScriptSpec) -> str:
    length = spec.clip[1] - spec.clip[0]
    q = '"'
    constants = [
        ("DURATION", f"{length:.1f}", "seconds, start to finish"),
        ("FPS", f"{spec.fps:g}", "same as the video"),
        ("TAU", "2 * math.pi", ""),
        ("CROP", str(tuple(spec.crop)), "the part we keep"),
        ("BPM", f"{spec.tempo:.1f}", "one pulse per beat"),
        ("COLS", str(spec.columns), "letters per row"),
        ("PALETTE", f"{q}{spec.style.name}{q}", ""),
        ("CLIP", f"({spec.clip[0]:.1f}, {spec.clip[1]:.1f})", "the part of the song we use"),
    ]
    if spec.object:
        steps = spec.object.steps
        constants = [c for c in constants if c[0] != "CROP"] + [
            ("OBJECT", f"{q}{snake(spec.object.label)}{q}", "what the letters turn into"),
            ("STEPS", str(len(steps)), "one after another"),
        ]
    ramp = " .:-=+*#%@" if "{letters}" in spec.style.charset else spec.style.charset
    if width(ramp) > 34:
        ramp = ramp[:: max(1, len(ramp) // 24)]
    env = Environment(
        loader=FileSystemLoader(TEMPLATES / "code"), undefined=StrictUndefined,
        trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=False,
    )
    env.filters["note"] = lambda code, note: with_note(code, note, spec.max_cols)
    text = env.get_template("main.py.j2").render(
        constants=constants, lyric_function=lyric_function(spec), ramp=repr(ramp),
        steps=[snake(x) for x in spec.object.steps] if spec.object else [],
        glyph_size=round(1080 / spec.columns / 0.6), effect_lines=_effect_lines(spec.style),
    ).rstrip() + "\n"
    ast.parse(text)  # a template mistake should fail here, not look wrong in a finished video
    return text


def llm_statements(spec: ScriptSpec, cfg: CodePanelCfg) -> list[str]:
    """One pseudo-code statement per lyric line, written by Claude. Empty list on any problem."""
    if not spec.lines or spec.lyrics_mode != "in_code":
        return []
    try:
        import anthropic
        from pydantic import BaseModel

        class Statements(BaseModel):
            statements: list[str]

        listing = "\n".join(f"{i + 1}. {line.text}" for i, line in enumerate(spec.lines))
        with anthropic.Anthropic(timeout=90).beta.messages.stream(
            model=cfg.llm_model, max_tokens=16000, output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", output_format=Statements,
            messages=[{"role": "user", "content": (
                "These are consecutive lyric lines from a song. For each line write one short poetic "
                "Python statement that reflects its imagery, like `helmet.fill(water, slowly)` or "
                "`streets.shine(wet)`. Each must be a single valid Python expression statement, at most "
                f"30 characters, lowercase, in your own words without quoting the lyric.\n\n{listing}\n\n"
                f"Return exactly {len(spec.lines)} statements, in order."
            )}],
        ) as stream:
            message = stream.get_final_message()
        if message.stop_reason != "end_turn" or message.parsed_output is None:
            raise ValueError(f"stopped early: {message.stop_reason}")
        out = []
        for s in message.parsed_output.statements[: len(spec.lines)]:
            s = s.strip()
            try:
                ok = len(s) <= 40 and "\n" not in s and "#" not in s and bool(ast.parse(s).body)
            except SyntaxError:
                ok = False
            out.append(s if ok else "")
        return out
    except Exception as e:  # optional garnish: the template bank is always good enough
        log.warning("LLM pseudo-code unavailable, using templates: %s", e)
        return []


# -- the app's own code ---------------------------------------------------------------------------


def real_script(spec: ScriptSpec) -> str:
    """The real source of what drew this video, as it is in this app. The first function, the one that draws every
    frame, carries the lyrics as comments between its statements (its own comments are left out, so that only
    lyrics are there to be found). Long lines are folded to fit the panel."""
    from . import compose, model3d
    from .render.ascii import AsciiRenderer
    from .render.scene import Scene, lathe, relief

    if spec.object:
        funcs = [Scene._object, Scene._moved, Scene._camera, AsciiRenderer.scene_cells,
                 {"model": model3d.sample, "recipe": lathe}.get(spec.object.kind, relief)]
    else:
        funcs = [AsciiRenderer.to_cells, AsciiRenderer.compose, compose.crop_box]
    parts = []
    for i, fn in enumerate(funcs):
        code = textwrap.dedent(inspect.getsource(fn))
        if i == 0:
            code = _with_lyrics(code, spec.lines, spec.max_cols)
        where = Path(inspect.getfile(fn)).relative_to(ROOT).as_posix()
        parts.append(f"# {where}\n" + "\n".join(_fold(x, spec.max_cols) for x in code.rstrip().split("\n")))
    return "\n\n\n".join(parts) + "\n"


def _with_lyrics(code: str, lyrics: list[Line], max_cols: int) -> str:
    """The function without its comments, the lyric lines spread over the gaps before its statements."""
    comments = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type == tokenize.COMMENT]
    rows = code.split("\n")
    for t in reversed(comments):
        r, c = t.start[0] - 1, t.start[1]
        rows[r] = rows[r][:c].rstrip()
    rows = [r for r, was in zip(rows, code.split("\n"), strict=True) if r.strip() or not was.strip()]
    code = "\n".join(rows)
    fn = ast.parse(code).body[0]
    assert isinstance(fn, ast.FunctionDef)
    body = fn.body[1:] if isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant) else fn.body
    slots = [s.lineno - 1 for s in body] or [len(rows)]
    notes: dict[int, list[str]] = {}
    for k, line in enumerate(lyrics):
        at = slots[k * len(slots) // len(lyrics)]
        pad = " " * (len(rows[at]) - len(rows[at].lstrip())) if at < len(rows) else "    "
        notes.setdefault(at, []).extend(f"{pad}# {p}" for p in wrap(line.text, max_cols - len(pad) - 2))
    return "\n".join(x for i, row in enumerate(rows) for x in [*notes.get(i, []), row])


def _fold(line: str, limit: int) -> str:
    """A line that is too long, broken after a comma or a space outside of strings, the rest indented further."""
    out = []
    indent = " " * (len(line) - len(line.lstrip()) + 4)
    while width(line) > limit:
        scan = line.replace('"""', "   ").replace("\'\'\'", "   ")  # a docstring may be broken anywhere
        quote, cut = "", 0
        for i, ch in enumerate(scan[:limit]):
            if ch in "'\"" and (not quote or ch == quote):
                quote = "" if quote else ch
            elif not quote and i > len(indent) and ch in " (,":
                cut = i if ch == " " else i + 1
        if not cut:
            break
        out.append(line[:cut].rstrip())
        line = indent + line[cut:].lstrip()
    return "\n".join([*out, line])

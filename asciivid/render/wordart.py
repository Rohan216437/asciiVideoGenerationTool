"""Word art: a generated object written with phrases instead of the style's characters.

The object is drawn on the usual character grid, so it is exactly as sharp as in letters, but where it stands the
characters spell out the phrases along the rows of the screen ("I love you · Te amo · …"), drifting slowly. Below
it, the line being sung. `AsciiRenderer.scene_cells` does the drawing; this module chooses the text.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import fonts
from ..config import ROOT
from ..data import Line

LOVE = ROOT / "assets" / "words" / "i-love-you.tsv"
WORD_COLUMNS = 100  # fewer than for letters, so the words can be read on a phone
SERIF = [  # (regular, bold), the first that exists
    ("/System/Library/Fonts/Supplemental/Georgia.ttf", "/System/Library/Fonts/Supplemental/Georgia Bold.ttf"),
    ("C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/georgiab.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
]
# scripts whose letters join or stack: one letter per cell would tear them apart
NEEDS_SHAPING = re.compile("[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff\u0900-\u0dff"
                           "\u0e00-\u0eff\u0f00-\u0fff\u1000-\u109f\u1780-\u17ff]")
HEBREW = re.compile("[\u0590-\u05ff]")


def serif(bold: bool = False) -> str:
    return next((p[bold] for p in SERIF if Path(p[bold]).exists()),
                str(fonts.font_path("JetBrainsMono", "Bold" if bold else "Medium")))


@lru_cache(maxsize=1)
def love() -> list[str]:
    """"I love you" in every language of the bundled list."""
    rows = (x.split("\t") for x in LOVE.read_text("utf-8").splitlines() if x.strip() and not x.startswith("#"))
    return [r[1].strip() for r in rows]


def phrases(kind: str, own: str, lines: list[str], fallback: str) -> list[str]:
    """What the object is written with. kind: lyrics (the lines of the clip, in short pieces), love or own (one
    phrase per line of `own`). Repeats are dropped."""
    if kind == "love":
        found = love()
    elif kind == "own":
        found = own.splitlines()
    else:
        found = [p for x in lines for p in _pieces(x)]
    seen: dict[str, str] = {}
    for x in (" ".join(x.split()) for x in found):
        if x:
            seen.setdefault(x.casefold(), x[:40])
    return list(seen.values()) or [fallback or "love"]


def _pieces(line: str) -> list[str]:
    """A lyric line split at brackets and punctuation, long pieces into three words each."""
    out = []
    for part in re.split(r"[()\[\],;:!?.\"]+| - ", line):
        w = part.split()
        out += [" ".join(w)] if len(w) <= 4 else [" ".join(w[i : i + 3]) for i in range(0, len(w), 3)]
    return out


def drawable(text: str) -> str | None:
    """The text as it is laid out letter by letter, left to right, or None when that would come out wrong."""
    if NEEDS_SHAPING.search(text) or any(unicodedata.east_asian_width(c) in "WF" for c in text):
        return None  # joined, stacked or twice as wide as a cell
    if HEBREW.search(text):
        text = text[::-1]  # right to left; Hebrew letters need nothing else
    return text if fonts.covered(text, fonts.font_path("JetBrainsMono", "Bold")) else None


def stream(words: list[str]) -> str:
    """The text the object is written with: the phrases one after another, with a dot between them."""
    kept = [t for t in (drawable(w) for w in words) if t]
    return "".join(f"{t} · " for t in kept or ["love"])


class Caption:
    """The lyric line being sung, in serif letters, its last row ending at `bottom`. `shade` darkens a band behind
    each row, so that it reads like a subtitle over a moving picture."""

    def __init__(self, lines: list[Line], width: int, size: int, bottom: int, shade: bool = False) -> None:
        self.font, self.size, self.width, self.bottom, self.shade = serif(bold=True), size, width, bottom, shade
        self.x, self.pad = 0.5, 0  # each row's place across: a share of the room beside it, 0.5 = centred
        self.lh = round(size * 1.3)
        self.lines = [(x.start, x.end, self._wrap(x.text)) for x in lines]

    @property
    def height(self) -> int:
        return 2 * self.lh

    def _wrap(self, text: str) -> list[str]:
        rows: list[str] = []
        for w in text.split():
            if rows and fonts.measure(f"{rows[-1]} {w}", self.font, self.size) <= self.width * 0.86:
                rows[-1] += f" {w}"
            else:
                rows.append(w)
        return rows[:2] if len(rows) <= 2 else [rows[0], " ".join(rows[1:])]

    def draw(self, out: np.ndarray, t: float) -> None:
        for start, end, rows in reversed(self.lines):  # the latest line that has begun
            if start - 0.1 <= t <= end + 0.6:
                fade = max(0.0, min(1.0, (t - start + 0.1) / 0.15, (end + 0.6 - t) / 0.3))
                for k, text in enumerate(rows):
                    y = self.bottom - (len(rows) - k) * self.lh
                    w = fonts.measure(text, self.font, self.size)
                    mid = round(self.pad + self.x * max(0.0, self.width - 2 * self.pad - w) + w / 2)
                    if self.shade:
                        half, pad = round(w) // 2 + self.lh // 3, self.lh // 8
                        x0, x1 = max(0, mid - half), min(self.width, mid + half)
                        band = out[max(0, y - pad) : y + self.lh + pad, x0:x1]
                        band[:] = band * (1 - 0.6 * fade)
                    fonts.draw(out, text, mid, y, self.lh, np.full(3, 250.0), self.size, self.font, fade,
                               anchor="m")
                return

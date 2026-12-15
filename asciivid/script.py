"""Reads a code-panel script back: syntax tokens per line, and where each lyric sits.

The link between lyrics and code lines is always recovered from the script text itself, never
from a side file, so the script can be edited freely before rendering.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, Punctuation, String, _TokenType
from rapidfuzz import fuzz

from .data import Line, Word
from .text import norm_word


@dataclass
class Token:
    col: int
    text: str
    kind: str  # keyword, function, name, builtin, number, string, operator, comment


@dataclass
class CodeLine:
    text: str
    tokens: list[Token] = field(default_factory=list)

    @property
    def blank(self) -> bool:
        return not self.text.strip()

    @property
    def comment_col(self) -> int | None:
        return next((t.col for t in self.tokens if t.kind == "comment"), None)


@dataclass
class LyricRow:
    """The words of one lyric line that sit on one code line."""

    line: int  # code line index
    lyric: int  # lyric line index
    words: list[tuple[Word, int, int]]  # word with its character range in the code line


def _kind(t: _TokenType) -> str:
    if t in Comment:
        return "comment"
    if t in Keyword or t in Operator.Word:
        return "keyword"
    if t in Name.Function or t in Name.Class:
        return "function"
    if t in Name.Builtin:
        return "builtin"
    if t in Number:
        return "number"
    if t in String:
        return "string"
    if t in Operator or t in Punctuation:
        return "operator"
    return "name"


def parse(script: str) -> list[CodeLine]:
    script = script.replace("\r\n", "\n").expandtabs(4).rstrip("\n")
    lines = [CodeLine(s) for s in script.split("\n")]
    row, col = 0, 0
    for ttype, value in PythonLexer(stripnl=False, ensurenl=False).get_tokens(script):
        for i, part in enumerate(value.split("\n")):
            if i:
                row, col = row + 1, 0
            if part and row < len(lines):
                if part.strip():
                    lines[row].tokens.append(Token(col, part, _kind(ttype)))
                col += len(part)
    return lines


def lyric_function_range(lines: list[CodeLine]) -> tuple[int, int]:
    """Line range of the first top-level function, which is the one that holds the lyrics."""
    start = next((i for i, c in enumerate(lines) if c.text.startswith("def ")), None)
    if start is None:
        return 0, len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].text[:1].strip() and not lines[i].text.startswith("#"):
            return start, i
    return start, len(lines)


def _comment_words(lines: list[CodeLine], lo: int, hi: int) -> list[tuple[str, int, int, int]]:
    out = []
    for i in range(lo, hi):
        c = lines[i].comment_col
        if c is None:
            continue
        text, pos = lines[i].text, c
        while pos < len(text) and text[pos] == "#":
            pos += 1
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            end = pos
            while end < len(text) and not text[end].isspace():
                end += 1
            out.append((text[pos:end], i, pos, end))
            pos = end
    return out


def map_lyrics(lines: list[CodeLine], lyrics: list[Line]) -> tuple[list[LyricRow], list[str]]:
    """Find every lyric line in the script's comments, in order. Returns (rows, lines not found)."""
    lo, hi = lyric_function_range(lines)
    pool = _comment_words(lines, lo, hi)
    keys = [norm_word(w[0]) or w[0] for w in pool]
    rows: list[LyricRow] = []
    missing: list[str] = []
    cursor = 0
    for n, lyric in enumerate(lyrics):
        pieces = [(w, p) for w in lyric.words for p in (w.text.split() or [w.text])]
        want = [norm_word(p) or p for _, p in pieces]
        size = len(want)
        at = next((j for j in range(cursor, len(keys) - size + 1) if keys[j : j + size] == want), None)
        spots: list[tuple[Word, int]] = []
        if at is not None:
            spots = [(w, at + k) for k, (w, _) in enumerate(pieces)]
        else:  # the line was reworded in the editor: take the closest stretch of comment
            best, score = None, 72.0
            for j in range(cursor, min(len(keys), cursor + 80)):
                for length in {size, size - 1, size + 1} - {0}:
                    if j + length <= len(keys):
                        s = fuzz.ratio(" ".join(keys[j : j + length]), " ".join(want))
                        if s > score:
                            best, score = (j, length), s
            if best is None:
                missing.append(lyric.text)
                continue
            at, size = best
            spots = [(w, at + min(size - 1, k * size // len(pieces))) for k, (w, _) in enumerate(pieces)]
        cursor = at + size
        for word, k in spots:
            _, line, a, b = pool[k]
            if not rows or rows[-1].line != line or rows[-1].lyric != n:
                rows.append(LyricRow(line, n, []))
            rows[-1].words.append((word, a, b))
    return rows, missing

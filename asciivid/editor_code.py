"""Turns sung lines into lines of code: "but I still love you" -> `but.I.still("love you");`.

Rules only, no language model. Every word of the song stays visible, in order, and keeps its time, so that the editor
(`render/editor3d.py`) can type it when it is sung.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from .data import Line, Word

GAP = 5.0  # seconds without singing that get a line of their own
INDENT = "  "
Role = str  # a colour of styles.code_theme: keyword, function, builtin, string, operator, comment, name


@dataclass
class Piece:
    text: str
    role: Role
    word: Word | None = None  # the sung word it shows


@dataclass
class TypedLine:
    pieces: list[Piece] = field(default_factory=list)
    start: float = 0.0  # when its first word is sung
    end: float = 0.0
    typed: bool = True  # False: already there when the video begins

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.pieces)


def _name(word: str) -> str:
    """The word as a name in code, or "" if it can only stand in a string: "Now," -> "Now", "I'm" -> ""."""
    bare = word.strip(".,!?;:…()\"“”‘’'")
    return bare if bare.isidentifier() else ""


def camel(title: str) -> str:
    parts = re.findall(r"\w+", title.replace("'", "").replace("’", ""))
    out = ""
    for p in parts:
        nxt = p.lower() if not out else p[:1].upper() + p[1:].lower()
        if out and len(out + nxt) > 18:
            break
        out += nxt
    out = out[:22]
    return out if out.isidentifier() else "song" + out if ("song" + out).isidentifier() else "song"


def line_of(words: list[Word], rng: random.Random) -> list[Piece]:
    """One sung line: a chain of names, and the rest as text in brackets."""
    names = [_name(w.text) for w in words]
    n, lead = len(words), 0
    while lead < n and names[lead]:
        lead += 1
    out = [Piece(INDENT, "name")]

    def op(text: str) -> None:
        out.append(Piece(text, "operator"))

    def quoted(part: list[Word]) -> None:
        out.append(Piece('"', "string"))
        for i, w in enumerate(part):
            if i:
                out.append(Piece(" ", "string"))
            out.append(Piece(w.text.replace('"', "'").replace("\\", ""), "string", w))
        out.append(Piece('"', "string"))

    def chain(a: int, b: int) -> None:
        """Names a..b joined by dots; the last one is what is called."""
        for i in range(a, b):
            if i > a:
                op(".")
            out.append(Piece(names[i], "function" if i == b - 1 else "builtin", words[i]))

    if lead == n and n <= 3:  # love.me.tender();
        chain(0, n)
        op("();")
    elif not lead:
        if n > 2 and names[1]:  # "I'm".at("a payphone");
            quoted(words[:1])
            op(".")
            chain(1, 2)
            op("(")
            quoted(words[2:])
            op(");")
        else:
            op("(")
            quoted(words)
            op(");")
    else:
        lead = min(lead, n - 1)
        shape = rng.choice(["one", "two", "two", "three", "inside", "inside"])
        if shape == "inside" and lead >= 3 and n >= 5:  # I.would(still.be("holding you"));
            outer = 2 if lead >= 4 and rng.random() < 0.5 else 1
            chain(0, outer)
            op("(")
            inner = min(lead, outer + 2)
            chain(outer, inner)
            op("(")
            quoted(words[inner:])
            op("));")
        else:
            k = min(lead, {"one": 1, "two": 2, "three": 3, "inside": 2}[shape])
            chain(0, k)
            op("(")
            quoted(words[k:])
            op(");")
    return out


def write(lines: list[Line], title: str, handle: str, seed: int, end_at: float) -> list[TypedLine]:
    """The whole file for a clip. Times are seconds from the clip's start; the last lines are typed from `end_at`."""
    head = [Piece("async", "keyword"), Piece(" ", "name"), Piece("function", "keyword"), Piece(" ", "name"),
            Piece(camel(title), "function"), Piece("()", "operator"), Piece(" {", "operator")]
    out = [TypedLine(head, typed=False)]
    last = 0.0

    def rest(a: float, b: float) -> None:
        """Nobody sings: one line that says so, typed at the start of the break."""
        if b - a < GAP:
            return
        at = a + 0.6
        spoken = [Word(x, at + d, at + d + 0.3) for x, d in (("await", 0.0), ("music", 0.35))]
        out.append(TypedLine([
            Piece(INDENT, "name"), Piece("await", "keyword", spoken[0]), Piece(" ", "name"),
            Piece("music", "function", spoken[1]), Piece("(", "operator"), Piece(str(round(b - a)), "string"),
            Piece(");", "operator")], at, at + 0.65))

    for i, line in enumerate(lines):
        rest(last, line.start)
        out.append(TypedLine(line_of(line.words, random.Random(f"{seed}:{i}:{line.text}")), line.start, line.end))
        last = line.end
    rest(last, end_at)
    close, call = Word("}", end_at + 0.1, end_at + 0.2), Word("follow", end_at + 0.35, end_at + 0.7)
    tag = Word(f"@{handle}", end_at + 0.75, end_at + 1.4)
    out.append(TypedLine([Piece("}", "operator", close)], close.start, close.end))
    out.append(TypedLine([Piece("follow", "function", call), Piece("(", "operator"), Piece('"', "string"),
                          Piece(tag.text, "string", tag), Piece('"', "string"), Piece(");", "operator")],
                         call.start, tag.end))
    return out

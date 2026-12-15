"""Small text helpers: names for files and functions, lyric normalisation."""

from __future__ import annotations

import keyword
import re
import unicodedata
from datetime import date

from anyascii import anyascii


def snake(title: str, fallback: str = "song") -> str:
    """'No Surprises!' -> 'no_surprises'. Always a valid, non-keyword Python identifier."""
    s = re.sub(r"[^a-z0-9]+", "_", anyascii(title).lower().replace("'", "")).strip("_")
    s = s[:40].strip("_") or fallback
    return f"song_{s}" if s[0].isdigit() or keyword.iskeyword(s) else s


def dashed(text: str, limit: int = 60) -> str:
    """Letters, digits and dashes only."""
    s = anyascii(text).lower().replace("'", "")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:limit].strip("-")


def output_name(artist: str, title: str, style: str, day: date) -> str:
    parts = [dashed(artist) or "unknown", dashed(title) or "song", dashed(style), day.isoformat()]
    return "-".join(p for p in parts if p) + ".mp4"


def norm_word(word: str) -> str:
    w = unicodedata.normalize("NFKC", word).casefold()
    return "".join(c for c in w if unicodedata.category(c)[0] in "LNM")


def norm_line(line: str) -> str:
    return " ".join(filter(None, (norm_word(w) for w in line.split())))

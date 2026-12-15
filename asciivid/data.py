"""Plain data passed between pipeline stages. Everything here round-trips through small JSON files."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Word:
    text: str
    start: float
    end: float
    conf: float = 1.0
    low: bool = False  # flagged for a manual check in the UI


@dataclass
class Line:
    text: str
    words: list[Word] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.words[0].start if self.words else 0.0

    @property
    def end(self) -> float:
        return self.words[-1].end if self.words else 0.0


@dataclass
class SongWords:
    lines: list[Line] = field(default_factory=list)
    source: str = "none"  # user, lrc, lrclib, whisper, none
    method: str = "none"  # forced, lrc-estimate, spread, transcribed
    language: str = ""

    def words(self) -> Iterator[Word]:
        for line in self.lines:
            yield from line.words

    @property
    def low_ratio(self) -> float:
        words = list(self.words())
        return sum(w.low for w in words) / len(words) if words else 0.0

    def clipped(self, start: float, end: float) -> list[Line]:
        """Lines whose singing begins inside [start, end), with times relative to start."""
        out = []
        for line in self.lines:
            words = [
                Word(w.text, w.start - start, min(w.end, end) - start, w.conf, w.low)
                for w in line.words
                if start - 0.02 <= w.start < end - 0.05
            ]
            if words:
                out.append(Line(" ".join(w.text for w in words), words))
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SongWords:
        lines = [Line(x["text"], [Word(**w) for w in x["words"]]) for x in d.get("lines", [])]
        return cls(lines, d.get("source", "none"), d.get("method", "none"), d.get("language", ""))


@dataclass
class Section:
    start: float
    end: float
    label: int


@dataclass
class Analysis:
    duration: float
    tempo: float
    beats: list[float]
    downbeats: list[float]
    hop: float  # seconds between curve samples
    onset: list[float]  # 0..1
    rms: list[float]  # 0..1, full mix
    vocals: list[float]  # 0..1, vocal stem
    repetition: list[float]  # 0..1, how much this moment comes back elsewhere in the song
    sections: list[Section] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Analysis:
        return cls(**{**d, "sections": [Section(**s) for s in d.get("sections", [])]})


@dataclass
class Candidate:
    start: float
    end: float
    score: float
    reason: str
    clip_type: str  # chorus or other
    parts: dict[str, float] = field(default_factory=dict)

    @property
    def length(self) -> float:
        return self.end - self.start


def write_json(path: Path, obj: Any) -> None:
    """Atomic write, so an interrupted job never leaves half a cache file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), "utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))

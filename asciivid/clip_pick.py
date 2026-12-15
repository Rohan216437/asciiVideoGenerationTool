"""Stage 7: choose the 30-60 seconds worth posting."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from rapidfuzz import fuzz

from .config import Config
from .data import Analysis, Candidate, Line, Section, SongWords
from .text import norm_line

STEP = 0.5


def line_repeats(lines: list[Line]) -> np.ndarray:
    """0..1 per line: 0 = sung once, 1 = comes back three times or more (fuzzy match)."""
    keys = [norm_line(x.text) for x in lines]
    out = np.zeros(len(keys))
    for i, a in enumerate(keys):
        n = sum(1 for j, b in enumerate(keys) if i != j and a and b and fuzz.ratio(a, b) >= 85)
        out[i] = {0: 0.0, 1: 0.7}.get(n, 1.0)
    return out


class _Curve:
    """Fast averages of a curve over any window."""

    def __init__(self, values: list[float], hop: float) -> None:
        self.sum = np.concatenate([[0], np.cumsum(np.asarray(values, float))])
        self.hop = hop

    def mean(self, a: float, b: float) -> float:
        n = len(self.sum) - 1
        i, j = int(np.clip(a / self.hop, 0, n)), int(np.clip(b / self.hop, 0, n))
        return float(self.sum[j] - self.sum[i]) / (j - i) if j > i else 0.0


class Picker:
    def __init__(self, words: SongWords, an: Analysis, cfg: Config) -> None:
        self.lines = [x for x in words.lines if x.words]
        self.an, self.c, self.end = an, cfg.clip, cfg.endcard_seconds
        self.repeats = line_repeats(self.lines)
        self.energy = _Curve(an.rms, an.hop)
        on = np.asarray(an.onset)
        peaks = np.zeros(len(on))
        if len(on) > 2:
            peaks[1:-1] = (on[1:-1] > 0.25) & (on[1:-1] >= on[:-2]) & (on[1:-1] > on[2:])
        self.density = _Curve(list(peaks), an.hop)
        self.voice = _Curve([float(v > 0.15) for v in an.vocals], an.hop)
        self.rep = _Curve(an.repetition, an.hop)
        self.song_energy = self.energy.mean(0, an.duration) or 1.0
        self.song_density = self.density.mean(0, an.duration) or 1.0
        self.lo = min(self.c.min_length, an.duration)
        self.hi = min(self.c.max_length, an.duration)

    def chorus(self, a: float, b: float) -> float:
        rep = self.rep.mean(a, b)
        sung = [(max(0.0, min(x.end, b) - max(x.start, a)), r) for x, r in zip(self.lines, self.repeats, strict=True)]
        total = sum(d for d, _ in sung)
        if total < 1:
            return rep * 0.6
        return 0.7 * sum(d * r for d, r in sung) / total + 0.3 * rep

    def parts(self, start: float, end: float) -> dict[str, float]:
        """Every ingredient of the score, 0..1. `stop` is where the end card takes over."""
        stop = end - self.end
        span = max(stop - start, 1e-6)
        rel = 0.65 * self.energy.mean(start, stop) / self.song_energy
        rel += 0.35 * self.density.mean(start, stop) / self.song_density
        inside = [x for x in self.lines if x.end > start and x.start < stop]
        mid = lambda t: any(x.start + 0.05 < t < x.end - 0.05 for x in self.lines)  # noqa: E731
        cut = lambda t: any(w.start + 0.02 < t < w.end - 0.02 for x in inside for w in x.words)  # noqa: E731
        edges = [start, *(t for x in inside for t in (max(x.start, start), min(x.end, stop))), stop]
        gaps = [max(0.0, b - a - self.c.max_gap) for a, b in zip(edges[::2], edges[1::2], strict=True)]
        wide = max(self.c.max_length - self.c.min_length, 1)
        return {
            "chorus": self.chorus(start, stop),
            "energy": float(np.clip((rel - 0.6) / 0.8, 0, 1)),
            "vocals": min(1.0, self.voice.mean(start, stop) / 0.7),
            "length": 1 - abs(end - start - self.c.target_length) / wide,
            "edge_penalty": (mid(start) + mid(stop)) / 2,
            "gap_penalty": min(1.0, sum(gaps) / span * 2) if self.lines else 0.0,
            "word_cut_penalty": (cut(start) + cut(stop)) / 2,
        }

    def score(self, parts: dict[str, float]) -> float:
        w = self.c.weights.model_dump()
        return sum(v * w[k] * (-1 if k.endswith("penalty") else 1) for k, v in parts.items())

    def snap(self, start: float, end: float) -> tuple[float, float]:
        """Start just before a line (on a bar if possible), stop after a line or at a bar end."""
        down = np.asarray(self.an.downbeats)
        dur = self.an.duration
        near = min(self.lines, key=lambda x: abs(x.start - self.c.lead_in - start), default=None)
        if near and abs(near.start - start) < 8:
            before = max((x.end for x in self.lines if x.end <= near.start + 1e-6), default=0.0)
            start = max(near.start - self.c.lead_in, min(before, near.start - 0.05), 0.0)
            ok = down[(down >= max(before - 0.02, near.start - 1.2)) & (down <= near.start - 0.1)]
            if len(ok):
                start = max(0.0, float(ok[-1]) - 0.03)
        elif len(down):
            start = max(0.0, float(down[np.abs(down - start).argmin()]) - 0.03)
        start = max(0.0, min(start, dur - self.lo))

        low, high = start + self.lo, min(start + self.hi, dur)
        fits = [x for x in self.lines if low <= x.end + 0.15 + self.end <= high]
        want = min(max(end, low), high)
        line = min(fits, key=lambda x: abs(x.end + self.end - want), default=None)
        if line and abs(line.end + self.end - want) < 6:
            after = min((x.start for x in self.lines if x.start >= line.end - 1e-6), default=dur)
            stop = min(line.end + 0.15, max(after, line.end))
            bars = down[(down >= line.end) & (down <= min(line.end + 1.5, after))]
            if len(bars):
                stop = float(bars[0])
            end = stop + self.end
        elif len(down):
            bars = down[(down + self.end >= low) & (down + self.end <= high)]
            end = float(bars[np.abs(bars + self.end - want).argmin()]) + self.end if len(bars) else want
        return round(start, 3), round(min(max(end, low), high), 3)

    def describe(self, parts: dict[str, float], start: float, end: float) -> tuple[str, str]:
        stop = end - self.end
        sung = [(max(0.0, min(x.end, stop) - max(x.start, start)), x.start, r > 0)
                for x, r in zip(self.lines, self.repeats, strict=True)]
        total = sum(d for d, _, _ in sung)
        share = sum(d for d, _, again in sung if again) / total if total else 0.0
        kind = "chorus" if share >= 0.45 else "other"
        if not total:
            words = ["instrumental"]
        elif share >= 0.75:
            words = ["chorus"]
        elif share >= 0.2:
            first = next(again for d, _, again in sung if d > 0)
            words = ["chorus, then verse" if first else "verse into chorus"]
        else:
            words = ["verse"]
        if parts["energy"] >= 0.6:
            words.append("high energy")
        elif parts["energy"] <= 0.25:
            words.append("quiet")
        if parts["vocals"] >= 0.85 and total:
            words.append("vocals throughout")
        if parts["gap_penalty"] > 0.1:
            words.append("has an instrumental gap")
        return ", ".join(words), kind

    def candidate(self, start: float, end: float) -> Candidate:
        p = self.parts(start, end)
        reason, kind = self.describe(p, start, end)
        shown = {k: round(float(v), 3) for k, v in p.items()}
        return Candidate(start, end, round(float(self.score(p)), 4), reason, kind, shown)

    def lengths(self) -> list[float]:
        n = np.arange(self.lo, self.hi + 1e-6, max(self.c.length_step, 1))
        return sorted({round(float(x), 2) for x in [*n, min(max(self.c.target_length, self.lo), self.hi), self.hi]})

    def pick(self, count: int = 3) -> list[Candidate]:
        raw = []
        for length in self.lengths():
            for start in np.arange(0, max(self.an.duration - length, 0) + 1e-6, STEP):
                raw.append((self.score(self.parts(start, start + length)), float(start), float(start + length)))
        raw.sort(reverse=True)
        seen: dict[tuple[float, float], Candidate] = {}
        for _, a, b in raw[:240]:
            s = self.snap(a, b)
            if s not in seen:
                seen[s] = self.candidate(*s)
        # also consider windows far from the winners, so the three choices really differ
        out: list[Candidate] = []
        for limit in (0.35, 0.6):
            pool = sorted(seen.values(), key=lambda c: -c.score)
            if len(out) < count and limit == 0.35:
                for _, a, b in raw[240::7]:
                    if all(_overlap(a, b, c.start, c.end) < 0.2 for c in pool[:1]):
                        s = self.snap(a, b)
                        seen.setdefault(s, self.candidate(*s))
                        if len(seen) > 400:
                            break
                pool = sorted(seen.values(), key=lambda c: -c.score)
            for c in pool:
                if len(out) < count and all(_overlap(c.start, c.end, o.start, o.end) < limit for o in out):
                    out.append(c)
        return out


def _overlap(a: float, b: float, c: float, d: float) -> float:
    shared = max(0.0, min(b, d) - max(a, c))
    return shared / max(min(b - a, d - c), 1e-6)


def lyric_sections(words: SongWords, an: Analysis) -> Analysis:
    """Add section changes where the chorus starts or stops, which audio alone often misses."""
    lines = [x for x in words.lines if x.words]
    again = line_repeats(lines) > 0
    down = np.asarray(an.downbeats)
    edges = [(s.start, s.label) for s in an.sections]
    for i in range(1, len(lines)):
        if again[i] == again[i - 1] or lines[i].start - lines[i - 1].end > 30:
            continue
        at = lines[i].start
        if len(down):
            near = float(down[np.abs(down - at).argmin()])
            at = near if abs(near - at) < 1.2 else at
        edges = [e for e in edges if e[0] == 0 or abs(e[0] - at) > 7]
        edges.append((at, 100 if again[i] else 101))
    edges.sort()
    ends = [e[0] for e in edges[1:]] + [an.duration]
    sections = [Section(round(a, 3), round(b, 3), label) for (a, label), b in zip(edges, ends, strict=True)]
    return replace(an, sections=sections)


def pick(words: SongWords, an: Analysis, cfg: Config, count: int = 3) -> list[Candidate]:
    return Picker(words, an, cfg).pick(count)


def classify(words: SongWords, an: Analysis, cfg: Config, start: float, end: float) -> Candidate:
    """Describe a clip chosen by hand, with the same rules."""
    return Picker(words, an, cfg).candidate(start, end)

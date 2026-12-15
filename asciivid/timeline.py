"""What the highlight bar does, when. Built once per clip, before rendering.

Rules: the bar is on a lyric's code line at each of its words' start times; between lyrics it
steps through code on the beat; it never moves backwards, except that the end card may jump it
anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .script import CodeLine, LyricRow

EASE = 0.12
SLOW_TEMPO = 90.0  # below this the bar steps on half beats
INTRO_RATE = 16.0  # lines per second while it runs down the imports and constants


@dataclass
class Step:
    t: float  # the moment the bar has arrived
    line: int
    ease: float
    kind: str  # start, intro, beat, lyric, end


def step_times(beats: list[float] | np.ndarray, tempo: float, end: float) -> np.ndarray:
    """Moments the bar may step at: beats, or half beats in slow songs."""
    b = np.asarray(beats, float)
    b = b[(b > -5) & (b < end + 5)]
    if len(b) < 2:
        b = np.arange(0, end + 1, 60 / max(tempo, 40))
    if tempo < SLOW_TEMPO:
        b = np.sort(np.concatenate([b, (b[1:] + b[:-1]) / 2]))
    return b[(b >= 0) & (b < end)]


def arrival(prev_end: float, first: float, beat: float, ease: float = EASE) -> float:
    """When to reach a lyric line: a beat early if there is room, never after its first word."""
    return min(first, max(first - beat, prev_end + ease))


def gap_steps(prev_end: float, first: float, steps: np.ndarray, beat: float) -> int:
    """How many steps fit between two lyric lines. Codegen writes this many filler lines."""
    a, b = prev_end + 0.05, arrival(prev_end, first, beat) - 0.05
    return int(((steps > a) & (steps < b)).sum())


def intro_time(first: float) -> float:
    """Time spent running from the imports to the lyric function."""
    return min(1.6, max(first * 0.6, 0.0))


@dataclass
class Timeline:
    steps: list[Step]
    end_at: float | None  # start of the end card

    def position(self, times: np.ndarray) -> np.ndarray:
        """Bar position in (fractional) code lines for each time."""
        out = np.empty(len(times))
        begins = np.array([s.t - s.ease for s in self.steps])
        idx = np.maximum(np.searchsorted(begins, times + 1e-9, side="right") - 1, 0)
        for k, (t, i) in enumerate(zip(times, idx, strict=True)):
            s = self.steps[i]
            if i == 0:
                out[k] = s.line
                continue
            x = min(1.0, max(0.0, (t - (s.t - s.ease)) / s.ease)) if s.ease > 1e-6 else 1.0
            prev = self.steps[i - 1].line
            out[k] = prev + (s.line - prev) * x * x * (3 - 2 * x)
        return out

    def line_at(self, t: float) -> int:
        return round(float(self.position(np.array([t]))[0]))


def _spread(lines: list[int], times: list[float]) -> list[tuple[float, int]]:
    """Give every time a line, in order, covering all lines as evenly as possible."""
    n, m = len(times), len(lines)
    if not n or not m:
        return []
    if n <= m:
        return [(times[k], lines[math.ceil((k + 1) * m / n) - 1]) for k in range(n)]
    return [(times[k], lines[k * m // n]) for k in range(n)]


def build(
    lines: list[CodeLine], rows: list[LyricRow], beats: list[float] | np.ndarray, tempo: float,
    length: float, endcard: float, def_line: int, ease: float = EASE,
) -> Timeline:
    end_at = max(0.0, length - endcard) if endcard else None
    stop = end_at if end_at is not None else length
    beat = 60 / max(tempo, 40)
    grid = step_times(beats, tempo, stop)
    code = [i for i, c in enumerate(lines) if not c.blank]
    if not code:
        return Timeline([Step(0, 0, 0, "start")], end_at)
    lyric_lines = {r.line for r in rows}
    steps = [Step(0.0, code[0], 0.0, "start")]

    def move(t: float, line: int, kind: str) -> None:
        last = steps[-1]
        if line == last.line or line < last.line:
            return
        t = max(t, last.t)
        steps.append(Step(t, line, min(ease, t - last.t), kind))

    def between(a: int, b: int) -> list[int]:
        return [i for i in code if a < i < b and i not in lyric_lines]

    rows = [r for r in rows if r.words and r.words[0][0].start < stop]
    first_line = rows[0].line if rows else None
    first = max(0.0, rows[0].words[0][0].start) if rows else None

    # run down the top of the file
    target = min(def_line, first_line) if first_line is not None else def_line
    run = [i for i in code if code[0] < i <= target]
    span = intro_time(first) if first is not None else min(2.0, stop * 0.3)
    span = min(span, len(run) / INTRO_RATE) if run else 0.0
    for k, i in enumerate(run):
        move(span * (k + 1) / len(run), i, "intro")

    prev_end = span
    prev_line = steps[-1].line
    for n, r in enumerate(rows):
        start = max(0.0, r.words[0][0].start)
        same = n > 0 and rows[n - 1].lyric == r.lyric
        arrive = start if same else arrival(prev_end, start, beat, ease)
        if not same:
            free = [float(t) for t in grid if prev_end + 0.05 < t < arrive - 0.05]
            for t, i in _spread(between(prev_line, r.line), free):
                move(t, i, "beat")
        # never leave the previous row before its last word has begun
        hold = rows[n - 1].words[-1][0].start if n else 0.0
        move(max(arrive, hold), r.line, "lyric")
        prev_end = max(r.words[-1][0].end, start)
        prev_line = r.line

    rest = [float(t) for t in grid if t > prev_end + 0.05]
    tail = [i for i in code if i > prev_line and i not in lyric_lines]
    if rows or len(tail) > len(rest):  # one line per beat through the helpers
        for t, i in zip(rest, tail, strict=False):
            move(t, i, "beat")
    else:
        for t, i in _spread(tail, rest):
            move(t, i, "beat")

    if end_at is not None:
        last = steps[-1]
        eof = len(lines) + 1  # a blank line, then the line that types itself
        while len(steps) > 1 and steps[-1].t > end_at:
            steps.pop()
        last = steps[-1]
        steps.append(Step(end_at + ease, eof, min(ease, end_at + ease - last.t), "end"))
    return Timeline(steps, end_at)


def smooth_scroll(target: np.ndarray, fps: float, speed: float = 9.0) -> np.ndarray:
    """Critically damped follow, so the code glides instead of snapping."""
    out = np.empty_like(target)
    x, v = float(target[0]), 0.0
    sub = 4
    dt = 1 / fps / sub
    for i, goal in enumerate(target):
        for _ in range(sub):
            v += (speed * speed * (goal - x) - 2 * speed * v) * dt
            x += v * dt
        out[i] = x
    return out

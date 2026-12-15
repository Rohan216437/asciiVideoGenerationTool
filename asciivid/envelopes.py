"""Turns analysis.json into per-frame control signals for the effects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .colors import hue_of, rgb, rotate
from .data import Analysis
from .styles import Style

BEAT_DECAY = 0.120  # seconds
DOWNBEAT_DECAY = 0.200


def pulse(times: np.ndarray, events: np.ndarray, decay: float) -> tuple[np.ndarray, np.ndarray]:
    """Instant attack, exponential decay. Returns (pulse 0..1, seconds since the last event)."""
    if len(events) == 0:
        return np.zeros(len(times), np.float32), np.full(len(times), np.inf, np.float32)
    i = np.searchsorted(events, times + 1e-6, side="right") - 1
    since = np.where(i >= 0, times - events[np.maximum(i, 0)], np.inf)
    since = np.maximum(since, 0)
    return np.exp(-since / decay).astype(np.float32), since.astype(np.float32)


def smoothstep(x: np.ndarray | float) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


@dataclass
class Envelopes:
    """All arrays have one value per output frame; times are relative to the clip start."""

    times: np.ndarray
    beat: np.ndarray
    downbeat: np.ndarray
    since_downbeat: np.ndarray
    beats_done: np.ndarray
    downbeats_done: np.ndarray
    onset: np.ndarray
    energy: np.ndarray
    glitch: np.ndarray  # 0..1 strength while a glitch is active
    glitch_id: np.ndarray
    section_changes: list[float]
    beat_times: np.ndarray
    downbeat_times: np.ndarray
    tempo: float


def build(an: Analysis, start: float, fps: float, frames: int, glitch_gap: float = 1.6) -> Envelopes:
    t = np.arange(frames, dtype=np.float64) / fps
    end = frames / fps
    song_t = t + start
    all_beats, all_down = np.array(an.beats, float) - start, np.array(an.downbeats, float) - start
    beat, _ = pulse(t, all_beats, BEAT_DECAY)
    down, since = pulse(t, all_down, DOWNBEAT_DECAY)
    curve_t = np.arange(len(an.rms)) * an.hop
    energy = np.interp(song_t, curve_t, an.rms) if len(an.rms) else np.zeros(frames)
    onset = np.interp(song_t, curve_t[: len(an.onset)], an.onset) if len(an.onset) else np.zeros(frames)

    inside = all_beats[(all_beats >= 0) & (all_beats < end)]
    inside_down = all_down[(all_down >= 0) & (all_down < end)]

    # glitches: only the very strongest onsets, spaced out
    glitch, gid = np.zeros(frames, np.float32), np.zeros(frames, np.int64)
    if len(an.onset):
        on = np.array(an.onset)
        ct = curve_t[: len(on)] - start
        sel = np.where((ct >= 0.2) & (ct < end))[0]
        limit = max(0.55, float(np.quantile(on, 0.985)))
        last, n = -1e9, 0
        for i in sel:
            peak = on[i] >= limit and on[i] >= on[max(i - 1, 0)] and on[i] >= on[min(i + 1, len(on) - 1)]
            if peak and ct[i] - last >= glitch_gap:
                last, n = ct[i], n + 1
                dur = 0.07 + 0.06 * on[i]
                hit = (t >= ct[i] - 0.5 / fps) & (t < ct[i] + dur)
                glitch[hit], gid[hit] = on[i], n

    return Envelopes(
        times=t, beat=beat, downbeat=down, since_downbeat=since,
        beats_done=np.searchsorted(inside, t + 1e-6, side="right"),
        downbeats_done=np.searchsorted(inside_down, t + 1e-6, side="right"),
        onset=onset.astype(np.float32), energy=energy.astype(np.float32), glitch=glitch, glitch_id=gid,
        section_changes=[s.start - start for s in an.sections if 0.5 < s.start - start < end],
        beat_times=inside, downbeat_times=inside_down, tempo=an.tempo,
    )


@dataclass
class PaletteTrack:
    """The palette at every frame: eased hue steps on beats, crossfades between colour sets."""

    colors: np.ndarray  # (frames, N, 3)
    accent: np.ndarray  # (frames, 3)
    hue: np.ndarray  # degrees rotated so far, for full-colour styles
    hue_stat: np.ndarray  # accent hue in degrees, for the HUD


def palette_track(style: Style, env: Envelopes) -> PaletteTrack:
    n = max(len(p.colors) for p in style.palettes)
    sets, accents = [], []
    for p in style.palettes:
        c = np.stack([rgb(x) for x in p.colors])
        grid = np.linspace(0, len(c) - 1, n)
        sets.append(np.stack([np.interp(grid, np.arange(len(c)), c[:, k]) for k in range(3)], 1))
        accents.append(rgb(p.accent))
    if len(sets) == 1 and style.color_mode != "mono" and not style.paper:
        sets.append(rotate(sets[0].astype(np.float32), 35))  # so a new section still looks different
        accents.append(rotate(accents[0], 35))

    bar = 240 / max(env.tempo, 40)
    changes = [(t, bar) for t in env.section_changes]
    if style.shift.mode == "cycle" and len(sets) > 1:
        step = max(1, style.shift.every_downbeats)
        changes += [(float(t), 0.15) for t in env.downbeat_times[step::step]]
    changes.sort()

    t = env.times
    colors = np.repeat(sets[0][None].astype(np.float32), len(t), 0)
    accent = np.repeat(accents[0][None].astype(np.float32), len(t), 0)
    for k, (at, dur) in enumerate(changes, 1):
        w = smoothstep((t - at) / dur).astype(np.float32)
        colors = colors * (1 - w)[:, None, None] + sets[k % len(sets)] * w[:, None, None]
        accent = accent * (1 - w)[:, None] + accents[k % len(sets)] * w[:, None]

    hue = np.zeros(len(t), np.float32)
    if style.shift.mode == "hue" and style.shift.hue_per_beat:
        for b in env.beat_times:
            hue += smoothstep((t - b) / 0.10) * style.shift.hue_per_beat
        if style.color_mode != "full":
            for i, h in enumerate(hue):
                colors[i] = rotate(colors[i], float(h))
        for i, h in enumerate(hue):
            accent[i] = rotate(accent[i], float(h))
    stat = np.array([hue_of(a) for a in accent], np.float32)
    return PaletteTrack(colors, accent, hue + (style.hue_offset if style.color_mode == "full" else 0), stat)

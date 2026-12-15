"""Generates a small song video with known beats, words and choruses. Used by tests and `asciivid demo`."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from .data import Line, SongWords, Word
from .media import tool

RATE = 44100

VERSE_1 = ["paper boats on a silver stream", "counting lanterns in a dream", "the harbour hums a quiet tune",
           "we fold our letters to the moon"]
CHORUS = ["light me up in letters", "line by line we glow", "every word is brighter", "everywhere we go"]
VERSE_2 = ["morning writes in yellow ink", "windows open, curtains blink", "a hundred streets begin to sing",
           "the smallest sound is everything"]


@dataclass
class Song:
    video: Path
    words: SongWords
    tempo: float
    beats: list[float]
    downbeats: list[float]
    duration: float
    choruses: list[tuple[float, float]] = field(default_factory=list)

    def lrc(self) -> str:
        return "\n".join(f"[{int(x.start // 60):02d}:{x.start % 60:05.2f}]{x.text}" for x in self.words.lines)


def _structure(seconds: float, bar: float) -> list[tuple[str, int]]:
    """(part, bars) sections that fill the requested duration."""
    full = [("intro", 2), ("verse1", 8), ("chorus", 8), ("gap", 4), ("verse2", 8), ("chorus", 8), ("outro", 2)]
    out, left = [], max(1, round(seconds / bar))
    for part, bars in full:
        if left <= 0:
            break
        out.append((part, min(bars, left)))
        left -= bars
    return out


def make_song(folder: Path, seconds: float = 80, tempo: float = 120, size: tuple[int, int] = (640, 360),
              fps: int = 30) -> Song:
    folder.mkdir(parents=True, exist_ok=True)
    beat = 60 / tempo
    bar = 4 * beat
    parts = _structure(seconds, bar)
    duration = sum(b for _, b in parts) * bar
    n = int(duration * RATE)
    rng = np.random.default_rng(4)
    drums, music, voice = np.zeros(n), np.zeros(n), np.zeros(n)

    def add(track: np.ndarray, at: float, sound: np.ndarray) -> None:
        i = int(at * RATE)
        m = min(len(sound), n - i)
        if m > 0:
            track[i : i + m] += sound[:m]

    tk = np.arange(int(0.22 * RATE)) / RATE
    kick = np.sin(2 * np.pi * (48 * tk + 60 * (1 - np.exp(-tk * 30)) / 30)) * np.exp(-tk * 18)
    snare = (rng.normal(0, 0.5, len(tk)) + 0.4 * np.sin(2 * np.pi * 190 * tk)) * np.exp(-tk * 24)
    hat = np.diff(rng.normal(0, 0.3, len(tk) // 3 + 1)) * np.exp(-tk[: len(tk) // 3] * 90)

    lines, choruses, sections = [], [], []
    cursor = 0.0
    chords = {"verse": [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)],
              "chorus": [(53, 57, 60, 65), (55, 59, 62, 67), (57, 60, 64, 69), (48, 52, 55, 60)]}
    for part, bars in parts:
        loud = {"chorus": 1.0, "verse1": 0.55, "verse2": 0.6}.get(part, 0.4)
        sections.append((cursor, part))
        if part == "chorus":
            choruses.append((cursor, cursor + bars * bar))
        for b in range(bars):
            at = cursor + b * bar
            for q in range(4):
                add(drums, at + q * beat, kick * (1.0 if q % 2 == 0 else 0.35) * (1.25 if q == 0 else 1) * loud)
                if q % 2:
                    add(drums, at + q * beat, snare * 0.7 * loud)
                add(drums, at + (q + 0.5) * beat, hat * loud)
            notes = chords["chorus" if part == "chorus" else "verse"][b % 4]
            tb = np.arange(int(bar * RATE)) / RATE
            env = np.minimum(1, tb / 0.05) * np.exp(-tb * 0.6)
            for note in notes:
                f = 440 * 2 ** ((note - 69) / 12)
                add(music, at, 0.10 * loud * env * (np.sin(2 * np.pi * f * tb) + 0.4 * np.sin(4 * np.pi * f * tb)))
        text = {"verse1": VERSE_1, "chorus": CHORUS, "verse2": VERSE_2}.get(part, [])
        for k, sentence in enumerate(text):
            begin = cursor + k * 2 * bar + (beat if part != "chorus" else 0)
            if begin + bar > cursor + bars * bar + 1e-6:
                break
            tokens = sentence.split()
            step = min(beat, 1.6 * bar / len(tokens)) if len(tokens) > 4 else beat
            words = []
            for j, token in enumerate(tokens):
                a = begin + j * step
                words.append(Word(token, round(a, 3), round(a + step * 0.85, 3)))
                tw = np.arange(int(step * 0.85 * RATE)) / RATE
                f0 = 220 * 2 ** (((j * 3 + k * 2) % 8) / 12)
                vibrato = 0.15 * np.sin(2 * np.pi * 5.5 * tw)
                tone = sum(np.sin(2 * np.pi * f0 * h * tw + vibrato) / h for h in range(1, 7))
                env = np.minimum(1, tw / 0.02) * np.minimum(1, (tw[-1] - tw) / 0.04)
                add(voice, a, 0.16 * tone * env)
            lines.append(Line(sentence, words))
        cursor += bars * bar

    mix = drums * 0.5 + music + voice
    wav = folder / "demo.wav"
    sf.write(wav, np.clip(mix / max(1.0, np.abs(mix).max()) * 0.9, -1, 1)[:, None].repeat(2, 1), RATE)
    sf.write(folder / "vocals.wav", np.clip(voice, -1, 1).astype(np.float32), RATE)
    sf.write(folder / "drums.wav", np.clip(drums * 0.5, -1, 1).astype(np.float32), RATE)

    video = folder / "demo.mp4"
    _draw(video, wav, duration, size, fps, beat, sections)
    beats = [round(k * beat, 4) for k in range(int(duration / beat))]
    return Song(video, SongWords(lines, "user", "forced", "en"), tempo, beats, beats[::4], duration, choruses)


def _draw(out: Path, wav: Path, duration: float, size: tuple[int, int], fps: int, beat: float,
          sections: list[tuple[float, str]]) -> None:
    """A singer in front of a big sun over water: a face, strong shapes and moving colour."""
    W, H = size
    cmd = [tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0", "-i", str(wav), "-c:v", "libx264", "-preset", "ultrafast",
           "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert enc.stdin
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = (x - W / 2) / H, (y - H / 2) / H
    looks = {"chorus": ((250, 120, 80), (70, 20, 90)), "verse2": ((250, 190, 90), (30, 70, 110))}
    for i in range(round(duration * fps)):
        t = i / fps
        part = next(p for s, p in reversed(sections) if s <= t + 1e-6)
        warm, deep = looks.get(part, ((120, 190, 240), (16, 24, 70)))
        k = np.clip(v + 0.6, 0, 1)[..., None]
        img = np.array(deep, np.float32) * (1 - k) + np.array(warm, np.float32) * 0.45 * k
        pulse = np.exp(-(t % beat) / 0.15)
        sun = np.hypot(u - 0.22 * np.sin(t * 0.4), v + 0.10)
        img += np.array(warm, np.float32) * (np.clip((0.30 + 0.02 * pulse - sun) * 60, 0, 1) * 0.95)[..., None]
        waves = np.sin(v * 90 + np.sin(u * 6 + t) * 2 - t * 4) * np.clip((v - 0.22) * 8, 0, 1)
        img += (waves * 38)[..., None]
        sway = 0.04 * np.sin(t * np.pi / beat / 2)
        hx, hy = sway, -0.03 + 0.01 * pulse
        body = np.clip((0.30 - np.hypot((u - sway * 0.4) * 0.8, (v - 0.46))) * 40, 0, 1)
        head = np.clip((1 - np.hypot((u - hx) / 0.135, (v - hy) / 0.18)) * 12, 0, 1)
        hair = np.clip((1 - np.hypot((u - hx) / 0.160, (v - hy + 0.035) / 0.195)) * 12, 0, 1)
        for m, c in ((body, (28, 26, 52)), (hair, (34, 18, 26)), (head, (232, 178, 142))):
            img = img * (1 - m[..., None]) + np.array(c, np.float32) * m[..., None]
        img *= (1 - 0.35 * head * np.clip((u - hx) * 6, 0, 1))[..., None]  # side light
        frame = np.clip(img, 0, 255).astype(np.uint8).copy()
        cx, cy = int(W / 2 + hx * H), int(H / 2 + hy * H)
        blink = 1 if t % 3.1 < 0.12 else max(2, H // 60)
        for side in (-1, 1):
            cv2.ellipse(frame, (cx + side * int(H * 0.052), cy - int(H * 0.02)), (max(2, H // 48), blink), 0, 0, 360,
                        (30, 22, 30), -1, cv2.LINE_AA)
        mouth = max(1, int(H * 0.028 * abs(np.sin(t * np.pi / beat))))
        cv2.ellipse(frame, (cx, cy + int(H * 0.085)), (H // 22, mouth), 0, 0, 360, (120, 30, 45), -1, cv2.LINE_AA)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg could not write the demo video")

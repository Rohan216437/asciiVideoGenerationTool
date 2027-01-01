"""Stage 5: a start and end time for every word of the song."""

from __future__ import annotations

import bisect
import importlib.util
import logging
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import AlignCfg
from .data import Line, SongWords, Word
from .lyrics import Lyrics
from .media import Progress, quiet
from .text import norm_word

log = logging.getLogger(__name__)


def available() -> bool:
    return importlib.util.find_spec("stable_whisper") is not None


# -- post-processing ------------------------------------------------------------------------


def _trusted(starts: list[float]) -> set[int]:
    """Indices of the longest non-decreasing run of starts; everything else is an outlier."""
    tails: list[float] = []
    at: list[int] = []
    back: list[int] = [-1] * len(starts)
    for i, s in enumerate(starts):
        if not math.isfinite(s):
            continue
        k = bisect.bisect_right(tails, s)
        if k == len(tails):
            tails.append(s)
            at.append(i)
        else:
            tails[k], at[k] = s, i
        back[i] = at[k - 1] if k else -1
    out = set()
    i = at[-1] if at else -1
    while i >= 0:
        out.add(i)
        i = back[i]
    return out


def postprocess(words: list[Word], duration: float, min_word: float = 0.08, low: float = 0.35) -> None:
    """Make timings usable, in place: in order, no overlaps, no word shorter than min_word.

    Words that had to be moved, or that the model was unsure about, are flagged `low`.
    """
    n = len(words)
    if not n:
        return
    min_word = min(min_word, duration / n)
    good = _trusted([w.start for w in words])
    for i, w in enumerate(words):
        w.low = w.low or w.conf < low or i not in good
    # place outliers evenly between their trusted neighbours
    i = 0
    while i < n:
        if i in good:
            i += 1
            continue
        j = i
        while j < n and j not in good:
            j += 1
        a = words[i - 1].end if i else max(0.0, (words[j].start if j < n else 0.0) - 0.3 * (j - i))
        b = words[j].start if j < n else min(duration, a + 0.3 * (j - i))
        a = min(a, b)
        for k in range(i, j):
            words[k].start = a + (b - a) * (k - i) / (j - i)
            words[k].end = a + (b - a) * (k - i + 1) / (j - i)
        i = j

    before = [w.start for w in words]
    for i, w in enumerate(words):
        w.start = max(0.0, w.start, words[i - 1].start + min_word if i else 0.0)
    limit = duration
    for w in reversed(words):
        w.start = max(0.0, min(w.start, limit - min_word))
        limit = w.start
    for i, w in enumerate(words):
        room = words[i + 1].start if i + 1 < n else duration
        end = w.end if math.isfinite(w.end) else w.start
        w.end = round(min(max(end, w.start + min_word), room), 3)
        if abs(w.start - before[i]) > 0.3:
            w.low = True
        w.start = round(w.start, 3)


# -- estimates ------------------------------------------------------------------------------


PACE = 0.085  # seconds per letter (and two per word), when the song gives no better idea


def estimate_line(text: str, start: float, limit: float, pace: float = PACE) -> list[Word]:
    """Spread a line's words from `start`, by length, without running into `limit`."""
    tokens = text.split()
    weight = np.array([len(norm_word(t)) + 2.0 for t in tokens])
    total = min(max(0.2, limit - start - 0.05), float(weight.sum()) * pace)
    edges = start + np.concatenate([[0], np.cumsum(weight)]) / weight.sum() * total
    return [Word(t, float(a), float(b), 0.5) for t, a, b in zip(tokens, edges[:-1], edges[1:], strict=True)]


def from_line_times(lyrics: Lyrics, duration: float) -> SongWords:
    assert lyrics.times
    ends = [*lyrics.times[1:], duration]
    lines = [Line(t, estimate_line(t, a, max(b, a + 0.3)))
             for t, a, b in zip(lyrics.lines, lyrics.times, ends, strict=True)]
    return SongWords(lines, lyrics.source, "lrc-estimate")


def spread(lyrics: Lyrics, vocals: list[float], hop: float, duration: float) -> SongWords:
    """Last resort: lay the words over the moments where somebody is singing."""
    level = np.array(vocals) if len(vocals) else np.ones(10)
    hop = hop if len(vocals) else duration / 10
    active = (level > 0.15).astype(float) + 1e-4
    clock = np.concatenate([[0], np.cumsum(active)]) / active.sum()
    t = np.arange(len(clock)) * hop
    tokens = [(n, w) for n, line in enumerate(lyrics.lines) for w in line.split()]
    weight = np.array([len(norm_word(w)) + 2.0 for _, w in tokens])
    share = np.concatenate([[0], np.cumsum(weight)]) / weight.sum()
    starts, ends = np.interp(share[:-1] + 1e-3, clock, t), np.interp(share[1:], clock, t)
    lines = [Line(x) for x in lyrics.lines]
    for (n, w), a, b in zip(tokens, starts, ends, strict=True):
        lines[n].words.append(Word(w, float(a), float(min(b, a + 0.8)), 0.1, True))
    return SongWords(lines, lyrics.source, "spread")


# -- lyrics timed for another version -------------------------------------------------------------

LEAD = 0.2  # how much better than every other speed the best one must fit before it is trusted


def find_speed(lyrics: Lyrics, vocals: list[float], hop: float, duration: float) -> tuple[float, float] | None:
    """(scale, shift) that brings .lrc times of a slower or faster version onto this song, or None if they fit as they
    are, or if nothing fits clearly. Tries speeds and shifts, and scores how well the lines cover the singing: loud
    during a line, quieter just before it, rising where it starts."""
    if not lyrics.times or len(lyrics.lines) < 8 or not len(vocals):
        return None
    step = 0.05
    n = int(duration / step) + 1
    clock = np.arange(n) * step
    level = np.interp(clock, np.arange(len(vocals)) * hop, vocals)
    k = int(12 / step)  # louder than the 12 seconds around it
    around = np.convolve(np.pad(level, (k // 2, k - k // 2 - 1), mode="edge"), np.ones(k) / k, "valid")[:n]
    level = _normal(level - around)
    total = np.concatenate([[0], np.cumsum(level)]) * step
    rise = _normal(np.maximum(0, np.interp(clock + 0.15, clock, level) - np.interp(clock - 0.15, clock, level)))
    x = np.array(lyrics.times)
    sung = np.array([sum(len(norm_word(t)) + 2.0 for t in line.split()) for line in lyrics.lines]) * PACE
    sung = np.maximum(0.2, np.minimum(sung, np.append(np.diff(x), sung[-1]) * 0.98))
    shifts = np.arange(-12, 12.01, step)

    def index(t: np.ndarray) -> np.ndarray:
        return np.clip((t / step).astype(int), 0, n - 1)

    def best(scale: float) -> tuple[float, float, float]:
        start = scale * x[:, None] + shifts
        long = sung[:, None] * scale
        a, b, before = index(start), index(start + long), index(start - 0.5)
        score = 0.6 * (total[b] - total[a]) / long - 0.25 * (total[a] - total[before]) / 0.5 + 0.5 * rise[a]
        score = np.where((start >= 0) & (start + long < duration), score, -1).mean(0)
        i = int(score.argmax())
        return float(score[i]), scale, float(shifts[i])

    found = [best(float(s)) for s in np.arange(0.70, 1.4201, 0.0025)]
    top = max(found)
    if top[0] - max(f[0] for f in found if abs(f[1] - top[1]) > 0.02) < LEAD:
        return None
    _, scale, shift = max(best(float(s)) for s in np.arange(top[1] - 0.0025, top[1] + 0.0026, 0.0005))
    return None if abs(scale - 1) < 0.01 and abs(shift) < 1.5 else (scale, shift)


def _normal(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


def to_this_version(lyrics: Lyrics, vocals: list[float], hop: float, duration: float) -> tuple[Lyrics, str]:
    """The lyrics with their times moved onto this version of the song, and a note for the user if they were."""
    if not (found := find_speed(lyrics, vocals, hop, duration)):
        return lyrics, ""
    scale, shift = found
    times = [min(duration, max(0.0, t * scale + shift)) for t in lyrics.times or []]
    log.info("line times scaled by %.4f and moved by %.2f s", scale, shift)
    note = f"This song runs {abs(1 / scale - 1):.1%} {'faster' if scale < 1 else 'slower'} than the timed lyrics" \
        if abs(scale - 1) >= 0.01 else f"The timed lyrics were {abs(shift):.1f} s {'early' if shift > 0 else 'late'}"
    return replace(lyrics, times=times), f"{note}, so their times were adjusted to it."


# -- forced alignment -------------------------------------------------------------------------


def transfer(tokens: list[str], heard: list[Word]) -> list[Word]:
    """Carry timings from the aligner's own word pieces over to our words, character by character."""
    from rapidfuzz.distance import Levenshtein

    ours = "".join(norm_word(t) for t in tokens)
    theirs, owner = "", []
    for k, h in enumerate(heard):
        s = norm_word(h.text)
        theirs += s
        owner += [(k, i / len(s), (i + 1) / len(s)) for i in range(len(s))]
    link: dict[int, int] = {}
    for op in Levenshtein.opcodes(ours, theirs):
        if op.tag in ("equal", "replace"):
            for d in range(min(op.src_end - op.src_start, op.dest_end - op.dest_start)):
                link[op.src_start + d] = op.dest_start + d
    out, pos = [], 0
    for t in tokens:
        size = len(norm_word(t))
        hits = [link[i] for i in range(pos, pos + size) if i in link]
        pos += size
        if not hits:
            out.append(Word(t, math.nan, math.nan, 0.0, True))
            continue
        (a, fa, _), (b, _, fb) = owner[hits[0]], owner[hits[-1]]
        ha, hb = heard[a], heard[b]
        conf = min(h.conf for h in heard[a : b + 1])
        out.append(Word(t, ha.start + (ha.end - ha.start) * fa, hb.start + (hb.end - hb.start) * fb, round(conf, 3)))
    return out


def forced(lyrics: Lyrics, vocals: Path, cfg: AlignCfg, language: str, progress: Progress = quiet) -> SongWords:
    """stable-ts alignment of the known text against the vocal stem."""
    import stable_whisper
    import torch
    import whisper

    from .audio import load_mono

    device = cfg.device if cfg.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    progress(0.05, f"Loading the {cfg.model} alignment model")
    model = stable_whisper.load_model(cfg.model, device=device)
    if not language:
        probe = whisper.pad_or_trim(_loudest(vocals))
        mel = whisper.log_mel_spectrogram(probe, model.dims.n_mels).to(model.device)
        _, probs = model.detect_language(mel)
        language = max(probs, key=probs.get)
    progress(0.2, f"Aligning words to the vocals ({language})")
    result = model.align(
        load_mono(vocals, 16000), "\n".join(lyrics.lines), language=language, original_split=True, verbose=None,
        progress_callback=lambda seek, total: progress(0.2 + 0.75 * min(1, seek / max(total, 1)),
                                                       "Aligning words to the vocals"),
    )
    if result is None:
        raise ValueError("the aligner gave up on this song")
    heard = [Word(w.word.strip(), float(w.start), float(w.end), float(w.probability or 0)) for w in result.all_words()]
    heard = [h for h in heard if norm_word(h.text)]
    timed = iter(transfer([w for line in lyrics.lines for w in line.split()], heard))
    lines = [Line(text, [next(timed) for _ in text.split()]) for text in lyrics.lines]
    return SongWords(lines, lyrics.source, "forced", language)


def _loudest(vocals: Path, seconds: int = 30) -> np.ndarray:
    """The half minute with the most singing, for language detection."""
    from .audio import load_mono

    y = load_mono(vocals, 16000)
    n = seconds * 16000
    if len(y) <= n:
        return y
    power = np.concatenate([[0], np.cumsum(y.astype(np.float64) ** 2)])
    starts = np.arange(0, len(y) - n, 16000)
    k = int(starts[np.argmax(power[starts + n] - power[starts])])
    return y[k : k + n]


def apply_line_times(song: SongWords, lyrics: Lyrics, duration: float, tolerance: float) -> int:
    """Check aligned lines against .lrc times; re-estimate those that drifted. Returns how many."""
    if not lyrics.times:
        return 0
    fixed = 0
    for i, (line, at) in enumerate(zip(song.lines, lyrics.times, strict=True)):
        nxt = lyrics.times[i + 1] if i + 1 < len(lyrics.times) else duration
        drift = abs(line.start - at) if line.words and math.isfinite(line.start) else math.inf
        if drift > tolerance or line.end > nxt + tolerance:
            line.words = estimate_line(line.text, at, max(nxt, at + 0.3))
            for w in line.words:
                w.low = True
            fixed += 1
    return fixed


def singing_pace(song: SongWords, low: float) -> float:
    """Seconds per letter in the lines the aligner was sure about."""
    paces = []
    for line in song.lines:
        sure = [w for w in line.words if w.conf >= low and math.isfinite(w.start) and math.isfinite(w.end)]
        if len(sure) >= 3 and len(sure) >= 0.7 * len(line.words):
            paces.append((sure[-1].end - sure[0].start) / sum(len(norm_word(w.text)) + 2.0 for w in sure))
    return float(np.clip(np.median(paces), 0.05, 0.25)) if len(paces) >= 3 else PACE


def close_leaps(song: SongWords, duration: float, low: float, pace: float, leap: float = 2.5) -> int:
    """Words the aligner lost can land behind an instrumental break. Bring them back to their line.

    Only words it was unsure about are moved; a confident word after a long pause stays. Returns how many moved.
    """
    moved = 0
    for n, line in enumerate(song.lines):
        ws = line.words
        for i in range(1, len(ws)):
            gap = ws[i].start - ws[i - 1].end
            if not gap > leap or any(w.conf >= low for w in ws[i:]):
                continue
            following = next((x.start for x in song.lines[n + 1:] if x.words and math.isfinite(x.start)), duration)
            rest = estimate_line(" ".join(w.text for w in ws[i:]), ws[i - 1].end, max(following, ws[i - 1].end), pace)
            for w, new in zip(ws[i:], rest, strict=True):
                w.start, w.end, w.low = new.start, new.end, True
            moved += len(rest)
            break
    return moved


def align(
    lyrics: Lyrics, vocals: Path | None, vocal_level: list[float], hop: float, duration: float, cfg: AlignCfg,
    language: str = "", progress: Progress = quiet,
) -> tuple[SongWords, list[str]]:
    """Timings for the whole song, plus warnings for the user."""
    warnings: list[str] = []
    if not lyrics.lines:
        return SongWords(), ["No lyrics were found. Paste them on the clip step, or continue without lyrics."]
    if not lyrics.words:
        lyrics, note = to_this_version(lyrics, vocal_level, hop, duration)
        warnings += [note] if note else []
    if lyrics.words:
        song = lyrics.words
    else:
        song = None
        if cfg.enabled and vocals and available():
            try:
                song = forced(lyrics, vocals, cfg, language, progress)
                if moved := apply_line_times(song, lyrics, duration, cfg.lrc_tolerance):
                    log.info("%d lines re-timed from the .lrc", moved)
                pace = singing_pace(song, cfg.low_confidence)
                if moved := close_leaps(song, duration, cfg.low_confidence, pace):
                    log.info("%d lost words brought back to their line", moved)
            except Exception as e:
                log.warning("forced alignment failed: %s", e)
                warnings.append("Word alignment failed, so word timings are estimated.")
        elif cfg.enabled:
            warnings.append("stable-ts is not installed, so word timings are estimated.")
        if song is None:
            song = from_line_times(lyrics, duration) if lyrics.times else spread(lyrics, vocal_level, hop, duration)
    postprocess(list(song.words()), duration, cfg.min_word, cfg.low_confidence)
    if song.low_ratio > 0.3:
        warnings.append(f"Low confidence in {song.low_ratio:.0%} of the word timings. "
                        "Check the flagged words before rendering.")
    return song, warnings

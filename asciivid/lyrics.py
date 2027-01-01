"""Stage 4: find the lyrics. The user's own text wins, then LRCLIB, then transcription."""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .config import LyricsCfg
from .data import Line, SongWords, Word
from .media import Progress, quiet

log = logging.getLogger(__name__)

_STAMP = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
_WORD_STAMP = re.compile(r"<\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?>")
_META = re.compile(r"^\[(ar|ti|al|by|re|ve|length|au|la|tool|#)\s*:.*\]$", re.I)
_OFFSET = re.compile(r"^\[offset:\s*([+-]?\d+)\s*\]$", re.I)
_TAG = re.compile(r"\[[^\]]*\]|\{[^}]*\}")
_SECTION = re.compile(
    r"^\(?\s*(verse|chorus|pre-?chorus|bridge|intro|outro|hook|refrain|interlude|instrumental|solo|drop)"
    r"(\s*\d+)?\s*(x\s*\d+)?\s*\)?\s*:?\s*$", re.I,
)
_REPEAT = re.compile(r"\s*[\(\[]?\s*(?:x\s*\d+|\d+\s*x)\s*[\)\]]?\s*$", re.I)


@dataclass
class Lyrics:
    lines: list[str] = field(default_factory=list)
    times: list[float] | None = None  # line start times, when known
    source: str = "none"
    words: SongWords | None = None  # set when a transcription already has word timings


def clean_line(text: str) -> str:
    """Remove [Chorus] style tags, musical notes and stray spaces."""
    text = _TAG.sub(" ", _WORD_STAMP.sub(" ", text))
    text = re.sub(r"[♪♫♩♬]", " ", text)
    text = _REPEAT.sub("", " ".join(text.split()))
    return "" if _SECTION.match(text) or not any(c.isalnum() for c in text) else text


def parse(text: str) -> Lyrics:
    """Plain lyrics or .lrc."""
    text = text.lstrip("﻿")
    stamped: list[tuple[float, str]] = []
    plain: list[str] = []
    offset = 0.0
    for raw in text.splitlines():
        raw = raw.strip()
        if m := _OFFSET.match(raw):
            offset = int(m[1]) / 1000
            continue
        if _META.match(raw):
            continue
        stamps = _STAMP.findall(raw)
        line = clean_line(_STAMP.sub("", raw))
        if not line:
            continue
        plain.append(line)
        for minutes, seconds in stamps:
            stamped.append((max(0.0, int(minutes) * 60 + float(seconds.replace(":", ".")) - offset), line))
    if stamped and len(stamped) >= 0.6 * len(plain):
        stamped.sort(key=lambda x: x[0])
        return Lyrics([x[1] for x in stamped], [x[0] for x in stamped])
    return Lyrics(plain)


def _get(client: httpx.Client, path: str, params: dict[str, str | int]) -> httpx.Response:
    r = client.get(path, params=params)
    if r.status_code == 429:
        wait = float(r.headers.get("Retry-After", "5") or 5)
        if wait <= 20:
            time.sleep(wait * (1 + 0.3 * random.random()))
            r = client.get(path, params=params)
    return r


def from_lrclib(artist: str, title: str, duration: float, cfg: LyricsCfg,
                transport: httpx.BaseTransport | None = None) -> Lyrics | None:
    if not title.strip():
        return None
    try:
        with httpx.Client(base_url=cfg.lrclib_url, timeout=20, transport=transport,
                          headers={"User-Agent": cfg.user_agent}) as c:
            record = None
            if artist.strip():
                r = _get(c, "/api/get", {"artist_name": artist, "track_name": title, "duration": round(duration)})
                record = r.json() if r.status_code == 200 else None
            if not record or not (record.get("syncedLyrics") or record.get("plainLyrics")):
                params: dict[str, str | int] = {"track_name": title}
                if artist.strip():
                    params["artist_name"] = artist
                r = _get(c, "/api/search", params)
                found = [x for x in (r.json() if r.status_code == 200 else []) if x.get("plainLyrics")]
                if not artist.strip():  # a title alone is ambiguous: only trust a matching length
                    found = [x for x in found if abs((x.get("duration") or 0) - duration) <= 3]
                found.sort(key=lambda x: (abs((x.get("duration") or 0) - duration) > 3, not x.get("syncedLyrics"),
                                          abs((x.get("duration") or 0) - duration)))
                record = found[0] if found else None
    except (httpx.HTTPError, ValueError) as e:
        log.warning("LRCLIB lookup failed: %s", e)
        return None
    if not record or record.get("instrumental"):
        return None
    # line times only help if they belong to this version of the song
    same = abs((record.get("duration") or 0) - duration) <= 3
    out = parse(record.get("syncedLyrics") if same and record.get("syncedLyrics") else record.get("plainLyrics") or "")
    if not out.lines and record.get("syncedLyrics"):
        out = parse(record["syncedLyrics"])
        out.times = out.times if same else None
    out.source = "lrclib"
    return out if out.lines else None


def transcribe(vocals: Path, cfg: LyricsCfg, duration: float, progress: Progress = quiet) -> Lyrics | None:
    """faster-whisper on the vocal stem, with word timings."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    import torch

    cuda = torch.cuda.is_available()
    progress(0.02, f"Loading the {cfg.whisper_model} speech model")
    device, precision = ("cuda", "float16") if cuda else ("cpu", "int8")
    model = WhisperModel(cfg.whisper_model, device=device, compute_type=precision)
    segments, info = model.transcribe(
        str(vocals), language=cfg.language or None, word_timestamps=True, vad_filter=True,
        condition_on_previous_text=False, beam_size=5,
    )
    lines: list[Line] = []
    for seg in segments:
        progress(min(0.99, seg.end / max(duration, 1)), "Transcribing the vocals")
        if seg.no_speech_prob > 0.8 and seg.avg_logprob < -1:
            continue
        heard = [w for w in seg.words or [] if w.word.strip()]
        words = [Word(w.word.strip(), w.start, w.end, round(w.probability, 3)) for w in heard]
        lines.extend(split_words(words))
    if sum(len(x.words) for x in lines) < 4:
        return None
    song = SongWords(lines, "whisper", "transcribed", info.language)
    return Lyrics([x.text for x in lines], None, "whisper", song)


def split_words(words: list[Word], limit: int = 42) -> list[Line]:
    """Break a long transcribed segment into singable lines at pauses, punctuation or length."""
    out: list[list[Word]] = []
    for w in words:
        cur = out[-1] if out else None
        size = sum(len(x.text) + 1 for x in cur) if cur else 0
        if cur is None or w.start - cur[-1].end > 0.7 or size + len(w.text) > limit or (
            size > limit * 0.5 and cur[-1].text[-1] in ",.!?;:"
        ):
            out.append([w])
        else:
            cur.append(w)
    return [Line(" ".join(w.text for w in x), x) for x in out]


def find(
    user_text: str, artist: str, title: str, duration: float, vocals: Callable[[], Path], cfg: LyricsCfg,
    progress: Progress = quiet, listen: bool = True,
) -> Lyrics:
    """Best available lyrics; an empty result means none were found (the song may be instrumental).
    `listen` allows the speech model as a last resort."""
    if user_text.strip():
        out = parse(user_text)
        if out.lines:
            out.source = "lrc" if out.times else "user"
            return out
    if cfg.use_lrclib:
        progress(0.05, "Looking up lyrics on LRCLIB")
        if out := from_lrclib(artist, title, duration, cfg):
            return out
    if not listen:
        return Lyrics()
    progress(0.1, "No lyrics found online, listening to the vocals")
    return transcribe(vocals(), cfg, duration, progress) or Lyrics()

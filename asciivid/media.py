"""Thin wrappers around ffmpeg and ffprobe."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

from .errors import MediaError

log = logging.getLogger(__name__)

Progress = Callable[[float, str], None]


def quiet(_p: float, _msg: str = "") -> None:
    """A progress callback that does nothing."""


@dataclass
class MediaInfo:
    duration: float
    width: int
    height: int
    fps: Fraction
    variable_fps: bool
    has_audio: bool
    rotated: bool = False
    square_pixels: bool = True
    title: str = ""
    artist: str = ""


def tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaError(f"{name} was not found. Install ffmpeg and make sure it is on your PATH (see the README).")
    return path


def _tail(text: str, lines: int = 4) -> str:
    return " / ".join([s for s in text.strip().splitlines() if s.strip()][-lines:])


def run_ffmpeg(args: Sequence[str | Path], what: str, duration: float = 0, progress: Progress = quiet) -> None:
    """Run ffmpeg, reporting progress when the output duration is known."""
    cmd = [tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-progress", "pipe:1",
           *map(str, args)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as p:
        log = []
        assert p.stdout
        for line in p.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and duration and value.lstrip("-").isdigit():
                progress(min(1.0, max(0, int(value)) / 1e6 / duration), what)
            elif not value or " " in key:
                log.append(line)
    if p.returncode:
        raise MediaError(f"{what} failed: {_tail(''.join(log)) or 'ffmpeg error'}")


def _fraction(text: str) -> Fraction:
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def _ffprobe(path: Path, kind: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Streams, container information and lower-cased tags of a file."""
    cmd = [tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise MediaError(f"This file could not be read as {kind}: {_tail(r.stderr, 1)}")
    data = json.loads(r.stdout)
    fmt = data.get("format", {})
    return data.get("streams", []), fmt, {k.lower(): v for k, v in fmt.get("tags", {}).items()}


@dataclass
class SoundInfo:
    duration: float
    title: str = ""
    artist: str = ""


def probe_sound(path: Path) -> SoundInfo:
    """Like probe, for a song: only the sound has to be there."""
    streams, fmt, tags = _ffprobe(path, "a song")
    sound = next((s for s in streams if s["codec_type"] == "audio"), None)
    if sound is None:
        raise MediaError("The song file has no sound in it.")
    return SoundInfo(float(fmt.get("duration") or sound.get("duration") or 0), tags.get("title", ""),
                     tags.get("artist", ""))


def probe(path: Path) -> MediaInfo:
    streams, fmt, tags = _ffprobe(path, "a video")
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise MediaError("This file has no video track.")
    avg, real = _fraction(video.get("avg_frame_rate", "0")), _fraction(video.get("r_frame_rate", "0"))
    rotation = next((int(float(d.get("rotation", 0))) for d in video.get("side_data_list", []) if "rotation" in d), 0)
    return MediaInfo(
        duration=float(fmt.get("duration") or video.get("duration") or 0),
        width=int(video["width"]), height=int(video["height"]), fps=avg or real,
        variable_fps=bool(avg and real and abs(float(avg) - float(real)) / float(avg) > 0.005),
        has_audio=any(s["codec_type"] == "audio" for s in streams),
        rotated=rotation % 360 != 0,
        square_pixels=video.get("sample_aspect_ratio", "1:1") in ("1:1", "0:1", "N/A"),
        title=tags.get("title", ""), artist=tags.get("artist", ""),
    )


@lru_cache(maxsize=1)
def _can_tonemap() -> bool:
    r = subprocess.run([tool("ffmpeg"), "-hide_banner", "-filters"], capture_output=True, text=True, errors="replace")
    return " zscale " in r.stdout and " tonemap " in r.stdout


def color_filters(path: Path) -> list[str]:
    """ffmpeg filters that turn decoded pictures into RGB with the colours a video player would show."""
    streams, _, _ = _ffprobe(path, "a video")
    v = next((s for s in streams if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), {})
    if v.get("color_transfer") in ("smpte2084", "arib-std-b67"):  # HDR, as phones record it
        if _can_tonemap():
            return ["format=yuv444p10le", "zscale=t=linear:npl=203", "format=gbrpf32le", "zscale=p=bt709",
                    "tonemap=mobius:desat=0", "zscale=t=bt709:m=gbr:r=pc", "format=gbrp"]
        log.warning("This ffmpeg cannot convert HDR colours (it lacks zscale), so they will look pale.")
    unlabelled = v.get("color_space", "unknown") == "unknown" and v.get("pix_fmt", "").startswith("yuv")
    if unlabelled and max(v.get("width", 0), v.get("height", 0)) >= 1280:
        return ["format=yuv444p", "scale=in_color_matrix=bt709"]  # ffmpeg would assume the SD standard
    return []


def output_fps(source: Fraction, setting: float | str, fallback: float, maximum: float) -> Fraction:
    """The frame rate to render at: the source's own, unless the config says otherwise."""
    fps = source if setting == "source" else Fraction(setting).limit_denominator(1001)
    if not 5 <= fps <= 240:
        fps = Fraction(fallback).limit_denominator(1001)
    while fps > maximum:
        fps /= 2
    while setting == "source" and fps < 20 and fps * 2 <= maximum:  # old clips: keep the code panel moving smoothly
        fps *= 2
    return fps

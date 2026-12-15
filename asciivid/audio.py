"""Stage 2: full-quality WAV for analysis, plus small files for the browser."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .data import write_json
from .media import Progress, quiet, run_ffmpeg

RATE = 44100


def extract(video: Path, wav: Path, duration: float, progress: Progress = quiet) -> None:
    tmp = wav.with_suffix(".part.wav")
    run_ffmpeg(["-i", video, "-vn", "-ac", "2", "-ar", str(RATE), "-c:a", "pcm_s16le", tmp],
               "Extracting the audio", duration, progress)
    tmp.replace(wav)


def browser_files(wav: Path, m4a: Path, peaks: Path, points: int = 1600) -> None:
    """A light audio file and its waveform, for the clip picker."""
    run_ffmpeg(["-i", wav, "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", m4a], "Preparing the waveform")
    data, rate = sf.read(wav, dtype="float32", always_2d=True)
    mono = np.abs(data.mean(1))
    edges = np.linspace(0, len(mono), points + 1).astype(int)
    values = [float(mono[a:b].max()) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:], strict=True)]
    top = max(max(values), 1e-6)
    write_json(peaks, {"duration": len(mono) / rate, "peaks": [round(v / top, 3) for v in values]})


def load_mono(path: Path, rate: int) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=rate, mono=True)
    return y


def loudness(path: Path) -> tuple[list[float], float]:
    """RMS curve 0..1 of a file, and the seconds between its values."""
    import librosa

    rms = librosa.feature.rms(y=load_mono(path, 22050), hop_length=1024)[0]
    top = max(float(np.quantile(rms, 0.95)), 1e-6)
    return [float(min(1.0, v / top)) for v in rms], 1024 / 22050

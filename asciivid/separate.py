"""Stage 3: split the song into vocals and drums with Demucs."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import SeparateCfg
from .media import Progress, quiet

log = logging.getLogger(__name__)


def available() -> bool:
    return importlib.util.find_spec("demucs") is not None


def devices(setting: str) -> list[str]:
    """Devices to try, best first. The CPU is always the last resort."""
    import torch

    if setting != "auto":
        return list(dict.fromkeys([setting, "cpu"]))
    out = []
    if torch.cuda.is_available():
        out.append("cuda")
    if torch.backends.mps.is_available():
        out.append("mps")
    return [*out, "cpu"]


def separate(wav: Path, vocals: Path, drums: Path, cfg: SeparateCfg, progress: Progress = quiet) -> list[str]:
    """Writes mono vocals.wav and drums.wav. Returns warnings for the user."""
    if cfg.enabled and available():
        for device in devices(cfg.device):
            try:
                _demucs(wav, vocals, drums, cfg.model, device, progress)
                return []
            except Exception as e:  # out of memory, unsupported op: the next device may still work
                log.warning("demucs on %s failed: %s", device, e)
        why = "Vocal separation failed"
    else:
        why = "Demucs is not installed" if cfg.enabled else "Vocal separation is switched off"
    _approximate(wav, vocals, drums, progress)
    return [f"{why}, so a rough vocal filter was used. Word timings may be less accurate."]


def _write(path: Path, data: np.ndarray, rate: int) -> None:
    tmp = path.with_suffix(".part.wav")
    sf.write(tmp, np.clip(data, -1, 1), rate, subtype="PCM_16")
    tmp.replace(path)


def _demucs(wav: Path, vocals: Path, drums: Path, name: str, device: str, progress: Progress) -> None:
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    progress(0.0, f"Loading {name}")
    model = get_model(name).eval()
    audio, rate = sf.read(wav, dtype="float32", always_2d=True)
    if rate != model.samplerate:
        raise ValueError(f"expected {model.samplerate} Hz audio, got {rate}")
    mix = torch.from_numpy(audio.T.copy())
    if mix.shape[0] == 1:
        mix = mix.repeat(2, 1)
    mean, std = mix.mean(), mix.std() + 1e-8
    mix = (mix - mean) / std
    picks = [model.sources.index("vocals"), model.sources.index("drums")]
    total = mix.shape[1]
    out = np.zeros((2, total), np.float32)
    # work in blocks with context on both sides: steady memory use and real progress
    block, context = 40 * rate, 4 * rate
    with torch.no_grad():
        for a in range(0, total, block):
            b = min(total, a + block)
            lo, hi = max(0, a - context), min(total, b + context)
            est = apply_model(model, mix[None, :, lo:hi], device=device, shifts=0, split=True, overlap=0.25)[0]
            stems = (est[picks] * std + mean).mean(1).cpu().numpy()
            out[:, a:b] = stems[:, a - lo : b - lo]
            progress(b / total, f"Separating vocals and drums ({device})")
    if not np.isfinite(out).all():
        raise ValueError("the model returned invalid samples")
    _write(vocals, out[0], rate)
    _write(drums, out[1], rate)


def _approximate(wav: Path, vocals: Path, drums: Path, progress: Progress) -> None:
    """Without Demucs: centre channel in the voice band, and the percussive part of the mix."""
    import librosa
    from scipy.signal import butter, sosfiltfilt

    audio, rate = sf.read(wav, dtype="float32", always_2d=True)
    centre = audio.mean(1)
    progress(0.2, "Filtering vocals")
    sos = butter(4, [180, 3800], "bandpass", fs=rate, output="sos")
    harmonic, percussive = librosa.effects.hpss(centre)
    _write(vocals, sosfiltfilt(sos, harmonic).astype(np.float32), rate)
    progress(0.9, "Filtering drums")
    _write(drums, percussive, rate)

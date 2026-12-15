"""Stage 6: beats, bars, loudness, repetition and sections."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import load_mono
from .data import Analysis, Section
from .media import Progress, quiet

RATE = 22050
HOP = 512


def _unit(x: np.ndarray, q: float = 0.97) -> np.ndarray:
    top = float(np.quantile(x, q)) if len(x) else 0
    return np.clip(x / top, 0, 1) if top > 1e-9 else np.zeros_like(x)


def _onsets(y: np.ndarray, **kw: float) -> np.ndarray:
    """Onset strength. librosa reports rises one frame late, which would show as a lagging pulse."""
    import librosa

    o = librosa.onset.onset_strength(y=y, sr=RATE, hop_length=HOP, **kw)
    return np.append(o[1:], 0.0)


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def estimate_tempo(onset: np.ndarray, hop: float) -> float:
    """Tempo whose beat, half bar, bar and two bars all line up with the onsets.

    Looking at several multiples avoids the 3:2 and 4:3 mistakes a single lag makes.
    """
    x = onset - onset.mean()
    size = 2 ** int(np.ceil(np.log2(2 * len(x))))
    spectrum = np.fft.rfft(x, size)
    ac = np.fft.irfft(spectrum * np.conj(spectrum))[: len(x)]
    ac = ac / (ac[0] + 1e-9)
    bpm = np.arange(56, 200, 0.25)
    period = 60 / bpm / hop
    lags = np.arange(len(ac))
    score = np.zeros(len(bpm))
    for multiple, weight in ((1, 1.6), (2, 1.0), (4, 1.2), (8, 0.8), (16, 0.5)):
        score += weight * np.interp(period * multiple, lags, ac, right=0)
    prior = np.exp(-0.5 * (np.log2(bpm / 118) / 0.75) ** 2)
    return float(bpm[np.argmax(np.maximum(score, 0) * prior)])


def track_beats(onset: np.ndarray) -> tuple[float, np.ndarray]:
    import librosa

    guess = estimate_tempo(onset, HOP / RATE)
    _, beats = librosa.beat.beat_track(
        onset_envelope=onset, sr=RATE, hop_length=HOP, units="time", trim=False, bpm=guess, tightness=200)
    beats = np.asarray(beats, float)
    if len(beats) < 5:
        return guess, beats
    # least squares over steady stretches is finer than the 23 ms grid of single beats
    gaps = np.diff(beats)
    steady = np.abs(gaps - np.median(gaps)) < 0.06
    return 60 / float(gaps[steady].mean()), beats


def find_downbeats(beats: np.ndarray, low: np.ndarray, chroma: np.ndarray, hop: float) -> np.ndarray:
    """Assume 4/4 and take the phase whose beats have the most bass and chord changes."""
    if len(beats) < 8:
        return beats[::4]
    idx = np.clip(np.round(beats / hop).astype(int), 0, len(low) - 1)
    bass = np.array([low[max(0, i - 2) : i + 3].max() for i in idx])
    # harmony of the beat that starts here against the beat before it
    ends = [*idx[1:], chroma.shape[1]]
    mean = np.stack([chroma[:, a : max(b, a + 1)].mean(1) for a, b in zip(idx, ends, strict=True)], 1)
    mean /= np.linalg.norm(mean, axis=0, keepdims=True) + 1e-9
    change = np.concatenate([[0], 1 - (mean[:, 1:] * mean[:, :-1]).sum(0)])
    score = bass / (bass.mean() + 1e-9) + 1.5 * change / (change.mean() + 1e-9)
    phase = max(range(4), key=lambda p: score[p::4].mean())
    return beats[phase::4]


def repetition_curve(chroma: np.ndarray, step: float, context: float = 4.0, min_lag: float = 8.0) -> np.ndarray:
    """How strongly each moment reappears elsewhere, from a chroma self-similarity matrix."""
    k = max(1, round(context / step))
    n = chroma.shape[1]
    lag = round(min_lag / step)
    if n < k + lag + 2:
        return np.zeros(n)
    x = chroma - chroma.mean(1, keepdims=True)
    stacked = np.concatenate([x[:, i : n - k + i + 1] for i in range(k)], 0)
    stacked = stacked / (np.linalg.norm(stacked, axis=0, keepdims=True) + 1e-9)
    sim = stacked.T @ stacked
    i, j = np.indices(sim.shape)
    sim[np.abs(i - j) < lag] = -1
    top = np.sort(sim, 1)[:, -2:].mean(1)
    lo, hi = np.quantile(top, 0.1), np.quantile(top, 0.97)
    rep = np.clip((top - lo) / max(hi - lo, 0.05), 0, 1)
    out = np.zeros(n)
    hits = np.zeros(n)
    for s in range(len(rep)):  # each window speaks for all the time it covers
        out[s : s + k] += rep[s]
        hits[s : s + k] += 1
    return out / np.maximum(hits, 1)


def find_sections(features: np.ndarray, step: float, duration: float) -> list[Section]:
    """Section boundaries plus a label shared by sections that sound alike."""
    import librosa

    n = features.shape[1]
    k = int(np.clip(round(duration / 18), 1, 14))
    if n < 2 * k or k < 2:
        return [Section(0, round(duration, 2), 0)]
    z = (features - features.mean(1, keepdims=True)) / (features.std(1, keepdims=True) + 1e-9)
    cuts = librosa.segment.agglomerative(z, k) * step
    edges = [0.0]
    for c in cuts:
        if c - edges[-1] >= 5 and duration - c >= 5:
            edges.append(float(c))
    edges.append(duration)
    means, out = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        m = z[:, int(a / step) : max(int(a / step) + 1, int(b / step))].mean(1)
        m = m / (np.linalg.norm(m) + 1e-9)
        sims = [float(m @ x) for x in means]
        label = int(np.argmax(sims)) if sims and max(sims) > 0.75 else len(means)
        if label == len(means):
            means.append(m)
        out.append(Section(round(a, 2), round(b, 2), label))
    return out


def analyze(wav: Path, drums: Path | None, vocals: Path | None, progress: Progress = quiet) -> Analysis:
    import librosa

    y = load_mono(wav, RATE)
    duration = len(y) / RATE
    hop = HOP / RATE
    progress(0.15, "Measuring loudness")
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    n = len(rms)

    d = load_mono(drums, RATE) if drums and drums.exists() else y
    # songs without drums: the separated stem is nearly silent, so listen to the full mix
    if float(np.sqrt((d**2).mean())) < 0.08 * float(np.sqrt((y**2).mean()) + 1e-9):
        d = y
    progress(0.3, "Finding the beat")
    low = _onsets(d, fmax=160, n_mels=8)
    beat_onset = _onsets(d)
    beat_onset = beat_onset / (beat_onset.std() + 1e-9) + low / (low.std() + 1e-9)  # kicks count too
    tempo, beats = track_beats(beat_onset)
    if len(beats) < 4:  # ambient or silent: fall back to a steady pulse
        tempo = 100.0
        beats = np.arange(0, duration, 0.6)

    progress(0.55, "Finding bars and sections")
    chroma = librosa.feature.chroma_cqt(y=y, sr=RATE, hop_length=HOP)
    downbeats = find_downbeats(beats, _fit(low, n), chroma, hop)

    step = 0.5
    per = max(1, round(step / hop))
    real = per * hop

    def pool(x: np.ndarray) -> np.ndarray:
        m = x.shape[1] // per
        return x[:, : m * per].reshape(x.shape[0], m, per).mean(2)

    coarse = librosa.util.normalize(pool(chroma), axis=0)
    rep = repetition_curve(coarse, real)
    mfcc = pool(librosa.feature.mfcc(y=y, sr=RATE, hop_length=HOP, n_mfcc=13))
    size = min(mfcc.shape[1], coarse.shape[1])
    sections = find_sections(np.concatenate([mfcc[:, :size], coarse[:, :size] * 1.5]), real, duration)

    if vocals and vocals.exists():
        v = librosa.feature.rms(y=load_mono(vocals, RATE), hop_length=HOP)[0]
        # relative to the song too, so a silent stem does not look like singing
        v = np.clip(v / max(float(np.quantile(v, 0.95)), 0.1 * float(rms.max()), 1e-6), 0, 1)
    else:
        v = np.zeros(n)
    progress(0.95, "Saving the analysis")
    t = np.arange(n) * hop
    r3 = lambda x: [round(float(a), 3) for a in x]  # noqa: E731
    return Analysis(
        duration=round(duration, 3), tempo=round(tempo, 2), beats=r3(beats), downbeats=r3(downbeats), hop=hop,
        onset=r3(_unit(_fit(_onsets(y), n), 0.995)),
        rms=r3(_unit(rms)), vocals=r3(_fit(v, n)),
        repetition=r3(np.interp(t, np.arange(len(rep)) * real, rep)), sections=sections,
    )

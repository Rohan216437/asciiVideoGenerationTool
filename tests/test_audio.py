import numpy as np
import pytest

from asciivid import envelopes, styles
from asciivid.analyze import estimate_tempo
from asciivid.config import Config
from asciivid.data import Analysis, Line, Section, SongWords, Word


def make_analysis(**kw) -> Analysis:
    beats = [0.5 * i for i in range(120)]
    hop = 0.02
    n = int(60 / hop)
    base = dict(duration=60.0, tempo=120.0, beats=beats, downbeats=beats[::4], hop=hop, onset=[0.1] * n, rms=[0.5] * n,
                vocals=[1.0] * n, repetition=[0.0] * n, sections=[Section(0, 30, 0), Section(30, 60, 1)])
    return Analysis(**(base | kw))


def test_beat_pulse_has_instant_attack_and_exponential_decay():
    env = envelopes.build(make_analysis(), 10.0, 100, 400)
    on = int(round(0.5 * 100))
    assert env.beat[on] == pytest.approx(1.0, abs=1e-3)
    assert env.beat[on - 1] < 0.05  # nothing before the hit
    assert env.beat[on + 12] == pytest.approx(np.exp(-1), abs=0.03)  # 120 ms time constant
    assert np.all(np.diff(env.beat[on : on + 49]) < 0)


def test_downbeats_are_stronger_and_counted():
    env = envelopes.build(make_analysis(), 10.0, 100, 400)
    assert env.downbeat[0] == pytest.approx(1.0, abs=1e-3)  # 10.0 s is a bar line
    assert env.downbeat[50] < 0.1
    assert env.beats_done[-1] == 8 and env.downbeats_done[-1] == 2


def test_glitches_are_rare_and_short():
    onset = [0.1] * 3000
    for i in (600, 610, 900, 1200):
        onset[i] = 1.0
    env = envelopes.build(make_analysis(onset=onset), 10.0, 50, 1000)
    starts = np.where(np.diff((env.glitch > 0).astype(int)) == 1)[0]
    assert len(starts) <= 3  # the one at 12.2 s is too close to the one before it
    assert (env.glitch > 0).mean() < 0.05


def test_palette_moves_smoothly_over_one_bar_at_a_section_change():
    style = styles.presets()["sunset-duotone"].model_copy(deep=True)
    style.shift.mode = "none"
    env = envelopes.build(make_analysis(), 20.0, 30, 600)
    track = envelopes.palette_track(style, env)
    at, bar = 10 * 30, 2 * 30
    assert np.allclose(track.accent[0], track.accent[at])
    steps = np.abs(np.diff(track.accent, axis=0)).max(1)
    assert steps.max() < 15  # no jump anywhere
    assert not np.allclose(track.accent[at], track.accent[at + bar], atol=5)
    assert np.allclose(track.accent[at + bar + 2], track.accent[-1], atol=1)


def test_analysis_finds_tempo_beats_and_bars(song, analysis):
    assert analysis.tempo == pytest.approx(120, abs=0.5)
    truth = np.array(song.beats)
    error = [np.abs(truth - b).min() for b in analysis.beats if b < song.duration - 1]
    assert np.median(error) < 0.015
    bars = np.array(song.downbeats)
    assert np.median([np.abs(bars - b).min() for b in analysis.downbeats]) < 0.02


@pytest.mark.parametrize("bpm", [84, 97, 112, 128, 150])
def test_tempo_estimate_avoids_three_to_two_mistakes(bpm):
    hop, n = 512 / 22050, 2600
    onset = np.zeros(n)
    for k in range(int(n * hop * bpm / 60 * 2)):
        i = int(round(k * 30 / bpm / hop))
        if i < n:
            onset[i] = {0: 1.0, 2: 0.8}.get(k % 4, 0.35)
    assert estimate_tempo(onset, hop) == pytest.approx(bpm, rel=0.01)


def repeated_song() -> SongWords:
    """Verse lines are unique, the chorus (40-60 s and 100-120 s) repeats."""
    lines = []
    for block, start in (("v1", 10), ("c", 40), ("v2", 70), ("c", 100)):
        for k in range(5):
            verse = f"{block} unique words {'xyzqw'[k] * 5} {k}"
            text = f"we sing the chorus number {k} again" if block == "c" else verse
            a = start + k * 4
            tokens = text.split()
            lines.append(Line(text, [Word(w, a + j * 0.4, a + j * 0.4 + 0.35) for j, w in enumerate(tokens)]))
    return SongWords(lines, "user", "forced")


def song_analysis() -> Analysis:
    hop, n = 0.05, int(140 / 0.05)
    t = np.arange(n) * hop
    chorus = ((t >= 40) & (t < 60)) | ((t >= 100) & (t < 120))
    beats = [0.5 * i for i in range(280)]
    return Analysis(140, 120, beats, beats[::4], hop, [0.1] * n, list(np.where(chorus, 1.0, 0.5)),
                    [1.0] * n, list(chorus.astype(float)), [])


def test_clip_picker_prefers_the_repeated_chorus():
    from asciivid.clip_pick import pick

    cfg = Config()
    found = pick(repeated_song(), song_analysis(), cfg)
    assert len(found) == 3
    best = found[0]
    assert best.clip_type == "chorus" and "chorus" in best.reason
    shared = max(min(best.end, b) - max(best.start, a) for a, b in ((40, 57), (100, 117)))
    assert shared >= 15
    assert [c.score for c in found] == sorted((c.score for c in found), reverse=True)


def test_clips_respect_limits_and_line_edges():
    from asciivid.clip_pick import pick

    cfg, words = Config(), repeated_song()
    for c in pick(words, song_analysis(), cfg):
        assert cfg.clip.min_length - 1e-6 <= c.length <= cfg.clip.max_length + 1e-6
        stop = c.end - cfg.endcard_seconds
        for line in words.lines:
            assert not line.start + 0.05 < c.start < line.end - 0.05
            assert not line.start + 0.05 < stop < line.end - 0.05
        assert c.parts["word_cut_penalty"] == 0


def test_clip_starts_shortly_before_a_line():
    from asciivid.clip_pick import pick

    words = repeated_song()
    best = pick(words, song_analysis(), Config())[0]
    lead = min(x.start - best.start for x in words.lines if x.start >= best.start - 0.01)
    assert 0 <= lead <= 1.3


def test_clip_picker_handles_songs_without_lyrics_and_short_songs(analysis):
    from asciivid.clip_pick import pick

    found = pick(SongWords(), song_analysis(), Config())
    assert found and "instrumental" in found[0].reason
    short = make_analysis(duration=20.0)
    only = pick(SongWords(), short, Config())[0]
    assert only.start == 0 and only.end == pytest.approx(20, abs=0.01)


def test_lyric_sections_follow_the_chorus(song, analysis):
    from asciivid.clip_pick import lyric_sections

    starts = [s.start for s in lyric_sections(song.words, analysis).sections]
    for a, _ in song.choruses:
        assert min(abs(s - a) for s in starts) < 0.6
    assert starts == sorted(starts) and starts[0] == 0

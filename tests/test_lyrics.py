import math

import httpx
import numpy as np
import pytest

from asciivid import align
from asciivid.config import AlignCfg, LyricsCfg
from asciivid.data import Line, SongWords, Word
from asciivid.lyrics import Lyrics, from_lrclib, parse, split_words


def check(words, duration, low=0.08):
    for a, b in zip(words, words[1:], strict=False):
        assert a.end <= b.start + 1e-6 and a.start <= b.start
    for w in words:
        assert w.end - w.start >= low - 2e-3 and 0 <= w.start and w.end <= duration + 1e-6


def test_plain_lyrics_lose_their_tags():
    out = parse("[Verse 1]\nHello there\n\nChorus:\n(Chorus x2)\n♪\nLight me up (x2)\n[Guitar solo]\nGoodbye {soft}")
    assert out.lines == ["Hello there", "Light me up", "Goodbye"] and out.times is None


def test_lrc_with_repeated_stamps_offset_and_word_tags():
    out = parse("[ar:Someone]\n[offset:500]\n[00:10.50][01:00.00]Again and again\n"
                "[00:05.00]<00:05.00>First <00:05.50>line")
    assert out.lines == ["First line", "Again and again", "Again and again"]
    assert out.times == [4.5, 10.0, 59.5]


def test_postprocess_orders_words_and_keeps_minimum_length():
    words = [Word("a", 1.0, 1.0), Word("b", 1.01, 1.02), Word("c", 1.0, 3.0), Word("d", 1.5, 1.6)]
    align.postprocess(words, 10)
    check(words, 10)


def test_postprocess_isolates_one_wild_word():
    words = [Word(str(i), i * 1.0, i + 0.5) for i in range(10)]
    words[4] = Word("4", 50.0, 51.0)
    align.postprocess(words, 60)
    check(words, 60)
    assert words[4].low and 3.4 < words[4].start < 5.0
    assert words[5].start == 5.0 and not words[5].low  # the neighbours stay where they were


def test_postprocess_fills_in_missing_times_and_flags_low_confidence():
    words = [Word("a", 1, 1.4, 0.9), Word("b", math.nan, math.nan, 0.0), Word("c", 2, 2.4, 0.1)]
    align.postprocess(words, 10)
    check(words, 10)
    assert [w.low for w in words] == [False, True, True]


def test_postprocess_squeezes_words_into_the_song():
    words = [Word(str(i), 9.9 + i, 10.5 + i) for i in range(5)]
    align.postprocess(words, 10)
    check(words, 10)


def test_transfer_survives_different_word_splitting():
    heard = [Word("don", 1.0, 1.2), Word("'t", 1.2, 1.3), Word("stop", 1.5, 1.9), Word("me now", 2.0, 3.0)]
    out = align.transfer(["Don't", "stop", "me", "now"], heard)
    assert out[0].start == 1.0 and out[0].end == pytest.approx(1.3)
    assert out[1].start == 1.5
    assert out[2].start == 2.0 and 2.3 < out[3].start < 2.6 and out[3].end == 3.0


def test_lines_that_drift_from_the_lrc_are_put_back():
    lyrics = Lyrics(["one two", "three four"], [5.0, 10.0])
    song = align.from_line_times(lyrics, 20)
    for w in song.lines[1].words:
        w.start += 6
        w.end += 6
    assert align.apply_line_times(song, lyrics, 20, 1.5) == 1
    assert song.lines[1].start == 10.0 and song.lines[1].words[0].low
    assert song.lines[0].start == 5.0


def test_estimates_without_an_aligner():
    lyrics = Lyrics(["a b c", "d e"], source="user")
    song, warnings = align.align(lyrics, None, [0.0] * 50 + [1.0] * 50, 0.1, 10, AlignCfg(enabled=False))
    words = list(song.words())
    check(words, 10)
    assert words[0].start > 4.5 and all(w.low for w in words)  # only where somebody sings
    assert any("Low confidence" in w for w in warnings)


def test_no_lyrics_is_a_warning_not_a_crash():
    song, warnings = align.align(Lyrics(), None, [], 0.1, 10, AlignCfg())
    assert not song.lines and "No lyrics" in warnings[0]


def lrclib(handler):
    return from_lrclib("Artist", "Song", 180, LyricsCfg(), httpx.MockTransport(handler))


def test_lrclib_prefers_synced_lyrics():
    def handler(r):
        assert r.url.path == "/api/get" and r.url.params["duration"] == "180"
        return httpx.Response(200, json={"duration": 181, "plainLyrics": "x y", "syncedLyrics": "[00:01.00]x y"})

    out = lrclib(handler)
    assert out.times == [1.0] and out.source == "lrclib"


def test_lrclib_ignores_line_times_of_another_version():
    def handler(r):
        if r.url.path == "/api/get":
            return httpx.Response(404, json={})
        return httpx.Response(200, json=[{"duration": 240, "plainLyrics": "x y\nz", "syncedLyrics": "[00:01.00]x y"}])

    out = lrclib(handler)
    assert out.lines == ["x y", "z"] and out.times is None


def test_lrclib_problems_are_not_fatal():
    def boom(r):
        raise httpx.ConnectError("offline")

    assert lrclib(boom) is None
    assert lrclib(lambda r: httpx.Response(200, json={"instrumental": True, "plainLyrics": None})
                  if r.url.path == "/api/get" else httpx.Response(200, json=[])) is None


def test_transcribed_segments_are_split_into_lines():
    words = [Word(f"word{i}", i * 0.4, i * 0.4 + 0.3) for i in range(20)]
    words[10].start += 0  # a long breath before word 10
    for w in words[10:]:
        w.start += 2
        w.end += 2
    lines = split_words(words)
    assert all(len(x.text) <= 48 for x in lines)
    assert any(x.words[0].text == "word10" for x in lines)
    assert [w.text for x in lines for w in x.words] == [w.text for w in words]


def test_lost_words_come_back_across_an_instrumental_break():
    from asciivid.align import close_leaps

    lost = [Word("in", 10.0, 10.2, 0.9), Word("the", 10.2, 10.4, 0.1), Word("fake", 21.0, 21.2, 0.0)]
    pause = [Word("wait", 30.0, 30.5, 0.9), Word("now", 36.0, 36.5, 0.9)]  # sung after a real pause
    song = SongWords([Line("in the fake", lost), Line("wait now", pause)], "user", "forced")
    assert close_leaps(song, 60, 0.35, 0.1) == 1
    assert 10.4 <= lost[2].start < 11.5 and lost[2].low
    assert pause[1].start == 36.0


def singing(starts, sung, duration, hop=0.05):
    """A vocal curve: loud while a line is sung, with some noise."""
    t = np.arange(int(duration / hop)) * hop
    level = np.random.default_rng(1).uniform(0, 0.25, len(t))
    for a, d in zip(starts, sung, strict=True):
        level[(t >= a) & (t < a + d)] += 0.6
    return level.tolist(), hop


@pytest.mark.parametrize("scale, shift", [(0.921, 0.85), (1.2, -1.0), (1.0, 4.0), (1.0, 0.1), (0.8, 0.0)])
def test_lyrics_of_another_version_are_brought_to_this_speed(scale, shift):
    rng = np.random.default_rng(3)
    lines = [" ".join(["word"] * int(rng.integers(3, 9))) for _ in range(24)]
    gaps = [len(x.split()) * 0.51 + rng.uniform(0.6, 4) for x in lines]
    times = (3 + np.concatenate([[0], np.cumsum(gaps[:-1])])).tolist()
    real = [t * scale + shift for t in times]
    level, hop = singing(real, [len(x.split()) * 0.51 * scale for x in lines], 190)
    lyrics = Lyrics(lines, times, "lrc")
    song, warnings = align.align(lyrics, None, level, hop, 190, AlignCfg(enabled=False))
    assert max(abs(line.start - t) for line, t in zip(song.lines, real, strict=True)) < 0.35
    assert any("adjusted" in w for w in warnings) == ((scale, shift) != (1.0, 0.1))


def test_speed_is_left_alone_when_nothing_fits_clearly():
    lyrics = Lyrics(["some words here"] * 20, [3 + 5.0 * i for i in range(20)], "lrc")
    noise = np.random.default_rng(2).uniform(0, 1, 3000).tolist()
    assert align.find_speed(lyrics, noise, 0.05, 150) is None
    assert align.find_speed(Lyrics(["a"] * 20), noise, 0.05, 150) is None

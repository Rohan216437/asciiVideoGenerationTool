import time

import numpy as np
import pytest

from asciivid import styles
from asciivid.frame import Frame
from asciivid.render.ascii import STROKES, AsciiRenderer


def frame(style, **kw):
    pal = np.stack([np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)], np.float32) for c in style.palettes[0].colors])
    base = dict(index=0, t=0.0, beat=0.0, downbeat=0.0, since_downbeat=9.0, onset=0.0, energy=0.5, glitch=0.0,
                glitch_id=0, colors=pal, accent=pal[-1], hue=0.0, hue_stat=0.0)
    return Frame(**(base | kw))


def gradient(r):
    w, h = r.source_size
    return np.repeat(np.linspace(0, 255, w).astype(np.uint8)[None, :, None], h, 0).repeat(3, 2)


def plain(**kw):
    """dense-classic without effects or local contrast, so the mapping itself is visible."""
    s = styles.presets()["dense-classic"].model_copy(deep=True)
    for k, v in ({"effects": {}, "detail": 0, "charset": " .:-=+*#%@"} | kw).items():
        setattr(s, k, v)
    return s


def test_gradient_maps_to_rising_density():
    s = plain()
    r = AsciiRenderer(s, 540, 500, 60)
    cells = r.to_cells(gradient(r), frame(s))
    row = cells.chars[10]
    assert np.all(np.diff(row[4:]) >= 0)  # the first cells are near-black and thin out at random
    assert row[0] <= 1 and row[-1] == r.n - 1
    assert len(set(row)) >= r.n - 1  # the whole ramp is used (blank only appears in near-black)
    ink = r.atlas.ink[row]
    assert ink[-5:].mean() > ink[:5].mean() + 0.2


def test_every_cell_column_is_the_same_for_a_horizontal_gradient():
    s = plain()
    r = AsciiRenderer(s, 540, 500, 60)
    chars = r.to_cells(gradient(r), frame(s)).chars
    middle = chars[:, 10:]  # the darkest cells thin out randomly on purpose
    assert (middle == middle[0]).all()


def test_paper_style_is_inverted():
    s = plain(paper=True, color_mode="mono")
    r = AsciiRenderer(s, 540, 500, 60)
    row = r.to_cells(gradient(r), frame(s)).chars[10]
    assert row[0] > row[-1]


def test_floor_keeps_faint_characters_in_dark_areas():
    s = plain(floor=0.2)
    r = AsciiRenderer(s, 540, 500, 60)
    src = np.full((*r.source_size[::-1], 3), 30, np.uint8)
    src[:, -40:] = 255
    cells = r.to_cells(src, frame(s))
    assert (cells.chars[:, :30] > 0).mean() > 0.4


def test_beat_makes_characters_denser():
    s = plain(effects={"density": {"amount": 0.2}})
    quiet, loud = (AsciiRenderer(s, 540, 500, 60) for _ in range(2))
    src = gradient(quiet)
    a = quiet.to_cells(src, frame(s)).chars
    b = loud.to_cells(src, frame(s, beat=1.0, downbeat=1.0)).chars
    assert b.mean() > a.mean()


def test_full_mode_keeps_the_source_hue():
    s = plain(saturation=1.0)
    r = AsciiRenderer(s, 540, 500, 60)
    src = np.zeros((*r.source_size[::-1], 3), np.uint8)
    src[:] = (200, 40, 40)
    red, green, blue = r.to_cells(src, frame(s)).color.mean((0, 1))
    assert red > 2 * green and abs(green - blue) < 2


@pytest.mark.parametrize("name", list(styles.presets()))
def test_every_preset_renders(name):
    s = styles.resolve(name, 11)
    r = AsciiRenderer(s, 270, 250, 60, letters="light me up in letters")
    f = frame(s, beat=1.0, downbeat=1.0, since_downbeat=0.2, glitch=0.9, glitch_id=1, onset=0.9)
    cells = r.to_cells(gradient(r), f)
    out = r.compose(cells)
    assert out.shape == (250, 270, 3) and out.dtype == np.uint8
    assert out.std() > 5
    assert 0 < cells.letters() <= cells.chars.size


def test_speed_at_140_columns():
    s = styles.resolve("neon-pink-blue", 1)
    r = AsciiRenderer(s, 1080, 1000, 140)
    src, f = gradient(r), frame(s)
    r.compose(r.to_cells(src, f))
    best = min(_timed(r, src, f) for _ in range(8))
    assert best < 1 / 30, f"{best * 1000:.1f} ms per frame"


def _timed(r, src, f):
    t = time.perf_counter()
    r.compose(r.to_cells(src, f))
    return time.perf_counter() - t


def stripes(r, degrees):
    """Lines at an angle as seen on the finished picture, clockwise from the horizontal."""
    w, h = r.source_size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.radians(degrees)
    wave = np.sin((y * r.grid.aspect * np.cos(a) - x * np.sin(a)) * 2 * np.pi / 24)
    return np.round((wave * 0.5 + 0.5) * 255).astype(np.uint8)[..., None].repeat(3, 2)


@pytest.mark.parametrize("degrees,expected", [(0, "-="), (35, "\\"), (60, "\\"), (90, "|"), (120, "/"), (145, "/")])
def test_strokes_follow_the_lines_of_the_picture(degrees, expected):
    s = styles.presets()["line-flow"]
    r = AsciiRenderer(s, 540, 500, 60)
    chars = r.to_cells(stripes(r, degrees), frame(s)).chars
    glyphs = [*r.atlas.charset, *(ch for group in STROKES for ch, _ in group)]
    drawn = [glyphs[c] for c in chars[3:-3, 3:-3].ravel() if glyphs[c] != " "]
    assert sum(g in expected for g in drawn) > 0.95 * len(drawn)


def test_flat_areas_keep_the_ramp_in_styles_with_few_strokes():
    s = plain(strokes=0.5)
    r = AsciiRenderer(s, 540, 500, 60)
    src = np.full((*r.source_size[::-1], 3), 120, np.uint8)
    src[:, src.shape[1] // 2 :] = 250
    chars = r.to_cells(src, frame(s)).chars
    middle = r.grid.cols // 2
    assert (chars[:, middle - 1 : middle + 1] >= r.n).any() and (chars[:, 5 : middle - 4] < r.n).all()


def test_full_screen_with_strokes_is_fast_enough():
    s = styles.resolve("line-flow", 1)
    r = AsciiRenderer(s, 1080, 1920, 140)
    src, f = gradient(r), frame(s)
    best = min(_timed(r, src, f) for _ in range(8))
    assert best < 0.08, f"{best * 1000:.1f} ms per frame"

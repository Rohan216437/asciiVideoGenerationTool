import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from asciivid.errors import StudioError
from asciivid.reels import REELS, film
from asciivid.reels.film import CHARS, COLS, PICTURE, ROWS, Camera, Cloud, Film, H, Plate, Printer, W


@pytest.fixture(scope="module", params=sorted(REELS))
def reel(request):
    return REELS[request.param]()


def test_frame_depends_only_on_its_number(reel):
    f = Film(reel, "someone")
    first = f.frame(500)
    f.frame(20)
    assert first.shape == (H, W, 3)
    assert np.array_equal(first, Film(type(reel)(), "someone").frame(500))


def test_every_look_has_its_own_picture(reel):
    assert reel.about and reel.caption and 0 < reel.cover < reel.length
    frames = [Film(type(reel)(look), "someone").frame(round(reel.cover * 30)) for look in reel.looks]
    assert len({f.tobytes() for f in frames}) == len(reel.looks) >= 3
    with pytest.raises(StudioError, match="Choose from"):
        type(reel)("nonsense")


def test_every_moment_has_a_picture_and_a_chapter(reel):
    printer, panel = Printer(), film.SourcePanel(reel)
    for t in np.linspace(0, reel.length - 1 / 30, 9):
        chars, _ = printer.choose(reel.plate(t))
        assert 500 < np.count_nonzero(chars) < ROWS * COLS * 0.95
        name, since = reel.chapter(t)
        assert name in panel.starts and since >= 0
        assert reel.stats(t)


def test_the_source_on_show_fits_the_panel(reel):
    panel = film.SourcePanel(reel)
    visible = (H - PICTURE) // film.CODE_LINE + 2
    for t in np.arange(0, reel.length, 0.5):
        name, since = reel.chapter(t)
        first = int(panel.starts[name] + max(0, since - 0.8) * film.SCROLL)
        for line in panel.lines[first : first + visible]:
            assert len(line) <= 82, line


def test_butterfly_lands_and_leaves():
    from asciivid.reels.monarch import LAND, LEAVE

    fly = REELS["monarch"]().flight
    assert LAND - 0.6 < fly.landed < LAND + 0.5
    assert fly.at(fly.sway, LAND + 2)[1] < -0.1  # the stalk gives way under it
    assert fly.at(fly.pos, LEAVE + 4)[1] > fly.at(fly.pos, LEAVE - 1)[1] + 0.5
    assert np.abs(np.diff(fly.pos, axis=0)).max() < 0.08  # no jumps


def test_strokes_follow_the_surface():
    s = np.linspace(-1, 1, 900)
    for way, want in (((1, 0, 0), "-"), ((0, 1, 0), "|"), ((1, 1, 0), "/"), ((1, -1, 0), "\\")):
        plate = Plate(Camera(np.array([0.0, 0, 4]), np.zeros(3)))
        pos = np.stack(np.meshgrid(s, s), -1).reshape(-1, 2)
        pos = np.column_stack([pos, np.zeros(len(pos))]).astype(np.float32)
        plate.splat(Cloud(pos, np.ones_like(pos), np.broadcast_to(np.float32(way), pos.shape), 0))
        chars, _ = Printer().choose(plate)
        assert CHARS[chars[ROWS // 2, COLS // 2]] == want


def test_render_writes_a_silent_mp4(tmp_path: Path):
    out = tmp_path / "reel.mp4"
    film.render(Film(REELS["monarch"](), "someone"), out, seconds=0.2)
    info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames",
                           "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout
    assert re.findall(r"\w+", info) == ["video", "1080", "1920", "6"]


def test_octopus_takes_the_colour_of_the_rock():
    octopus = REELS["octopus"]()
    skin = np.random.default_rng(0).uniform(-1, 1, (300, 3)).astype(np.float32)
    red = octopus.paint(skin, np.ones(300), 7.0)
    hidden = octopus.paint(skin, np.ones(300), 11.0)
    assert red[:, 0].mean() > 3 * red[:, 2].mean()
    assert np.abs(hidden[:, 0] - hidden[:, 1]).mean() < 0.15
    assert octopus.hidden(7.0) == 0 and octopus.hidden(11.0) == 1


def test_koi_waves_spread_and_fade():
    waves = REELS["koi"]().waves.astype(np.float32)
    assert not waves[: round(6.5 * 30)].any()
    assert 0 < np.abs(waves[-1]).max() < np.abs(waves).max() < 1


def test_hummingbird_throat_flashes_at_one_angle_only():
    bird = REELS["hummingbird"]()
    normal, toward = np.float32([[0, -0.4, 0.9]]), np.float32([0, 0, 1])
    for ahead, bright in ((toward, True), (np.float32([1, 0, 0]), False)):
        _, flash = bird.feathers(normal, ahead, toward[None], toward, bird.back, bird.flat, bird.throat)
        assert (flash.max() > 0.8) == bright

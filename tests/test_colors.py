"""Styles with `color_mode: source` show the colours of the uploaded video, whatever kind of file it is."""

import subprocess
from fractions import Fraction

import numpy as np
import pytest

from asciivid import compose, styles
from asciivid.config import Config
from asciivid.ingest import ingest
from asciivid.media import _can_tonemap, probe
from asciivid.render.ascii import AsciiRenderer
from tests.test_ascii import frame

COLORS = [(255, 0, 0), (0, 0, 255), (0, 200, 80), (200, 120, 90), (110, 60, 40), (40, 70, 50), (128, 128, 128)]


@pytest.mark.parametrize("name", ["lyric-letters", "binary"])
@pytest.mark.parametrize("seed", [1, 2])
def test_colours_of_the_video_stay(name, seed):
    s = styles.resolve(name, seed)
    assert s.color_mode == "source"
    r = AsciiRenderer(s, 540, 500, 70, letters="light me up in letters")
    w, h = r.source_size
    stripes = np.repeat(np.arange(len(COLORS)), -(-w // len(COLORS)))[:w]
    src = np.broadcast_to(np.array(COLORS, np.uint8)[stripes], (h, w, 3)).copy()
    beat = dict(beat=1.0, downbeat=1.0, since_downbeat=0.2, hue=90.0, onset=0.9)
    for f in (frame(s), frame(s, index=1, **beat), frame(s, index=2, **beat, glitch=0.9, glitch_id=1)):
        cells = r.to_cells(src, f)
        shown = cells.color.reshape(-1, 3)
        shown = shown / shown.max(1, keepdims=True)
        want = np.array(COLORS, float) / np.max(COLORS, 1, keepdims=True)
        off = np.abs(shown[:, None] - want[None]).max(-1).min(1)
        assert (off < 0.02).mean() > 0.9  # the rest are cells across two stripes
        if not f.glitch:
            out = r.compose(cells)
            for k, c in enumerate(COLORS):
                x = np.flatnonzero(stripes == k) * 540 // w
                got = out[:, x.min() + 12 : x.max() - 12].mean((0, 1))
                assert np.abs(got / got.max() - want[k]).max() < 0.03, c
                assert got.max() > 0.55 * max(c), c


def picture(path, color, *output, vf="scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"):
    raw = np.full((720, 1280, 3), color, np.uint8).tobytes() * 5
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "10",
                    "-i", "-", "-vf", vf, "-crf", "10", *output, str(path)], input=raw, check=True)
    return path


def decoded(path):
    m = probe(path)
    clip = compose.Clip(source=path, source_size=(m.width, m.height), fps=Fraction(10), audio=None, start=0, end=0.4,
                        words=None, analysis=None, style=None, script="", title="")
    return next(iter(compose.read_frames(clip, Config(), (64, 64), 1))).mean((0, 1))


def test_hd_video_with_and_without_a_colour_label(tmp_path):
    color = (200, 60, 30)
    tagged = picture(tmp_path / "a.mp4", color, "-colorspace", "bt709")
    plain = picture(tmp_path / "b.mp4", color, "-bsf:v", "h264_metadata=matrix_coefficients=2")
    assert decoded(tagged) == pytest.approx(color, abs=4)
    assert decoded(plain) == pytest.approx(color, abs=4)


def test_hdr_from_a_phone_is_converted(tmp_path):
    if not _can_tonemap():
        pytest.skip("this ffmpeg has no zscale")
    color, hlg = (200, 60, 30), "arib-std-b67"
    hdr = picture(tmp_path / "phone.mov", color, "-color_primaries", "bt2020", "-color_trc", hlg, "-colorspace",
                  "bt2020nc", vf="format=gbrp,zscale=pin=bt709:tin=bt709:min=gbr:rin=pc:p=bt2020:t=arib-std-b67"
                                 ":m=bt2020nc:r=tv:npl=203,format=yuv420p10le")
    assert decoded(hdr) == pytest.approx(color, abs=14)
    # phones also store the picture turned, which makes a converted copy: it has to stay labelled as HDR
    turned = tmp_path / "turned.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(hdr), "-c", "copy",
                    str(turned)], check=True)
    assert probe(turned).rotated
    folder = tmp_path / "work"
    folder.mkdir()
    assert decoded(ingest(str(turned), folder, False, need_sound=False).path) == pytest.approx(color, abs=14)

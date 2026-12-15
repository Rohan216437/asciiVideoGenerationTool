"""Puts the panels together and renders a clip (or a small preview of it) to mp4."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import envelopes, layout, script, timeline
from .config import Config
from .data import Analysis, Line, SongWords
from .errors import MediaError
from .frame import Frame
from .media import Progress, _tail, quiet, run_ffmpeg, tool
from .render.ascii import AsciiRenderer, Cells
from .render.codepanel import CodePanel
from .render.endcard import EndCard
from .render.hud import Hud, TabBar, Window
from .styles import Style

log = logging.getLogger(__name__)


@dataclass
class Clip:
    """Everything a render needs. The script text is the single source for the code panel."""

    source: Path
    source_size: tuple[int, int]
    fps: Fraction
    audio: Path | None
    start: float  # seconds into the song
    end: float
    words: SongWords
    analysis: Analysis
    style: Style
    script: str
    title: str
    lyrics_mode: str = "in_code"

    @property
    def length(self) -> float:
        return self.end - self.start


def crop_box(size: tuple[int, int], cfg: Config) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the source area shown in the ASCII panel."""
    w, h = size
    c = cfg.ascii
    if c.fit == "contain":
        return 0, 0, w, h
    want = cfg.layout.width / cfg.layout.ascii_height
    cw, ch = (round(h * want), h) if w / h > want else (w, round(w / want))
    cw, ch = min(w, cw) // 2 * 2, min(h, ch) // 2 * 2
    x, y = round((w - cw) * c.crop_x) // 2 * 2, round((h - ch) * c.crop_y) // 2 * 2
    return x, y, x + cw, y + ch


def clip_lines(words: SongWords, start: float, end: float, endcard: float, mode: str) -> list[Line]:
    """Lyric lines shown for a clip. Lines that would only start under the end card are left out."""
    return words.clipped(start, end - endcard) if mode == "in_code" else []


class Composer:
    """Renders single frames. `cells` must be called in order; `paint` may run in any thread."""

    def __init__(self, clip: Clip, cfg: Config, scale: float = 1.0, frames: int | None = None) -> None:
        self.clip, self.cfg = clip, cfg
        self.L = layout.build(cfg, scale)
        self.fps = float(clip.fps)
        self.total = max(1, round(clip.length * self.fps))
        self.frames = min(frames or self.total, self.total)
        end = cfg.endcard_seconds
        self.env = envelopes.build(clip.analysis, clip.start, self.fps, self.total)
        self.track = envelopes.palette_track(clip.style, self.env)

        lyrics = clip_lines(clip.words, clip.start, clip.end, end, clip.lyrics_mode)
        lines = script.parse(clip.script)
        rows, self.missing = script.map_lyrics(lines, lyrics)
        if self.missing:
            log.warning("lyric lines missing from the script: %s", self.missing)
        self.timeline = timeline.build(
            lines, rows, self.env.beat_times, clip.analysis.tempo, clip.length, end,
            script.lyric_function_range(lines)[0], cfg.code_panel.bar_ease,
        )
        letters = "".join(w.text for w in clip.words.words())
        self.ascii = AsciiRenderer(
            clip.style, self.L.W, self.L.ascii_h, cfg.ascii.columns, cfg.ascii.glyph_aspect,
            cfg.ascii.temporal_smoothing, letters,
        )
        self.endcard = EndCard(self.ascii, cfg.brand.handle, clip.length - end, end) if end else None
        self.hud = Hud(cfg, self.L, clip.style, clip.title, clip.analysis.tempo)
        self.tab = TabBar(cfg, self.L, clip.title, self.fps)
        self.code = CodePanel(
            cfg.code_panel, self.L, clip.style, lines, rows, self.timeline, self.fps, self.frames, cfg.brand.handle,
        )
        self.window = Window(cfg, self.L)

    def frame(self, i: int) -> Frame:
        e, p = self.env, self.track
        return Frame(
            i, i / self.fps, float(e.beat[i]), float(e.downbeat[i]), float(e.since_downbeat[i]), float(e.onset[i]),
            float(e.energy[i]), float(e.glitch[i]), int(e.glitch_id[i]), p.colors[i], p.accent[i],
            float(p.hue[i]), float(p.hue_stat[i]),
        )

    def cells(self, src: np.ndarray, f: Frame) -> Cells:
        cells = self.ascii.to_cells(src, f)
        return self.endcard.apply(cells, f) if self.endcard else cells

    def paint(self, cells: Cells, f: Frame) -> np.ndarray:
        L = self.L
        out = np.empty((L.H, L.W, 3), np.uint8)
        out[: L.ascii_h] = self.hud.draw(self.ascii.compose(cells), f, cells.letters())
        out[L.ascii_h : L.code_y] = self.tab.render(f, bool(self.endcard and self.endcard.active(f.t)))
        out[L.code_y :] = self.code.render(f)
        self.window.apply(out)
        return out


def _decoder_args(clip: Clip, cfg: Config, size: tuple[int, int], seconds: float) -> list[str]:
    w, h = size
    x0, y0, x1, y1 = crop_box(clip.source_size, cfg)
    vf = [f"fps={clip.fps}"]
    if cfg.ascii.fit == "contain":
        have = clip.source_size[0] / clip.source_size[1]
        want = cfg.layout.width / cfg.layout.ascii_height
        iw = max(2, round(w * min(1, have / want)))
        ih = max(2, round(h * min(1, want / have)))
        vf += [f"scale={iw}:{ih}:flags=area", f"pad={w}:{h}:{(w - iw) // 2}:{(h - ih) // 2}:black"]
    else:
        vf += [f"crop={x1 - x0}:{y1 - y0}:{x0}:{y0}", f"scale={w}:{h}:flags=area"]
    return [
        tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{clip.start:.4f}",
        "-t", f"{seconds + 0.5:.4f}", "-i", str(clip.source), "-an", "-sn", "-vf", ",".join(vf),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]


def read_frames(clip: Clip, cfg: Config, size: tuple[int, int], count: int) -> Iterator[np.ndarray]:
    """Exactly `count` source frames; the last one repeats if the picture ends before the song."""
    w, h = size
    n = w * h * 3
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(_decoder_args(clip, cfg, size, count / float(clip.fps)), stdout=subprocess.PIPE,
                             stderr=err, bufsize=n * 4)
        assert p.stdout
        last = None
        try:
            for _ in range(count):
                buf = p.stdout.read(n)
                if len(buf) == n:
                    last = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                elif last is None:
                    err.seek(0)
                    why = _tail(err.read().decode(errors="replace"), 2)
                    raise MediaError(f"No picture at this point of the video. {why}")
                yield last
        finally:
            p.stdout.close()
            p.kill()
            p.wait()


def _encoder_args(clip: Clip, cfg: Config, comp: Composer, seconds: float, out: Path, quick: bool) -> list[str]:
    o = cfg.output
    args = [
        tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{comp.L.W}x{comp.L.H}", "-r", str(clip.fps), "-i", "pipe:0",
    ]
    if clip.audio:
        args += ["-ss", f"{clip.start:.4f}", "-t", f"{seconds:.4f}", "-i", str(clip.audio)]
        fades = [f"afade=t=in:st=0:d={cfg.clip.audio_fade_in}"]
        if cfg.endcard_seconds and seconds >= clip.length - 0.1:
            fades.append(f"afade=t=out:st={clip.length - cfg.endcard_seconds:.3f}:d={cfg.endcard_seconds:.3f}")
        args += ["-af", ",".join([*fades, "apad"]), "-c:a", "aac", "-b:a", o.audio_bitrate, "-ar", "44100"]
    args += [
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:v", "libx264", "-preset", "ultrafast" if quick else o.preset, "-crf", "24" if quick else str(o.crf),
        "-t", f"{seconds:.4f}", "-movflags", "+faststart", str(out),
    ]
    return args


def render(
    clip: Clip, cfg: Config, out: Path, scale: float = 1.0, seconds: float | None = None,
    progress: Progress = quiet,
) -> Composer:
    """Render the clip to `out`. `seconds` renders only the beginning (for previews)."""
    count = round(seconds * float(clip.fps)) if seconds else None
    comp = Composer(clip, cfg, scale, count)
    n = comp.frames
    length = n / comp.fps
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.part.mp4")
    threads = cfg.output.render_threads or max(2, min(6, (os.cpu_count() or 4) - 2))
    with tempfile.TemporaryFile() as err, ThreadPoolExecutor(threads) as pool:
        args = _encoder_args(clip, cfg, comp, length, tmp, scale < 1)
        enc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=err)
        assert enc.stdin
        pending: deque[Future[np.ndarray]] = deque()
        frames = read_frames(clip, cfg, comp.ascii.source_size, n)
        try:
            done = 0

            def flush(limit: int) -> None:
                nonlocal done
                while len(pending) > limit:
                    enc.stdin.write(pending.popleft().result().tobytes())
                    done += 1
                    if done % 15 == 0 or done == n:
                        progress(done / n, f"frame {done} of {n}")

            for i, src in enumerate(frames):
                f = comp.frame(i)
                pending.append(pool.submit(comp.paint, comp.cells(src, f), f))
                flush(threads * 2)
            flush(0)
            enc.stdin.close()
            if enc.wait():
                raise BrokenPipeError
        except BrokenPipeError:
            enc.wait()
            err.seek(0)
            raise MediaError(f"Encoding failed: {_tail(err.read().decode(errors='replace'))}") from None
        finally:
            frames.close()
            if enc.poll() is None:
                enc.kill()
                enc.wait()
            if enc.returncode:
                tmp.unlink(missing_ok=True)
    tmp.replace(out)
    return comp


def cover_time(comp: Composer) -> float:
    """A good still: loud, right after a beat, with the clip well under way and no end card."""
    e = comp.env
    stop = comp.clip.length - comp.cfg.endcard_seconds
    ok = (e.times > min(3.0, stop * 0.3)) & (e.times < stop - 0.5) & (e.glitch == 0)
    if not ok.any():
        return stop / 2
    score = np.where(ok, e.energy + 0.5 * e.downbeat + 0.25 * e.beat, -1)
    return float(e.times[int(score.argmax())])


def save_cover(video: Path, at: float, out: Path) -> None:
    run_ffmpeg(["-ss", f"{at:.3f}", "-i", video, "-frames:v", "1", "-q:v", "3", out], "Saving the cover")

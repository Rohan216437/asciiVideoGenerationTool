"""Puts the panels together and renders a clip (or a small preview of it) to mp4."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from . import envelopes, layout, script, timeline
from .config import Config
from .data import Analysis, Line, SongWords
from .errors import MediaError
from .frame import Frame
from .media import Progress, _tail, color_filters, quiet, run_ffmpeg, tool
from .objects import Found
from .render.ascii import AsciiRenderer, Cells
from .render.codepanel import CodePanel
from .render.editor3d import Editor3D
from .render.endcard import EndCard
from .render.flyin import FlyIn
from .render.hud import SAFE_BOTTOM, SAFE_TOP, HandleTag, Hud, TabBar, Window
from .render.scene import RAMPS, Scene
from .render.wordart import WORD_COLUMNS, Caption, stream
from .styles import Style

log = logging.getLogger(__name__)
Crop = tuple[float, float, float]  # x, y, zoom


@dataclass
class Clip:
    """Everything a render needs. The script text is the single source for the code panel."""

    source: Path | None  # None: a generated object instead of a video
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
    video_start: float | None = None  # the song is not the video's own: show the video from here, back and forth
    video_end: float | None = None  # ... to here; None = the end of the file
    tag: tuple[float, float] | None = None  # where the handle sits, 0..1 each way; None = its usual place
    object: Found | None = None
    show_tag: bool = True  # off in previews for the web page, which draws a movable one itself
    crop: Crop | None = None  # the part of the video that is shown; None = config's crop_x and crop_y
    phrases: list[str] | None = None  # word art: the object is written with these, on the whole screen
    places: dict[str, Any] = field(default_factory=dict)  # moved "hud", "subtitles", "note": x, y of the free room
    note: str = ""  # the user's own text on the video; like the handle, not in previews (the page draws it)
    fly_in: bool = False  # the picture starts as large characters that fly into place
    editor: bool = False  # the lyrics typed in a 3D code editor, on the whole screen; no picture

    @property
    def length(self) -> float:
        return self.end - self.start


NOTE_SIZE, NOTE_AT = 54, (0.5, 0.2)  # the user's own text: px and its usual place
SUBTITLE_SIZE = 52  # px of the sung line under word art and of the full-screen subtitles


def subtitle_default(cfg: Config) -> tuple[float, float]:
    """Where the full-screen subtitles sit unless moved, as x, y of the free room (what `places` holds)."""
    c, pad, height = cfg.layout, HandleTag.PAD, 2 * round(SUBTITLE_SIZE * 1.3)
    bottom = c.height - SAFE_BOTTOM - 4 * HandleTag.LINE * c.hud_font_size - 10  # as `Composer._low`
    return 0.5, (bottom - height - pad) / (c.height - 2 * pad - height)


def canvas(cfg: Config, mode: str) -> Config:
    """The config with the layout for a lyrics mode: "full_ascii" gives the whole screen to the picture."""
    if mode != "full_ascii":
        return cfg
    cfg = cfg.model_copy(deep=True)
    cfg.layout.ascii_height, cfg.layout.tab_height = cfg.layout.height, 0
    return cfg


def crop_box(size: tuple[int, int], cfg: Config, crop: Crop | None = None) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the source area shown in the ASCII panel. `crop` is the frame chosen on the page:
    x and y place it, 0..1 of the room left around it, and zoom 2 shows half the width the panel could hold."""
    w, h = size
    c = cfg.ascii
    if c.fit == "contain" and not crop:
        return 0, 0, w, h
    x, y, zoom = crop or (c.crop_x, c.crop_y, 1.0)
    want = cfg.layout.width / cfg.layout.ascii_height
    cw, ch = (round(h * want), h) if w / h > want else (w, round(w / want))
    cw, ch = max(2, round(min(w, cw) / zoom)) // 2 * 2, max(2, round(min(h, ch) / zoom)) // 2 * 2
    x, y = round((w - cw) * x) // 2 * 2, round((h - ch) * y) // 2 * 2
    return x, y, x + cw, y + ch


def clip_lines(words: SongWords, start: float, end: float, endcard: float, mode: str) -> list[Line]:
    """Lyric lines shown for a clip. Lines that would only start under the end card are left out."""
    return words.clipped(start, end - endcard) if mode == "in_code" else []


class Composer:
    """Renders single frames. `cells` must be called in order; `paint` may run in any thread."""

    def __init__(self, clip: Clip, cfg: Config, scale: float = 1.0, frames: int | None = None) -> None:
        cfg = canvas(cfg, clip.lyrics_mode)
        self.clip, self.cfg = clip, cfg
        self.L = layout.build(cfg, scale)
        self.fps = float(clip.fps)
        self.total = max(1, round(clip.length * self.fps))
        self.frames = min(frames or self.total, self.total)
        end = cfg.endcard_seconds
        self.env = envelopes.build(clip.analysis, clip.start, self.fps, self.total)
        self.track = envelopes.palette_track(clip.style, self.env)
        self.missing: list[str] = []
        # word art: the object is written with the phrases, and the line being sung takes the place of its caption
        self.object = replace(clip.object, caption="") if clip.object and clip.phrases else clip.object
        words = stream(clip.phrases) if clip.phrases else ""
        letters = "".join(w.text for w in clip.words.words())
        extra = "".join(dict.fromkeys("".join(RAMPS.values()) + self.object.caption.upper())) if self.object else ""
        self.ascii = AsciiRenderer(
            clip.style, self.L.W, self.L.ascii_h, WORD_COLUMNS if words else cfg.ascii.columns,
            cfg.ascii.glyph_aspect, cfg.ascii.temporal_smoothing, letters, extra, words,
        )
        # the sung line: below the word art, or as subtitles when the picture fills the screen
        self.caption = Caption(clip.words.clipped(clip.start, clip.end - end), self.L.W, self.L.px(SUBTITLE_SIZE),
                               self._low() - self.L.px(10), shade=not words) \
            if words or clip.lyrics_mode == "full_ascii" else None
        if self.caption and (at := clip.places.get("subtitles")):
            c, pad = self.caption, self.L.px(HandleTag.PAD)
            c.x, c.pad, c.bottom = at[0], pad, pad + round(at[1] * max(0, self.L.H - 2 * pad - c.height)) + c.height
        self.fly = FlyIn(self.ascii, clip.style.seed) if clip.fly_in else None
        self.endcard = EndCard(self.ascii, cfg.brand.handle, clip.length - end, end) if end else None
        self.scene = self._scene(end) if clip.object else None
        self.hud = Hud(cfg, self.L, clip.style, clip.title, clip.analysis.tempo,
                       self.scene.stats(0) if self.scene else "", clip.places.get("hud"))
        self.tag = None
        if clip.show_tag and (clip.tag or cfg.layout.hud):
            self.tag = HandleTag(cfg, self.L, clip.tag, clip.length - end if clip.tag and end else None)
        self.note = HandleTag(cfg, self.L, clip.places.get("note") or NOTE_AT, clip.length - end if end else None,
                              clip.note, NOTE_SIZE, "Bold") if clip.show_tag and clip.note.strip() else None
        self.window = Window(cfg, self.L)
        self.full = clip.lyrics_mode == "full_ascii"
        if self.full:
            return

        lyrics = clip_lines(clip.words, clip.start, clip.end, end, clip.lyrics_mode)
        lines = script.parse(clip.script)
        rows, self.missing = script.map_lyrics(lines, lyrics)
        if self.missing:
            log.warning("lyric lines missing from the script: %s", self.missing)
        self.timeline = timeline.build(
            lines, rows, self.env.beat_times, clip.analysis.tempo, clip.length, end,
            script.lyric_function_range(lines)[0], cfg.code_panel.bar_ease,
        )
        self.tab = TabBar(cfg, self.L, clip.object.label if clip.object else clip.title, self.fps)
        self.code = CodePanel(
            cfg.code_panel, self.L, clip.style, lines, rows, self.timeline, self.fps, self.frames, cfg.brand.handle,
        )

    def _low(self) -> int:
        """The lowest pixel row the object may use: above the handle and the HUD."""
        bottom = self.L.px(SAFE_BOTTOM if self.clip.lyrics_mode == "full_ascii" else HandleTag.PAD)
        return self.L.ascii_h - bottom - self.L.px(4 * HandleTag.LINE * self.cfg.layout.hud_font_size)

    def _scene(self, endcard: float) -> Scene:
        """The object, between the top of the picture and the HUD (and the sung line, in word art). A short preview
        shows the whole build, faster."""
        assert self.object
        g = self.ascii.grid
        seconds = self.frames / self.fps if self.frames < self.total else self.clip.length - endcard
        cell = self.L.ascii_h / g.rows
        top = self.L.px(SAFE_TOP if self.clip.lyrics_mode == "full_ascii" else 54)
        moved = "subtitles" in self.clip.places  # then the object keeps its usual room
        low = self.caption.bottom - self.caption.height - self.L.px(20) if self.caption and not moved else self._low()
        return Scene(self.object, g.cols, g.rows, g.aspect, seconds, self.env.beat_times,
                     self.clip.analysis.tempo, self.clip.style.seed, round(top / cell), round(low / cell) - 2)

    def frame(self, i: int) -> Frame:
        e, p = self.env, self.track
        return Frame(
            i, i / self.fps, float(e.beat[i]), float(e.downbeat[i]), float(e.since_downbeat[i]), float(e.onset[i]),
            float(e.energy[i]), float(e.glitch[i]), int(e.glitch_id[i]), p.colors[i], p.accent[i],
            float(p.hue[i]), float(p.hue_stat[i]),
        )

    def cells(self, src: np.ndarray | None, f: Frame) -> Cells:
        cells = self.ascii.scene_cells(self.scene, f) if self.scene else self.ascii.to_cells(src, f)
        return self.endcard.apply(cells, f) if self.endcard else cells

    def cover_time(self) -> float:
        return cover_time(self)

    def paint(self, cells: Cells, f: Frame) -> np.ndarray:
        L = self.L
        out = np.empty((L.H, L.W, 3), np.uint8)
        out[: L.ascii_h] = self.hud.draw(
            self.fly.compose(cells, f.t) if self.fly and self.fly.active(f.t) else self.ascii.compose(cells), f,
            cells.letters(), self.scene.stats(f.t) if self.scene else "")
        if self.caption:
            self.caption.draw(out, f.t)
        if not self.full:
            out[L.ascii_h : L.code_y] = self.tab.render(f, bool(self.endcard and self.endcard.active(f.t)))
            out[L.code_y :] = self.code.render(f)
        if self.tag:
            self.tag.draw(out, f)
        if self.note:
            self.note.draw(out, f)
        self.window.apply(out)
        return out


def _decoder_args(clip: Clip, cfg: Config, size: tuple[int, int], start: float, seconds: float) -> list[str]:
    w, h = size
    x0, y0, x1, y1 = crop_box(clip.source_size, cfg, clip.crop)
    vf = [f"fps={clip.fps}"]
    if cfg.ascii.fit == "contain" and not clip.crop:
        have = clip.source_size[0] / clip.source_size[1]
        want = cfg.layout.width / cfg.layout.ascii_height
        iw = max(2, round(w * min(1, have / want)))
        ih = max(2, round(h * min(1, want / have)))
        vf += [f"scale={iw}:{ih}:flags=area", f"pad={w}:{h}:{(w - iw) // 2}:{(h - ih) // 2}:black"]
    else:
        vf += [f"crop={x1 - x0}:{y1 - y0}:{x0}:{y0}", f"scale={w}:{h}:flags=area"]
    vf += color_filters(clip.source)  # last, when the picture is small
    return [
        tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{start:.4f}",
        "-t", f"{seconds + 0.5:.4f}", "-i", str(clip.source), "-an", "-sn", "-vf", ",".join(vf),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]


def _decode(clip: Clip, cfg: Config, size: tuple[int, int], start: float, count: int) -> Iterator[np.ndarray]:
    """Up to `count` source frames from `start`, fewer if the video ends before that."""
    w, h = size
    n = w * h * 3
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(_decoder_args(clip, cfg, size, start, count / float(clip.fps)), stdout=subprocess.PIPE,
                             stderr=err, bufsize=n * 4)
        assert p.stdout
        try:
            for i in range(count):
                buf = p.stdout.read(n)
                if len(buf) < n:
                    if i == 0:
                        err.seek(0)
                        why = _tail(err.read().decode(errors="replace"), 2)
                        raise MediaError(f"No picture at this point of the video. {why}")
                    return
                yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        finally:
            p.stdout.close()
            p.kill()
            p.wait()


BACKWARDS_PIECE = 2.0  # seconds decoded at a time while playing backwards, so that memory stays small


def read_frames(clip: Clip, cfg: Config, size: tuple[int, int], count: int) -> Iterator[np.ndarray]:
    """Exactly `count` source frames. If the picture ends before the song, it plays backwards to where it began,
    then forwards again, and so on."""
    at = clip.start if clip.video_start is None else clip.video_start
    span, last = 0, None  # frames from `at` to the end of the picture
    while True:
        try:
            end = clip.video_end or 0
            first = min(count, max(1, round((end - at) * float(clip.fps)))) if end > at else count
            for last in _decode(clip, cfg, size, at, first):
                span += 1
                yield last
            break
        except MediaError:  # a start right at the end of the video has no frame left: from the top then
            if not at or clip.video_start is None:
                raise
            at = 0.0
    count -= span
    if span < 2:
        yield from [last] * count
        return
    fps, piece = float(clip.fps), max(1, round(BACKWARDS_PIECE * float(clip.fps)))
    while count > 0:
        top = span - 1  # backwards from the frame before the last, which was just shown
        while top > 0 and count > 0:
            low = max(0, top - piece)
            frames = list(_decode(clip, cfg, size, at + low / fps, top - low))[::-1][:count]
            count -= len(frames)
            yield from frames
            top = low
        if count > 0:  # forwards from the second frame
            for frame in _decode(clip, cfg, size, at + 1 / fps, min(count, span - 1)):
                count -= 1
                yield frame


def _encoder_args(
    clip: Clip, cfg: Config, comp: Composer | Editor3D, seconds: float, out: Path, quick: bool,
) -> list[str]:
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
) -> Composer | Editor3D:
    """Render the clip to `out`. `seconds` renders only the beginning (for previews)."""
    count = round(seconds * float(clip.fps)) if seconds else None
    comp = Editor3D(clip, cfg, scale, count) if clip.editor else Composer(clip, cfg, scale, count)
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
        frames = read_frames(clip, comp.cfg, comp.ascii.source_size, n) if clip.source else (None for _ in range(n))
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
    first = min(comp.scene.done + 1, stop * 0.9) if comp.scene else min(3.0, stop * 0.3)
    ok = (e.times > first) & (e.times < stop - 0.5) & (e.glitch == 0)
    if not ok.any():
        return stop / 2
    score = np.where(ok, e.energy + 0.5 * e.downbeat + 0.25 * e.beat, -1)
    return float(e.times[int(score.argmax())])


def save_cover(video: Path, at: float, out: Path) -> None:
    run_ffmpeg(["-ss", f"{at:.3f}", "-i", video, "-frames:v", "1", "-q:v", "3", out], "Saving the cover")

"""What every reel shares: points -> plate -> letters -> pixels, the readout, the source panel, the mp4.

A reel moves clouds of points. `Plate.splat` draws them with a depth buffer on a grid finer than the letters, `Printer`
picks a character for every cell, and the panel below shows the reel's own source, the code that is moving the picture.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import tempfile
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, String

from .. import fonts
from ..colors import LUMA, rgb
from ..errors import MediaError, StudioError
from ..media import Progress, _tail, quiet, tool

W, H = 1080, 1920
CELL_W, CELL_H = 12, 20
COLS, ROWS = W // CELL_W, 65
PICTURE = ROWS * CELL_H  # px, the source panel is below
SUB_X, SUB_Y = 4, 5  # plate pixels per cell
PW, PH = COLS * SUB_X, ROWS * SUB_Y
SQUASH = (CELL_W / SUB_X) / (CELL_H / SUB_Y)  # a plate pixel is not square

# How a material is written, faint to strong. "" = strokes that follow the direction of the surface.
STROKES = "-\\|/"
RAMPS = {"stroke": "", "scale": "oO08B", "chalk": "o8@", "fur": "+*%#", "seed": "^*%&", "dust": ".+*"}
KINDS = list(RAMPS)
OUTLINE = "/\\|-_()'`,."  # for cells at the rim: the character with the most similar shape
CHARS = " " + "".join(dict.fromkeys(STROKES + OUTLINE + ":" + "".join(RAMPS.values())))


@dataclass
class Cloud:
    """Points of a surface. `along` is the direction its strokes follow."""

    pos: np.ndarray  # (n, 3)
    color: np.ndarray  # (n, 3) 0..1
    along: np.ndarray  # (n, 3)
    kind: int
    size: int = 1  # plate pixels


@dataclass
class Camera:
    eye: np.ndarray
    look: np.ndarray
    zoom: float = 1.5  # focal length in picture widths
    axes: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        back = self.eye - self.look
        back = back / np.linalg.norm(back)
        right = np.cross([0.0, 1.0, 0.0], back)
        right /= np.linalg.norm(right)
        self.axes = np.stack([right, np.cross(back, right), back]).astype(np.float32)

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = (p - self.eye.astype(np.float32)) @ self.axes.T
        z = np.maximum(-q[:, 2], 1e-3)
        f = self.zoom * PW / z
        return PW / 2 + q[:, 0] * f, PH / 2 - q[:, 1] * f * SQUASH, z


class Plate:
    """The picture before it is written: colour, stroke direction and material on the fine grid."""

    def __init__(self, camera: Camera, fog: tuple[float, float] = (5.0, 16.0)) -> None:
        self.camera, self.fog = camera, fog
        self.parts: list[tuple[np.ndarray, ...]] = []

    def splat(self, c: Cloud) -> None:
        x, y, z = self.camera.project(c.pos)
        ok = (z > 0.25) & (x > -3) & (x < PW + 3) & (y > -3) & (y < PH + 3)
        if not ok.any():
            return
        pos, along = c.pos[ok], c.along[ok]
        x, y, z = x[ok], y[ok], z[ok]
        ax, ay, _ = self.camera.project(pos + along * 0.02)
        turn = 2 * np.arctan2((ay - y) / SQUASH, ax - x)  # doubled: a stroke has no front end
        fade = np.clip(1 - (z - self.fog[0]) / (self.fog[1] - self.fog[0]), 0.10, 1.0)
        color = c.color[ok] * fade[:, None]
        for dy in range(c.size):
            for dx in range(c.size):
                self.parts.append((x + dx, y + dy, z, color, np.cos(turn), np.sin(turn), np.full(len(x), c.kind)))

    def develop(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        color = np.zeros((PH, PW, 3), np.float32)
        cos, sin = np.zeros((PH, PW), np.float32), np.zeros((PH, PW), np.float32)
        kind, full = np.zeros((PH, PW), np.int8), np.zeros((PH, PW), np.float32)
        if self.parts:
            x, y, z, col, c, s, k = (np.concatenate(p) for p in zip(*self.parts, strict=True))
            xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
            ok = np.flatnonzero((xi >= 0) & (xi < PW) & (yi >= 0) & (yi < PH))
            ok = ok[np.argsort(-z[ok], kind="stable")]  # far to near: the nearest is written last
            at = yi[ok], xi[ok]
            color[at], cos[at], sin[at], kind[at], full[at] = col[ok], c[ok], s[ok], k[ok], 1
        return color, cos, sin, kind, full


def cells(a: np.ndarray) -> np.ndarray:
    """(rows, cols, SUB_Y * SUB_X, ...) view of a plate."""
    a = a.reshape(ROWS, SUB_Y, COLS, SUB_X, *a.shape[2:]).swapaxes(1, 2)
    return a.reshape(ROWS, COLS, SUB_Y * SUB_X, *a.shape[4:])


class Printer:
    def __init__(self) -> None:
        face = fonts.load(str(fonts.font_path("JetBrainsMono", "Bold")), 19)
        self.atlas = np.zeros((len(CHARS), CELL_H, CELL_W), np.float32)
        for i, ch in enumerate(CHARS):
            im = Image.new("L", (CELL_W, CELL_H))
            ImageDraw.Draw(im).text((CELL_W / 2, 15), ch, font=face, fill=255, anchor="ms")
            self.atlas[i] = np.asarray(im, np.float32) / 255
        self.rim = np.array([CHARS.index(c) for c in OUTLINE])
        shapes = [cv2.resize(self.atlas[i], (SUB_X, SUB_Y), interpolation=cv2.INTER_AREA).ravel() for i in self.rim]
        shapes = np.stack(shapes)
        self.shapes = shapes / np.linalg.norm(shapes, axis=1, keepdims=True)
        self.strokes = np.array([CHARS.index(c) for c in STROKES])

    def choose(self, plate: Plate) -> tuple[np.ndarray, np.ndarray]:
        """The character and the colour of every cell."""
        color, cos, sin, kind, full = (cells(a) for a in plate.develop())
        cover = full.mean(2)
        ink = color.sum(2) / np.maximum(full.sum(2), 1)[..., None]
        level = np.clip((ink @ LUMA) * 1.25, 0, 1)
        counts = np.stack([((kind == k) * full).sum(2) for k in range(len(KINDS))], -1)
        main = counts.argmax(-1)
        angle = np.arctan2(sin.sum(2), cos.sum(2)) / 2  # screen y points down, so + is a backslash
        stroke = self.strokes[np.rint(angle / (np.pi / 4)).astype(int) % 4]
        out = stroke.copy()
        for k, name in enumerate(KINDS):
            if ramp := RAMPS[name]:
                step = np.minimum((level * len(ramp)).astype(int), len(ramp) - 1)
                codes = np.array([CHARS.index(c) for c in ramp])
                out = np.where(main == k, codes[step], out)
        # dark scales are written as strokes too, so that veins and shaded wings keep their direction
        out = np.where((main == KINDS.index("scale")) & (level < 0.30), stroke, out)
        rim = (cover > 0.08) & (cover < 0.55) & (main != KINDS.index("dust")) & (main != KINDS.index("stroke"))
        fit = full[rim] @ self.shapes.T
        out[rim] = self.rim[fit.argmax(1)]
        out[cover <= 0.08] = 0
        dust = (main == KINDS.index("dust")) & (cover > 0)
        out[dust] = np.where(out[dust] == 0, CHARS.index("."), out[dust])
        return out, ink * np.clip(cover * 1.6, 0.35, 1)[..., None] * (out > 0)[..., None]

    def paint(self, chars: np.ndarray, ink: np.ndarray, back: np.ndarray) -> np.ndarray:
        """(PICTURE, W, 3) uint8. The letters stand on a dim wash of their own colour and glow a little."""
        mask = self.atlas[chars].swapaxes(1, 2).reshape(PICTURE, W)
        ink = ink.astype(np.float32)
        wash = cv2.GaussianBlur(ink, (0, 0), 0.7) * 0.20 + back
        glow = cv2.GaussianBlur(np.maximum(ink - 0.45, 0), (0, 0), 2.2) * 0.55
        under = cv2.resize(wash + glow, (W, PICTURE), interpolation=cv2.INTER_CUBIC)
        lift = np.clip(ink * 1.18 + 0.03, 0, 1.25)
        out = under + mask[..., None] * lift.repeat(CELL_H, 0).repeat(CELL_W, 1)
        out = np.where(out > 0.8, 0.8 + 0.2 * (1 - np.exp(-(out - 0.8) / 0.2)), out)
        return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


class Reel:
    """One film. A subclass simulates in `__init__`, and answers for any moment, in any order."""

    title = ""
    about = ""  # one sentence for the web page
    caption = ""  # to post it with
    length = 20.0
    cover = 1.0  # the moment of its still picture
    looks: dict[str, str] = {}  # colour variants, name -> label; the first is the usual one

    def __init__(self, look: str = "") -> None:
        if look and look not in self.looks:
            raise StudioError(f"There is no “{look}” version of {self.title}. Choose from: {', '.join(self.looks)}.")
        self.look = look or next(iter(self.looks), "")

    def plate(self, t: float) -> Plate:
        raise NotImplementedError

    def backdrop(self, t: float) -> np.ndarray:
        """(ROWS, COLS, 3) light behind the letters, 0..1."""
        return np.zeros((ROWS, COLS, 3), np.float32)

    def stats(self, t: float) -> str:
        return ""

    def chapter(self, t: float) -> tuple[str, float]:
        """The `# [name]` section of the source on show, and for how many seconds it has been."""
        raise NotImplementedError


THEME = [(Comment, "#6f9f78"), (Keyword, "#c792ea"), (Name.Function, "#82aaff"), (Name.Class, "#ffcb6b"),
         (Name.Builtin, "#89ddff"), (Number, "#f78c6c"), (String, "#c3e88d"), (Operator, "#89ddff")]
CODE_SIZE, CODE_LINE, SCROLL = 20, 28, 0.8  # px, px, lines per second


class SourcePanel:
    """The reel's own source file, scrolling slowly from the section that is at work."""

    def __init__(self, reel: Reel) -> None:
        self.reel = reel
        path = Path(inspect.getfile(type(reel)))
        self.name = path.name
        self.lines = path.read_text(encoding="utf-8").splitlines()
        self.starts = {s.strip()[3:-1]: i for i, s in enumerate(self.lines) if s.strip().startswith("# [")}
        self.H = H - PICTURE
        self.font = str(fonts.font_path("JetBrainsMono", "Regular"))

    @lru_cache(maxsize=400)  # noqa: B019 - lives as long as the render
    def row(self, i: int) -> np.ndarray:
        im = Image.new("RGB", (W, CODE_LINE), "#070b10")
        if 0 <= i < len(self.lines):
            d, face = ImageDraw.Draw(im), fonts.load(self.font, CODE_SIZE)
            d.text((72, 20), str(i + 1), font=face, fill="#3d4a5a", anchor="rs")
            x = 96.0
            for kind, text in lex(self.lines[i], PythonLexer(stripnl=False, ensurenl=False)):
                color = next((c for k, c in THEME if kind in k), "#c5d1db")
                d.text((x, 20), text, font=face, fill=color, anchor="ls")
                x += face.getlength(text)
        return np.asarray(im)

    def render(self, t: float) -> np.ndarray:
        name, since = self.reel.chapter(t)
        at = self.starts[name] + max(0.0, since - 0.8) * SCROLL
        first, shift = int(at), round((at % 1) * CODE_LINE)
        n = self.H // CODE_LINE + 2
        rows = np.concatenate([self.row(first + k) for k in range(n)])
        out = np.empty((self.H, W, 3), np.uint8)
        out[:] = rgb("#070b10")
        top = 34
        out[top:] = rows[shift : shift + self.H - top]
        fade = np.clip((self.H - np.arange(self.H)) / 150, 0, 1)[:, None, None]  # Instagram's own caption covers this
        return (out * (0.25 + 0.75 * fade)).astype(np.uint8)


class Film:
    """Frame number in, finished frame out; any thread, any order."""

    def __init__(self, reel: Reel, handle: str, fps: int = 30) -> None:
        self.reel, self.handle, self.fps = reel, handle, fps
        self.printer, self.panel = Printer(), SourcePanel(reel)
        self.frames = round(reel.length * fps)

    def frame(self, i: int) -> np.ndarray:
        t = i / self.fps
        chars, ink = self.printer.choose(self.reel.plate(t))
        out = np.empty((H, W, 3), np.uint8)
        out[:PICTURE] = self.printer.paint(chars, ink, self.reel.backdrop(t))
        out[PICTURE:] = self.panel.render(t)
        face, white = fonts.font_path("JetBrainsMono", "Medium"), rgb("#dfe7ee")
        shade = np.linspace(0.35, 1, 90)[:, None, None]
        out[110:200] = (out[110:200] * np.minimum(1, shade + 0.1)).astype(np.uint8)
        left = f"{self.reel.stats(t)}   chars {np.count_nonzero(chars)}"
        fonts.draw(out, left, 64, 124, 36, white, 23, face, 0.9)
        fonts.draw(out, f"@{self.handle}", W - 64, 124, 36, white, 23, face, 0.9, "r")
        return out


_film: Film | None = None  # each worker process has its own


def _start(reel: type[Reel], look: str, handle: str, fps: int) -> None:
    global _film
    cv2.setNumThreads(1)
    _film = Film(reel(look), handle, fps)


def _draw(i: int) -> bytes:
    assert _film
    return _film.frame(i).tobytes()


def render(film: Film, out: Path, song: Path | None = None, song_start: float = 0.0, seconds: float | None = None,
           progress: Progress = quiet) -> None:
    """Write the mp4. Without a song it is silent: music is then added in the Instagram app."""
    n = min(film.frames, round(seconds * film.fps)) if seconds else film.frames
    length = n / film.fps
    args = [tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt",
            "rgb24", "-s", f"{W}x{H}", "-r", str(film.fps), "-i", "pipe:0"]
    if song:
        args += ["-ss", f"{song_start:.3f}", "-t", f"{length:.3f}", "-i", str(song), "-map", "0:v", "-map", "1:a",
                 "-af", f"afade=t=in:d=0.1,afade=t=out:st={max(0, length - 0.6):.3f}:d=0.6,apad",
                 "-c:a", "aac", "-b:a", "192k", "-ar", "44100"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.part.mp4")
    args += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-colorspace", "bt709",
             "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
             "-t", f"{length:.4f}", "-movflags", "+faststart", str(tmp)]
    workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    with tempfile.TemporaryFile() as err, ProcessPoolExecutor(
            workers, initializer=_start, initargs=(type(film.reel), film.reel.look, film.handle, film.fps)) as pool:
        enc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=err)
        assert enc.stdin
        pending: deque[Future[bytes]] = deque()
        try:
            sent = 0
            for done in range(1, n + 1):
                while sent < n and len(pending) < workers * 3:
                    pending.append(pool.submit(_draw, sent))
                    sent += 1
                enc.stdin.write(pending.popleft().result())
                progress(done / n, f"frame {done} of {n}")
            enc.stdin.close()
            if enc.wait():
                raise BrokenPipeError
        except BrokenPipeError:
            enc.wait()
            err.seek(0)
            raise MediaError(f"Encoding failed: {_tail(err.read().decode(errors='replace'))}") from None
        finally:
            if enc.poll() is None:
                enc.kill()
                enc.wait()
            if enc.returncode:
                tmp.unlink(missing_ok=True)
    tmp.replace(out)

"""The ASCII engine: picture -> grid of characters and colours -> pixels.

Characters are pre-rendered once into an atlas of alpha masks. A frame is then composed with
array lookups only, so no text is ever drawn per character.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .. import fonts
from ..colors import LUMA, gradient, hue_matrix, rgb
from ..frame import Frame
from ..styles import Style
from . import effects as fx
from .scene import NAMES, RAMPS, SKY, Scene

SUPER = 4  # source pixels per cell column/row that ffmpeg hands us
SUPER_STROKES = 8  # the same for styles that follow lines: fine texture must survive to show its direction

# Characters that follow the lines of the picture, each from faint to strong.
STROKES = (
    (("-", "Regular"), ("-", "ExtraBold"), ("=", "ExtraBold")),
    (("\\", "Regular"), ("\\", "Bold"), ("\\", "ExtraBold")),
    (("|", "Regular"), ("|", "Bold"), ("|", "ExtraBold")),
    (("/", "Regular"), ("/", "Bold"), ("/", "ExtraBold")),
)
STROKE_LEVELS = len(STROKES[0])
# Where one gives way to the next: degrees from the horizontal, clockwise, as seen on the finished picture.
# The diagonals get the widest share, because a row of them can step along gentle slopes too.
STROKE_LIMITS = (18, 78, 102, 162)
WORD_SPEED = 2.5  # characters per second the text of word art moves along
EDGE = 0.004  # squared brightness change per source pixel of a distinct edge
GLARE = 0.0006  # squared brightness change per source pixel below which a bright area counts as flat


@dataclass
class Cells:
    """One frame as characters: indices into the atlas and a colour per cell."""

    chars: np.ndarray  # (rows, cols) int
    color: np.ndarray  # (rows, cols, 3) float32 0..255

    def letters(self, blank: int = 0) -> int:
        return int(np.count_nonzero(self.chars != blank))


class Grid:
    """Cell boundaries. Cells may differ by a pixel so that any column count fills the panel."""

    def __init__(self, width: int, height: int, cols: int, glyph_aspect: float) -> None:
        self.width, self.height, self.cols = width, height, cols
        self.rows = max(1, round(height / (width / cols * glyph_aspect)))
        xe = np.round(np.linspace(0, width, cols + 1)).astype(int)
        ye = np.round(np.linspace(0, height, self.rows + 1)).astype(int)
        self.col_w, self.row_h = np.diff(xe), np.diff(ye)
        self.cell_w, self.cell_h = int(self.col_w.max()), int(self.row_h.max())
        self.aspect = (height / self.rows) / (width / cols)
        col = np.repeat(np.arange(cols), self.col_w)
        row = np.repeat(np.arange(self.rows), self.row_h)
        gx, gy = np.arange(width) - xe[col], np.arange(height) - ye[row]
        self.cell = (row[:, None] * cols + col[None]).astype(np.int32)
        self.local = (gy[:, None] * self.cell_w + gx[None]).astype(np.int32)


class Atlas:
    """Alpha masks of the ramp, followed by `extra` (character, weight) pairs that are not part of it."""

    def __init__(self, charset: str, grid: Grid, weight: str, cell_fill: float,
                 extra: Sequence[tuple[str, str]] = (), blank_fill: float = 0.5) -> None:
        self.charset = charset
        w, h = grid.cell_w, grid.cell_h
        big = 4  # draw large, shrink once: crisp at tiny cell sizes
        size = max(4, round(w * big / 0.6))
        masks, bigs = [], []
        for ch, face_weight in [*((c, weight) for c in charset), *extra]:
            path = str(fonts.font_path("JetBrainsMono", face_weight))
            im = Image.new("L", (w * big, h * big), 0)
            face = fonts.runs(ch, path)[0][1] if not ch.isspace() else path
            f = fonts.load(face, size)
            if f.getlength(ch) > w * big:
                f = fonts.load(face, max(4, int(size * w * big / f.getlength(ch))))
            asc, desc = fonts.load(path, size).getmetrics()
            y = (h * big - (asc + desc)) / 2 + asc
            ImageDraw.Draw(im).text((w * big / 2, y), ch, font=f, fill=255, anchor="ms")
            masks.append(np.asarray(im.resize((w, h), Image.Resampling.BOX)))
            bigs.append(np.asarray(im))
        self.masks = np.stack(masks).astype(np.uint8)
        self.big = np.stack(bigs)  # the same at four times the size, for letters drawn large (fly-in)
        self.ink = self.masks[: len(charset)].reshape(len(charset), -1).mean(1) / 255
        # colour behind the glyph, so the picture reads even where characters are thin
        filled = self.masks.astype(np.float32) / 255
        self.flat = np.round((cell_fill + (1 - cell_fill) * filled) * 255).astype(np.uint8)
        blank = [i for i, c in enumerate(charset) if c.isspace()]
        self.flat[blank] = round(cell_fill * blank_fill * 255)  # `blank_fill`: share of it behind empty cells
        self.flat = self.flat.reshape(-1)
        self.cell_px = w * h


def letters_ramp(text: str) -> str:
    """A ramp made of the song's own letters (the atlas sorts it by ink)."""
    found = [c for c in dict.fromkeys(text) if c.isalnum()]
    return " .'" + ("".join(found[:60]) if len(found) >= 8 else "lyricsongAMW")


class AsciiRenderer:
    def __init__(
        self, style: Style, width: int, height: int, columns: int = 140, glyph_aspect: float = 1.75,
        smoothing: float = 0.35, letters: str = "", extra: str = "", words: str = "",
    ) -> None:
        """`extra`: characters a generated object needs besides the style's own. `words`: text that a generated
        object is written with instead of the style's characters (word art)."""
        extra = "".join(dict.fromkeys(extra + words))
        self.style = style
        self.smoothing = smoothing
        self.grid = Grid(width, height, style.columns or columns, glyph_aspect)
        charset = style.charset.replace("{letters}", letters_ramp(letters))
        charset = "".join(dict.fromkeys(charset))  # unique, order kept
        if not charset.startswith(" "):
            charset = " " + charset
        blank_fill = 1.0 if style.color_mode == "source" else 0.5  # there, a gap must not darken the colour
        atlas = Atlas(charset, self.grid, style.weight, style.cell_fill, blank_fill=blank_fill)
        if style.sort_charset:
            charset = " " + "".join(charset[i] for i in np.argsort(atlas.ink, kind="stable") if charset[i] != " ")
            atlas = Atlas(charset, self.grid, style.weight, style.cell_fill, blank_fill=blank_fill)
        if style.strokes or extra:
            glyphs = [glyph for glyphs in STROKES for glyph in glyphs] if style.strokes else []
            self.extra = {c: len(charset) + len(glyphs) + i for i, c in enumerate(extra)}
            glyphs += [(c, "Bold") for c in extra]
            atlas = Atlas(charset, self.grid, style.weight, style.cell_fill, glyphs, blank_fill)
        self.atlas = atlas
        self.n = len(charset)
        self.words = np.array([self.extra[c] for c in words], np.int32) if words else None
        # characters cover only part of a cell; this makes up for the light lost between them
        self._lift = 255 / float(atlas.flat.reshape(-1, atlas.cell_px)[: self.n].mean())
        self.effects = fx.build(style.effects, self.grid, style.seed)
        r = np.random.default_rng(style.seed & 0xFFFFFFFF)
        self.noise = r.uniform(-1, 1, (self.grid.rows, self.grid.cols)).astype(np.float32)
        self.background = rgb(style.background)
        m = np.arange(256, dtype=np.float32)[:, None]
        self._bg_lut = np.round(self.background[None] * (255 - m) / 255).astype(np.uint8)[:, None, :]
        self._anchor = self._palette_index() if style.color_mode == "palette" else None
        self._lum: np.ndarray | None = None
        self._levels: tuple[float, float] | None = None
        self._flow: np.ndarray | None = None

    @property
    def source_size(self) -> tuple[int, int]:
        """(width, height) the source frames must have."""
        n = SUPER_STROKES if self.style.strokes else SUPER
        return self.grid.cols * n, self.grid.rows * n

    # -- picture to cells ----------------------------------------------------------------

    def _palette_index(self) -> np.ndarray:
        """RGB (5 bits per channel) -> nearest palette entry, measured in Lab."""
        lv = (np.arange(32, dtype=np.float32) + 0.5) / 32
        cube = np.stack(np.meshgrid(lv, lv, lv, indexing="ij"), -1).reshape(1, -1, 3)
        pal = np.stack([rgb(c) for c in self.style.palettes[0].colors])[None] / 255
        a, b = (cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2Lab)[0] for x in (cube, pal))
        d = ((a[:, None] - b[None]) * np.array([0.9, 1.0, 1.0], np.float32)) ** 2
        return d.sum(-1).argmin(1).astype(np.int32)

    def _auto_levels(self, lum: np.ndarray) -> np.ndarray:
        """Stretch dim or flat footage to the full range, slowly, so cuts do not pump."""
        lo, hi = (float(v) for v in np.quantile(lum[::2, ::2], (0.02, 0.985)))
        if self._levels is None:
            self._levels = (lo, hi)
        else:
            a = 0.08
            self._levels = (self._levels[0] * (1 - a) + lo * a, self._levels[1] * (1 - a) + hi * a)
        lo, hi = self._levels
        lo = min(lo, 0.35)
        return np.clip((lum - lo) / max(hi - lo, 0.30), 0, 1.15)

    def to_cells(self, src: np.ndarray, f: Frame) -> Cells:
        """src: RGB uint8 of `source_size`. Call in frame order: smoothing keeps state."""
        s, g = self.style, self.grid
        zoom = sum(e.zoom(f) for e in self.effects)
        if zoom > 1e-4:
            w, h = src.shape[1], src.shape[0]
            k = 1 + zoom
            m = np.array([[k, 0, w / 2 * (1 - k)], [0, k, h / 2 * (1 - k)]], np.float32)
            src = cv2.warpAffine(src, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cell = cv2.resize(src, (g.cols, g.rows), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

        # with the video's own colours, pure red and blue need dense characters too, or they turn dark
        lum = self._auto_levels(cell.max(-1) if s.color_mode == "source" else cell @ LUMA)
        if s.detail:
            lum = lum + s.detail * (lum - cv2.GaussianBlur(lum, (0, 0), 3.0))
        lum = np.clip((lum - 0.5) * s.contrast + 0.5, 0, 1) ** s.gamma
        if self._lum is not None and self.smoothing:
            lum = self.smoothing * self._lum + (1 - self.smoothing) * lum
        self._lum = lum
        for e in self.effects:
            lum = e.luma(lum, f)
        lum = np.clip(lum, 0, 1)

        ink = 1 - lum if s.paper else lum
        level = s.floor + (1 - s.floor) * ink + sum(e.density(f) for e in self.effects)
        if s.jitter:
            noise = self.noise
            if f.beat > 0.5:  # letters reshuffle a little on the beat
                noise = np.roll(noise, (f.index * 7) % g.cols, 1)
            level = level + noise * s.jitter * 0.5
        chars = np.clip((level * (self.n - 1) + 0.5).astype(np.int32), 0, self.n - 1)

        # the darkest cells thin out to a scatter of faint characters instead of a solid sheet
        thin = (ink < 0.06) & (self.noise > 0.1 + 8 * ink)
        if s.strokes:
            chars = self._follow_lines(chars, src, ink, level)
        chars[thin] = 0

        color = self._color(cell, lum, f)
        for e in self.effects:
            chars, color = e.geometry(chars, color, f)
        return Cells(chars, color)

    def _follow_lines(self, chars: np.ndarray, src: np.ndarray, ink: np.ndarray, level: np.ndarray) -> np.ndarray:
        """Swap ramp characters for | / \\ - wherever the picture has a direction.

        The direction comes from the structure tensor. Wider neighbourhoods are mixed in weakly, so a clear line
        decides for itself while a smooth area takes over the direction of what is around it.
        """
        g = self.grid
        grey = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        dx = cv2.Scharr(grey, cv2.CV_32F, 1, 0, scale=1 / 32)
        dy = cv2.Scharr(grey, cv2.CV_32F, 0, 1, scale=1 / 32 / g.aspect)  # source pixels are as tall as cells
        tensor = cv2.resize(cv2.merge((dx * dx, dx * dy, dy * dy)), (g.cols, g.rows), interpolation=cv2.INTER_AREA)
        if self._flow is not None and self.smoothing:  # keeps still areas from flickering between characters
            tensor = self.smoothing * self._flow + (1 - self.smoothing) * tensor
        self._flow = tensor
        near = cv2.GaussianBlur(tensor, (0, 0), 0.7, sigmaY=0.7 / g.aspect)
        mid = cv2.GaussianBlur(tensor, (0, 0), 2.5, sigmaY=2.5 / g.aspect)
        wide = cv2.GaussianBlur(tensor, (0, 0), 8.0, sigmaY=8.0 / g.aspect)
        xx, xy, yy = cv2.split(near + 0.2 * mid + 0.04 * wide)
        energy = xx + yy
        clear = np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (energy + 1e-5)  # 0 = no direction, 1 = one direction only
        angle = np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) + 90  # lines run across the gradient

        which = np.digitize(angle % 180, STROKE_LIMITS) % len(STROKES)
        strength = np.clip(level * STROKE_LEVELS, 0, STROKE_LEVELS - 1).astype(np.int32)
        # bright flat spots keep the dense end of the ramp, which is what makes highlights stand out
        calm = cv2.GaussianBlur(tensor, (0, 0), 2.0, sigmaY=2.0 / g.aspect)
        glare = (ink > 0.8) & (calm[..., 0] + calm[..., 2] < GLARE)
        pickiness = 1 - self.style.strokes
        follow = (clear >= pickiness) & (near[..., 0] + near[..., 2] >= EDGE * pickiness) & ~glare
        return np.where(follow, self.n + which * STROKE_LEVELS + strength, chars).astype(np.int32)

    def _color(self, cell: np.ndarray, lum: np.ndarray, f: Frame) -> np.ndarray:
        s = self.style
        if s.color_mode == "source":  # one factor for all three channels, small enough that none of them clips
            return cell * np.minimum(self._lift, 1 / np.maximum(cell.max(-1, keepdims=True), 1e-3)) * 255
        value = s.floor + (1 - s.floor) * lum
        if s.color_mode == "full":
            peak = cell.max(-1, keepdims=True)
            hue = cell / np.maximum(peak, 0.04)
            grey = hue @ LUMA
            hue = grey[..., None] + (hue - grey[..., None]) * s.saturation
            if abs(f.hue) > 0.5:
                hue = hue @ hue_matrix(f.hue).T
            return np.clip(hue * (0.15 + 0.95 * value[..., None]), 0, 1) * 255
        if s.color_mode == "mono":
            ink = f.colors[-1]
            if s.paper:  # light areas are typed faintly, dark ones with full pressure
                press = (0.25 + 0.75 * np.clip((1 - lum) * 1.2, 0, 1))[..., None]
                return self.background * (1 - press) + ink * press
            return ink * (0.2 + 0.8 * value[..., None])
        if s.color_mode == "duotone":
            return gradient(f.colors)[np.clip(value * 255, 0, 255).astype(np.int32)]
        if s.poster:
            idx = np.clip(lum * len(f.colors), 0, len(f.colors) - 1).astype(np.int32)
            return f.colors[idx] * (0.6 + 0.4 * value[..., None])
        # Vivid, mid-bright version of the cell, so colours land on colours instead of on
        # the palette's black and white ends.
        tone = cell * ((0.10 + 0.66 * lum) / np.maximum(cell @ LUMA, 0.02))[..., None]
        grey = (tone @ LUMA)[..., None]
        tone = grey + (tone - grey) * 1.7 * s.saturation
        q = np.clip(tone * 32, 0, 31).astype(np.int32)
        idx = self._anchor[q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2]]
        return f.colors[idx] * (0.45 + 0.55 * value[..., None])

    # -- generated object to cells ---------------------------------------------------------

    def scene_cells(self, scene: Scene, f: Frame) -> Cells:
        """Like `to_cells`, but the scene already knows what is where. The style adds effects and colours."""
        s = self.style
        pic = scene.draw(f, sum(e.zoom(f) for e in self.effects))
        chars = np.zeros(pic.ramp.shape, np.int32)
        there = (pic.ramp >= 0) | (pic.fixed >= 0)
        lum = pic.level
        for e in self.effects:
            lum = e.luma(lum, f)
        lum = np.where(there, np.clip(lum, 0, 1), 0)
        gain = ((0.4 + lum) / (0.4 + pic.level))[..., None]
        level = np.clip(lum + sum(e.density(f) for e in self.effects), 0, 1)
        for k, name in enumerate(NAMES):
            here = pic.ramp == k
            if k > SKY + 1 and name != "ray" and self.words is not None:
                # word art: the text runs along the rows of the screen, so it reads, and drifts slowly to the left
                spot = np.nonzero(here.ravel())[0]
                chars.reshape(-1)[spot] = self.words[(spot + int(f.t * WORD_SPEED)) % len(self.words)]
                continue
            if k > SKY + 2 and not s.materials and name != "ray":  # the object in the characters of the style
                chars[here] = 1 + np.round(level[here] * (self.n - 2)).astype(np.int32)
                continue
            table = np.array([self.extra[c] for c in RAMPS[name]])
            fine = pic.level if k <= SKY + 1 or name == "ray" else level
            chars[here] = table[np.round(fine[here] * (len(table) - 1)).astype(int)]
        named = np.array([self.extra[c] for c in scene.caption_glyphs] or [0])
        typed = pic.fixed >= 0
        chars[typed] = named[pic.fixed[typed]]

        rgb_ = np.clip(pic.color * np.where(typed[..., None], 1, gain), 0, 1).astype(np.float32)
        if s.color_mode == "source":
            color = rgb_ * 255
        else:
            value = np.where(there, np.clip(rgb_ @ LUMA * 1.25, 0, 1), 0).astype(np.float32)
            color = self._color(rgb_, 1 - value if s.paper else value, f)
        for e in self.effects:
            chars, color = e.geometry(chars, color.astype(np.float32), f)
        return Cells(chars, color.astype(np.float32))

    # -- cells to pixels -------------------------------------------------------------------

    def compose(self, cells: Cells) -> np.ndarray:
        """RGB uint8 panel. Stateless, so frames can be composed in parallel."""
        g = self.grid
        start = (cells.chars.ravel() * self.atlas.cell_px).astype(np.int32)
        mask = self.atlas.flat.take(start.take(g.cell) + g.local)
        small = np.clip(cells.color, 0, 255).astype(np.uint8)
        color = small.repeat(g.col_w, 1).repeat(g.row_h, 0)
        m3 = cv2.merge((mask, mask, mask))
        out = cv2.add(cv2.multiply(color, m3, scale=1 / 255), cv2.LUT(m3, self._bg_lut))
        if self.style.bloom:
            w, h = g.width, g.height
            glow = cv2.resize(out, (max(1, w // 6), max(1, h // 6)), interpolation=cv2.INTER_AREA)
            glow = cv2.GaussianBlur(glow, (0, 0), max(0.8, w / 1080 * 2.2))
            glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
            out = cv2.addWeighted(out, 1.0, glow, self.style.bloom, 0)
        return out

"""End card for the ASCII panel: the picture dissolves into noise, then resolves into text."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .. import fonts
from ..colors import legible, mix
from ..envelopes import smoothstep
from ..frame import Frame
from .ascii import AsciiRenderer, Cells

WHITE = np.array([250, 250, 252], np.float32)


def split_handle(handle: str, limit: int = 13) -> list[str]:
    """'@quite_a_long_handle' -> two or more lines, broken at dots and underscores if possible."""
    if len(handle) <= limit:
        return [handle]
    mid = len(handle) / 2
    cuts = [i + 1 for i, c in enumerate(handle[:-1]) if c in "._" and i > 1]
    cut = min(cuts, key=lambda i: abs(i - mid)) if cuts else round(mid)
    if not 0.2 < cut / len(handle) < 0.8:
        cut = round(mid)
    return split_handle(handle[:cut], limit) + split_handle(handle[cut:], limit)


def text_grid(lines: list[str], cols: int, rows: int, aspect: float) -> np.ndarray:
    """Coverage 0..1 per cell of centred text, as large as fits."""
    path = str(fonts.font_path("JetBrainsMono", "ExtraBold"))
    s = 6
    W, H = cols * s, round(rows * s * aspect)
    size = 10
    while size < H:
        f = fonts.load(path, size + 2)
        if max(f.getlength(t) for t in lines) > W * 0.90 or (size + 2) * 1.12 * len(lines) > H * 0.62:
            break
        size += 2
    f = fonts.load(path, size)
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    step = size * 1.12
    y = H / 2 - step * (len(lines) - 1) / 2
    for t in lines:
        d.text((W / 2, y), t, font=f, fill=255, anchor="mm")
        y += step
    small = cv2.resize(np.asarray(im), (cols, rows), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255


class EndCard:
    def __init__(self, ascii_: AsciiRenderer, handle: str, start: float, duration: float) -> None:
        self.a, self.start = ascii_, start
        # dissolve, then resolve; whatever is left shows the finished card
        self.out = min(0.7, duration * 0.25)
        self.into = min(0.8, duration * 0.27)
        g = ascii_.grid
        self.mask = text_grid(["FOLLOW", *split_handle(f"@{handle}")], g.cols, g.rows, g.aspect)
        r = np.random.default_rng((ascii_.style.seed & 0xFFFFFFFF) + 1)
        self.order = r.uniform(0, 1, self.mask.shape).astype(np.float32)
        self.seed = int(r.integers(1 << 31))
        self.dense = np.argsort(ascii_.atlas.ink)

    def active(self, t: float) -> bool:
        return t >= self.start

    def apply(self, cells: Cells, f: Frame) -> Cells:
        t = f.t - self.start
        if t < 0:
            return cells
        n = self.a.n
        r = np.random.default_rng((self.seed, f.index // 2))
        noise_chars = r.integers(1, n, cells.chars.shape)
        accent = legible(f.accent, 130)
        paper = self.a.style.paper
        ink = f.colors[-1] if paper else accent

        gone = float(smoothstep(t / self.out))
        turned = self.order < gone
        noise_color = ink * (0.25 + 0.35 * r.random(cells.chars.shape)[..., None])
        if paper:
            noise_color = mix(self.a.background, ink, 0.55) + np.zeros_like(noise_color)
        chars = np.where(turned, noise_chars, cells.chars)
        color = np.where(turned[..., None], noise_color, cells.color).astype(np.float32)

        done = float(smoothstep((t - self.out) / self.into))
        if done > 0:
            settled = self.order[::-1] < done
            text = self.mask
            beat = max(f.beat, f.downbeat)
            level = np.clip(text * 1.25, 0, 1) ** 0.8
            idx = self.dense[np.clip((level * (n - 1)).astype(int), 0, n - 1)]
            keep = text > 0.12
            dust = (self.order > 0.975) & ~keep  # a few letters stay adrift around the text
            final_chars = np.where(keep, idx, np.where(dust, noise_chars, 0))
            bright = ink if paper else mix(accent, WHITE, 0.15 + 0.55 * beat)
            faint = mix(self.a.background, ink, 0.30)
            final_color = np.where(keep[..., None], bright * (1 if paper else 0.75 + 0.25 * level[..., None]), faint)
            chars = np.where(settled, final_chars, chars)
            color = np.where(settled[..., None], final_color, color).astype(np.float32)
        return Cells(chars.astype(np.int32), color)

"""HUD in the ASCII panel, the tab bar with the handle, the optional watermark and the frame."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import fonts
from ..colors import legible, mix, rgb
from ..config import Config
from ..frame import Frame
from ..layout import Layout
from ..styles import Style
from ..text import snake

ORANGE = rgb("#ffa24a")
GREEN = rgb("#4ade80")
DIM = rgb("#b4bcc8")


def stat_text(kind: str, f: Frame, tempo: float) -> str:
    return {
        "beat": f"beat {f.beat:.2f}",
        "energy": f"energy {f.energy * 100:.0f} %",
        "hue": f"hue {f.hue_stat:.0f}°",
        "bpm": f"bpm {tempo:.0f}",
        "onset": f"onset {f.onset:.2f}",
    }[kind]


class Hud:
    def __init__(self, cfg: Config, layout: Layout, style: Style, title: str, tempo: float) -> None:
        self.cfg, self.L, self.style, self.tempo = cfg, layout, style, tempo
        self.handle = f"@{cfg.brand.handle}"
        self.title = title.lower()
        c = cfg.layout
        self.size = layout.px(c.hud_font_size, 5)
        self.lh = round(self.size * 1.45)
        self.pad = layout.px(34)
        self.font = fonts.font_path("JetBrainsMono", "Medium")
        W, H = layout.W, layout.ascii_h
        while len(self.title) > 4 and fonts.measure(self.title, self.font, self.size) > W * 0.7:
            self.title = self.title[:-2].rstrip() + "…"
        # soft shade behind the text, so it reads on any picture
        shade = np.zeros((H, W), np.float32)
        widest = max(fonts.measure(t, self.font, self.size) for t in (self.handle, self.title, "letters 88888"))
        shade[H - self.pad - 4 * self.lh - self.lh // 3 : H, : int(self.pad + widest + self.lh)] = 1
        tw = fonts.measure("t 88.88s", self.font, self.size)
        shade[: self.pad + self.lh + self.lh // 3, int(W - self.pad - tw - self.lh) :] = 1
        shade = cv2.GaussianBlur(shade, (0, 0), max(1.0, self.lh * 0.7))
        self.shade = cv2.merge([np.round((1 - 0.72 * shade) * 255).astype(np.uint8)] * 3)

    def draw(self, panel: np.ndarray, f: Frame, letters: int) -> np.ndarray:
        if self.cfg.layout.watermark:
            self._watermark(panel, f)
        if not self.cfg.layout.hud:
            return panel
        panel = cv2.multiply(panel, self.shade, scale=1 / 255)
        W, H = self.L.W, self.L.ascii_h
        fonts.draw(panel, f"t {f.t:05.2f}s", W - self.pad, self.pad, self.lh, ORANGE, self.size, self.font, anchor="r")
        rows = [
            (self.handle, mix(legible(f.accent, 150), DIM, 0.25)),
            (self.title, DIM),
            (stat_text(self.style.hud_stat, f, self.tempo), DIM),
            (f"letters {letters}", DIM),
        ]
        y = H - self.pad - 4 * self.lh
        for k, (text, color) in enumerate(rows):
            fonts.draw(panel, text, self.pad, y + k * self.lh, self.lh, color, self.size, self.font, 0.92)
        return panel

    def _watermark(self, panel: np.ndarray, f: Frame) -> None:
        c = self.cfg.layout
        slot = int(f.t // c.watermark_interval)
        r = np.random.default_rng((self.style.seed & 0xFFFFFFFF, slot))
        size = self.L.px(46, 6)
        w = fonts.measure(self.handle, self.font, size)
        x = int(r.uniform(0.05, 0.95) * max(1, self.L.W - w))
        y = int(r.uniform(0.15, 0.70) * self.L.ascii_h)
        into = f.t % c.watermark_interval
        ease = min(1.0, into / 0.5, (c.watermark_interval - into) / 0.5)
        fonts.draw(panel, self.handle, x, y, round(size * 1.4), np.full(3, 255.0), size, self.font,
                   c.watermark_opacity * max(0.0, ease))


class TabBar:
    def __init__(self, cfg: Config, layout: Layout, title: str, fps: float) -> None:
        self.L = layout
        self.handle = f"@{cfg.brand.handle}"
        self.fps = fps
        self.size = layout.px(cfg.layout.tab_font_size, 5)
        self.regular = fonts.font_path("JetBrainsMono")
        self.bold = fonts.font_path("JetBrainsMono", "Bold")
        W, h = layout.W, layout.tab_h
        self.pad = layout.px(40)
        hw = fonts.measure(self.handle, self.bold, self.size)
        self.right_room = fonts.measure("running · 30 fps", self.regular, self.size) + self.pad
        # centred, unless a very long handle would run into the status text
        self.center = min(W / 2, W - self.right_room - layout.px(24) - hw / 2)
        room = self.center - hw / 2 - self.pad - layout.px(44)
        name = snake(title)
        while len(name) > 3 and fonts.measure(name + ".py", self.regular, self.size) > room:
            name = name.rstrip("…")[:-1] + "…"
        self.filename = name + ".py"
        bar = np.empty((h, W, 3), np.uint8)
        bar[:] = rgb(cfg.layout.tab_background).astype(np.uint8)
        fw = fonts.measure(self.filename, self.regular, self.size)
        tab = int(self.pad + fw + layout.px(26))
        bar[:, :tab] = rgb("#0f1216").astype(np.uint8)  # the open tab joins the editor below
        bar[: layout.px(1), :] = rgb(cfg.layout.border_color).astype(np.uint8)
        bar[h - layout.px(1) :, tab:] = rgb(cfg.layout.border_color).astype(np.uint8)
        fonts.draw(bar, self.filename, self.pad, 0, h, rgb("#d5dae2"), self.size, self.regular)
        self.base, self.tab = bar, tab

    def render(self, f: Frame, done: bool) -> np.ndarray:
        bar = self.base.copy()
        h = self.L.tab_h
        accent = legible(f.accent, 140)
        bar[: self.L.px(3), : self.tab] = accent.astype(np.uint8)
        fonts.draw(bar, self.handle, round(self.center), 0, h, mix(accent, np.full(3, 255.0), 0.25 * f.beat),
                   self.size, self.bold, anchor="m")
        status = "done · exit 0" if done else f"running · {self.fps:.0f} fps"
        x = self.L.W - self.pad
        w = fonts.draw(bar, status, x, 0, h, GREEN, self.size, self.regular, anchor="r")
        if not done:  # status light
            r = max(2, self.L.px(5))
            a = 0.45 + 0.55 * (0.5 + 0.5 * math.cos(f.t * math.pi))
            color = mix(rgb("#161a20"), GREEN, a)
            cv2.circle(bar, (int(x - w - self.L.px(18)), h // 2), r, color.tolist(), -1, cv2.LINE_AA)
        return bar


class Window:
    """The rounded border around everything."""

    def __init__(self, cfg: Config, layout: Layout) -> None:
        c = cfg.layout
        W, H = layout.W, layout.H
        s = 4
        r, inset = layout.px(c.border_radius), layout.px(5)
        bw = layout.px(c.border_width)
        self.band = min(H // 2, r + inset + 2)
        # only a thin ring differs from the picture, so composite the four edges and skip the middle
        outer = self._rounded(W, H, inset, r, s)
        inner = self._rounded(W, H, inset + bw, max(1, r - bw), s)
        bg, line = rgb(c.background), rgb(c.border_color)
        self.keep = inner[..., None]
        self.paint = (1 - outer)[..., None] * bg + (outer - inner)[..., None] * line
        self.side = inset + bw + 2

    @staticmethod
    def _rounded(W: int, H: int, inset: int, r: int, s: int) -> np.ndarray:
        corner = np.zeros((r * s, r * s), np.uint8)
        cv2.circle(corner, (r * s, r * s), r * s, 255, -1)
        corner = cv2.resize(corner, (r, r), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        m = np.zeros((H, W), np.float32)
        m[inset : H - inset, inset : W - inset] = 1
        a, b = inset, inset + r
        m[a:b, a:b] = corner
        m[a:b, W - b : W - a] = corner[:, ::-1]
        m[H - b : H - a, a:b] = corner[::-1]
        m[H - b : H - a, W - b : W - a] = corner[::-1, ::-1]
        return m

    def apply(self, frame: np.ndarray) -> None:
        n, e = self.band, self.side
        for s in (np.s_[:n], np.s_[-n:], np.s_[n:-n, :e], np.s_[n:-n, -e:]):
            frame[s] = (frame[s] * self.keep[s] + self.paint[s]).astype(np.uint8)

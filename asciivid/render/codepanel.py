"""The fake code editor: highlight bar, scrolling script, lyrics that light up word by word.

Each code line is rendered once into a cached strip. A frame only blits strips, the bar and
the colour of the lyric words, so it stays cheap. All motion is precomputed, which makes
`render` a pure function of the frame number and safe to call from several threads.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import fonts
from ..colors import hexa, legible, mix, rgb
from ..config import CodePanelCfg
from ..envelopes import smoothstep
from ..frame import Frame
from ..layout import Layout
from ..script import CodeLine, LyricRow, Token
from ..styles import Style, code_theme
from ..timeline import Timeline, smooth_scroll

MIN_FONT = 22
MARGIN = 14  # room around strips for italics and glow, full-scale pixels
WHITE = np.array([246, 248, 252], np.float32)


def max_columns(cfg: CodePanelCfg, layout_width: int) -> int:
    """How many characters fit on one line at the configured size."""
    adv = fonts.measure("0" * 100, fonts.font_path(cfg.font), cfg.font_size) / 100
    room = layout_width - cfg.padding_left - 34 - (adv * 5 if cfg.line_numbers else 0)
    return max(40, int(room // adv))


@dataclass
class _WordSpan:
    start: float
    end: float
    x0: float
    x1: float


class CodePanel:
    def __init__(
        self, cfg: CodePanelCfg, layout: Layout, style: Style, lines: list[CodeLine], rows: list[LyricRow],
        timeline: Timeline, fps: float, frames: int, handle: str, first_frame: int = 0,
    ) -> None:
        self.cfg, self.L, self.fps = cfg, layout, fps
        self.lines = lines
        self.timeline = timeline
        self.first = first_frame
        self.W, self.H = layout.W, layout.code_h
        self.theme = {k: rgb(v) for k, v in code_theme(style).items()}
        self.endlines = self._endcard_lines(handle)

        size = cfg.font_size
        regular = fonts.font_path(cfg.font)
        longest = max((fonts.measure(c.text, regular, 100) / 100 for c in [*lines, *self.endlines[0]]), default=1)
        gutter = 3.2 if cfg.line_numbers else 0
        while size > MIN_FONT and (longest + gutter) * size > layout.W / layout.scale - cfg.padding_left - 30:
            size -= 1
        self.size = layout.px(size)
        self.lh = max(2, round(size * cfg.line_height * layout.scale))
        self.regular, self.italic = str(regular), str(fonts.font_path(cfg.font, "Italic"))
        self.adv = fonts.measure("0" * 100, self.regular, self.size) / 100
        self.left = layout.px(cfg.padding_left) + round(gutter * self.size)
        self.margin = layout.px(MARGIN)

        self.spans: dict[int, list[_WordSpan]] = {}
        self.lyric_mask: dict[int, np.ndarray] = {}
        self.glow_mask: dict[int, np.ndarray] = {}
        self.dim_mask: dict[int, np.ndarray] = {}
        self.strips: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.ends: dict[int, float] = {}
        by_line: dict[int, list[LyricRow]] = {}
        for r in rows:
            by_line.setdefault(r.line, []).append(r)
        for i, line in enumerate(lines):
            self._prepare(i, line, by_line.get(i, []))
        self._prepare_endcard()

        # motion, computed from the clip start so that previews match the full render
        total = first_frame + frames
        t = np.arange(total) / fps
        self.pos = timeline.position(t)
        anchor = self.H * cfg.bar_anchor - self.lh / 2
        self.scroll = smooth_scroll(np.maximum(self.pos * self.lh - anchor + layout.px(12), 0), fps)
        y = np.arange(self.H, dtype=np.float32) / self.H
        self.fade_top = 0.12 + 0.88 * np.clip(y / 0.07, 0, 1)
        self.fade_bottom = 0.12 + 0.88 * np.clip((1 - y) / 0.16, 0, 1)

    # -- preparation -----------------------------------------------------------------------

    def _endcard_lines(self, handle: str) -> tuple[list[CodeLine], list[str]]:
        """The line that types itself and the terminal output below it, wrapped to fit."""
        from ..script import parse

        text = f"follow @{handle} for more songs in letters"
        limit = max_columns(self.cfg, round(self.L.W / self.L.scale))
        one = f'print("{text}")'
        if len(one) <= limit:
            return parse(one), [text]
        cut = text.index(" for more")
        return parse(f'print("{text[:cut]}"\n      "{text[cut:]}")'), [text[:cut], text[cut + 1 :]]

    def _text_mask(self, pieces: list[tuple[float, str, str]], width: float) -> np.ndarray:
        """Draw (x, text, font path) pieces on one strip."""
        m = np.zeros((self.lh, int(width) + 2 * self.margin), np.uint8)
        for x, text, path in pieces:
            g = fonts.mask(text, path, self.size, self.lh)
            x0 = round(x) + self.margin
            w = min(g.shape[1], m.shape[1] - x0)
            if w > 0:
                np.maximum(m[:, x0 : x0 + w], g[:, :w], out=m[:, x0 : x0 + w])
        return m

    def _x(self, text: str, upto: int) -> float:
        return fonts.measure(text[:upto], self.regular, self.size)

    def _strip(self, text: str, tokens: list[Token]) -> tuple[np.ndarray, np.ndarray]:
        """(premultiplied colour, alpha) of the static part of a line."""
        w = self._x(text, len(text)) + self.size
        color = np.zeros((self.lh, int(w) + 2 * self.margin, 3), np.float32)
        alpha = np.zeros(color.shape[:2], np.float32)
        for tok in tokens:
            path = self.italic if tok.kind == "comment" else self.regular
            m = self._text_mask([(self._x(text, tok.col), tok.text, path)], w).astype(np.float32) / 255
            alpha = np.maximum(alpha, m)
            color = np.maximum(color, m[..., None] * self.theme[tok.kind])
        return color, alpha[..., None]

    def _prepare(self, i: int, line: CodeLine, rows: list[LyricRow]) -> None:
        if line.blank:
            return
        self.ends[i] = self._x(line.text, len(line.text))
        if not rows:
            self.strips[i] = self._strip(line.text, line.tokens)
            return
        words = [w for r in rows for w in r.words]
        col = line.comment_col or 0
        self.strips[i] = self._strip(line.text, [t for t in line.tokens if t.kind != "comment"])
        spans, lit, pieces = [], set(), []
        for word, a, b in words:
            x0, x1 = self._x(line.text, a), self._x(line.text, b)
            spans.append(_WordSpan(word.start, word.end, x0, x1))
            pieces.append((x0, line.text[a:b], self.italic))
            lit.update(range(a, b))
        rest = [(self._x(line.text, k), line.text[k], self.italic)
                for k in range(col, len(line.text)) if k not in lit and line.text[k].strip()]
        w = self.ends[i] + self.size
        self.spans[i] = spans
        self.lyric_mask[i] = self._text_mask(pieces, w)
        self.dim_mask[i] = self._text_mask(rest, w)
        soft = cv2.GaussianBlur(self.lyric_mask[i], (0, 0), max(1.0, self.size * 0.22))
        self.glow_mask[i] = soft

    def _prepare_endcard(self) -> None:
        self.end_strips = [self._strip(c.text, c.tokens) for c in self.endlines[0]]
        green = [Token(0, t, "string") for t in self.endlines[1]]
        saved, self.theme["string"] = self.theme["string"], rgb("#4ade80")
        self.out_strips = [self._strip(t.text, [t]) for t in green]
        self.theme["string"] = saved

    # -- drawing ---------------------------------------------------------------------------

    def _blit(
        self, panel: np.ndarray, color: np.ndarray, alpha: np.ndarray, x: int, y: int, fade: np.ndarray,
    ) -> None:
        x -= self.margin
        y0, y1 = max(y, 0), min(y + color.shape[0], self.H)
        x0, x1 = max(x, 0), min(x + color.shape[1], self.W)
        if y0 >= y1 or x0 >= x1:
            return
        s = np.s_[y0 - y : y1 - y, x0 - x : x1 - x]
        f = fade[y0:y1, None, None]
        region = panel[y0:y1, x0:x1]
        region *= 1 - alpha[s] * f
        region += color[s] * f

    def _lyrics(self, i: int, t: float, accent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Colour strip of a lyric line at time t: dim, then filled left to right, then bright."""
        mask = self.lyric_mask[i]
        w = mask.shape[1]
        xs = np.arange(w, dtype=np.float32) - self.margin
        dim = self.theme["comment"]
        col = np.repeat(dim[None], w, 0)
        glow = np.zeros(w, np.float32)
        feather = max(1.0, self.size * 0.18)
        for s in self.spans[i]:
            if t < s.start:
                continue
            inside = (xs >= s.x0 - self.size * 0.25) & (xs < s.x1 + self.size * 0.25)
            p = min(1.0, (t - s.start) / max(s.end - s.start, 1e-3))
            # the word starts visibly lit, so short words never look late
            edge = s.x0 + (s.x1 - s.x0) * (0.12 + 0.88 * p) if p < 1 else s.x1 + self.size
            fill = np.clip((edge - xs[inside]) / feather + 0.5, 0, 1)[:, None]
            settled = float(smoothstep((t - s.end) / 0.35)) if t > s.end else 0.0
            col[inside] = col[inside] * (1 - fill) + mix(accent, WHITE, 0.15 + 0.85 * settled) * fill
            glow[inside] = np.maximum(glow[inside], fill[:, 0] * (1 - settled))
        a = mask.astype(np.float32) / 255
        rest = self.dim_mask[i].astype(np.float32) / 255
        color = a[..., None] * col[None] + rest[..., None] * dim
        if glow.max() > 0.01:
            halo = self.glow_mask[i].astype(np.float32) / 255 * glow[None] * 0.55
            color = color + halo[..., None] * accent * (1 - a[..., None])
        return color, np.maximum(a, rest)[..., None]

    def render(self, f: Frame) -> np.ndarray:
        """RGB uint8 panel for frame `f.index` (counted from the clip start)."""
        k = f.index
        t = f.t
        accent = legible(f.accent)
        panel = np.empty((self.H, self.W, 3), np.float32)
        panel[:] = self.theme["background"]
        top = self.L.px(12) - round(float(self.scroll[k]))
        # lines fade near the edges, but not at the top while the file has not scrolled yet
        scrolled = min(1.0, max(0.0, float(self.scroll[k]) / self.lh))
        fade = np.minimum(1 - scrolled * (1 - self.fade_top), self.fade_bottom)

        ending = self.timeline.end_at is not None and t >= self.timeline.end_at
        eof = len(self.lines) + 1
        typed_chars, total_chars = 0, sum(len(c.text) for c in self.endlines[0])
        if ending:
            since = t - float(self.timeline.end_at) - 0.2
            typed_chars = int(np.clip(since / 1.0, 0, 1) * total_chars)

        # highlight bar, behind the text
        pos = float(self.pos[k])
        extra = 0
        if ending and typed_chars > len(self.endlines[0][0].text):
            extra = len(self.endlines[0]) - 1
        y = round(top + (pos + extra) * self.lh)
        y0, y1 = max(y, 0), min(y + self.lh, self.H)
        if y0 < y1:
            a = self.cfg.bar_opacity * (1 + 0.25 * f.beat)
            panel[y0:y1] = panel[y0:y1] * (1 - a) + accent * a
            edge = self.L.px(4) + round(self.L.px(3) * f.beat)
            panel[y0:y1, :edge] = mix(accent, WHITE, 0.55 * f.beat)

        lo = max(0, int(-top // self.lh) - 1)
        for i in range(lo, min(len(self.lines), lo + self.H // self.lh + 3)):
            y = top + i * self.lh
            if self.cfg.line_numbers and -self.lh < y < self.H:
                tag = f"{i + 1:>3}"
                m = fonts.mask(tag, self.regular, self.size, self.lh).astype(np.float32)[..., None] / 255
                self._blit(panel, m * self.theme["comment"] * 0.7, m * 0.7, self.left - round(3.9 * self.adv), y, fade)
            if i not in self.strips:
                continue
            self._blit(panel, *self.strips[i], self.left, y, fade)
            if i in self.lyric_mask:
                self._blit(panel, *self._lyrics(i, t, accent), self.left, y, fade)

        cursor_x, cursor_line = None, round(pos)
        if ending:
            left = typed_chars
            for n, (line, strip) in enumerate(zip(self.endlines[0], self.end_strips, strict=True)):
                shown = min(left, len(line.text))
                left -= shown
                if shown:
                    cut = round(self._x(line.text, shown)) + self.margin + (self.size if shown == len(line.text) else 0)
                    y = top + (eof + n) * self.lh
                    self._blit(panel, strip[0][:, :cut], strip[1][:, :cut], self.left, y, fade)
                    cursor_x, cursor_line = self._x(line.text, shown), eof + n
            if typed_chars >= total_chars and t > float(self.timeline.end_at) + 1.35:
                base = eof + len(self.endlines[0])
                for n, strip in enumerate(self.out_strips):
                    self._blit(panel, *strip, self.left, top + (base + n) * self.lh, fade)
            cursor_x = cursor_x or 0.0
        elif cursor_line in self.ends and abs(pos - cursor_line) < 0.02:
            singing = any(s.start - 0.05 <= t <= s.end + 0.1 for s in self.spans.get(cursor_line, []))
            cursor_x = None if singing else self.ends[cursor_line]
        if cursor_x is not None and (t % 0.9) < 0.5 or (ending and 0 < typed_chars < total_chars):
            x = self.left + round((cursor_x or 0) + self.adv * 0.25)
            y = top + cursor_line * self.lh
            a, b = max(0, y + round(self.lh * 0.16)), min(self.H, y + round(self.lh * 0.84))
            if a < b:
                panel[a:b, x : x + round(self.adv)] = mix(accent, WHITE, 0.3)
        return np.clip(panel, 0, 255).astype(np.uint8)


def theme_css(style: Style) -> dict[str, str]:
    """Editor colours for the web UI."""
    return {k: hexa(rgb(v)) for k, v in code_theme(style).items()}

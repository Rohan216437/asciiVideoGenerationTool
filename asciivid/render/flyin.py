"""Fly-in intro: every character starts large, a little away from its place, and flies there while it shrinks,
until the whole picture stands. Shows the watcher that the video is made of characters."""

from __future__ import annotations

import cv2
import numpy as np

from .ascii import AsciiRenderer, Cells

SECONDS = 2.5  # until the last character has landed
FLIGHT = 0.7  # seconds one character flies
BIG = 6.0  # its size at the start, in cells


class FlyIn:
    def __init__(self, ascii: AsciiRenderer, seed: int, seconds: float = SECONDS) -> None:
        g = ascii.grid
        self.ascii, self.seconds = ascii, seconds
        r = np.random.default_rng((seed & 0xFFFFFFFF, 7))
        shape = (g.rows, g.cols)
        self.arrive = r.uniform(0, seconds - FLIGHT, shape).astype(np.float32)  # when each one starts flying
        angle, reach = r.uniform(0, 2 * np.pi, shape), r.uniform(0.08, 0.3, shape) * g.width
        self.dx, self.dy = np.cos(angle) * reach, np.sin(angle) * reach
        self.cx = np.cumsum(g.col_w) - g.col_w / 2  # centre of each column and row
        self.cy = np.cumsum(g.row_h) - g.row_h / 2
        self.masks: dict[tuple[int, int, int], np.ndarray] = {}

    def active(self, t: float) -> bool:
        return t < self.seconds

    def _mask(self, char: int, w: int, h: int) -> np.ndarray:
        key = (char, w, h)
        if key not in self.masks:  # shortcut: grows to a few thousand small masks, fine for one video
            self.masks[key] = cv2.resize(self.ascii.atlas.big[char], (w, h), interpolation=cv2.INTER_AREA)
        return self.masks[key]

    def compose(self, cells: Cells, t: float) -> np.ndarray:
        """Like `AsciiRenderer.compose`, with the characters that have not landed yet in flight or not there."""
        g = self.ascii.grid
        p = np.clip((t - self.arrive) / FLIGHT, 0, 1)
        landed = (p >= 1) | (cells.chars == 0)
        out = self.ascii.compose(Cells(np.where(landed, cells.chars, 0),
                                       np.where(landed[..., None], cells.color, 0).astype(np.float32)))
        rows, cols = np.nonzero(~landed & (p > 0))
        ease = 1 - (1 - p[rows, cols]) ** 3
        H, W = out.shape[:2]
        for k in np.argsort(-ease, kind="stable"):  # nearly landed first, so the large ones are on top
            r, c, e = rows[k], cols[k], float(ease[k])
            s = 1 + (BIG - 1) * (1 - e)
            w, h = max(1, round(g.col_w[c] * s)), max(1, round(g.row_h[r] * s))
            x0 = round(self.cx[c] + self.dx[r, c] * (1 - e) - w / 2)
            y0 = round(self.cy[r] + self.dy[r, c] * (1 - e) - h / 2)
            xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
            if xa >= xb or ya >= yb:
                continue
            m = self._mask(int(cells.chars[r, c]), w, h)[ya - y0 : yb - y0, xa - x0 : xb - x0]
            a = m[..., None] * (min(1.0, float(p[r, c]) * 4) / 255)  # fades in as it starts
            region = out[ya:yb, xa:xb]
            region[:] = region + (cells.color[r, c] - region) * a
        return out

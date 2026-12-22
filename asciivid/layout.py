"""Where everything sits on the canvas. One Layout is built per render, at any scale."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config


@dataclass(frozen=True)
class Layout:
    W: int
    H: int
    ascii_h: int
    tab_h: int
    scale: float

    @property
    def code_y(self) -> int:
        return self.ascii_h + self.tab_h

    @property
    def code_h(self) -> int:
        return self.H - self.code_y

    def px(self, value: float, minimum: int = 1) -> int:
        """A size given for the full 1080x1920 canvas, at this render's scale."""
        return max(minimum, round(value * self.scale))


def _even(v: float) -> int:
    return max(2, round(v / 2) * 2)


def build(cfg: Config, scale: float = 1.0) -> Layout:
    c = cfg.layout
    W, H = _even(c.width * scale), _even(c.height * scale)
    ascii_h = H if c.ascii_height >= c.height else round(c.ascii_height * scale)
    return Layout(W, H, ascii_h, round(c.tab_height * scale), scale)


# The full-size defaults, as used by the code shown in the video.
W, H, ASCII_H, TAB_H = 1080, 1920, 1000, 60

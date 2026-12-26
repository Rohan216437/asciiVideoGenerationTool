"""Beat-reactive effects for the ASCII panel.

To add one: subclass Effect, decorate it with @register("name"), override the hooks you need,
and list it under `effects:` in a style. Every hook works on the character grid, not on pixels.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, TypeVar

import numpy as np

from ..frame import Frame


class GridInfo(Protocol):
    cols: int
    rows: int
    aspect: float  # cell height / cell width


class Effect:
    name = "effect"
    amount = 1.0

    def __init__(self, params: dict[str, float], grid: GridInfo, seed: int) -> None:
        self.params = params
        self.amount = params.get("amount", type(self).amount)
        self.grid = grid
        self.seed = seed

    def zoom(self, f: Frame) -> float:
        """Extra scale of the source picture, 0 = none."""
        return 0.0

    def luma(self, lum: np.ndarray, f: Frame) -> np.ndarray:
        """Brightness 0..1 per cell; drives both the character and its colour."""
        return lum

    def density(self, f: Frame) -> float:
        """Shift towards denser characters, 0..1 of the ramp."""
        return 0.0

    def geometry(self, chars: np.ndarray, color: np.ndarray, f: Frame) -> tuple[np.ndarray, np.ndarray]:
        """Move cells around after characters and colours are chosen."""
        return chars, color


EFFECTS: dict[str, type[Effect]] = {}
E_ = TypeVar("E_", bound=type[Effect])


def register(name: str) -> Callable[[E_], E_]:
    def deco(cls: E_) -> E_:
        cls.name = name
        EFFECTS[name] = cls
        return cls

    return deco


def build(specs: dict[str, dict[str, float]], grid: GridInfo, seed: int) -> list[Effect]:
    unknown = set(specs) - set(EFFECTS)
    if unknown:
        raise ValueError(f"unknown effects: {', '.join(sorted(unknown))}; available: {', '.join(EFFECTS)}")
    return [EFFECTS[n](p or {}, grid, seed) for n, p in specs.items()]


@register("pulse")
class Pulse(Effect):
    """Brightness and contrast lift on every beat."""

    amount = 0.25

    def luma(self, lum: np.ndarray, f: Frame) -> np.ndarray:
        k = self.amount * max(f.beat * 0.75, f.downbeat)
        return (lum - 0.45) * (1 + 0.6 * k) + 0.45 + 0.45 * k * lum


@register("density")
class Density(Effect):
    """Denser characters on the beat."""

    amount = 0.12

    def density(self, f: Frame) -> float:
        return self.amount * max(f.beat * 0.7, f.downbeat)


@register("zoom")
class Zoom(Effect):
    """Small scale bump on the beat."""

    amount = 0.02

    def zoom(self, f: Frame) -> float:
        return min(0.03, self.amount * max(f.beat * 0.6, f.downbeat))


@register("shockwave")
class Shockwave(Effect):
    """A bright ring that runs outwards from the centre on every downbeat."""

    amount = 0.5

    def __init__(self, params: dict[str, float], grid: GridInfo, seed: int) -> None:
        super().__init__(params, grid, seed)
        y = (np.arange(grid.rows) - (grid.rows - 1) / 2)[:, None] * grid.aspect
        x = (np.arange(grid.cols) - (grid.cols - 1) / 2)[None]
        self.dist = np.sqrt(x * x + y * y).astype(np.float32)
        self.reach = float(self.dist.max())
        self.width = params.get("width", 0.05) * grid.cols
        self.speed = params.get("speed", 1.7)  # panel radii per second

    def luma(self, lum: np.ndarray, f: Frame) -> np.ndarray:
        if f.since_downbeat * self.speed > 1.15:
            return lum
        radius = f.since_downbeat * self.speed * self.reach
        ring = np.exp(-(((self.dist - radius) / self.width) ** 2))
        fade = 1 - min(1.0, f.since_downbeat * self.speed)
        return lum + ring * fade * self.amount * (0.35 + 0.65 * lum)


@register("glitch")
class Glitch(Effect):
    """Rows tear sideways for a few frames on the strongest onsets. `fringe: 0` keeps their colours together."""

    amount = 0.5

    def geometry(self, chars: np.ndarray, color: np.ndarray, f: Frame) -> tuple[np.ndarray, np.ndarray]:
        if f.glitch <= 0:
            return chars, color
        r = np.random.default_rng((self.seed & 0xFFFFFFFF, f.glitch_id, f.index // 2))
        rows, cols = chars.shape
        shift = np.zeros(rows, np.int64)
        for _ in range(r.integers(3, 7)):
            top = r.integers(0, rows)
            shift[top : top + r.integers(1, 7)] = r.integers(-1, 2) * r.integers(2, 4 + int(cols * 0.14 * self.amount))
        idx = (np.arange(cols)[None] - shift[:, None]) % cols
        chars = np.take_along_axis(chars, idx, 1)
        color = np.take_along_axis(color, idx[..., None], 1)
        torn = shift != 0
        if self.params.get("fringe", 1):
            color[torn, :, 0] = np.roll(color[torn, :, 0], 2, 1)  # red slips off the other channels
        return chars, color


@register("chroma")
class Chroma(Effect):
    """Worn-tape colour fringes that widen with the onsets."""

    amount = 1.0

    def geometry(self, chars: np.ndarray, color: np.ndarray, f: Frame) -> tuple[np.ndarray, np.ndarray]:
        k = round(self.amount * (1 + 2 * f.onset))
        if k:
            color = color.copy()
            color[..., 0] = np.roll(color[..., 0], k, 1)
            color[..., 2] = np.roll(color[..., 2], -k, 1)
        return chars, color


@register("scanlines")
class Scanlines(Effect):
    """A slow bright band drifting down the picture, plus slightly dimmed alternate rows."""

    amount = 0.2

    def luma(self, lum: np.ndarray, f: Frame) -> np.ndarray:
        y = np.arange(self.grid.rows)
        band = np.exp(-((((y / self.grid.rows - f.t * 0.22) % 1) - 0.5) ** 2) / 0.004)
        rows = 1 - self.amount * 0.5 * (y % 2) + self.amount * band
        return lum * rows[:, None].astype(np.float32)


@register("rain")
class Rain(Effect):
    """Columns of falling light, quicker when the song is loud."""

    amount = 0.5

    def __init__(self, params: dict[str, float], grid: GridInfo, seed: int) -> None:
        super().__init__(params, grid, seed)
        r = np.random.default_rng(seed & 0xFFFFFFFF)
        self.phase = r.uniform(0, 1, grid.cols).astype(np.float32)
        self.speed = r.uniform(0.25, 0.7, grid.cols).astype(np.float32)

    def luma(self, lum: np.ndarray, f: Frame) -> np.ndarray:
        y = (np.arange(self.grid.rows) / self.grid.rows)[:, None]
        head = (self.phase + f.t * self.speed) % 1.0
        behind = (head[None] - y) % 1.0
        trail = np.exp(-behind * 7).astype(np.float32)
        return lum * (1 - 0.25 * self.amount) + trail * self.amount * (0.30 + 0.5 * lum) * (0.7 + 0.6 * f.energy)

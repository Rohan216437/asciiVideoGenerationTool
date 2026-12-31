"""Small geometry every reel uses. Points are float32 arrays of (n, 3)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .film import KINDS, Cloud, Plate

TAU = 2 * np.pi
GOLDEN = np.pi * (3 - 5**0.5)
STROKE, SCALE, CHALK, FUR, SEED, DUST = (
    KINDS.index(k) for k in ("stroke", "scale", "chalk", "fur", "seed", "dust"))


def v3(*a: float) -> np.ndarray:
    return np.array(a, np.float32)


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def smooth(t: float, a: float, b: float) -> float:
    x = min(1.0, max(0.0, (t - a) / (b - a)))
    return x * x * (3 - 2 * x)


def curve(points: list[tuple[float, ...]], n: int = 24, closed: bool = True) -> np.ndarray:
    """A soft line through the points (Catmull-Rom)."""
    p = np.array(points, float)
    p = np.vstack([p[-1:], p, p[:2]]) if closed else np.vstack([p[:1], p, p[-1:]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
           for a, b, c, d in zip(p, p[1:], p[2:], p[3:], strict=False)]
    return np.vstack(out)


def sample(series: np.ndarray, t: float, step: float) -> np.ndarray:
    """A simulated series at any moment, between its steps."""
    x = min(max(t, 0) / step, len(series) - 1.001)
    i = int(x)
    return series[i] + (series[i + 1] - series[i]) * (x - i)


def ball(n: int) -> np.ndarray:
    """n points spread evenly over the unit sphere; each is also its own normal."""
    k = np.arange(n) + 0.5
    y = 1 - 2 * k / n
    r = np.sqrt(1 - y * y)
    return np.column_stack([r * np.cos(k * GOLDEN), y, r * np.sin(k * GOLDEN)]).astype(np.float32)


class Skin(NamedTuple):
    pos: np.ndarray
    normal: np.ndarray
    along: np.ndarray
    s: np.ndarray  # 0..1 along the line
    turn: np.ndarray  # angle around it: 0 = side, pi/2 = up


def tube(line: np.ndarray, up: np.ndarray, wide: np.ndarray, high: np.ndarray, around: int) -> Skin:
    """The skin around a line, `wide` to the side and `high` along `up`."""
    along = unit(np.gradient(line, axis=0))
    side = unit(np.cross(along, up))
    top = np.cross(side, along)
    a = np.linspace(0, TAU, around, endpoint=False)
    c, s = np.cos(a)[None, :, None], np.sin(a)[None, :, None]
    w, h = np.asarray(wide)[:, None, None], np.asarray(high)[:, None, None]
    pos = line[:, None] + side[:, None] * c * w + top[:, None] * s * h
    normal = unit(side[:, None] * c * h + top[:, None] * s * w)
    n = len(line)
    return Skin(pos.reshape(-1, 3).astype(np.float32), normal.reshape(-1, 3).astype(np.float32),
                along.repeat(around, 0).astype(np.float32), np.linspace(0, 1, n).repeat(around), np.tile(a, n))


def noise(p: np.ndarray, seed: float = 0.0) -> np.ndarray:
    """Soft blotches, about -1..1, for patterns on skins and ground."""
    x, y, z = p[..., 0] + seed, p[..., 1] + 1.7 * seed, p[..., 2] - seed
    return (np.sin(x * 1.9 + 1.3 * np.sin(z * 1.4 + y)) + np.sin(z * 2.3 + 1.1 * np.sin(x * 1.7))
            + np.sin((x + z) * 1.3 + 2 * np.sin(y * 1.6 + x * 0.6))) / 3


def draw(plate: Plate, pos: np.ndarray, color: np.ndarray, along: np.ndarray, kind: int, size: int = 1,
         where: np.ndarray | None = None) -> None:
    """Hand points to the plate; one colour or direction for all of them is fine."""
    pos = np.asarray(pos, np.float32)
    color = np.broadcast_to(np.asarray(color, np.float32), pos.shape)
    along = np.broadcast_to(np.asarray(along, np.float32), pos.shape)
    if where is not None:
        pos, color, along = pos[where], color[where], along[where]
    if len(pos):
        plate.splat(Cloud(pos, color, along, kind, size))


def leaf(plate: Plate, root: np.ndarray, tip: np.ndarray, wide: float, color: np.ndarray, light: float = 1.0,
         n: int = 60) -> None:
    """A flat pointed leaf or petal between two points, with a lighter middle."""
    u, w = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, n), np.linspace(-1, 1, max(8, n // 3))))
    way = tip - root
    side = unit(np.cross(way, v3(0.15, 1, 0.3)))
    pos = root + way * u[:, None] + side * (w * wide * np.sin(np.pi * u**0.8))[:, None]
    draw(plate, pos, np.asarray(color) * (light * (0.6 + 0.4 * (1 - np.abs(w))))[:, None], unit(way), STROKE, 2)

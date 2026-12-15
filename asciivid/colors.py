"""Colour helpers. Colours are float32 RGB in 0..255 unless noted."""

from __future__ import annotations

import colorsys
import math

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], np.float32)


def hexa(c: np.ndarray) -> str:
    return "#" + "".join(f"{int(np.clip(round(float(v)), 0, 255)):02x}" for v in c)


def mix(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a * (1 - t) + b * t


def rotate(colors: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate hue, keeping saturation and value. colors: (..., 3)."""
    if abs(degrees) < 1e-3:
        return colors
    flat = colors.reshape(-1, 3) / 255
    out = []
    for r, g, b in flat:
        h, s, v = colorsys.rgb_to_hsv(float(r), float(g), float(b))
        out.append(colorsys.hsv_to_rgb((h + degrees / 360) % 1, s, v))
    return (np.array(out, np.float32) * 255).reshape(colors.shape)


def hue_matrix(degrees: float) -> np.ndarray:
    """3x3 matrix that rotates hue around the grey axis (fast, for whole images)."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    k = 1 / 3
    q = math.sqrt(k)
    d, e, f = c + (1 - c) * k, (1 - c) * k - q * s, (1 - c) * k + q * s
    return np.array([[d, e, f], [f, d, e], [e, f, d]], np.float32)


def hue_of(c: np.ndarray) -> float:
    return colorsys.rgb_to_hsv(*(float(v) / 255 for v in c))[0] * 360


def legible(c: np.ndarray, minimum: float = 120) -> np.ndarray:
    """Lift a colour towards white until it reads well on the near-black panels."""
    lum = float(c @ LUMA)
    if lum >= minimum:
        return c
    return mix(c, np.full(3, 255, np.float32), min(1.0, (minimum - lum) / (255 - lum)))


def gradient(colors: np.ndarray, n: int = 256) -> np.ndarray:
    """(N,3) stops -> (n,3) ramp."""
    x = np.linspace(0, 1, n)
    xp = np.linspace(0, 1, len(colors))
    return np.stack([np.interp(x, xp, colors[:, i]) for i in range(3)], 1).astype(np.float32)

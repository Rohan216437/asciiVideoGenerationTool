"""Font loading with fallbacks, so lyrics in any script render instead of showing empty boxes."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageDraw, ImageFont

from .config import ROOT

FONT_DIR = ROOT / "assets" / "fonts"

_SYSTEM = {
    "darwin": [
        "/System/Library/Fonts/Kohinoor.ttc",  # Devanagari
        "/System/Library/Fonts/KohinoorBangla.ttc",
        "/System/Library/Fonts/KohinoorTelugu.ttc",
        "/System/Library/Fonts/Supplemental/Tamil MN.ttc",
        "/System/Library/Fonts/Supplemental/Gurmukhi MN.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/SFArabic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    ],
    "win32": [
        f"C:/Windows/Fonts/{n}"
        for n in ("Nirmala.ttc", "Nirmala.ttf", "msyh.ttc", "YuGothM.ttc", "malgun.ttf", "segoeui.ttf", "arial.ttf")
    ],
}
_LINUX_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts"]


def font_path(name: str, weight: str = "Regular") -> Path:
    p = FONT_DIR / f"{name}-{weight}.ttf"
    return p if p.exists() else FONT_DIR / f"JetBrainsMono-{weight}.ttf"


@lru_cache(maxsize=256)
def load(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


@lru_cache(maxsize=64)
def _cmap(path: str) -> frozenset[int]:
    try:
        font = TTCollection(path).fonts[0] if path.endswith((".ttc", ".otc")) else TTFont(path, lazy=True)
        return frozenset(font.getBestCmap() or ())
    except Exception:  # an unreadable system font is simply not a fallback
        return frozenset()


@lru_cache(maxsize=1)
def _fallbacks() -> tuple[str, ...]:
    paths = _SYSTEM.get(sys.platform, [])
    if not paths:
        paths = sorted(
            str(p) for d in _LINUX_DIRS if Path(d).exists()
            for p in Path(d).rglob("*") if p.suffix in (".ttf", ".otf", ".ttc") and "Noto" in p.name
            and not any(w in p.name for w in ("Bold", "Italic", "Light", "Thin", "Black", "Emoji"))
        )
    return tuple(p for p in paths if Path(p).exists())


@lru_cache(maxsize=4096)
def _font_for(ch: str, main: str) -> str:
    if ch.isspace() or ord(ch) in _cmap(main):
        return main
    return next((p for p in _fallbacks() if ord(ch) in _cmap(p)), main)


def runs(text: str, main: str) -> list[tuple[str, str]]:
    """Split text into (piece, font path). Spaces and combining marks stay with their neighbours."""
    out: list[tuple[str, str]] = []
    for ch in text:
        path = _font_for(ch, main)
        if out and (out[-1][1] == path or (out[-1][1] != main and ord(ch) in _cmap(out[-1][1]))):
            out[-1] = (out[-1][0] + ch, out[-1][1])
        else:
            out.append((ch, path))
    return out


def measure(text: str, path: Path | str, size: int) -> float:
    return sum(load(p, size).getlength(t) for t, p in runs(text, str(path)))


@lru_cache(maxsize=4096)
def mask(text: str, path: str, size: int, height: int) -> np.ndarray:
    """Alpha mask (height, width) uint8 of one line of text, vertically centred on the main font."""
    main = load(path, size)
    asc, desc = main.getmetrics()
    base = (height - (asc + desc)) / 2 + asc
    pad = max(2, size // 4)  # italics and some scripts overhang their advance
    im = Image.new("L", (int(measure(text, path, size)) + pad, height), 0)
    d = ImageDraw.Draw(im)
    x = 0.0
    for piece, p in runs(text, path):
        f = load(p, size)
        d.text((x, base), piece, font=f, fill=255, anchor="ls")
        x += f.getlength(piece)
    out = np.asarray(im).copy()
    out.setflags(write=False)
    return out


def blit(frame: np.ndarray, m: np.ndarray, x: int, y: int, color: np.ndarray, alpha: float = 1.0) -> None:
    """Draw a mask in one colour onto an RGB frame, clipped to the frame."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + m.shape[1], W), min(y + m.shape[0], H)
    if x0 >= x1 or y0 >= y1 or alpha <= 0:
        return
    a = m[y0 - y : y1 - y, x0 - x : x1 - x, None].astype(np.float32) * (alpha / 255)
    region = frame[y0:y1, x0:x1]
    region[:] = (region * (1 - a) + color * a).astype(np.uint8)


def draw(
    frame: np.ndarray, text: str, x: int, y: int, height: int, color: np.ndarray, size: int,
    path: Path | str, alpha: float = 1.0, anchor: str = "l",
) -> int:
    """Draw one line of text. Returns its width. anchor: l, m or r."""
    m = mask(text, str(path), size, height)
    w = round(measure(text, path, size))
    blit(frame, m, x - {"l": 0, "m": w // 2, "r": w}[anchor], y, color, alpha)
    return w


def covered(text: str, main: Path | str) -> bool:
    """Every letter of the text is in the main font or one of the fallbacks."""
    return all(ch.isspace() or ord(ch) in _cmap(_font_for(ch, str(main))) for ch in text)

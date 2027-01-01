"""Style presets: loading, seeded variation, and the automatic choice."""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .colors import hexa, rgb, rotate
from .config import ROOT, StylesCfg

STYLE_DIR = ROOT / "styles"


class Palette(BaseModel):
    colors: list[str]  # dark to light
    accent: str


class ColorShift(BaseModel):
    """How the palette moves with the music."""

    mode: Literal["none", "hue", "cycle"] = "hue"
    hue_per_beat: float = 0  # degrees, mode "hue"
    every_downbeats: int = 2  # mode "cycle": next palette every N downbeats


class Style(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    label: str
    description: str = ""
    charset: str  # light to dense. "{letters}" = built from the song's own lyrics
    sort_charset: bool = False  # order by measured ink instead of trusting the list
    strokes: float = Field(0.0, ge=0, le=1)  # how readily | / \\ - replace the ramp to follow lines; 0 = never
    materials: bool = False  # generated objects: each material has its own characters instead of the charset
    jitter: float = 0.0  # 0..1, random spread along the ramp (for letter and digit styles)
    # source = the video's own colours, untouched; full = its hues, brightened and moving with the music
    color_mode: Literal["source", "full", "mono", "duotone", "palette"] = "full"
    palettes: list[Palette] = Field(min_length=1)
    background: str = "#0b0d10"
    paper: bool = False  # light background: dark areas become dense characters
    poster: bool = False  # palette mode: colours follow brightness (dark to light) instead of the cell's own colour
    saturation: float = 1.0
    gamma: float = 1.0
    contrast: float = 1.0
    floor: float = 0.10  # brightness floor, so dark areas keep faint characters
    detail: float = 0.6  # local contrast, keeps faces readable
    cell_fill: float = 0.10  # how much colour shows behind the characters
    bloom: float = 0.0
    columns: int | None = None
    weight: str = "Bold"
    effects: dict[str, dict[str, float]] = {}
    shift: ColorShift = ColorShift()
    code_theme: dict[str, str] = {}
    verbs: str = "default"
    hud_stat: Literal["beat", "energy", "hue", "bpm", "onset"] = "beat"
    # filled in by resolve()
    seed: int = 0
    hue_offset: float = 0.0


def _load(folder: Path) -> dict[str, Style]:
    return {p.stem: Style(name=p.stem, **yaml.safe_load(p.read_text("utf-8"))) for p in sorted(folder.glob("*.yaml"))}


@lru_cache(maxsize=1)
def editor_looks() -> dict[str, Style]:
    """Colours of the 3D code editor (`render/editor3d.py`); never suggested for other videos."""
    return _load(STYLE_DIR / "editor")


def known() -> dict[str, Style]:
    return presets() | editor_looks()


@lru_cache(maxsize=1)
def presets() -> dict[str, Style]:
    out = _load(STYLE_DIR)
    if not out:
        raise FileNotFoundError(f"no style presets in {STYLE_DIR}")
    return out


def resolve(name: str, seed: int) -> Style:
    """A preset plus a seeded variation inside safe ranges. Same name + seed = same look."""
    base = known().get(name)
    if base is None:
        raise ValueError(f"unknown style {name!r}; available: {', '.join(presets())}")
    s = base.model_copy(deep=True)
    r = random.Random(f"{name}:{seed}")
    s.seed = seed
    # monochrome and paper looks keep their identity; colourful ones may wander further
    reach = 0 if s.color_mode in ("mono", "source") or s.paper else 24 if s.color_mode == "palette" else 12
    s.hue_offset = round(r.uniform(-reach, reach), 1)
    if s.color_mode != "full":
        for p in s.palettes:
            p.colors = [hexa(rotate(rgb(c), s.hue_offset)) for c in p.colors]
            p.accent = hexa(rotate(rgb(p.accent), s.hue_offset))
    s.gamma = round(s.gamma * r.uniform(0.92, 1.08), 3)
    s.contrast = round(s.contrast * r.uniform(0.95, 1.08), 3)
    if s.columns is not None:
        s.columns = round(s.columns * r.uniform(0.95, 1.05))
    for params in s.effects.values():
        if "amount" in params:
            params["amount"] = round(params["amount"] * r.uniform(0.8, 1.2), 3)
    if len(s.palettes) > 1:
        k = r.randrange(len(s.palettes))
        s.palettes = s.palettes[k:] + s.palettes[:k]
    return s


def choose(
    cfg: StylesCfg, recent: Sequence[str], views: Mapping[str, float] | None = None,
    rng: random.Random | None = None, count: int = 1, exclude: Iterable[str] = (), editor: bool = False,
) -> list[str]:
    """Pick `count` different presets for "auto", newest videos' styles excluded."""
    rng = rng or random.Random()
    pool_of = editor_looks() if editor else presets()
    names = [n for n in pool_of if n not in set(exclude)] or list(pool_of)
    blocked = set(recent[: cfg.avoid_last]) if cfg.avoid_last else set()
    pool = [n for n in names if n not in blocked]
    if len(pool) < count:  # everything was used lately: allow the oldest ones back in
        pool += [n for n in reversed(list(recent)) if n in names and n not in pool]
        pool += [n for n in names if n not in pool]
        pool = list(dict.fromkeys(pool))[: max(count, len(pool))]
    picked: list[str] = []
    while pool and len(picked) < count:
        known = [n for n in pool if views and n in views]
        greedy = cfg.learn_from_views and known and rng.random() >= cfg.epsilon
        pick = max(known, key=lambda n: views[n]) if greedy and views else rng.choice(pool)
        picked.append(pick)
        pool.remove(pick)
    return picked


def code_theme(style: Style, accent: np.ndarray | None = None) -> dict[str, str]:
    """Editor colours derived from the palette; a style may override any of them."""
    from .colors import mix

    accent = rgb(style.palettes[0].accent) if accent is None else accent
    theme = {
        "keyword": hexa(mix(rgb("#d67be8"), accent, 0.30)),
        "function": hexa(mix(rgb("#82aaff"), accent, 0.20)),
        "name": "#c9ced6",
        "builtin": "#9cc4e4",
        "number": "#f2b36b",
        "string": "#e6c07b",
        "operator": "#9aa3b0",
        "comment": "#66748c",
        "background": "#0f1216",
    }
    return theme | style.code_theme


def summary(style: Style) -> dict[str, Any]:
    return style.model_dump()

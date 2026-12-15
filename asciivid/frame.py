"""Per-frame state handed to effects, the HUD and the panels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    index: int
    t: float  # seconds since the clip started
    beat: float
    downbeat: float
    since_downbeat: float
    onset: float
    energy: float
    glitch: float
    glitch_id: int
    colors: np.ndarray  # current palette, dark to light
    accent: np.ndarray
    hue: float
    hue_stat: float

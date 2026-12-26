"""The generated object: a cloud of surface points that is built up step by step, turned and drawn into cells.

Every step of a recipe has a way of building:
  grow  from the bottom up, with a bright edge        draw  along its length, with a bright tip
  pop   one part after another, out of nothing        drop  one part after another, falling in from above
`Scene.draw` is a pure function of the frame. Units: an object is about 2 high, y = 0 is the ground, z points to you.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from .. import model3d
from ..colors import LUMA, rgb
from ..errors import MediaError
from ..frame import Frame
from ..objects import Found

# characters per material, faint to strong
RAMPS = {
    "sky": ".+*", "ground": ".-", "solid": ".:+=*%&#", "leaf": ".^*vx%&W#", "ribbon": "~-=+*#@", "bead": "ooO0@",
    "bauble": ":o0%&@", "ray": "-\\|/",
}
NAMES = list(RAMPS)
SKY, GROUND, RAY = (NAMES.index(n) for n in ("sky", "ground", "ray"))
EYE = 7.0  # distance of the camera
PITCH = math.radians(11)  # how far the camera looks down
BUILD = 0.72  # share of the clip in which the object is built
MOVE = 0.5  # seconds a part takes to pop up or to fall
LIGHT = np.array([-0.55, 0.45, 0.70], np.float32)


@dataclass
class Cloud:
    """Points of one part."""

    pos: np.ndarray
    normal: np.ndarray
    color: np.ndarray  # (n, 3) 0..1
    order: np.ndarray  # 0..1, when a point appears within its part (for draw)
    tone: np.ndarray  # strength of the characters besides the light, 1 = full
    ramp: int = 0
    glow: float = 0.0
    counted: bool = False
    flicker: bool = False
    rays: bool = False
    faces: bool = False  # always turned to the camera
    sheet: bool = False  # thin (a double-sided petal of a model), so seen from both sides
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))


@dataclass
class Picture:
    """One frame, cell by cell. Where `fixed` is set it names the character, otherwise ramp and level do."""

    ramp: np.ndarray  # int, -1 = empty
    level: np.ndarray  # 0..1
    color: np.ndarray  # (rows, cols, 3) 0..1
    fixed: np.ndarray  # index into Scene.caption_glyphs, -1 = none


# -- shapes ------------------------------------------------------------------------------------------


def _along(profile: list[list[float]], step: float) -> np.ndarray:
    """(radius, y, normal radius, normal y, share of the length) every `step` along a profile."""
    p = np.array(profile, float)
    seg = np.diff(p, axis=0)
    size = np.maximum(np.hypot(*seg.T), 1e-6)
    done, out = 0.0, []
    for a, d, n in zip(p[:-1], seg, size, strict=True):
        u = np.linspace(0, 1, max(2, math.ceil(n / step) + 1))[:, None]
        share = (done + u * n) / size.sum()
        out.append(np.hstack([a + d * u, np.broadcast_to([d[1] / n, -d[0] / n], (len(u), 2)), share]))
        done += n
    return np.concatenate(out)


def lathe(profile: list[list[float]], step: float, rough: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A profile of (radius, height) turned around the upright axis. `rough` frays it like a hedge."""
    pos, nor = [], []
    for r, y, nr, ny, _ in _along(profile, step):
        n = max(1, math.ceil(2 * math.pi * r / step))
        a = np.arange(n) * 2 * math.pi / n
        rr = np.full(n, r)
        if rough:
            k, row = np.floor(a * r / 0.045), math.floor(y / 0.06)
            rr = r + rough * r**0.5 * (_hash(k, row) - 0.6)
        pos.append(np.stack([np.cos(a) * rr, np.full(n, y), np.sin(a) * rr], 1))
        nor.append(np.stack([np.cos(a) * nr, np.full(n, ny), np.sin(a) * nr], 1))
    return np.concatenate(pos), np.concatenate(nor)


def ball(size: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    r = size / 2
    a = np.linspace(-math.pi / 2, math.pi / 2, max(5, math.ceil(math.pi * r.max() / step)))
    unit, _ = lathe(np.stack([np.cos(a), np.sin(a)], 1).tolist(), step / r.max())
    n = unit / r
    return unit * r, n / np.linalg.norm(n, axis=1, keepdims=True)


def box(size: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    pos, nor = [], []
    for axis in range(3):
        sides = size[(axis + 1) % 3], size[(axis + 2) % 3]
        u, v = (np.linspace(-0.5, 0.5, math.ceil(x / step) + 1) * x for x in sides)
        uu, vv = (x.ravel() for x in np.meshgrid(u, v))
        for side in (-1, 1):
            p, n = np.zeros((len(uu), 3)), np.zeros((len(uu), 3))
            p[:, axis], p[:, (axis + 1) % 3], p[:, (axis + 2) % 3] = side * size[axis] / 2, uu, vv
            n[:, axis] = side
            pos.append(p)
            nor.append(n)
    return np.concatenate(pos), np.concatenate(nor)


def relief(mask: np.ndarray, px: float, depth: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A flat shape blown up like a cushion. mask: one entry per `px` units. Returns points, normals, pixel index."""
    m = np.pad(mask.astype(np.uint8), 1)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    reach = min(float(dist.max()), depth * 1.6 / px)
    t = depth * np.sqrt(1 - (1 - np.clip(dist / max(reach, 1), 0, 1)) ** 2)
    t = cv2.GaussianBlur(t.astype(np.float32), (0, 0), 1.0) * m
    gy, gx = np.gradient(t, px)
    ys, xs = np.nonzero(m)
    h, w = m.shape
    x, y, z = (xs - (w - 1) / 2) * px, ((h - 1) / 2 - ys) * px, t[ys, xs]
    n = np.stack([-gx[ys, xs], gy[ys, xs], np.ones(len(xs))], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    back = n * [1, 1, -1]
    index = (ys - 1) * mask.shape[1] + xs - 1
    pos, nor, idx = [np.stack([x, y, z], 1), np.stack([x, y, -z], 1)], [n, back], [index, index]
    rim = np.nonzero(dist[ys, xs] < 2.2)[0]
    for level in np.arange(-depth, depth, px):  # closes the edge, for when it is seen from the side
        k = rim[np.abs(level) < z[rim]]
        side = n[k] * [1, 1, 0]
        pos.append(np.stack([x[k], y[k], np.full(len(k), level)], 1))
        nor.append(side / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6))
        idx.append(index[k])
    return np.concatenate(pos), np.concatenate(nor), np.concatenate(idx)


def _hash(*v: Any) -> np.ndarray:
    """Steady random number 0..1 for whole-number coordinates."""
    s = sum(np.asarray(x, float) * k for x, k in zip(v, (12.9898, 78.233, 37.719), strict=False))
    return np.mod(np.sin(s) * 43758.5453, 1.0)


def _tube(profile: list[list[float]], turns: float, start: float, thick: float, step: float,
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A round strip that winds around the axis while it follows a profile."""
    p = np.array(profile, float)
    at = np.linspace(0, 1, len(p))
    length = 2 * math.pi * p[:, 0].mean() * abs(turns) + np.hypot(*np.diff(p, axis=0).T).sum()
    u = np.linspace(0, 1, max(4, math.ceil(length / step)))
    a = math.radians(start) + u * turns * 2 * math.pi
    r, y = np.interp(u, at, p[:, 0]), np.interp(u, at, p[:, 1])
    out = np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], 1)
    mid = out * r[:, None] + np.stack([0 * y, y, 0 * y], 1)
    flat = abs(turns) < 0.01  # a straight stick: its sides are where a winding strip has its length
    side = np.stack([-np.sin(a), np.zeros_like(a), np.cos(a)], 1) if flat else out
    ring = np.linspace(0, 2 * math.pi, max(6, math.ceil(2 * math.pi * thick / step)), endpoint=False)
    nor = (side[:, None] * np.cos(ring)[None, :, None] + np.array([0, 1, 0]) * np.sin(ring)[None, :, None])
    pos = mid[:, None] + nor * thick
    return pos.reshape(-1, 3), nor.reshape(-1, 3), np.repeat(u, len(ring))


def clouds(part: dict[str, Any], step: float) -> list[Cloud]:
    """The points of one part of a recipe."""
    d = {"chars": "solid", "glow": 0.0, "at": [0, 0, 0], "color": "#cccccc"} | part
    colors = d["color"] if isinstance(d["color"], list) else [d["color"]]
    at = np.array(d["at"], float)
    base = {"ramp": NAMES.index(d["chars"]), "glow": float(d["glow"]), "counted": d.get("counted", False),
            "flicker": d.get("flicker", False), "rays": d.get("rays", False), "faces": d.get("faces") == "camera"}

    def cloud(pos: np.ndarray, nor: np.ndarray, color: str = colors[0], order: np.ndarray | None = None,
              tint: np.ndarray | None = None, center: np.ndarray = at, extra: dict[str, Any] | None = None) -> Cloud:
        n = len(pos)
        return Cloud(
            pos.astype(np.float32), nor.astype(np.float32),
            (np.broadcast_to(rgb(color) / 255, (n, 3)) if tint is None else tint).astype(np.float32),
            np.zeros(n, np.float32) if order is None else order.astype(np.float32),
            np.full(n, d.get("bright", 1.0), np.float32), center=center.astype(np.float32), **(base | (extra or {})),
        )

    kind = d["shape"]
    if kind == "lathe":
        pos, nor = lathe(d["profile"], step, d.get("rough", 0.0))
        pos = pos + at
        out = [cloud(pos, nor, center=(pos.min(0) + pos.max(0)) / 2)]
    elif kind == "ball":
        pos, nor = ball(np.broadcast_to(np.array(d["size"], float), 3), step)
        out = [cloud(pos + at, nor)]
    elif kind == "gift":
        size = np.array(d["size"], float)
        pos, nor = box(size, step)
        band = (np.abs(pos[:, 0]) < size[0] * 0.10) | (np.abs(pos[:, 2]) < size[2] * 0.10)
        tint = np.where(band[:, None], rgb(d["ribbon"]) / 255, rgb(colors[0]) / 255)
        bow, bow_n = ball(np.array([0.16, 0.08, 0.16]), step)
        pos, nor = np.concatenate([pos, bow + [0, size[1] / 2 + 0.03, 0]]), np.concatenate([nor, bow_n])
        tint = np.concatenate([tint, np.broadcast_to(rgb(d["ribbon"]) / 255, bow.shape)])
        out = [cloud(pos + at + [0, size[1] / 2, 0], nor, tint=tint)]
    elif kind == "cut":
        s, n = float(d["size"]), max(8, math.ceil(d["size"] / step))
        mask = np.zeros((n, n), np.uint8)
        xy = np.array(d["outline"], float)
        corners = np.stack([xy[:, 0] + 1, 1 - xy[:, 1]], 1) * (n - 1) / 2
        cv2.fillPoly(mask, [np.round(corners * 16).astype(np.int32)], 1, shift=4)
        pos, nor, _ = relief(mask, s / n, d["depth"])
        out = [cloud(pos + at, nor)]
    elif kind == "spiral":
        pos, nor, order = _tube(d["profile"], d["turns"], d.get("start", 90), d["thickness"], step)
        out = [cloud(pos + at, nor, order=order)]
    elif kind == "beads":  # spread evenly over a profile by the golden angle, from the bottom up
        rows = _along(d["profile"], 0.01)
        area = np.cumsum(rows[:, 0])
        unit, unit_n = ball(np.full(3, 2 * d["size"]), min(step, d["size"]))
        out = []
        for i in range(d["count"]):
            r, y = rows[np.searchsorted(area, (i + 0.5) / d["count"] * area[-1]), :2]
            a = i * 2.39996
            c = np.array([math.cos(a) * r, y, math.sin(a) * r])
            out.append(cloud(unit + c, unit_n, colors[i % len(colors)], center=c))
    else:
        raise ValueError(f"unknown shape {kind!r}")
    for c in out[:]:
        for k in range(1, d.get("around", 1)):
            a = 2 * math.pi * k / d["around"]
            turn = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]], np.float32)
            out.append(Cloud(c.pos @ turn, c.normal @ turn, c.color, c.order, c.tone, center=c.center @ turn, **base))
    return out


def picture_clouds(px: np.ndarray, step: float) -> list[tuple[str, str, float, list[Cloud]]]:
    """An image or emoji in three steps: its outline, its shape without colour, its colours."""
    h, w = px.shape[:2]
    k = 2.1 / max(h, w * 0.85) / step  # target pixels per source pixel
    size = max(8, round(w * k)), max(8, round(h * k))
    solid = px[..., 3:].astype(np.float32) / 255
    small = cv2.resize(px[..., :3] * solid, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(solid, size, interpolation=cv2.INTER_AREA)
    tint = np.clip(small / np.maximum(alpha, 0.05)[..., None] / 255, 0, 1).reshape(-1, 3)
    peak = tint.max(1, keepdims=True)
    tint = (tint + 0.03) * (np.maximum(peak, 0.38) / (peak + 0.03))  # black would vanish in the night
    mask = alpha > 0.5
    pos, nor, idx = relief(mask, step, 0.26)
    lift = -pos[:, 1].min() + 0.06
    pos[:, 1] += lift
    color = tint[idx]
    tone = 0.35 + 0.65 * np.clip((color @ LUMA) ** 0.8, 0, 1)
    solid_ = NAMES.index("solid")

    def cloud(p: np.ndarray, n: np.ndarray, c: np.ndarray, t: np.ndarray, order: np.ndarray, **kw: Any) -> Cloud:
        return Cloud(*(x.astype(np.float32) for x in (p, n, c, order, t)), **({"ramp": solid_} | kw),
                     center=((pos.min(0) + pos.max(0)) / 2).astype(np.float32))

    lines = []
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in sorted(contours, key=len, reverse=True)[:6]:
        c = c[:, 0].astype(float)
        x, y = (c[:, 0] - (size[0] - 1) / 2) * step, ((size[1] - 1) / 2 - c[:, 1]) * step + lift
        p = np.stack([x, y, 0 * x], 1)
        out = p - p.mean(0)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
        lines.append(cloud(p, out, np.broadcast_to([0.72, 0.82, 1.0], p.shape), np.ones(len(p)),
                           np.linspace(0, 1, len(p)), glow=0.6))
    grey = np.broadcast_to([0.36, 0.44, 0.58], pos.shape)
    none = np.zeros(len(pos))
    return [("outline", "draw", 1.0, lines), ("shape", "grow", 1.5, [cloud(pos, nor, grey, none + 0.6, none)]),
            ("colours", "grow", 2.5, [cloud(pos + nor * step * 0.4, nor, color, tone, none)])]


def model_clouds(pieces: tuple[model3d.Piece, ...], step: float) -> list[tuple[str, str, float, list[Cloud]]]:
    """A 3D model, one step per material; every part pops up from where its node sits."""
    out = []
    for name, build, share, ps in model3d.steps(pieces):
        cs = []
        for i, p in enumerate(ps):
            pos, nor, color = model3d.sample(p, step, len(out) * 1000 + i)
            if len(pos):
                tone = 0.35 + 0.65 * np.clip((color @ LUMA) ** 0.8, 0, 1)
                cs.append(Cloud(*(x.astype(np.float32) for x in (pos, nor, color, np.zeros(len(pos)), tone)),
                                ramp=NAMES.index("solid"), sheet=p.double, center=p.origin.astype(np.float32)))
        if cs:
            out.append((name, build, share, cs))
    if not out:
        raise MediaError("This 3D model is too small to draw.")
    return out


Steps = list[tuple[str, str, float, list[Cloud]]]


def _flat(found: Found) -> bool:
    return all(_flat(p) for p in found.parts) if found.parts else found.kind in ("image", "emoji")


def found_clouds(found: Found, step: float) -> Steps:
    """The build steps of anything that was found."""
    if found.parts:
        return group_clouds(found.parts, step)
    if found.recipe:
        return [(s["name"], s["build"], float(s.get("share", 1)), [c for p in s["parts"] for c in clouds(p, step)])
                for s in found.recipe["steps"]]
    if found.model:
        return model_clouds(found.model, step)
    assert found.picture is not None
    return picture_clouds(found.picture, step)


def group_clouds(parts: tuple[Found, ...], step: float) -> Steps:
    """Several objects standing together, each built completely before the next, all in the same time. Pictures
    stand in a row; otherwise they stand in a ring that turns as one, the first in front."""
    made = [found_clouds(p, step) for p in parts]
    reach = [max(float(np.abs(c.pos[:, [0, 2]]).max()) for s in steps for c in s[3]) for steps in made]
    n = len(parts)
    if all(_flat(p) for p in parts):
        x = np.cumsum([0.0, *(reach[i] + reach[i + 1] + 0.15 for i in range(n - 1))])
        spots = [np.array([v - x[-1] / 2, 0, 0]) for v in x]
    else:  # neighbours a little closer than touching, like a bouquet
        ring = 0.8 * max(reach) / math.sin(math.pi / n)
        spots = [np.array([ring * math.cos(a), 0, ring * math.sin(a)])
                 for a in math.pi / 2 + 2 * math.pi * np.arange(n) / n]
    out = []
    for p, steps, at in zip(parts, made, spots, strict=True):
        total = sum(s[2] for s in steps)
        out += [(f"{p.label.lower()} {name}", build, share / total,
                 [replace(c, pos=c.pos + at.astype(np.float32), center=c.center + at.astype(np.float32)) for c in cs])
                for name, build, share, cs in steps]
    return out


# -- the scene ------------------------------------------------------------------------------------------


class Scene:
    """`seconds` is the time the object has to be finished in and shown; `top` and `bottom` are the first and last
    row it may use, the caption goes below."""

    def __init__(self, found: Found, cols: int, rows: int, aspect: float, seconds: float, beats: np.ndarray,
                 tempo: float, seed: int, top: int, bottom: int) -> None:
        self.found, self.cols, self.rows = found, cols, rows
        width = 2.9  # rough width of the view, only for choosing how close the points must be
        self._shape(0.55 * width / cols, seconds, beats, tempo)
        self._frame(aspect, top, bottom)
        self._background(seed)
        self._caption(found.caption, bottom + 2)

    def _shape(self, step: float, seconds: float, beats: np.ndarray, tempo: float) -> None:
        """The points, `step` apart, and when each appears."""
        r = next((p.recipe for p in (self.found, *self.found.parts) if p.recipe), None) or {}
        self.snow = bool(r.get("snow"))
        self.counter = r.get("counter", "")
        self.pitch = PITCH
        self.flat = _flat(self.found)  # no real back side: swing instead of turning around
        self.turn = 360 / min(22.0, max(14.0, 32 * 60 / max(tempo, 40)))  # degrees per second
        steps = found_clouds(self.found, step)
        self._schedule(steps, seconds, beats)
        self._join(steps)

    def _schedule(self, steps: list[tuple[str, str, float, list[Cloud]]], seconds: float, beats: np.ndarray) -> None:
        """When each step starts. Starts move to the nearest beat."""
        edges = np.cumsum([0, *(s[2] for s in steps)])
        edges = 0.15 + edges / edges[-1] * max(0.5, seconds * BUILD - 0.15)
        if len(beats):
            near = beats[np.abs(beats[None] - edges[1:-1, None]).argmin(1)]
            edges[1:-1] = np.where(np.abs(near - edges[1:-1]) < 0.45 * np.diff(edges).min(), near, edges[1:-1])
        self.edges, self.done = edges, float(edges[-1])
        self.names = [s[0] for s in steps]

    def _join(self, steps: list[tuple[str, str, float, list[Cloud]]]) -> None:
        """One big set of points, sorted by the moment they appear, so a frame only looks at a prefix."""
        born, part, parts = [], [], []
        for (_, build, _, cs), t0, t1 in zip(steps, self.edges[:-1], self.edges[1:], strict=True):
            lo, hi = min(c.pos[:, 1].min() for c in cs), max(c.pos[:, 1].max() for c in cs)
            share = (t1 - t0) / len(cs)
            move = min(MOVE, (t1 - t0) * 0.6)
            for k, c in enumerate(cs):
                if build == "grow":
                    b = t0 + (c.pos[:, 1] - lo) / max(hi - lo, 1e-6) * (t1 - t0) * 0.96
                elif build == "draw":
                    b = t0 + (k + c.order) * share
                else:
                    b = np.full(len(c.pos), t0 + k / len(cs) * (t1 - t0 - move))
                born.append(b)
                part.append(np.full(len(b), len(parts)))
                parts.append((c, build, float(b.min()), move))
        cat = [p[0] for p in parts]
        order = np.argsort(np.concatenate(born), kind="stable")
        self.born = np.concatenate(born)[order].astype(np.float32)
        self.part = np.concatenate(part)[order]
        pos, self.normal, self.color, self.tone = (
            np.concatenate([getattr(c, k) for c in cat])[order] for k in ("pos", "normal", "color", "tone"))
        self.center = np.stack([c.center for c in cat])
        self.rel = pos - self.center[self.part]
        self.kind = np.array([{"pop": 1, "drop": 2}.get(b, 0) for _, b, _, _ in parts])
        self.start, self.move = (np.array([p[k] for p in parts], np.float32) for k in (2, 3))
        for name in ("ramp", "glow", "counted", "flicker", "rays", "faces", "sheet"):
            setattr(self, name, np.array([getattr(c, name) for c in cat]))
        self.ramp = self.ramp.astype(int)
        # characters belong to spots on the surface, not to the screen, or they would boil while it turns
        around = np.arctan2(self.rel[:, 2], self.rel[:, 0]) * np.hypot(self.rel[:, 0], self.rel[:, 2])
        flat = np.where(self.flat, self.rel[:, 0], around)
        self.noise = _hash(np.floor(flat / 0.05), np.floor(pos[:, 1] / 0.07), self.part % 97).astype(np.float32)

    def _frame(self, aspect: float, top: int, bottom: int) -> None:
        """Choose the scale so that the object fits at every angle."""
        pos = (self.rel + self.center[self.part])[:: max(1, len(self.rel) // 6000)]
        xs, ys = [], []
        for a in (np.linspace(0, 2 * math.pi, 16) if not self.flat else np.radians([-38, -19, 0, 19, 38])):
            x, y, _ = self._view(pos, a)
            xs.append(np.abs(x).max())
            ys += [y.min(), y.max()]
        self.scale = min(self.cols * 0.46 / max(xs), (bottom - top) * aspect / (max(ys) - min(ys)))
        self.aspect = aspect
        self.mid = top + (bottom - top) / 2 + (max(ys) + min(ys)) / 2 * self.scale / aspect
        base = self.mid - min(ys) * self.scale / aspect
        self.mid += max(0.0, bottom - base) * 0.6  # a wide, low object stands on the ground, not in the air

    def _camera(self, pos: np.ndarray, angle: float, lift: float = 1.0) -> np.ndarray:
        """Turned and seen from slightly above: x right, y up, z towards the camera. `lift` 0 is for directions."""
        c, s, cp, sp = math.cos(angle), math.sin(angle), math.cos(self.pitch), math.sin(self.pitch)
        x, z, y = pos[:, 0] * c + pos[:, 2] * s, pos[:, 2] * c - pos[:, 0] * s, pos[:, 1] - lift
        return np.stack([x, y * cp - z * sp, z * cp + y * sp], 1)

    def _view(self, pos: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x, y on the picture plane and the nearness."""
        x, y, near = self._camera(pos, angle).T
        k = EYE / (EYE - near)
        return x * k, y * k, near

    def _background(self, seed: int) -> None:
        r = np.random.default_rng((seed & 0xFFFFFFFF, 7))
        n = self.cols * self.rows
        self.horizon = round(self.rows * 0.52)
        sky = (r.random((self.rows, self.cols)) < 0.085)
        self.star_phase = r.uniform(0, 2 * math.pi, (self.rows, self.cols)).astype(np.float32)
        self.star_size = np.where(sky, r.random((self.rows, self.cols)) ** 2.2, -1).astype(np.float32)
        self.star_size[self.horizon :] = -1
        kept = r.random((self.rows, self.cols))
        rows = np.arange(self.rows)[:, None]
        depth = np.clip((rows - self.horizon) / max(1, self.rows - self.horizon), 0, 1)
        dash = (rows % 3 != 0) & (depth > 0.16)
        self.ground = (rows >= self.horizon) & np.where(dash, kept < 0.62, np.arange(self.cols)[None] % 2 == 0)
        self.dash, self.depth = np.broadcast_to(dash, kept.shape), depth
        count = round(n * 0.028) if self.snow else 0
        self.flakes = r.random((6, count)).astype(np.float32)
        self.flight = self.found.scene == "flight"
        self.warp = r.random((3, 320)).astype(np.float32)  # direction, head start and speed of each streaming star
        self.planets = r.random((2, 5)).astype(np.float32)  # direction, phase, size and two colour picks

    def _caption(self, text: str, row: int) -> None:
        text = " ".join(text.upper().split())[: self.cols - 4]
        self.caption_glyphs = "".join(dict.fromkeys(text.replace(" ", "")))
        gap = 2 if len(text) * 2 < self.cols * 0.8 else 1
        x = (self.cols - len(text) * gap) // 2
        self.letters = [(x + i * gap, self.caption_glyphs.index(c), i) for i, c in enumerate(text) if c != " "]
        self.caption_row = min(row, self.rows - 1)
        bright = [c for c in dict.fromkeys(tuple(np.round(c, 2)) for c in self.color[:: max(1, len(self.color) // 400)])
                  if max(c) > 0.55]
        picks = bright[:: max(1, len(bright) // 4)][:4] if self.found.recipe else []
        self.caption_colors = [np.array(c) for c in picks] or [np.array([1, 0.86, 0.45])]

    # -- drawing -------------------------------------------------------------------------------------------

    def angle(self, t: float) -> float:
        """Degrees."""
        if self.flat:
            return 38 * math.sin(t * 2 * math.pi / 9)
        return (20 + t * self.turn) % 360

    def away(self, t: float) -> float:
        """0 until the object is built, then 1 within a second and a half: the flight has begun."""
        if not self.flight:
            return 0.0
        u = min(1.0, max(0.0, (t - self.done) / 1.5))
        return u * u * (3 - 2 * u)

    def stats(self, t: float) -> str:
        left = f"rotation {self.angle(t) % 360:06.2f}°"
        if self.away(t):
            return f"{left}   warp {min(9.99, 1 + 0.35 * (t - self.done)):.2f}"
        if self.counter:
            return f"{left}   {self.counter} {int((self.counted & (self.start <= t)).sum()):>3}"
        return f"{left}   built {100 * float(np.clip(t / self.done, 0, 1)):>3.0f} %"

    def draw(self, f: Frame, zoom: float = 0.0) -> Picture:
        shape = (self.rows, self.cols)
        ramp, level = np.full(shape, -1), np.zeros(shape, np.float32)
        color, fixed = np.zeros((*shape, 3), np.float32), np.full(shape, -1)
        self._sky(f, ramp, level, color)
        if self.away(f.t):
            self._warp(f, ramp, level, color)
            self._planets(f, ramp, level, color)
        self._object(f, ramp, level, color, zoom)
        self._snow(f, ramp, level, color)
        self._type(f, ramp, fixed, color)
        return Picture(ramp, level, color, fixed)

    def _sky(self, f: Frame, ramp: np.ndarray, level: np.ndarray, color: np.ndarray) -> None:
        on = self.star_size >= 0
        twinkle = 0.72 + 0.28 * np.sin(f.t * 1.7 + self.star_phase[on])
        size = self.star_size[on]
        ramp[on], level[on] = SKY, np.clip(size * 1.1 - 0.12, 0, 1)
        color[on] = np.array([0.80, 0.86, 1.0]) * ((0.22 + 0.75 * size) * twinkle * (1 + 0.25 * f.downbeat))[:, None]
        away = self.away(f.t)
        if away:  # the stars of the sky fade, the ground falls behind
            color[on] *= 1 - 0.6 * away
            if away >= 1:
                return
        g = self.ground
        ramp[g], level[g] = GROUND, self.dash[g]
        shade = np.broadcast_to(0.20 + 0.14 * self.depth, g.shape)[g] * (1 + 0.35 * f.beat) * (1 - away)
        color[g] = np.array([0.72, 0.80, 1.0]) * shade[:, None]

    def _warp(self, f: Frame, ramp: np.ndarray, level: np.ndarray, color: np.ndarray) -> None:
        """Stars streaming past from the middle of the object outwards, longer the nearer they are."""
        side, start, speed = self.warp
        angle = side * 2 * math.pi
        reach = math.hypot(self.cols / 2, self.rows * self.aspect / 2)
        near = ((start + (f.t - self.done) * (0.18 + 0.32 * speed)) % 1.0) ** 1.8  # accelerates as it comes closer
        dist = near * reach
        length = 1 + dist * 0.22 * (1 + 0.6 * f.beat)
        degrees = np.degrees(angle) % 180
        char = np.select([(degrees >= 22.5) & (degrees < 67.5), (degrees >= 67.5) & (degrees < 112.5),
                          (degrees >= 112.5) & (degrees < 157.5)], [3, 2, 1], 0)
        for s in np.linspace(0, 1, 7):  # from the head of each streak back to its tail
            d = dist - length * s
            col = np.round(self.cols / 2 + np.cos(angle) * d).astype(int)
            row = np.round(self.mid - np.sin(angle) * d / self.aspect).astype(int)
            ok = (d > self.cols * 0.04) & (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
            ok[ok] &= np.isin(ramp[row[ok], col[ok]], (-1, SKY))
            r, c = row[ok], col[ok]
            ramp[r, c], level[r, c] = RAY, char[ok] / 3
            bright = (0.25 + 0.75 * near[ok]) * (1 - 0.75 * s) * self.away(f.t)
            color[r, c] = np.array([0.80, 0.88, 1.0]) * bright[:, None]

    def _planets(self, f: Frame, ramp: np.ndarray, level: np.ndarray, color: np.ndarray) -> None:
        """Two lit planets that come out of the distance and pass by, one after the other."""
        tints = np.array([[0.95, 0.55, 0.30], [0.45, 0.70, 1.0], [0.85, 0.80, 0.55], [0.60, 0.95, 0.75]])
        reach = math.hypot(self.cols / 2, self.rows * self.aspect / 2)
        bauble = NAMES.index("bauble")
        for side, phase, size, a, b in self.planets:
            u = ((f.t - self.done) / 9.0 + phase) % 1.0  # each passes every nine seconds
            angle = side * 2 * math.pi
            cx = self.cols / 2 + math.cos(angle) * u * u * reach * 1.1
            cy = self.mid - math.sin(angle) * u * u * reach * 1.1 / self.aspect
            radius = 0.6 + u**2.2 * self.cols * (0.12 + 0.14 * size)
            r0, r1 = max(0, int(cy - radius / self.aspect) - 1), min(self.rows, int(cy + radius / self.aspect) + 2)
            c0, c1 = max(0, int(cx - radius) - 1), min(self.cols, int(cx + radius) + 2)
            if r0 >= r1 or c0 >= c1:
                continue
            y, x = np.mgrid[r0:r1, c0:c1]
            px, py = (x + 0.5 - cx) / radius, -(y + 0.5 - cy) * self.aspect / radius
            inside = px * px + py * py < 1
            pz = np.sqrt(np.clip(1 - px * px - py * py, 0, 1))
            light = np.clip(px * LIGHT[0] + py * LIGHT[1] + pz * LIGHT[2], 0, 1)[inside]
            band = 0.85 + 0.15 * np.sin(py[inside] * 9 + a * 6)  # a few soft stripes, like a gas giant
            tint = tints[int(a * 4) % 4] * 0.6 + tints[int(b * 4) % 4] * 0.4
            rows, cols = y[inside], x[inside]
            ramp[rows, cols], level[rows, cols] = bauble, np.clip(0.08 + 0.9 * light * band, 0, 1)
            color[rows, cols] = tint * (0.10 + 0.9 * light * band)[:, None] * min(1.0, u * 6)

    def _object(self, f: Frame, ramp: np.ndarray, level: np.ndarray, color: np.ndarray, zoom: float) -> None:
        t = f.t
        n = int(np.searchsorted(self.born, t, side="right"))
        if not n:
            return
        angle = math.radians(self.angle(t))
        part, age = self.part[:n], t - self.born[:n]
        pos, normal = self._moved(f, n, angle)
        if away := self.away(t):  # floating, no longer standing on the ground
            pos = pos + np.array([0, 0.07 * math.sin(t * 2.1), 0], np.float32) * away
        x, y, near = self._view(pos, angle)
        scale = self.scale * (1 + zoom)
        col = np.floor(self.cols / 2 + x * scale).astype(int)
        row = np.floor(self.mid - y * scale / self.aspect).astype(int)
        c, s = math.cos(angle), math.sin(angle)
        nx, ny, nz = normal[:, 0] * c + normal[:, 2] * s, normal[:, 1], normal[:, 2] * c - normal[:, 0] * s
        facing = nz * math.cos(self.pitch) + ny * math.sin(self.pitch)
        back = self.sheet[part] & (facing < 0)  # the other side of a petal
        nx, ny, nz, facing = (np.where(back, -v, v) for v in (nx, ny, nz, facing))
        seen = (facing > -0.15) & (col >= 0) & (col < self.cols)
        k = np.nonzero(seen & (row >= 0) & (row < self.rows))[0]
        k = k[np.argsort(near[k], kind="stable")]  # the nearest point of a cell is written last and wins
        cell = np.full(self.rows * self.cols, -1)
        cell[row[k] * self.cols + col[k]] = k
        hit = np.nonzero(cell >= 0)[0]
        k = cell[hit]
        p = part[k]
        light = np.clip(nx[k] * LIGHT[0] + ny[k] * LIGHT[1] + nz[k] * LIGHT[2], 0, 1)
        glow = self.glow[p]
        blink = 1 + glow * (0.22 * np.sin(t * 3.1 + p * 2.4) + 0.35 * f.beat)
        shade = (0.30 + 0.78 * light) * (1 - glow) + glow * 0.95
        fresh = np.exp(-age[k] / 0.22) * np.where(self.kind[p] == 2, 0, 1)
        lum = np.clip(shade * self.tone[k] * 0.86 + (self.noise[k] - 0.5) * 0.62 * (1 - glow * 0.5), 0.02, 1)
        spark = (self.noise[k] > 0.972) & (np.sin(t * 2.3 + k) > 0.2) & (glow < 0.5) & self.snow
        fresh = np.maximum(fresh, spark * 0.8)
        paint = self.color[k] * (np.clip(0.30 + 0.80 * shade, 0, 1.1) * blink)[:, None]
        paint = paint * (1 - fresh[:, None]) + fresh[:, None]
        ramp.reshape(-1)[hit] = self.ramp[p]
        level.reshape(-1)[hit] = np.maximum(lum, fresh)
        color.reshape(-1, 3)[hit] = np.clip(paint, 0, 1)
        for i in np.nonzero(self.rays & (self.start + self.move <= t))[0]:
            self._rays(f, int(i), angle, scale, ramp, level, color)

    def _moved(self, f: Frame, n: int, angle: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the first `n` points are now, before turning, with the parts that are on their way in."""
        t, part = f.t, self.part[:n]
        size, rise = np.ones(len(self.kind), np.float32), np.zeros(len(self.kind), np.float32)
        u = np.clip((t - self.start) / self.move, 0, 1)
        pop, drop = self.kind == 1, self.kind == 2
        size[pop] = (u * (1 + 1.6 * (1 - u) * u * 2))[pop]
        fall = 1 - u
        rise[drop] = (2.4 * fall**2 + 0.10 * np.abs(np.sin(u * 3 * math.pi)) * fall)[drop]
        size = np.where(self.glow * pop > 0.9, size * (1 + 0.10 * f.beat), size)
        size = np.where(self.flicker, size * (1 + 0.16 * math.sin(t * 31) * math.sin(t * 17)), size)
        rel, normal = self.rel[:n], self.normal[:n]
        if self.faces.any():  # undo the turn for what always looks at you
            k = self.faces[part]
            c, s = math.cos(-angle), math.sin(-angle)
            back = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], np.float32)
            rel, normal = rel.copy(), normal.copy()
            rel[k], normal[k] = rel[k] @ back, normal[k] @ back
        pos = rel * size[part][:, None] + self.center[part]
        pos[:, 1] += rise[part]
        return pos, normal

    def _rays(self, f: Frame, i: int, angle: float, scale: float, ramp: np.ndarray, level: np.ndarray,
              color: np.ndarray) -> None:
        """Thin beams around a bright part, longer on the first beat of a bar."""
        x, y, _ = self._view(self.center[i : i + 1], angle)
        cx, cy = self.cols / 2 + float(x[0]) * scale, self.mid - float(y[0]) * scale / self.aspect
        reach = self.cols * (0.13 + 0.07 * f.downbeat + 0.015 * math.sin(f.t * 2))
        tint = self.color[self.part == i][0]
        for a, char, long in ((0, 0, 1.5), (180, 0, 1.5), (90, 2, 0.8), (62, 3, 0.9), (118, 1, 0.9)):
            for d in np.arange(self.cols * 0.065, reach * long, 0.8 if a % 180 == 0 else 1.6):
                c = round(cx + math.cos(math.radians(a)) * d)
                r = round(cy - math.sin(math.radians(a)) * d / self.aspect)
                if 0 <= c < self.cols and 0 <= r < self.rows and ramp[r, c] in (-1, SKY):
                    ramp[r, c], level[r, c] = RAY, char / 3
                    color[r, c] = tint * (0.65 * (1 - d / (reach * long)) + 0.12)

    def _snow(self, f: Frame, ramp: np.ndarray, level: np.ndarray, color: np.ndarray) -> None:
        x, y, speed, size, sway, front = self.flakes
        if not len(x):
            return
        row = ((y + f.t * (0.035 + 0.06 * size)) % 1 * self.rows).astype(int)
        col = ((x * self.cols + np.sin(f.t * (0.4 + speed) + sway * 6.3) * 1.6) % self.cols).astype(int)
        show = (ramp[row, col] <= GROUND) | (front > 0.86)
        row, col, size = row[show], col[show], size[show]
        ramp[row, col], level[row, col] = SKY, np.clip(size * 1.3 - 0.1, 0, 1)
        color[row, col] = np.array([0.92, 0.95, 1.0]) * (0.35 + 0.65 * size)[:, None]

    def _type(self, f: Frame, ramp: np.ndarray, fixed: np.ndarray, color: np.ndarray) -> None:
        """The caption is typed once the object stands."""
        shown = int(max(0.0, f.t - self.done) / 0.09)
        row = self.caption_row
        for col, glyph, i in self.letters:
            if i >= shown:
                break
            ramp[row - 1 : row + 2, max(0, col - 1) : col + 2] = np.where(
                ramp[row - 1 : row + 2, max(0, col - 1) : col + 2] <= GROUND, -1,
                ramp[row - 1 : row + 2, max(0, col - 1) : col + 2])
            fixed[row, col] = glyph
            tint = self.caption_colors[i % len(self.caption_colors)]
            color[row, col] = np.clip(tint * (1 + 0.25 * f.beat) + (0.8 if i == shown - 1 else 0), 0, 1)

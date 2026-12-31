"""Monarch: a butterfly beats its way to a coneflower, lands, opens, and leaves with all the others.

This file is also what the panel in the reel shows, so its lines are short and its comments are meant to be read.
Units: a wing is 1 long. y is up, z points to you.
"""

from __future__ import annotations

import cv2
import numpy as np

from .film import COLS, PW, ROWS, Camera, Cloud, Plate, Reel
from .shapes import CHALK, DUST, FUR, GOLDEN, SCALE, SEED, STROKE, TAU, curve, sample, smooth, unit, v3

# [wing]
# A monarch wing, drawn from nothing but a few numbers.
#   1. an outline: x runs from the body to the tip, y to the head
#   2. veins fan out from one closed cell and end at the rim
#   3. a black rim with a row of white dots
# Every pixel of it becomes a point that can bend in 3D.
FORE = [(.02, .13), (.30, .44), (.65, .75), (.93, .90), (1.04, .84),
        (1.0, .66), (.86, .42), (.77, .18), (.68, .02), (.35, -.02)]
HIND = [(.02, .06), (.35, .06), (.62, .00), (.77, -.16), (.77, -.38),
        (.62, -.60), (.43, -.70), (.26, -.60), (.13, -.36), (.03, -.12)]
FORE_CELL = [(.05, .10), (.30, .36), (.56, .52), (.55, .36), (.32, .16)]
HIND_CELL = [(.05, .02), (.26, -.02), (.44, -.12), (.40, -.28), (.20, -.20)]
FORE_ENDS = [(1.0, .66), (.90, .48), (.79, .24), (.68, .03)]
HIND_ENDS = [(.72, -.08), (.78, -.32), (.66, -.57), (.44, -.71), (.24, -.58)]
ORANGE, AMBER = np.array([1.0, .37, .02]), np.array([1.0, .52, .05])
SOOT, WHITE = np.array([.055, .03, .04]), np.array([1.0, .97, .90])
DOTS = 380  # points per wing length
FAR = (1, 2, 3, 4, 6, 8, 12)
HERO = 1.18  # its size; the others are smaller


def wing(outline, cell, ends, tip, inner=AMBER, outer=ORANGE) -> dict:
    size = round(DOTS * 1.9)

    def to_px(q):
        return np.rint((np.asarray(q) + [.06, .9]) * DOTS).astype(np.int32)

    rim = curve(outline)
    mask = np.zeros((size, round(DOTS * 1.2)), np.uint8)
    cv2.fillPoly(mask, [to_px(rim)], 1)
    edge = cv2.distanceTransform(mask, cv2.DIST_L2, 5) / DOTS
    y, x = np.nonzero(mask)
    p = np.column_stack([x, y]) / DOTS - [.06, .9]
    glow = np.clip(np.hypot(*p.T) / .9, 0, 1)[:, None]
    paint = np.zeros((*mask.shape, 3), np.float32)
    paint[y, x] = inner * (1 - glow) + outer * glow

    vein = tuple(float(v) for v in SOOT)
    ring = curve(cell, 12)
    cv2.polylines(paint, [to_px(ring)], True, vein, 15, cv2.LINE_AA)
    for end in ends:
        start = ring[np.hypot(*(ring - end).T).argmin()]
        cv2.line(paint, to_px(start), to_px(end), vein, 15, cv2.LINE_AA)
    paint[(edge < .105) & (mask > 0)] = SOOT
    if tip:  # the dark corner, with its three pale windows
        yy, xx = np.indices(mask.shape) / DOTS - np.array([.9, .06])[:, None, None]
        paint[(xx * .8 + yy * .75 > 1.13) & (mask > 0)] = SOOT
        for q in [(.80, .70), (.86, .60), (.72, .72)]:
            cv2.circle(paint, to_px(q), 17, (1.0, .72, .35), -1, cv2.LINE_AA)

    pale = np.zeros(mask.shape, np.uint8)
    far = rim[(rim[:, 0] > .42) & (edge[tuple(np.clip(to_px(rim), 0, [455, 721]).T[::-1])] < .1)]
    walk = np.r_[0, np.cumsum(np.hypot(*np.diff(far, axis=0).T))]
    for depth, gap in ((.045, .085),):  # the row of dots
        for d in np.arange(gap / 2, walk[-1], gap):
            q = np.array([np.interp(d, walk, far[:, k]) for k in (0, 1)])
            q += (rim.mean(0) - q) / np.linalg.norm(rim.mean(0) - q) * depth
            cv2.circle(pale, to_px(q), 11, 1, -1)
    paint[(pale > 0) & (mask > 0)] = WHITE
    at, color, chalk = p.astype(np.float32), paint[y, x], pale[y, x] > 0
    # the same wing with every 2nd, 3rd, 4th ... pixel, for butterflies far away
    grids = {k: (x % k == 0) & (y % k == 0) for k in FAR}
    return {k: (at[g], color[g], chalk[g]) for k, g in grids.items()}


# [flight]
# Only the downstroke carries. The wing pushes air down, the air
# pushes the body up, and on the way back up it falls a little.
# That is why a butterfly never flies in a straight line.
# A wing is 5 cm, so gravity is 196 wings/s2. Here time runs 2.16
# times slower: gravity 42, and 10 beats a second look like 4.6.
SLOW = 2.16
GRAVITY, BEAT, STEP = 196 / SLOW ** 2, 10 / SLOW, 1 / 240
LAND, LEAVE, END = 7.4, 16.6, 22.0


class Flight:
    def __init__(self, target, perch, stalk) -> None:
        n = round(END / STEP) + 2
        self.pos = np.zeros((n, 3))
        self.angle, self.lift, self.rate = np.zeros((3, n))
        self.sway = np.zeros((n, 3))
        pos, vel = target(0.0).astype(float), np.zeros(3)
        sway, slide, phase = np.zeros(3), np.zeros(3), 0.0
        seated, before, ease, late = False, 0.0, 0.0, np.zeros(3)
        self.landed = END
        for i in range(n):
            t = i * STEP
            flying = t < LAND - .5 or t > LEAVE
            want = target(t) if flying else perch + sway
            heading = (want - target(t - STEP)) / STEP if t > LEAVE else 0
            pull = 26 * (want - pos) - 7.5 * (vel - heading * .8)
            pull = np.clip(pull, -60, 60)
            if seated and t < LEAVE:
                rest = .5 + .5 * np.cos((t - self.landed) * TAU / 3.2)
                angle = .16 + 1.22 * rest ** 1.3  # slowly open, slowly shut
                late = late * np.exp(-9 * STEP)  # settle down softly
                pos, vel = perch + sway + late, slide.copy()
                lift = rate = 0.0
                load = np.array([1.2, -9.0, 0])  # its weight on the flower
            else:
                rate = BEAT * (1 + .35 * np.clip(pull[1] / GRAVITY, -.5, 1))
                phase += TAU * rate * STEP
                if seated:  # off again: start with the wings up
                    seated, phase, ease = False, 0.0, before - 1.05
                angle = .15 + .90 * np.cos(phase)
                push = max(0.0, np.sin(phase)) * np.pi  # mean 1 over a beat
                lift = push * max(.1, 1 + pull[1] / GRAVITY)
                force = np.array([pull[0], GRAVITY * (lift - 1), pull[2]])
                vel += force * STEP
                pos = pos + vel * STEP
                load = np.zeros(3)
                near = np.linalg.norm(pos - perch - sway) < .22
                if t > LAND - .5 and t < LEAVE and near:
                    seated, self.landed = True, t
                    late, ease = pos - perch - sway, angle - 1.38
                    slide += vel * .30  # the flower takes the blow
            slide += (load - 34 * sway - 2.6 * slide + stalk(t)) * STEP
            sway = sway + slide * STEP
            before = angle = angle + ease
            ease *= np.exp(-8 * STEP)
            self.pos[i], self.sway[i], self.angle[i] = pos, sway, angle
            self.lift[i], self.rate[i] = lift, rate * SLOW

    def at(self, series: np.ndarray, t: float):
        return sample(series, t, STEP)


# [meadow]
# Wind is one slow wave that rolls over the field. Each blade bends
# by the square of its height, so the roots hold and the tips play.
def wind(x, z, t):
    gust = .55 + .45 * np.sin(t * .7 - x * .25)
    return gust * (.6 * np.sin(1.9 * t - x * .9 + z * .6) + .5)


PETALS, SEEDS = 17, 620
GROUND = -5.2


def coneflower(rng) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Its head, around the point where the stalk ends."""
    out = []
    # the cone: seeds on the golden angle, each a small spike
    k = np.arange(SEEDS) + .5
    a, h = k * GOLDEN, 1 - k / SEEDS
    ring = np.sqrt(np.clip(1 - h * h, 0, 1)) * .50
    base = np.column_stack([ring * np.cos(a), h * .46, ring * np.sin(a)])
    spike = unit(base + [0, .25, 0])
    s = np.linspace(0, 1, 9)
    pos = (base[:, None] + spike[:, None] * (s[:, None] * .13)).reshape(-1, 3)
    root, tip = np.array([.30, .07, .05]), np.array([1.0, .52, .10])
    color = (root + (tip - root) * s[:, None] ** 1.5)[None].repeat(SEEDS, 0)
    color = color * (.62 + .38 * (np.arange(SEEDS) % 3 == 0))[:, None, None]
    out.append((pos, color.reshape(-1, 3), spike.repeat(9, 0), SEED))
    core = base * [.93, .93, .93]  # so that nobody looks through it
    out.append((core.repeat(1, 0), core * 0 + [.20, .05, .04], spike, SEED))
    # the petals: long, grooved, and hanging
    u, w = np.meshgrid(np.linspace(0, 1, 150), np.linspace(-1, 1, 46))
    u, w = u.ravel(), w.ravel()
    for j in range(PETALS):
        turn = TAU * j / PETALS + rng.normal(0, .05)
        long, droop = 1.16 + rng.normal(0, .06), .62 + rng.normal(0, .08)
        wide = .185 * np.sin(np.pi * np.clip(u * .86 + .12, 0, 1)) ** .6
        r, side = .22 + long * u * 1.09, w * wide
        y = .03 + .10 * u - droop * u ** 2 - .05 * w ** 2
        c, z = np.cos(turn), np.sin(turn)
        pos = np.column_stack([r * c - side * z, y, r * z + side * c])
        along = np.column_stack([c + u * 0, .1 - 2 * droop * u, z + u * 0])
        groove = .74 + .26 * np.cos(w * 9.5)
        shade = groove * (.50 + .50 * u) * (.86 + .14 * np.cos(j * 2.4))
        color = shade[:, None] * [.98, .30, .72]
        out.append((pos, color, unit(along), STROKE))
    return out


class Monarch(Reel):
    title = "Monarch"
    about = "A monarch flies through a meadow, lands on a coneflower, opens, and leaves with a swarm."
    caption = ("ASCII monarch 🦋 Every letter is placed by Python: only the downstroke lifts it, "
               "and the flower bends when it lands.\n\n#ascii #asciiart #python #butterfly #satisfying")
    length = END
    cover = 11.0
    looks = {"monarch": "Orange", "morpho": "Blue morpho", "brimstone": "Yellow", "rose": "Pink"}
    PAINT = {"monarch": (AMBER, ORANGE), "morpho": (np.array([.10, .72, 1]), np.array([.04, .36, 1])),
             "brimstone": (np.array([1, .95, .25]), np.array([.95, .80, .05])),
             "rose": (np.array([1, .55, .75]), np.array([1, .20, .52]))}

    def __init__(self, look: str = "") -> None:
        super().__init__(look)
        self.main = self.PAINT[self.look][1]
        rng = np.random.default_rng(7)
        self.wings = []
        for shape, lag in (((HIND, HIND_CELL, HIND_ENDS, False), .16), ((FORE, FORE_CELL, FORE_ENDS, True), 0.0)):
            self.wings.append((wing(*shape, *self.PAINT[self.look]), lag))
        self.perch = v3(0, .82, 0)
        self.path = curve([(-9.5, 2.5), (-7, 3.0), (-4.6, 2.2), (-2.4, 2.5), (-.7, 1.7), (0, .92), (0, .82)], 40, False)
        self.flight = Flight(self.target, self.perch, lambda t: v3(.9 * wind(0, 0, t), 0, .3 * np.sin(1.3 * t)))
        self.head = [(p.astype(np.float32), c.astype(np.float32), a.astype(np.float32), k)
                     for p, c, a, k in coneflower(rng)]
        self.others = [(v3(*at), size) for at, size in (
            ((-2.9, -1.5, -2.6), .85), ((2.7, -.9, -3.4), .95), ((-5.2, -1.7, -4.2), .8), ((5.0, -2.0, -4.6), .85),
            ((-8.6, -1.3, -3.4), .9), ((1.1, -2.4, -6.0), .8), ((-11.0, -1.7, -2.8), .9))]
        n = 420
        self.blades = np.column_stack([rng.uniform(-14, 8, n), rng.uniform(-8, 1.6, n), rng.uniform(1.6, 4.3, n),
                                       rng.normal(0, .35, n), rng.uniform(.55, 1, n)]).astype(np.float32)
        self.motes = rng.uniform((-13, -4, -6), (8, 6, 3), (170, 3)).astype(np.float32)
        self.crowd = [dict(zip(("x", "z", "at", "speed", "beat", "phase", "turn", "size"), r, strict=True)) for r in
                      np.column_stack([rng.uniform(-6, 6, 46), rng.uniform(-8, .8, 46), rng.uniform(15.7, 19.0, 46),
                                       rng.uniform(1.6, 2.9, 46), rng.uniform(4, 6, 46), rng.uniform(0, TAU, 46),
                                       rng.uniform(-1, 1, 46), rng.uniform(.75, 1.05, 46)])]

    def target(self, t: float) -> np.ndarray:
        if t < LEAVE:
            x = np.clip(t / LAND, 0, 1) ** .92 * (len(self.path) - 1)
            i = min(int(x), len(self.path) - 2)
            q = self.path[i] + (self.path[i + 1] - self.path[i]) * (x - i)
            return np.array([q[0], q[1], .7 * np.sin(q[0] * .7)])
        s = (t - LEAVE) / (END - LEAVE)
        return self.perch + np.array([1.7 * np.sin(s * 4.6) * (1 - s), 1.5 * s ** .7, 7.3 * s ** 2.1])

    # [butterfly]
    # Each wing turns around the body like a door on its hinge.
    # Its tip comes late, because the wing is soft and air is thick:
    # the bend grows with the square of the distance from the body.
    def butterfly(self, plate, pos, yaw, pitch, angle, swing, size=1.0,
                  seated=False, roll=0.0) -> None:
        level = np.cos(pitch)
        ahead = v3(np.cos(yaw) * level, np.sin(pitch), np.sin(yaw) * level)
        right = unit(np.cross(ahead, v3(0, 1, 0)))
        up = np.cross(right, ahead)
        c, s = np.cos(roll), np.sin(roll)
        right, up = right * c + up * s, up * c - right * s
        depth = float(plate.camera.project(pos[None])[2][0])
        if depth < .6:
            return
        scale = plate.camera.zoom * PW * size / depth  # plate pixels per wing
        step = max((k for k in FAR if k * scale <= DOTS), default=1)
        eye = unit(plate.camera.eye - pos)
        sun = unit(v3(-.4, .9, .5) + 1.5 * eye)
        for shape, lag in self.wings:
            at, paint, chalk = shape[step]
            out, fwd = at[:, :1], at[:, 1:]
            open_ = angle - swing * (lag + .42 * out ** 2)
            lift, wide = np.sin(open_), np.cos(open_)
            for side in (-right, right):
                p = side * (wide * out) + up * (lift * out) + ahead * fwd
                normal = up * wide - side * lift
                light = .66 + .52 * np.abs(normal @ sun)
                under = normal @ eye < 0  # paler on the underside
                color = paint * light[:, None]
                color = np.where(under[:, None], color * [.88, .95, 1], color)
                if scale < 90 and size < HERO:  # too small for veins
                    color = np.maximum(color * 1.3, self.main * .5)
                along = unit(p + side * (.1 * wide) + up * (.1 * lift))
                for part, kind in ((~chalk, SCALE), (chalk, CHALK)):
                    plate.splat(Cloud(p[part] * size + pos, color[part],
                                      along[part], kind, 1 + (scale > DOTS)))
        self.body(plate, pos, ahead, right, up, size, 1 if scale > 90 else 9, seated)

    def body(self, plate, pos, ahead, right, up, size, thin, seated) -> None:
        n = max(40, 2600 // thin)
        k = np.arange(n) + .5
        y, a = 1 - 2 * k / n, k * GOLDEN
        r = np.sqrt(1 - y * y)
        ball = np.column_stack([y, r * np.cos(a), r * np.sin(a)]).astype(np.float32)
        frame = np.stack([ahead, up, right])
        for mid, half in (((.10, 0, 0), (.17, .085, .085)), ((-.30, -.02, 0), (.30, .062, .062)),
                          ((.30, .01, 0), (.062, .06, .065))):
            q = (ball * half + mid) @ frame
            light = .55 + .45 * np.clip(ball @ v3(.1, .9, .3), 0, 1)
            spots = (np.sin(k * 7.7) > .86)[:, None]
            color = np.where(spots, [.95, .93, .86], [.27, .20, .19]) * light[:, None]
            plate.splat(Cloud((q * size + pos).astype(np.float32), color, np.tile(ahead, (n, 1)), FUR))
        if thin > 4:
            return
        s = np.linspace(0, 1, 90)[:, None]
        lines = [((.34, .03, .03 * d), (.62, .20, .13 * d), (.86, .26, .26 * d)) for d in (-1, 1)]
        if seated:
            lines += [((x, -.05, .05 * d), (x + .04, -.02, .22 * d), (x + .05, -.24, .20 * d))
                      for d in (-1, 1) for x in (.02, .14)]
        for a0, a1, a2 in np.array(lines):
            q = ((1 - s) ** 2 * a0 + 2 * s * (1 - s) * a1 + s * s * a2) @ frame * size + pos
            tone = np.where(s > .93, .95, .55) * np.array([1, .88, .72])
            plate.splat(Cloud(q.astype(np.float32), tone, np.gradient(q, axis=0).astype(np.float32) * 50, STROKE, 2))

    def flower(self, plate, tip, lean, size, thin, foot) -> None:
        """The head tilts with its stalk, and the stalk is held by the ground."""
        tilt = v3(-lean[0] * .55, 1, -lean[2] * .55)
        up = unit(tilt)
        side = unit(np.cross(up, v3(0, 0, 1)))
        frame = np.stack([side, up, np.cross(side, up)]).astype(np.float32)
        for p, c, a, kind in self.head:
            pos = p[::thin] @ frame * size + tip
            plate.splat(Cloud(pos, c[::thin], a[::thin] @ frame, kind, min(thin, 2)))
        s = np.linspace(0, 1, 260)[:, None]
        mid = (foot + tip) / 2 + v3(.25, .3, 0)
        line = (1 - s) ** 2 * foot + 2 * s * (1 - s) * mid + s * s * tip
        for off in np.linspace(-.05, .05, 5):
            color = np.array([.30, .62, .25]) * (1 - 4 * abs(off)) * (.35 + .65 * s)
            plate.splat(Cloud((line + v3(off, 0, 0)).astype(np.float32), color,
                              np.gradient(line, axis=0).astype(np.float32) * 50, STROKE))

    def meadow(self, plate, t) -> None:
        s = np.linspace(0, 1, 46)[None, :, None]
        x, z, tall, lean, tone = (self.blades[:, k][:, None, None] for k in range(5))
        bend = (lean + .55 * wind(x, z, t)) * s ** 2 * tall * .5
        p = np.concatenate([x + bend, GROUND + tall * s * (1 - .06 * bend ** 2), z + 0 * s], -1)
        along = np.gradient(p, axis=1) * 30
        color = np.array([.16, .42, .27]) * tone * (.18 + .82 * s) + 0 * p
        plate.splat(Cloud(*(q.reshape(-1, 3).astype(np.float32) for q in (p, color, along)), STROKE, 2))
        m = self.motes + np.stack([.5 * np.sin(t * .5 + self.motes[:, 1] * 3) + .12 * t,
                                   .4 * np.sin(t * .4 + self.motes[:, 0] * 2), self.motes[:, 2] * 0], 1)
        blink = .25 + .35 * (1 + np.sin(t * 1.7 + self.motes[:, 0] * 9))[:, None]
        plate.splat(Cloud(m.astype(np.float32), blink * [1.0, .85, .5], m * 0 + v3(1, 0, 0), DUST))

    # [camera]
    # Four shots: beside it in the air, waiting at the flower,
    # close to the open wings, and looking up when they all leave.
    CUTS = (0.0, 4.4, 9.2, 15.4)

    def shot(self, t: float) -> int:
        return sum(t >= c for c in self.CUTS) - 1

    def camera(self, t: float) -> Camera:
        k, me = self.shot(t), self.target(t)
        if k == 0:  # behind and above, so that both wings show
            far = 2.5 + .9 * smooth(t, 0, 1.6)
            a = -.55 + .20 * t
            eye = me + far * np.array([-.72, .74, .50 * np.sin(a)])
            return Camera(eye, me + [.25, .02, 0], .98)
        if k == 1:
            s = smooth(t, 4.4, 9.2)
            eye = np.array([-2.6 + 2.2 * s, 2.9, 5.6 - .5 * s])
            return Camera(eye, np.array([-1.1 + 1.1 * s, 1.15 - .35 * s, 0]), 1.05)
        if k == 2:
            a = -.62 + 1.1 * smooth(t, 8.6, 16)
            eye = np.array([3.3 * np.sin(a), 3.55, 3.3 * np.cos(a)])
            return Camera(eye, np.array([0, .74, 0]), 1.20)
        s = smooth(t, 15.4, 21)
        return Camera(np.array([.3, .5 + .9 * s, 8.4]), np.array([0, .9 + 1.6 * s, 0]), 1.02)

    def plate(self, t: float) -> Plate:
        cam, fly = self.camera(t), self.flight
        plate = Plate(cam, (11.0, 26.0) if self.shot(t) == 3 else (6.0, 17.0))
        sway = fly.at(fly.sway, t).astype(np.float32)
        self.meadow(plate, t)
        self.flower(plate, v3(0, 0, 0) + sway, sway, 1.0, 1, v3(-.5, GROUND, 0))
        for at, size in self.others:
            lean = v3(.22 * wind(at[0], at[2], t), 0, 0)
            self.flower(plate, at + lean, lean, size, 3, v3(at[0] - .4, GROUND, at[2]))
        pos = fly.at(fly.pos, t).astype(np.float32)
        angle = float(fly.at(fly.angle, t))
        swing = (float(fly.at(fly.angle, t + .012)) - float(fly.at(fly.angle, t - .012))) / .024 * .035
        air = 1 - smooth(t, fly.landed - .5, fly.landed) + smooth(t, LEAVE, LEAVE + .4)
        leave = smooth(t, LEAVE, LEAVE + 1.2)
        turn = smooth(t, LAND - 2.4, fly.landed)  # it lands looking away from us
        yaw = .22 * np.sin(t * 1.1) * air - 1.35 * turn + 2.7 * leave
        pitch = .12 + .22 * air + .45 * turn * (1 - leave) + .55 * leave + .04 * swing
        roll = .22 * np.sin(t * 1.7) * air
        self.butterfly(plate, pos, yaw, pitch, angle, swing, HERO, air < .5, roll)
        self.swarm(plate, t)
        return plate

    # [swarm]
    # In autumn they leave together. Every one has its own second to
    # go, its own beat and its own way up; nobody leads.
    def swarm(self, plate, t) -> None:
        for m in self.crowd:
            s = t - m["at"]
            if s < 0:
                continue
            beat = m["phase"] + TAU * m["beat"] * s
            climb = m["speed"] * s * (.45 + .16 * s) + .07 * np.sin(beat)
            drift = m["turn"] * np.sin(s * 1.3 + m["phase"]) * .8
            pos = v3(m["x"] + drift + .3 * s, -3.6 + climb, m["z"] + .2 * s)
            if pos[1] > 9:
                continue
            swing = -.8 * np.sin(beat)
            yaw = -1.57 + 1.1 * m["turn"]
            self.butterfly(plate, pos, yaw, .75, .2 + .95 * np.cos(beat), swing,
                           m["size"], roll=.4 * m["turn"])

    def backdrop(self, t: float) -> np.ndarray:
        y = np.linspace(0, 1, ROWS)[:, None, None]
        x = np.linspace(-1, 1, COLS)[None, :, None]
        dusk = np.exp(-((y - .62) / .30) ** 2 - (x / 1.1) ** 2)
        return (dusk * [.035, .022, .050] + .004).astype(np.float32)

    def chapter(self, t: float) -> tuple[str, float]:
        k = self.shot(t)
        return ("wing", "flight", "butterfly", "swarm")[k], t - self.CUTS[k]

    def stats(self, t: float) -> str:
        fly = self.flight
        if fly.landed <= t < LEAVE:
            return f"wings {np.degrees(fly.at(fly.angle, t)):2.0f}°  stalk -{-50 * fly.at(fly.sway, t)[1]:.0f} mm"
        beat = slice(max(0, round((t - .22) / STEP)), round(t / STEP) + 1)
        return f"beat {fly.at(fly.rate, t):4.1f} Hz  lift {fly.lift[beat].max():.1f} g"

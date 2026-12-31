"""Octopus: eight arms, three hearts and a skin that can be anything. It hides in plain sight, then it is gone.

This file is also what the panel in the reel shows, so its lines are short and its comments are meant to be read.
Units: 1 is about 20 cm. y is up, z points to you.
"""

from __future__ import annotations

import numpy as np

from .film import COLS, ROWS, Camera, Plate, Reel
from .shapes import CHALK, DUST, SCALE, STROKE, TAU, ball, draw, noise, sample, smooth, tube, unit, v3

END, STEP = 22.0, 1 / 120
CUTS = (0.0, 5.0, 11.4, 15.6)
HIDE, WAKE, FLASH = 8.0, 12.7, 14.3
SEAT = v3(0, -.42, 0)


# [skin]
# The skin is a screen. Millions of tiny bags of dye are pulled open
# by muscles, and a new colour runs over the animal like a wave:
# from the eyes, along every arm, to the last sucker.
SAND, MOSS = np.array([.50, .44, .33]), np.array([.24, .40, .33])
SPEED = 2.3  # how far a colour runs in a second


def rock(p) -> np.ndarray:
    """The ground, and what the octopus copies from it."""
    m = np.clip(.5 + .75 * noise(p * 3.1, 4), 0, 1)[:, None]
    grain = .62 + .38 * noise(p * 13, 1)[:, None]
    return (SAND * m + MOSS * (1 - m)) * grain * .82


# [jet]
# It fills its body with water and presses it out through a pipe.
# One push, then a long glide with all eight arms trailing.
def jets(start) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = round(END / STEP) + 2
    way, speed, press = np.zeros((3, n))
    y = v = 0.0
    for i in range(n):
        s = i * STEP - start
        beat = s % 1.55 if s > 0 else 9
        push = np.exp(-((beat - .22) / .11) ** 2)
        v += (13 * push - 1.1 * v * abs(v) - .35 * v) * STEP
        y += v * STEP
        way[i], speed[i], press[i] = y, v, push
    return way, speed, press


def height(x, z) -> np.ndarray:
    """The reef: one flat rock in the middle, and hills behind it."""
    r2 = (x / 1.9) ** 2 + (z / 1.4) ** 2
    hill = -1.75 + 1.25 * np.exp(-r2 ** 2)
    far = np.clip((-z - 2.2) / 5, 0, 1)
    hill = hill + far * (1.0 + 1.1 * np.sin(x * .9 + 1) + .5 * np.sin(x * 2.3))
    bump = np.sin(x * 5.1 + 2 * np.sin(z * 3)) * np.sin(z * 4.3 + x)
    return hill + .05 * bump


class Octopus(Reel):
    title = "Octopus"
    about = "An octopus lands on a rock, takes on its colour until it is gone, opens an eye, and jets away."
    caption = ("ASCII octopus 🐙 Every letter is placed by Python: a colour wave runs from its eyes "
               "to the last sucker.\n"
               "Can you still see it at 0:11?\n\n#ascii #asciiart #python #octopus #camouflage")
    length = END
    cover = 20.0
    looks = {"ember": "Red", "blue": "Electric blue", "violet": "Violet", "jade": "Green"}
    PAINT = {"ember": ([1.0, .24, .05], [1.0, .62, .30]), "blue": ([.06, .42, 1.0], [.45, .90, 1.0]),
             "violet": ([.66, .20, 1.0], [1.0, .55, .95]), "jade": ([.05, .78, .42], [.70, 1.0, .45])}

    def __init__(self, look: str = "") -> None:
        super().__init__(look)
        self.main, self.second = (np.array(c) for c in self.PAINT[self.look])
        rng = np.random.default_rng(5)
        # when a colour starts at the eyes, and which one
        cream = np.array([1.0, .82, .66])
        self.changes = [(-9.0, self.main), (1.5, self.second), (2.7, self.main), (HIDE, None),
                        (FLASH, cream), (FLASH + .30, self.main), (17.6, self.second), (18.7, self.main),
                        (19.9, cream), (20.4, self.main)]
        self.way, self.speed, self.press = jets(15.75)
        self.drift, self.pace, self.pump = jets(-1.2)
        x, z = (a.ravel() for a in np.meshgrid(np.linspace(-6.5, 6.5, 520), np.linspace(-8, 3.4, 300)))
        x, z = x + rng.uniform(-.012, .012, x.size), z + rng.uniform(-.019, .019, x.size)
        ground = np.column_stack([x, height(x, z), z]).astype(np.float32)
        e = .03
        slope = np.column_stack([height(x - e, z) - height(x + e, z), x * 0 + 2 * e,
                                 height(x, z - e) - height(x, z + e)])
        light = .40 + .75 * np.clip(unit(slope) @ unit(v3(-.35, .85, .45)), 0, 1)
        self.ground = ground, rock(ground) * light[:, None]
        self.weeds = [(rng.uniform(-5, 5), rng.uniform(-6, -1.7), rng.uniform(.8, 2.1), rng.integers(0, 3))
                      for _ in range(26)]
        self.bubbles = rng.uniform((-5, -2, -5), (5, 7, 3), (150, 3)).astype(np.float32)
        self.ink = rng.normal(size=(5200, 3)).astype(np.float32)
        self.head = ball(9000)
        self.eye = ball(1400)

    def paint(self, pos, reach, t, glow=1.0) -> np.ndarray:
        """The colour of skin that lies `reach` away from the eyes."""
        out = np.broadcast_to(self.main, pos.shape).copy()
        fleck = .74 + .26 * np.sign(np.sin(reach * 31 + 3 * noise(pos * 4)))
        for at, color in self.changes:
            front = (t - at) * SPEED - reach + .10 * noise(pos * 5)
            on = front > 0
            new = rock(pos) if color is None else color * fleck[:, None]
            out = np.where(on[:, None], new, out)
            edge = np.exp(-(front / .07) ** 2)[:, None]  # its front shines
            if color is not None or t < at + 1.2:
                out = out + edge * np.array([.55, .50, .42])
        return out * glow

    # [arms]
    # An arm has no bones, so it can bend at any point. A bend starts
    # at the body and travels to the tip, getting tighter on its way.
    # Add up the bends and you get the directions, add up the
    # directions and you get the arm. On the rock, it rests on it.
    def arms(self, plate, t, at, up, spread, seated, trail) -> None:
        side = unit(np.cross(up, v3(.02, .1, 1)))
        front = np.cross(side, up)
        s = np.linspace(0, 1, 210)
        long = 2.35
        for k in range(8):
            a = TAU * (k + .5) / 8
            out = side * np.cos(a) + front * np.sin(a)
            round_ = np.cross(up, out)
            wave = np.sin(TAU * (1.25 * s - .33 * t) + k * 2.4)
            slow = np.sin(t * .7 + k * 1.9)
            tip = s ** 2.2 * (3.6 + 1.1 * slow) * (1 if k % 2 else -.8)
            free = 1 - .75 * seated
            bend = .55 * s * wave + tip * (1 - .7 * trail)
            fold = spread + free * bend + .25 * s * slow
            reach = np.sin(TAU * (.8 * s - .21 * t) + k * 1.3)
            turn = .75 * s ** 1.2 * reach * (1 - .6 * trail)
            turn += seated * s ** 2 * (2.4 if k % 2 else -2.4)
            way = out * (np.cos(fold) * np.cos(turn))[:, None]
            way = way + round_ * (np.cos(fold) * np.sin(turn))[:, None]
            way = way + up * np.sin(fold)[:, None]
            line = at + out * .20 - up * .12 + np.cumsum(way, 0) * long / len(s)
            thick = .150 * (1 - s) ** .85 + .014
            if seated > 0:
                floor = height(line[:, 0], line[:, 2]) + thick * .7
                line[:, 1] = np.where(line[:, 1] < floor, floor, line[:, 1] + (floor - line[:, 1]) * seated * .92)
            if plate.camera.project(at[None].astype(np.float32))[2][0] < .5:
                continue
            skin = tube(line, up * .98 + round_ * .05, thick, thick, 44)
            eye = unit(plate.camera.eye - skin.pos)
            face = np.clip((skin.normal * eye).sum(1), 0, 1)
            sky = .5 + .5 * skin.normal[:, 1]
            light = .34 + .46 * face + .34 * sky
            color = self.paint(skin.pos, .35 + skin.s * long, t) * light[:, None]
            # two rows of suckers below, smaller and smaller to the tip
            low = np.sin(skin.turn) < -.35
            cup = (np.sin(skin.s ** .8 * 118 + (np.cos(skin.turn) > 0) * np.pi) > -.15) & (abs(np.cos(skin.turn)) > .22)
            hidden = self.hidden(t)
            pale = np.array([1.0, .84, .72]) * (.40 + .60 * face)[:, None]
            dots = low & cup & (skin.s < .93)
            color = np.where(dots[:, None], pale * (1 - hidden) + color * hidden, color)
            dots &= hidden < .5
            draw(plate, skin.pos, color, skin.along, SCALE, where=~dots)
            draw(plate, skin.pos, color, skin.along, CHALK, where=dots)

    def hidden(self, t: float) -> float:
        """How much of the skin has taken the colour of the rock."""
        return smooth(t, HIDE, HIDE + 2.7 / SPEED) - smooth(t, FLASH, FLASH + 1.0)

    def body(self, plate, t, at, up, lean, breath, lid) -> None:
        side = unit(np.cross(up, v3(.02, .1, 1)))
        front = np.cross(side, up)
        b = self.head
        # the mantle: a soft bag, leaning back
        way = unit(up * np.cos(lean) - front * np.sin(lean))
        back = np.cross(side, way)
        grow = 1 + .09 * breath
        long = .5 + .5 * b[:, 1:2]
        fat = (.33 + .16 * np.sin(np.pi * long ** .85)) * grow
        bag = at + way * (.10 + 1.12 * long / grow ** .5) + (side * b[:, :1] + back * b[:, 2:]) * fat
        knob = noise(b * 4.5, 2)
        bag = bag + b * (.018 * knob)[:, None] * (1 + 2.5 * self.hidden(t))
        eye = unit(plate.camera.eye - at)
        n = unit(side * b[:, :1] + back * b[:, 2:] + way * b[:, 1:2] * .5)
        light = .36 + .42 * np.clip(n @ eye, 0, 1) + .38 * np.clip(n @ unit(v3(-.35, .85, .45)), 0, 1)
        draw(plate, bag, self.paint(bag, .2 + 1.1 * long[:, 0], t) * light[:, None], way, SCALE, 2)
        head = at + up * .10 + (side * b[:, :1] * .36 + up * b[:, 1:2] * .27 + front * b[:, 2:] * .31)
        draw(plate, head, self.paint(head, np.abs(b[:, 1]) * .2, t) * light[:, None], side, SCALE, 2)
        # the eyes: gold, with a pupil that lies like a slot
        e = self.eye
        for d in (-1, 1):
            mid = at + side * d * .27 + up * .25 + front * .20
            look = unit(front + side * d * .45 + up * .1)
            across = unit(np.cross(up, look))
            u, w = e @ across, e @ np.cross(look, across)
            pos = mid + e * .125
            gold = np.array([1.0, .84, .28]) * (.70 + .30 * np.clip(e @ look, 0, 1))[:, None]
            slot = (np.abs(w) < .24) & (np.abs(u) < .72) & (e @ look > .2)
            shut = np.abs(w) > lid  # the lids close from above and below
            color = np.where(slot[:, None], [.02, .02, .03], gold)
            skin = self.paint(pos, e[:, 0] * 0 + .02, t) * .85
            draw(plate, pos, np.where(shut[:, None], skin, color), side, SCALE, 2)

    # [reef]
    def reef(self, plate, t) -> None:
        p, c = self.ground
        net = np.sin(p[:, 0] * 2.1 + t * .9 + np.sin(p[:, 2] * 1.7)) * np.sin(p[:, 2] * 2.6 - t * .7)
        sun = 1 + .35 * np.clip(net, 0, 1) ** 2  # light through the waves above
        draw(plate, p, c * sun[:, None], v3(1, 0, .2), SCALE, 4 if self.shot(t) == 2 else 3)
        s = np.linspace(0, 1, 70)
        for x, z, tall, kind in self.weeds:
            foot = float(height(np.float32(x), np.float32(z)))
            tone = np.array([[.10, .55, .40], [.75, .18, .38], [.55, .30, .75]][kind]) * .62
            for f in np.linspace(-.8, .8, 5 if kind else 3):
                bend = .28 * s ** 1.6 * np.sin(t * 1.1 - 2.4 * s + x * 2 + f)
                tops = foot + s * tall * (1 - .25 * f * f)
                line = np.column_stack([x + f * s ** .8 * tall * .5 + bend, tops, z + 0 * s])
                draw(plate, line, tone * (.45 + .55 * s)[:, None], np.gradient(line, axis=0) * 40, STROKE, 3)

    def cloud(self, plate, t) -> None:
        """Ink: thrown at whoever is watching."""
        s = t - 15.75
        if s < 0:
            return
        size = .25 + 1.15 * (1 - np.exp(-1.1 * s))
        k = self.ink
        swirl = np.column_stack([np.sin(k[:, 1] * 2 + t), np.cos(k[:, 0] * 2 + t * .7), np.sin(k[:, 2] + t)])
        pos = SEAT + v3(0, .35 + .12 * s, .2) + (k * .55 + swirl * .22) * size
        fade = np.exp(-.42 * s)
        color = np.array([.36, .28, .52]) * (fade * (.5 + .5 * np.abs(k[:, 0]) / 2))[:, None]
        draw(plate, pos, color, swirl, STROKE, 2, where=np.arange(len(k)) < len(k) * fade)

    def shot(self, t: float) -> int:
        return sum(t >= c for c in CUTS) - 1

    def camera(self, t: float) -> Camera:
        k = self.shot(t)
        if k == 0:  # it comes at you, arms first
            s = smooth(t, 0, 5)
            return Camera(np.array([.5 - .9 * s, 3.0 - .3 * s, 3.9 + .5 * s]), np.array([0, 3.45, 0]), 1.02)
        if k == 1:
            s = smooth(t, 5, 11.4)
            return Camera(np.array([-.8 + .9 * s, 1.35 - .1 * s, 4.7 - .5 * s]), np.array([0, .05, 0]), 1.05)
        if k == 2:
            s = smooth(t, 11.4, 14)
            return Camera(np.array([.30 - .2 * s, .45, 2.75 - .55 * s]), np.array([0, .02, 0]), 1.10)
        y = float(sample(self.way, t, STEP))
        s = smooth(t, 16.2, 21.5)
        return Camera(np.array([.4, .9 + .82 * y, 5.2 - .9 * s]), np.array([0, .15 + .90 * y, 0]), 1.05)

    def plate(self, t: float) -> Plate:
        k = self.shot(t)
        plate = Plate(self.camera(t), (5.5, 13.0))
        if k:
            self.reef(plate, t)
        drift = np.stack([.12 * np.sin(t + self.bubbles[:, 0] * 5), (t * .55) % 9 + 0 * self.bubbles[:, 1],
                          self.bubbles[:, 2] * 0], 1)
        pos = self.bubbles + drift
        pos[:, 1] = (pos[:, 1] + 2) % 9 - 2 + (float(sample(self.way, t, STEP)) - 2 if k == 3 else 0)
        draw(plate, pos, np.array([.40, .75, .85]) * .8, v3(1, 0, 0), DUST)
        if k == 0:
            press = float(sample(self.pump, t, STEP))
            pace = float(sample(self.pace, t, STEP))
            at = v3(.12 * np.sin(t * .8), 3.45 + .10 * np.sin(t * 1.3), .02 * t)
            up = unit(v3(.12 * np.sin(t * .6), .62, -.60))
            fold = -.10 - .28 * np.clip(pace / 2, 0, 1) + .12 * np.sin(t * 1.1)
            self.arms(plate, t, at, up, fold, 0.0, .12)
            self.body(plate, t, at, up, .25, -press, 1.0)
            return plate
        self.cloud(plate, t)
        breath = .7 * np.sin(t * TAU / 2.6)
        if k < 3:
            seat = smooth(t, 5.2, 7.0)
            at = SEAT + v3(0, .22 + 1.7 * (1 - seat), 0)
            lid = 1.0 * (1 - smooth(t, 9.6, 10.4) + smooth(t, WAKE, WAKE + .25))
            blink = np.exp(-((t - 13.55) / .07) ** 2)
            self.arms(plate, t, at, v3(0, 1, 0), -.75 + .60 * seat, seat, .3 * (1 - seat))
            self.body(plate, t, at, unit(v3(0, 1, .05)), .55 * seat + .1, breath, lid * (1 - blink))
            return plate
        y, pace = (float(sample(a, t, STEP)) for a in (self.way, self.speed))
        press = float(sample(self.press, t, STEP))
        lift = smooth(t, 15.7, 16.3)
        fast = np.clip(pace / 2.6, 0, 1)
        at = SEAT + v3(.5 * np.sin(y * .5) * lift, .22 + y, .35 * lift)
        up = unit(v3(.22 * np.cos(y * .5) * lift, 1, 0))
        self.arms(plate, t, at, up, -.15 - lift * (.35 + .95 * fast), 1 - lift, lift * fast)
        self.body(plate, t, at, up, .65 * (1 - lift), 1.2 - 2.6 * press, 1.0)
        return plate

    def backdrop(self, t: float) -> np.ndarray:
        """Shafts of light in deep water."""
        y, x = np.linspace(0, 1, ROWS)[:, None], np.linspace(-1, 1, COLS)[None]
        ray = np.sin((x + y * .45) * 7 + .25 * t) + np.sin((x + y * .45) * 11.3 - .18 * t)
        glow = np.clip(ray * .5, 0, 1) ** 2 * (1 - y) ** 1.2
        deep = (1 - y)[..., None] * [.002, .020, .034] + .004
        return (glow[..., None] * [.010, .060, .085] + deep).astype(np.float32)

    def chapter(self, t: float) -> tuple[str, float]:
        k = self.shot(t)
        return ("arms", "skin", "skin", "jet")[k], t - (CUTS[1] if k == 2 else CUTS[k])

    def stats(self, t: float) -> str:
        if 0 < self.shot(t) < 3:
            return f"arms 8  hidden {100 * self.hidden(t):3.0f} %"
        pace = sample(self.pace if t < 5 else self.speed, t, STEP)
        return f"arms 8  speed {pace * .2:.2f} m/s"

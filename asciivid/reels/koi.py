"""Koi: a pond from above. A petal falls, rings run over the water, and two fish draw a circle.

This file is also what the panel in the reel shows, so its lines are short and its comments are meant to be read.
Units: 1 is 32 cm. y is up, the water is at y = 0.
"""

from __future__ import annotations

import numpy as np

from .film import COLS, ROWS, Camera, Plate, Reel
from .shapes import CHALK, DUST, SCALE, STROKE, TAU, curve, draw, leaf, noise, sample, smooth, tube, unit, v3

END, STEP = 22.0, 1 / 120

# [swim]
# A fish pushes water back with its tail. Thrust grows with the
# square of the beat, drag with the square of the speed.
# Koi are lazy: a few strong beats, then a long glide.


class Swim:
    def __init__(self) -> None:
        n = round((END + 12) / STEP)
        self.way, self.speed = np.zeros(n), np.zeros(n)
        self.phase, self.beat = np.zeros(n), np.zeros(n)
        way, speed, phase = 0.0, 1.0, 0.0
        for i in range(n):
            t = i * STEP
            effort = .5 + .5 * np.sin(t * TAU / 4.2)
            beat = .75 + 1.15 * effort ** 2  # beats a second
            thrust = .85 * beat ** 2
            drag = 1.45 * speed ** 2
            speed += (thrust - drag) * STEP
            way += speed * STEP
            phase += TAU * beat * STEP
            self.way[i], self.speed[i] = way, speed
            self.phase[i], self.beat[i] = phase, beat


# [water]
# The pond is a sheet of 160 x 190 heights. Every point is pulled
# towards the mean of its four neighbours: that is the whole wave
# equation, and all rings, crossings and echoes come out of it.
WIDE, LONG, CELL = 160, 190, .065
SPEED, CALM, DRIP = 1.5, .75, 4.6


def pond(drops, frames, fps) -> np.ndarray:
    now, before = np.zeros((2, LONG, WIDE), np.float32)
    z, x = np.indices(now.shape) * CELL
    x, z = x - WIDE * CELL / 2, z - LONG * CELL / 2
    k = (SPEED * STEP / CELL) ** 2
    edge = np.minimum(WIDE * CELL / 2 - abs(x), LONG * CELL / 2 - abs(z))
    calm = (CALM + 9 * np.clip(1 - edge, 0, 1) ** 2) * STEP  # soft banks
    film = np.zeros((frames, LONG, WIDE), np.float16)
    for i in range(round(frames * 120 / fps)):
        t = i * STEP
        mean = (np.roll(now, 1, 0) + np.roll(now, -1, 0)
                + np.roll(now, 1, 1) + np.roll(now, -1, 1) - 4 * now)
        after = 2 * now - before + k * mean - calm * (now - before)
        for at, px, pz, power in drops:
            if at <= t < at + 3 / DRIP:  # bobs three times
                hit = np.exp(-((x - px) ** 2 + (z - pz) ** 2) / .012)
                bob = np.sin((t - at) * TAU * DRIP)
                after -= power * bob * hit * STEP ** 2
        now, before = after, now
        if i % 4 == 0 and i // 4 < frames:
            film[i // 4] = now
    return film


RED, SNOW = np.array([1.0, .26, .04]), np.array([1.0, .94, .84])
COAL, GOLD = np.array([.16, .17, .22]), np.array([1.0, .66, .10])
SIZE = 2.0


class Koi(Reel):
    title = "Koi"
    about = "Koi in a dark pond. A petal falls, rings run over the water, two fish draw a circle."
    caption = ("ASCII koi pond 🎏 Every letter is placed by Python: the rings are a real wave equation, "
               "and the tail pushes the fish.\nWatch what the last two draw.\n\n"
               "#ascii #asciiart #python #koi #satisfying")
    length = END
    cover = 17.5
    looks = {"kohaku": "Red and white", "gold": "Gold", "sakura": "Pink", "moon": "Ice blue"}
    PAINT = {"kohaku": RED, "gold": GOLD, "sakura": np.array([1.0, .36, .58]), "moon": np.array([.22, .62, 1.0])}
    CUTS = (0.0, 5.0, 10.6, 15.6)
    PETAL = 6.6  # when it touches the water

    def __init__(self, look: str = "") -> None:
        super().__init__(look)
        self.main = self.PAINT[self.look]
        rng = np.random.default_rng(11)
        self.swim = Swim()
        drops = [(self.PETAL, 0, .2, 95), (16.8, 0, 0, 70), (18.6, 0, 0, 80), (20.4, 0, 0, 95),
                 (9.1, -1.6, 1.5, 40), (9.7, 1.9, -1.2, 40), (12.4, .3, 1.0, 55), (13.7, -.8, .1, 45)]
        self.waves = pond(drops, round(END * 30) + 2, 30)
        self.floor = np.column_stack([rng.uniform(-9, 9, 52000), np.full(52000, -2.0),
                                      rng.uniform(-10, 10, 52000)]).astype(np.float32)
        loop = curve([(-2.4, -3.4), (-3.2, 0), (-1.5, 2.6), (1.3, 2.9), (3.1, .4), (2.0, -2.8)], 60)
        lane = curve([(.3, 9), (-.5, 5), (.6, 1.5), (-.4, -2), (.5, -6), (-.3, -11), (.4, -16)], 60, False)
        under = curve([(-4.8, 5), (-2.2, 2.6), (0, .9), (2.4, -.4), (4.4, -3.4), (5, -7), (5, -12)], 60, False)
        a = np.linspace(0, -TAU, 400, endpoint=False)
        ring = np.column_stack([1.32 * np.cos(a), 1.32 * np.sin(a)])
        # per shot: pattern, path, closed, start, pace, depth
        self.cast = (
            [(0, lane, False, 5.5, 1.15, -.35), (1, lane + [1.9, 0], False, 3.2, 1.05, -1.0),
             (2, lane + [-2.1, 0], False, 6.6, .95, -1.2)],
            [(0, loop, True, 1.0, .8, -.4), (1, loop, True, 7.2, .8, -.6), (2, loop, True, 13.2, .8, -.9),
             (3, loop[::-1] * .55, True, 3.0, .7, -1.2), (0, loop[::-1] * 1.45, True, 9.0, .8, -1.3)],
            [(0, under, False, 4.4, .85, -.22), (3, under + [1.5, 1.7], False, 3.4, .8, -.9),
             (1, under[::-1] + [-1.6, -1.4], False, 5.0, .7, -1.2)],
            [(0, ring, True, 0.0, .72, -.35), (1, ring, True, 1.32 * np.pi, .72, -.35)],
        )
        self.pads = [(-2.7, -3.1, .95, .4), (2.9, 3.0, 1.05, 2.0), (3.4, -2.6, .75, 4.0), (-3.3, 2.5, .8, 5.1),
                     (-2.0, -4.2, .6, 1.1), (3.9, 4.4, .7, 3.0)]

    def shot(self, t: float) -> int:
        return sum(t >= c for c in self.CUTS) - 1

    # [koi]
    # The spine follows the way the head has taken, plus a wave that
    # runs to the tail and grows on its way. Skin, fins and pattern are
    # hung on that line. Red on white is a Kohaku, black on white an Utsuri.
    def fish(self, plate, t, pattern, path, closed, start,
             pace, depth) -> None:
        steps = np.linalg.norm(np.diff(path, axis=0, append=path[:1]), axis=1)
        walk = np.r_[0, np.cumsum(steps if closed else steps[:-1])]
        points = np.vstack([path, path[:1]]) if closed else path
        off = start * .8  # no two of them beat together
        begin = self.CUTS[self.shot(t)] + off
        way = self.swim.way
        gone = sample(way, t + off, STEP) - sample(way, begin, STEP)
        phase = sample(self.swim.phase, t + off, STEP)
        s = np.linspace(0, 1, 230)
        at = start + pace * gone - s * SIZE
        at = at % walk[-1] if closed else at
        x, z = (np.interp(at, walk, points[:, k]) for k in (0, 1))
        line = np.column_stack([x, np.full_like(x, depth), z])
        ahead = unit(-np.gradient(line, axis=0))
        side = np.cross(ahead, v3(0, 1, 0))
        wave = (.02 + .19 * s ** 2) * np.sin(phase - 5.2 * s)
        line = line + side * wave[:, None]

        dim = 1 + .42 * (depth + .3)  # deeper is darker
        plump = np.clip(s * .93 + .045, 0, 1) ** .62
        wide = .235 * np.sin(np.pi * plump) ** .8 + .012
        skin = tube(line, v3(0, 1, 0), wide, wide * .9, 60)
        light = (.52 + .55 * np.clip(skin.normal[:, 1], 0, 1)) * dim
        spot = [skin.s * 5.4, np.cos(skin.turn) * .55, skin.s * 2.2]
        mark = noise(np.column_stack(spot), 2.1 + pattern * 3.3)
        blot = mark > (.02, .12, -9, .25)[pattern]
        first = (self.main, COAL, GOLD, self.main)[pattern]
        color = np.where(blot[:, None], first, SNOW)
        if pattern == 3:  # three colours: black dots on top
            spot = [skin.s * 11, np.cos(skin.turn), skin.s * 4]
            dots = noise(np.column_stack(spot), 7) > .5
            color = np.where(dots[:, None], COAL, color)
        scales = .82 + .18 * np.sin(skin.s * 95) * np.sin(skin.turn * 9)
        color = color * (light * scales)[:, None]
        white = ~blot & (pattern != 2)
        draw(plate, skin.pos, color, skin.along, SCALE, where=~white)
        draw(plate, skin.pos, color, skin.along, CHALK, where=white)
        ridge = (s > .30) & (s < .72)  # the fin on its back
        draw(plate, line[ridge] + v3(0, .26, 0), first * dim * .55, ahead[ridge], STROKE, 2)

        self.fins(plate, line, ahead, side, phase, first, dim)

    def fins(self, plate, line, ahead, side, phase, first, dim) -> None:
        u, w = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, 44), np.linspace(-1, 1, 40)))
        pale = (SNOW * .55 + first * .25) * dim
        # the tail fan trails a little behind the last wave
        lag = .55 * np.cos(phase - 5.6)
        turn = w * .52 + lag * u * .7
        far = u * .62 * (.62 + .38 * np.abs(w)) + 1e-3
        back, across = -ahead[-1], side[-1]
        way = back * np.cos(turn)[:, None] + across * np.sin(turn)[:, None]
        ray = .55 + .45 * np.cos(w * 22)
        draw(plate, line[-2] + way * far[:, None], pale * (ray * (1.1 - .5 * u))[:, None], way, STROKE)
        # two pairs of side fins, rowing slowly
        for where, long in ((62, .46), (140, .27)):
            for d in (-1, 1):
                turn = d * (1.05 + .22 * np.sin(phase * .5 + where) + w * .48)
                way = -ahead[where] * np.cos(turn)[:, None] + side[where] * np.sin(turn)[:, None]
                root = line[where] + side[where] * d * .15 - v3(0, .05, 0)
                far = (.04 + u * long * (1 - .35 * w * w))[:, None]
                draw(plate, root + way * far, pale * (ray * (1.1 - .5 * u))[:, None], way, STROKE)

    # [light]
    # Waves are lenses. Where they focus the sun, bright nets crawl
    # over the ground of the pond; two folded sines are enough.
    def ground(self, plate, t, mid) -> None:
        p = self.floor + v3(0, 0, mid)
        x, z = p[:, 0] * 1.5, p[:, 2] * 1.5
        for k in (1.0, 1.7):
            x, z = (x + .8 * np.sin(z * k + t * .8),
                    z + .8 * np.cos(x * k - t * .6))
        net = np.abs(np.sin(x) * np.sin(z)) ** .5
        glow = np.clip(1 - net * 2.1, 0, 1)
        color = np.array([.10, .42, .46]) * (glow * .95)[:, None]
        draw(plate, p, color, v3(1, 0, 0), DUST, where=glow > .28)

    def rings(self, plate, t) -> None:
        """Only the slopes of the water are seen, written along the crests."""
        a = min(t * 30, len(self.waves) - 1.001)
        i = int(a)
        one, two = self.waves[i : i + 2].astype(np.float32)
        h = one + (two - one) * (a - i)
        dz, dx = np.gradient(h)
        steep = np.hypot(dx, dz)
        z, x = (np.indices(h.shape) + .5) * CELL
        x, z = x - WIDE * CELL / 2, z - LONG * CELL / 2
        pos = np.stack([x, h * 1.5 + .02, z], -1)
        crest = np.stack([-dz, dz * 0, dx], -1) / (steep[..., None] + 1e-6)
        glow = np.clip(steep * 30, 0, 1) ** .8
        lit = (glow > .22) & (dx * .6 - dz * .8 > 0)  # lit from one side
        color = np.array([.62, .90, 1.0]) * (.75 * glow[..., None])
        draw(plate, pos[lit], color[lit], crest[lit], STROKE, 3)

    def garden(self, plate, t) -> None:
        r, a = (q.ravel() for q in np.meshgrid(np.linspace(.03, 1, 60), np.linspace(.22, TAU - .22, 260)))
        for x, z, size, turn in self.pads:
            sway = .05 * np.sin(t * .8 + turn)
            way = np.column_stack([np.cos(a + turn + sway), a * 0, np.sin(a + turn + sway)])
            vein = .55 + .45 * (np.cos(a * 13) > .75)
            color = np.array([.16, .60, .26]) * (vein * (.45 + .55 * r) * (.8 + .2 * np.cos(a)))[:, None]
            draw(plate, way * (r * size)[:, None] + v3(x + sway, .03, z), color, way, STROKE, 2)
        for x, z, size in ((-2.55, -2.9, .78), (3.0, 3.1, .85)):
            self.lotus(plate, v3(x, .08, z), size, t)

    def lotus(self, plate, at, size, t) -> None:
        for ring, (n, lean, long) in enumerate(((9, .95, 1.0), (8, .62, .86), (5, .28, .66))):
            for k in range(n):
                a = TAU * k / n + ring * .35 + .03 * np.sin(t + k)
                way = v3(np.cos(a) * np.sin(lean + .2), np.cos(lean + .2), np.sin(a) * np.sin(lean + .2))
                tone = np.array([1.0, .45 + .12 * ring, .72 + .06 * ring])
                leaf(plate, at + way * .06, at + way * long * size, .19 * size, tone, .75 + .12 * ring, 44)

    def petal(self, plate, t) -> None:
        s = np.clip((t - self.PETAL + 1.5) / 1.5, 0, 1)
        if t < self.PETAL - 1.5 or self.shot(t) not in (1, 2):
            return
        fall = 3.2 * (1 - s) ** 1.2
        at = v3(.7 * np.sin(s * 6) * (1 - s), .06 + fall, .2)
        a = t * 1.4 * (1 - s) + .6
        half = v3(np.cos(a), .25 * (1 - s), np.sin(a)) * .24
        leaf(plate, at - half, at + half, .15, np.array([1.0, .62, .80]), 1.1, 40)

    # [camera]
    CENTER = v3(0, 0, 0)

    def camera(self, t: float) -> Camera:
        k = self.shot(t)
        if k == 0:  # riding along right above the first one
            begin = 5.5 * .8
            gone = sample(self.swim.way, t + begin, STEP) - sample(self.swim.way, begin, STEP)
            z = 9 - (5.5 + 1.15 * gone) + .75
            high = 2.75 + 1.5 * smooth(t, 0, 4)
            return Camera(np.array([.10, high, z + .9]), np.array([.05, -.3, z - .12]), 1.05)
        if k == 1:
            s = smooth(t, 5, 10.6)
            return Camera(np.array([0, 8.4 - 1.6 * s, 3.4 - .4 * s]), np.array([0, 0, .1]), 1.12)
        if k == 2:
            s = smooth(t, 10.4, 15.8)
            return Camera(np.array([-1.7 + 2.6 * s, 4.0 + .2 * s, 3.9 - 1.9 * s]),
                          np.array([-1.5 + 2.6 * s, -.15, 1.45 - 1.7 * s]), 1.18)
        s = smooth(t, 15.6, 21.5)
        a = .7 - .9 * s
        high = 3.9 + 1.2 * s
        return Camera(np.array([.35 * np.sin(a), high, .35 * np.cos(a)]), np.array([0, -.3, 0]), 1.12)

    def plate(self, t: float) -> Plate:
        k, cam = self.shot(t), self.camera(t)
        plate = Plate(cam, (9.0, 24.0))
        self.ground(plate, t, float(cam.look[2]))
        for one in self.cast[k]:
            self.fish(plate, t, *one)
        if k:
            self.rings(plate, t)
            self.garden(plate, t)
            self.petal(plate, t)
        return plate

    def backdrop(self, t: float) -> np.ndarray:
        y, x = np.linspace(-1, 1, ROWS)[:, None, None], np.linspace(-1, 1, COLS)[None, :, None]
        return (np.exp(-(x * x + y * y) * .9) * [.004, .030, .040] + [.002, .006, .010]).astype(np.float32)

    def chapter(self, t: float) -> tuple[str, float]:
        k = self.shot(t)
        return ("swim", "water", "light", "koi")[k], t - self.CUTS[k]

    def stats(self, t: float) -> str:
        speed = sample(self.swim.speed, t + 4.4, STEP) * .32
        return f"tail {sample(self.swim.beat, t + 4.4, STEP):.1f} Hz  speed {speed:.2f} m/s"

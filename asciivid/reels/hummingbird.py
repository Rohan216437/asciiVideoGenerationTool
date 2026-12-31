"""Hummingbird: it hangs in the air at a flower, its throat catches fire, and a second one comes to argue.

This file is also what the panel in the reel shows, so its lines are short and its comments are meant to be read.
Units: a body is 1 long (9 cm). y is up, z points to you.
"""

from __future__ import annotations

import numpy as np

from .film import COLS, ROWS, Camera, Plate, Reel
from .shapes import CHALK, DUST, SCALE, STROKE, TAU, ball, curve, draw, leaf, sample, smooth, tube, unit, v3

END, STEP = 22.0, 1 / 240
CUTS = (0.0, 5.0, 10.6, 15.8)
BLOOM = v3(1.62, .62, 0)  # the mouth of the flower it drinks from

# [hover]
# Other birds lift only on the way down. A hummingbird turns its
# wings over and lifts on the way back too: about 75 % and 25 %.
# It beats 50 times a second. Here time runs 14 times slower.
BEATS, SLOW = 50, 14
PUSH, PULL = .75, .25


class Hover:
    def __init__(self, target) -> None:
        n = round(END / STEP) + 2
        self.pos, self.vel = np.zeros((2, n, 3))
        self.lift = np.zeros(n)
        pos, vel = target(0.0).astype(float), np.zeros(3)
        for i in range(n):
            t = i * STEP
            beat = np.sin(TAU * BEATS / SLOW * t)
            share = PUSH if beat > 0 else PULL
            lift = share * np.pi * abs(beat)  # mean 1 over a beat
            want = target(t)
            pull = 46 * (want - pos) - 9.5 * vel
            pull[1] += 5.0 * (lift - 1)  # so it trembles with every beat
            vel += pull * STEP
            pos = pos + vel * STEP
            self.pos[i], self.vel[i], self.lift[i] = pos, vel, lift


class Hummingbird(Reel):
    title = "Hummingbird"
    about = "A hummingbird hovers and drinks, its throat flashes when it turns, and a rival chases it into the sky."
    caption = ("ASCII hummingbird 🌺 Every letter is placed by Python: the throat is black "
               "until the angle is right.\n\n#ascii #asciiart #python #hummingbird #slowmotion")
    length = END
    cover = 12.8
    looks = {"ruby": "Green, ruby throat", "sapphire": "Blue", "amethyst": "Violet throat", "sun": "Copper"}
    # back, back seen flat, throat
    PAINT = {"ruby": ([.10, .95, .38], [.02, .42, .40], [1.0, .06, .22]),
             "sapphire": ([.10, .55, 1.0], [.06, .20, .62], [.15, .95, 1.0]),
             "amethyst": ([.18, .90, .62], [.05, .34, .48], [.86, .16, 1.0]),
             "sun": ([1.0, .56, .16], [.55, .20, .08], [1.0, .85, .10])}

    def __init__(self, look: str = "") -> None:
        super().__init__(look)
        self.back, self.flat, self.throat = (np.array(c) for c in self.PAINT[self.look])
        rng = np.random.default_rng(3)
        self.hover = Hover(self.target)
        self.rival = Hover(self.chase)
        self.eye = ball(900)
        self.motes = rng.uniform((-5, -4, -5), (6, 9, 3), (170, 3)).astype(np.float32)
        # the vine the flowers hang from, and more of them behind
        self.vines = [
            (curve([(4.6, 3.6, -.3), (3.2, 2.35, -.1), (2.3, 1.5, 0), (2.2, .4, -.1), (2.9, -1.6, -.4),
                    (2.6, -4.2, -.6)], 40, False), 1.0),
            (curve([(-3.6, 4.6, -3.2), (-2.6, 2.4, -3.0), (-3.1, .4, -2.8), (-2.3, -2.0, -2.8), (-3.0, -5, -3)],
                   40, False), .55),
            (curve([(.4, 5.2, -4.6), (1.0, 2.8, -4.4), (.2, 0.6, -4.4), (.9, -2.0, -4.2), (.3, -5, -4)],
                   40, False), .42),
        ]
        self.blooms = [(BLOOM, v3(-.93, -.10, .16), 1.0, 1.0), (v3(2.0, -1.05, .2), v3(-.75, -.60, .3), .92, .9),
                       (v3(3.0, 1.25, .5), v3(.25, -.75, .6), .85, .85), 
                       (v3(1.9, 2.35, -.2), v3(-.75, .25, .2), .8, .8),
                       (v3(-2.2, 1.6, -2.7), v3(.6, -.7, .4), .9, .5), (v3(-2.5, -.9, -2.5), v3(.7, -.5, .5), .9, .5),
                       (v3(.3, 1.9, -4.1), v3(-.6, -.6, .4), .9, .38), (v3(.7, -1.1, -3.9), v3(-.5, -.8, .4), .9, .38)]

    def target(self, t: float) -> np.ndarray:
        """Where it wants to be: free, at the flower, back off, fight, up and away."""
        free = np.array([-.10 + .10 * np.sin(t * 1.1), .10 + .10 * np.sin(t * 1.7), .55 - .10 * t])
        sip = .10 * np.sin(max(0, t - 7.0) * 2.1) if t < 9.6 else 0
        drink = np.array([.52 + sip, .50, 0])
        a = (t - 16.6) * 2.9
        ring = np.array([.95 * np.cos(a), .3 + .52 * max(0, t - 16.6) ** 1.15, .95 * np.sin(a)])
        k, m = smooth(t, 5.4, 6.8), smooth(t, 9.8, 11.2)
        q = free * (1 - k) + drink * k
        q = q * (1 - m) + np.array([-.35, .25 + .05 * np.sin(t * 2), .35]) * m
        g = smooth(t, 15.9, 17.0)
        q = q * (1 - g) + ring * g
        return q + np.array([0, 0, 4.4]) * smooth(t, 20.3, 22.4)

    def chase(self, t: float) -> np.ndarray:
        a = (t - 16.6) * 2.9 + np.pi
        ring = np.array([.95 * np.cos(a), .2 + .52 * max(0, t - 16.6) ** 1.15, .95 * np.sin(a)])
        g = smooth(t, 15.7, 16.9)
        return np.array([-6.5, 3.0, -1.5]) * (1 - g) + ring * g + np.array([0, 2.2, 0]) * smooth(t, 20.2, 22)

    # [iridescence]
    # There is no red in a red throat. Thin layers in each feather
    # send one colour back, and only one way. Look from the side and
    # it is black. It turns its head, the angle fits: fire.
    def feathers(self, normal, ahead, view, sun, base, flat, fire):
        half = unit(view + sun)  # between your eye and the light
        fit = np.clip((normal * half).sum(1), 0, 1)
        mirror = unit(normal + .95 * ahead)  # throat layers face forward
        good = np.clip((mirror * half).sum(1), 0, 1)
        shine = np.exp(-((1 - good) / .15) ** 2)[:, None]
        body = flat * (1 - fit[:, None]) + base * fit[:, None]
        body = body * (.42 + .72 * fit[:, None])
        flash = np.array([.10, .045, .07]) + fire * 1.35 * shine
        return body, flash

    def bird(self, plate, at, yaw, pitch, t, bend=0.0, dive=0.0,
             tone=1.0, shift=0.0) -> None:
        level = np.cos(pitch)
        ahead = v3(np.cos(yaw) * level, np.sin(pitch), np.sin(yaw) * level)
        right = unit(np.cross(ahead, v3(0, 1, 0)))
        up = np.cross(right, ahead)
        if plate.camera.project(at[None])[2][0] < .75:
            return
        # the spine: from the tail to the head, which looks level
        s = np.linspace(0, 1, 190)
        nod = np.clip(s - .60, 0, 1) ** 2 * (-1.25 * pitch + bend)
        line = at + ahead * ((s - .5) * 1.02)[:, None]
        line = line + up * (nod - .10 * np.sin(np.pi * s))[:, None]
        fat = np.interp(s, [0, .10, .30, .48, .62, .70, .78, .88, .96, 1],
                        [.035, .085, .165, .195, .160, .128, .142, .140, .085, .012])
        skin = tube(line, up, fat * .94, fat, 84)
        view = unit(plate.camera.eye - skin.pos)
        sun = unit(v3(-.35, .55, .75))
        body, flash = self.feathers(skin.normal, ahead, view, sun, self.back, self.flat, self.throat)
        rows = .76 + .24 * np.sign(np.sin(skin.s * 118) * np.sin(skin.turn * 11 + (skin.s * 18.8).astype(int) * 1.57))
        low = np.sin(skin.turn)  # -1 is the belly
        face = np.clip((skin.normal * view).sum(1), 0, 1)[:, None]
        belly = np.array([.86, .84, .76]) * (.38 + .55 * face)
        collar = (skin.s > .665) & (skin.s < .905) & (low < .02 + .22 * np.sin((skin.s - .665) * 13))
        white = (low < -.28) & (skin.s < .665) & (skin.s > .16)
        color = np.where(collar[:, None], flash, np.where(white[:, None], belly, body)) * (rows * tone)[:, None]
        draw(plate, skin.pos, color, skin.along, SCALE, 2, where=~white)
        draw(plate, skin.pos, color, skin.along, CHALK, 2, where=white)

        self.face(plate, line, up, right, unit(v3(np.cos(yaw), .10, np.sin(yaw))), tone)
        self.tail(plate, line[0], ahead, up, right, t, tone, dive)
        beat = TAU * BEATS / SLOW * t + shift
        shoulder = line[112] + up * .10
        for ghost, dim in ((0.0, 1.0), (.42, .40), (.84, .22)):  # and where they just were
            self.wings(plate, shoulder, ahead, up, right, pitch, beat - ghost, dim * tone, ghost)

    def face(self, plate, line, up, right, look, tone) -> None:
        s = np.linspace(0, 1, 150)[:, None]
        bill = line[-4] + look * (s * .86) + v3(0, -.05, 0) * s ** 2
        for off in (-.012, .012):
            draw(plate, bill + up * off * (1 - s), np.array([.78, .74, .66]) * (.85 - .25 * s) * tone, look, STROKE, 2)
        for d in (-1, 1):
            mid = line[-26] + right * d * .118 + up * .042
            e = self.eye
            glint = (e @ unit(v3(-.2, .7, .6)) > .86)[:, None]
            draw(plate, mid + e * .042, np.where(glint, 1.0, .015) * np.ones(3), up, CHALK, 2)
            spot = mid - look * .062 + up * .012  # the white fleck behind the eye
            draw(plate, spot + e * .020, np.array([.95, .95, .90]) * tone, up, CHALK, 2)

    def tail(self, plate, root, ahead, up, right, t, tone, dive) -> None:
        u, w = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, 60), np.linspace(-1, 1, 14)))
        fan = .17 + .10 * dive + .04 * np.sin(t * 2.3)
        for k in range(-3, 4):
            way = unit(-ahead + right * np.sin(k * fan) + up * (-.22 - .25 * dive - .015 * k * k))
            side = np.cross(way, up)
            long = .58 - .022 * k * k
            pos = root + ahead * .05 + way * (u * long)[:, None] + side * (w * .040 * (1 - .4 * u))[:, None]
            color = self.flat * .55 + self.back * .30 * (1 - np.abs(w))[:, None]
            color = np.where((u > .84)[:, None] & (abs(k) > 1), .85, color)
            draw(plate, pos, color * tone, way, STROKE, 2)

    # [wings]
    # The tip draws a lying eight. At each end the wing flips over,
    # so its front edge always leads, forward and back.
    def wings(self, plate, root, ahead, up, right, pitch, beat,
              dim, ghost) -> None:
        # the plane of the stroke stays level, however steep the body
        fore = unit(ahead * np.cos(pitch) - up * np.sin(pitch))
        high = np.cross(right, fore)
        sweep = 1.02 * np.cos(beat) + .08
        rise = .20 * np.sin(2 * beat) + .26
        twist = .85 * np.sin(beat)
        fine = np.linspace(0, 1, 46 if ghost else 92)
        r, c = np.meshgrid(fine, np.linspace(-.25, 1, 9))
        r, c = r.ravel(), c.ravel()
        for d in (-1, 1):
            arm = right * d * np.cos(sweep) + fore * np.sin(sweep)
            arm = unit(arm + high * rise)
            ahead_of = unit(np.cross(high, arm) * d)
            chord = unit(ahead_of * np.cos(twist) + high * np.sin(twist))
            for k in range(11):  # flight feathers, the outer ones longest
                q = k / 10
                a = 1.32 * (1 - q) ** 1.25
                way = unit(arm * np.cos(a) - chord * np.sin(a))
                hand = root + arm * (.10 + .30 * q)
                long = .40 + .66 * q ** .8
                lag = high * (-.16 * np.sin(beat) * r ** 2)[:, None]
                vane = c * .042 * np.sin(np.pi * (.12 + .82 * r))
                pos = hand + way * (r * long)[:, None] + lag
                pos = pos + chord * vane[:, None]
                tone = (.40 + .45 * r) * (.72 + .28 * (c < .1))
                color = np.array([.74, .72, .86]) * tone[:, None]
                color = color + self.back * .16
                draw(plate, pos, color * dim, way, STROKE, 1 if ghost else 2,
                     where=None if not ghost else np.arange(len(r)) % 3 > 0)

    # [garden]
    def bloom(self, plate, mouth, way, size, tone, t) -> None:
        """A trumpet: a long tube that opens into five lobes, with gold inside."""
        at = mouth + v3(0, .03 * np.sin(t * 1.2 + mouth[1] * 3), .03 * np.sin(t * .9 + mouth[0]))
        if mouth is BLOOM and 6.6 < t < 9.9:  # it nods while the bird drinks
            at = at + v3(.05, .02, 0) * np.sin(t * TAU * 1.4) * .6
        way = unit(way)
        s = np.linspace(0, 1, 90)
        line = at - way * ((1 - s) * 1.05 * size)[:, None] + v3(0, .22, 0) * ((1 - s) ** 2 * size)[:, None]
        r = size * (.055 + .055 * s + .15 * s ** 5)
        skin = tube(line, v3(.05, 1, .1), r, r, 70)
        light = .50 + .55 * np.clip(skin.normal @ unit(v3(-.35, .6, .7)), 0, 1)
        fold = .86 + .14 * np.cos(skin.turn * 10)
        color = np.array([1.0, .22, .20]) * (1 - skin.s[:, None]) + np.array([1.0, .42, .30]) * skin.s[:, None]
        draw(plate, skin.pos, color * (light * fold * tone)[:, None], skin.along, STROKE, 2)
        side = unit(np.cross(way, v3(.05, 1, .1)))
        top = np.cross(side, way)
        for k in range(5):
            a = TAU * k / 5 + .3
            out = side * np.cos(a) + top * np.sin(a)
            leaf(plate, at + out * .10 * size - way * .03, at + (out * .52 - way * .10) * size, .20 * size,
                 np.array([1.0, .40, .34]), 1.02 * tone, 50)
        for k in range(4):
            a = TAU * k / 4
            q = at + (side * np.cos(a) + top * np.sin(a)) * .05 * size
            thread = q + way * (np.linspace(-.1, .34, 40) * size)[:, None]
            draw(plate, thread, np.array([1.0, .86, .34]) * tone, way, STROKE, 2)

    def garden(self, plate, t) -> None:
        for line, tone in self.vines:
            sway = line + np.array([.05, 0, .03]) * np.sin(t * .8 + line[:, 1:2])
            for off in (-.022, 0, .022):
                green = np.array([.30, .55, .22]) * tone
                draw(plate, sway + v3(off, 0, 0), green, np.gradient(sway, axis=0) * 40, STROKE, 2)
            for i in range(12, len(line) - 6, 17):
                d = 1 if (i // 17) % 2 else -1
                root = sway[i]
                tip = root + v3(d * .72, -.36 + .06 * np.sin(t * 1.1 + i), .34)
                leaf(plate, root, tip, .21, np.array([.16, .62, .28]), tone, 50)
        for mouth, way, size, tone in self.blooms:
            self.bloom(plate, mouth, way, size, tone, t)

    def shot(self, t: float) -> int:
        return sum(t >= c for c in CUTS) - 1

    def camera(self, t: float) -> Camera:
        k, me = self.shot(t), sample(self.hover.pos, t, STEP)
        if k == 0:
            s = smooth(t, 0, 5)
            eye = me + [-.45 + .7 * s, .55 - .25 * s, 1.95 + .55 * s]
            return Camera(eye, me + [.16 + .10 * s, .06, 0], 1.02)
        if k == 1:
            s = smooth(t, 5, 10.6)
            eye = np.array([.45 + .5 * s, .60 + .25 * s, 3.3 - .7 * s])
            return Camera(eye, np.array([.62 + .25 * s, .40, 0]), 1.05)
        if k == 2:  # close to the throat
            return Camera(me + [.30, .10, 1.95], me + [.12, .12, 0], 1.12)
        s = smooth(t, 16, 21)
        y = .3 + .52 * max(0, t - 16.6) ** 1.15
        return Camera(np.array([.2, .2 + .80 * y, 4.3]), np.array([0, .1 + .95 * y + .1 * s, 0]), 1.05)

    def plate(self, t: float) -> Plate:
        plate = Plate(self.camera(t), (5.0, 14.0))
        self.garden(plate, t)
        x, y, _ = self.motes.T
        m = self.motes + np.column_stack([.3 * np.sin(t * .6 + y * 2), .10 * np.sin(t + x * 3), 0 * x])
        blink = .3 + .3 * (1 + np.sin(t * 1.6 + self.motes[:, 0] * 9))[:, None]
        draw(plate, m, blink * [1.0, .86, .45], v3(1, 0, 0), DUST)

        at = sample(self.hover.pos, t, STEP).astype(np.float32)
        vel = sample(self.hover.vel, t, STEP)
        drink = smooth(t, 5.2, 6.6)
        turn = smooth(t, 11.3, 12.5) - smooth(t, 13.3, 14.2) + smooth(t, 14.5, 15.3)  # the throat, twice
        go = smooth(t, 16.2, 17.2)
        ring = (t - 16.6) * 2.9 + np.pi / 2
        yaw = (.10 + .30 * np.sin(t * .9) * (1 - drink)) * (1 - turn) + 1.12 * turn
        yaw = yaw * (1 - go) + ring * go
        pitch = .62 - .22 * drink * (1 - turn) + .12 * turn + .20 * go - .04 * vel[0]
        self.bird(plate, at, yaw, pitch, t, .10 * np.sin(t * 1.3) * (1 - drink))
        if t > 15.6:
            foe = sample(self.rival.pos, t, STEP).astype(np.float32)
            head = np.arctan2(at[2] - foe[2], at[0] - foe[0])
            self.bird(plate, foe, head * (1 - go) + (ring + np.pi) * go, .35 + .45 * go, t, 0, 1.0, .95, 1.9)
        return plate

    def backdrop(self, t: float) -> np.ndarray:
        y, x = np.linspace(-1, 1, ROWS)[:, None, None], np.linspace(-1, 1, COLS)[None, :, None]
        glow = np.exp(-((x + .35) ** 2 + (y + .15) ** 2) * 1.6)
        return (glow * [.012, .040, .026] + .004).astype(np.float32)

    def chapter(self, t: float) -> tuple[str, float]:
        k = self.shot(t)
        return ("wings", "hover", "iridescence", "wings")[k], t - CUTS[k]

    def stats(self, t: float) -> str:
        lift = sample(self.hover.lift, t, STEP)
        return f"beat {BEATS} Hz  {SLOW}x slower  lift {lift:.1f} g"

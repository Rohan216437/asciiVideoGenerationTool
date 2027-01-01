"""The 3D code editor: the lyrics are typed as code on a tilted screen, and a camera follows the cursor.

There is no video and no 3D program behind it. The screen is a flat plane in space: one 3x3 matrix per frame says
where each point of it lands in the picture. Lines of text are drawn flat once and then bent by that matrix; what is
nearer or farther than the cursor is blurred, as with a real lens. Used by `compose` in place of `Composer`, with the
same methods.
"""

from __future__ import annotations

import math
from fractions import Fraction

import cv2
import numpy as np

from .. import editor_code, envelopes, fonts, layout
from ..colors import mix, rgb
from ..config import Config
from ..frame import Frame
from ..styles import code_theme, editor_looks
from ..text import dashed
from ..timeline import smooth_scroll
from .hud import HandleTag

# Lengths on the screen's plane are in em, the size of the letters.
EM = 82  # px of one em at the cursor, on the 1080 px wide picture
PITCH = 1.72  # from one line to the next
GUTTER = 4.4  # left edge of the window to the code
TOP = 3.1  # height of the title bar and tab above the first line
RIGHT = 74.0
FAR = 19.0  # eye to screen: smaller = stronger perspective
NEAR = 0.3  # nothing closer to the eye than this share of FAR is drawn
AHEAD = 0.30  # seconds the camera knows in advance, so that a fast word does not leave the picture
SWING = 0.10  # the same for the way back to the start of the next line
CENTER = (0.58, 0.53)  # where the camera holds the cursor
WHITE = np.array([246, 248, 255], np.float32)
PADDING = 0.5  # em around a line's strip, for the box and italics


def _tilt(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    p = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    r = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return r @ p @ y


class _Text:
    """One line drawn flat: letter shapes, a colour per column, and when each column is typed."""

    def __init__(self, line: editor_code.TypedLine, number: int, r: Editor3D) -> None:
        self.line, self.number = line, number
        size, adv, pad = r.size, r.adv, r.pad
        text = line.text
        self.width = fonts.measure(text, r.bold, size)
        w = int(self.width + 2 * pad + size)
        self.step = adv if text.isascii() else 0
        self.mask = np.zeros((r.lh, w), np.uint8)
        self.color = np.zeros((w, 3), np.float32)
        self.words: list[tuple[float, float, float, float]] = []  # typed from, sung until, x from, x to
        self.typing: list[tuple[float, float]] = [(line.start, 0.0)]  # (time, x of the cursor)
        x, at = 0.0, 0
        pieces = line.pieces
        for k, p in enumerate(pieces):
            shape = fonts.mask(p.text, r.bold, size, r.lh)
            x0 = round(x) + pad
            b = min(w, x0 + shape.shape[1])
            np.maximum(self.mask[:, x0:b], shape[:, : b - x0], out=self.mask[:, x0:b])
            x1 = x + fonts.measure(p.text, r.bold, size)
            self.color[max(0, x0 - round(adv * 0.1)) : round(x1) + pad + round(adv * 0.3)] = r.theme[p.role]
            if p.word:
                s, e = p.word.start, max(p.word.end, p.word.start + 0.12)
                lead = self.typing[-1]
                if x > lead[1]:  # brackets and dots before the word
                    self.typing.append((max(lead[0], s - 0.04), x))
                quick = min(e, s + max(0.10, min(0.34, 0.035 * len(p.text))))
                self.typing.append((max(self.typing[-1][0], quick), x1))
                self.words.append((s, e, x, x1))
                at = k
            x = x1
        if at < len(pieces) - 1 or not self.words:
            self.typing.append((self.typing[-1][0] + 0.12, x))
        self.times = np.array([t for t, _ in self.typing])
        self.xs = np.array([x for _, x in self.typing])
        a = self.mask[..., None].astype(np.float32) / 255
        self.done = np.dstack([a * self.color, a * 255]).astype(np.uint8)
        self.ends = max(line.end, float(self.times[-1])) + 0.7

    def cursor(self, t: float) -> float:
        if not self.line.typed:
            return self.width
        x = float(np.interp(t, self.times, self.xs))
        return min(math.ceil(x / self.step - 0.01) * self.step, self.width) if self.step else x  # whole letters


class _NoVideo:
    source_size = (2, 2)  # `compose.render` asks for the size of the frames it should read


class Editor3D:
    """Same outside as `compose.Composer`: frame, cells, paint."""

    scene = None
    missing: list[str] = []

    def __init__(self, clip, cfg: Config, scale: float = 1.0, frames: int | None = None) -> None:  # noqa: ANN001
        from ..compose import NOTE_AT, NOTE_SIZE, canvas

        cfg = canvas(cfg, "full_ascii")
        self.clip, self.cfg, self.L = clip, cfg, layout.build(cfg, scale)
        self.ascii = _NoVideo()
        self.fps = float(clip.fps)
        self.total = max(1, round(clip.length * self.fps))
        self.frames = min(frames or self.total, self.total)
        self.env = envelopes.build(clip.analysis, clip.start, self.fps, self.total)
        self.track = envelopes.palette_track(clip.style, self.env)
        end = cfg.endcard_seconds
        stop = clip.length - end if end else clip.length + 5  # without an end card the last lines never come

        style = clip.style
        self.theme = {k: rgb(v).astype(np.float32) for k, v in code_theme(style).items()}
        self.back = rgb(style.background).astype(np.float32)
        self.accent = rgb(style.palettes[0].accent).astype(np.float32)
        self.filled = style.seed % 2 == 0  # the sung word: a filled box, or an outlined one
        self.bold = str(fonts.font_path("JetBrainsMono", "Bold"))
        self.regular = str(fonts.font_path("JetBrainsMono", "Medium"))
        self.size = max(8, round(EM * self.L.scale))  # px of one em on the flat strips
        self.adv = fonts.measure("0" * 100, self.bold, self.size) / 100
        self.lh, self.pad = round(self.size * PITCH), round(self.size * PADDING)
        lines = editor_code.write(clip.words.clipped(clip.start, clip.start + stop), clip.title, cfg.brand.handle,
                                  style.seed, stop)
        self.text = [_Text(x, i + 1, self) for i, x in enumerate(lines)]
        self._title(clip.title)
        self._camera()
        self._lens()
        self.tag = HandleTag(cfg, self.L, clip.tag, clip.length - end if clip.tag and end else None) \
            if clip.show_tag and (clip.tag or cfg.layout.hud) else None
        self.note = HandleTag(cfg, self.L, clip.places.get("note") or NOTE_AT, clip.length - end if end else None,
                              clip.note, NOTE_SIZE, "Bold") if clip.show_tag and clip.note.strip() else None

    # -- preparation ---------------------------------------------------------------------------

    def _title(self, title: str) -> None:
        """Three window buttons and the open tab, as one flat strip above the code."""
        s, name = self.size, (dashed(title, 24) or "song") + ".ts"
        w = round(s * 24)
        self.bar = np.zeros((round(s * 1.7), w, 4), np.uint8)
        for k, c in enumerate(("#ff6159", "#ffc02f", "#2acb42")):
            cv2.circle(self.bar, (round(s * (0.95 + 0.85 * k)), round(s * 0.85)), round(s * 0.24),
                       (*rgb(c).tolist(), 255), -1, cv2.LINE_AA)
        x = round(s * 4.4)
        small = round(s * 0.72)
        for text, color in (("TS", rgb("#4aa8e8")), (name, self.theme["name"])):
            m = fonts.mask(text, self.bold if text == "TS" else self.regular, small, self.bar.shape[0])
            m = m[:, : max(0, w - x)]
            a = m[..., None].astype(np.float32) / 255
            self.bar[:, x : x + m.shape[1]] = np.dstack([a * color, a * 255]).astype(np.uint8)
            x += round(fonts.measure(text, self.regular, small) + s * 0.45)
        self.tab = (4.0 - GUTTER, x / s + 0.2 - GUTTER)  # em, left and right end of the open tab

    def _camera(self) -> None:
        """Which line the cursor is on, and where the camera looks, for every frame from the clip's start."""
        t = np.arange(self.frames) / self.fps
        move = [0.0]  # when the cursor goes to each line; the first one is already written
        for a, b in zip(self.text, self.text[1:], strict=False):
            last = float(a.times[-1]) if a.line.typed else 0.0
            move.append(max(min(b.line.start, max(last + 0.12, b.line.start - 0.45)), move[-1]) if len(move) > 1 else 0)
        self.moves = np.array(move)
        self.row = np.maximum(np.searchsorted(self.moves, t + 1e-6, side="right") - 1, 1)
        # ahead in time, but only a little ahead of the change to the next line: the last word is still being sung
        soon = np.maximum(np.searchsorted(self.moves, t + SWING, side="right") - 1, 1)
        x = np.array([self.text[i].cursor(float(s)) for i, s in zip(soon, t + AHEAD, strict=True)])
        x /= self.size
        # both edges matter: the start of the line should stay in view as long as it can
        self.look_x = smooth_scroll(np.maximum(x - 0.6, 3.4), self.fps, 8.0)
        self.look_y = smooth_scroll(self.row.astype(float), self.fps, 6.5)

    def _lens(self) -> None:
        H, W = self.L.H, self.L.W
        self.small = (W // 4, H // 4)
        yy, xx = np.mgrid[0 : H // 4, 0 : W // 4].astype(np.float32)
        self.grid = np.stack([xx * 4 + 1.5, yy * 4 + 1.5, np.ones_like(xx)], -1)
        r = np.hypot((xx / xx.max() - 0.54) / 0.95, (yy / yy.max() - 0.52) / 0.80)
        self.vignette = np.clip(1.12 - 0.85 * r ** 1.7, 0.10, 1.0)
        rng = np.random.default_rng(self.clip.style.seed & 0xFFFFFFFF)
        # a little noise, so that dark gradients do not show steps after compression
        self.noise = rng.normal(0, 1.1, (H + 64, W + 64, 1)).astype(np.float32)
        self.dust = rng.random((26, 6))

    def matrix(self, i: int, downbeat: float = 0.0) -> np.ndarray:
        """Plane (em, with y in em too) -> picture (px), as a 3x3 matrix."""
        t = i / self.fps
        phase = (self.clip.style.seed % 628) / 100
        opening = math.exp(-t / 1.4)
        yaw = 0.45 + 0.07 * math.sin(t * 0.23 + phase) + 0.10 * opening
        pitch = -0.52 + 0.06 * math.sin(t * 0.17 + 1 + phase)
        roll = -0.10 + 0.025 * math.sin(t * 0.29 + 2 + phase)
        zoom = EM * self.L.scale * FAR * (1 + 0.012 * downbeat + 0.05 * math.sin(t * 0.13 + phase))
        turn = _tilt(yaw, pitch, roll)
        focus = np.array([self.look_x[i], self.look_y[i] * PITCH + PITCH / 2, 0])
        shift = np.array([0, 0, FAR]) - turn @ focus
        lens = np.array([[zoom, 0, CENTER[0] * self.L.W], [0, zoom, CENTER[1] * self.L.H], [0, 0, 1]])
        return lens @ np.column_stack([turn[:, 0], turn[:, 1], shift])

    def cover_time(self) -> float:
        """In the middle of a longer line, well into the clip."""
        good = [x for x in self.text if x.line.typed and len(x.words) >= 4 and x.line.end < self.clip.length - 2]
        if not good:
            return min(3.0, self.clip.length / 2)
        line = good[min(len(good) - 1, max(3, len(good) // 2))]
        start, end, _, _ = line.words[len(line.words) * 2 // 3]
        return (start + min(end, start + 0.6)) / 2 + 0.1

    # -- drawing --------------------------------------------------------------------------------

    def frame(self, i: int) -> Frame:
        e, p = self.env, self.track
        return Frame(i, i / self.fps, float(e.beat[i]), float(e.downbeat[i]), float(e.since_downbeat[i]),
                     float(e.onset[i]), float(e.energy[i]), 0.0, 0, p.colors[i], p.accent[i], 0.0, 0.0)

    def cells(self, src: None, f: Frame) -> None:
        return None

    @staticmethod
    def _at(m: np.ndarray, points: list[tuple[float, float]]) -> np.ndarray:
        q = np.column_stack([np.array(points, float), np.ones(len(points))]) @ m.T
        return q[:, :2] / np.maximum(q[:, 2:], 1e-3)

    @staticmethod
    def _reach(m: np.ndarray, y: float) -> float:
        """How far right a row can be drawn: the plane comes towards the eye there, and would pass behind it."""
        return float((NEAR * FAR - m[2, 1] * y - m[2, 2]) / m[2, 0]) if m[2, 0] < -1e-6 else math.inf

    def _fill(self, out: np.ndarray, m: np.ndarray, box: tuple[float, float, float, float], color: np.ndarray,
              alpha: float) -> None:
        """A rectangle on the plane, given as x0, y0, x1, y1."""
        x0, y0, x1, y1 = box
        x1 = min(x1, self._reach(m, y0), self._reach(m, y1))
        if x1 <= x0:
            return
        p = np.round(self._at(m, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) * 16).astype(np.int64)
        x, y, w, h = cv2.boundingRect((p // 16).astype(np.int32))
        a, b, c, d = max(0, y - 1), min(self.L.H, y + h + 2), max(0, x - 1), min(self.L.W, x + w + 2)
        if a >= b or c >= d:
            return
        shape = np.zeros((b - a, d - c), np.uint8)
        cv2.fillConvexPoly(shape, (p - [c * 16, a * 16]).astype(np.int32), 255, cv2.LINE_AA, 4)
        k = shape[..., None].astype(np.float32) * (alpha / 255)
        region = out[a:b, c:d]
        region += (color - region) * k

    def _paste(self, out: np.ndarray, m: np.ndarray, strip: np.ndarray, x: float, y: float, alpha: float = 1.0) -> None:
        """A flat RGBA strip (colour already multiplied by alpha) with its corner at x, y of the plane."""
        s = 1 / self.size
        room = min(self._reach(m, y), self._reach(m, y + strip.shape[0] * s)) - x
        strip = strip[:, : max(0, int(min(room * self.size, strip.shape[1])))]
        h, w = strip.shape[:2]
        if not w:
            return
        put = m @ np.array([[s, 0, x], [0, s, y], [0, 0, 1]])
        q = self._at(m, [(x, y), (x + w * s, y), (x + w * s, y + h * s), (x, y + h * s)])
        x0, y0 = np.floor(q.min(0)).astype(int) - 1
        x1, y1 = np.ceil(q.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.L.W, x1), min(self.L.H, y1)
        if x0 >= x1 or y0 >= y1:
            return
        move = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
        flat = cv2.warpPerspective(strip, move @ put, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
        flat = flat.astype(np.float32)
        region = out[y0:y1, x0:x1]
        region *= 1 - flat[..., 3:] * (alpha / 255)
        region += flat[..., :3] * alpha

    def _typed(self, line: _Text, t: float) -> tuple[np.ndarray, tuple[float, float, float] | None]:
        """The strip of a line while it is written, and the box around the word being sung (x0, x1, strength)."""
        w = line.mask.shape[1]
        xs = np.arange(w, dtype=np.float32) - self.pad
        edge = line.cursor(t)
        color, box = line.color.copy(), None
        for n, (s, e, x0, x1) in enumerate(line.words):
            if t < s:
                break
            after = line.words[n + 1][0] if n + 1 < len(line.words) else e + 0.25
            until = max(e, min(after, e + 0.35))
            inside = (xs >= x0 - self.adv * 0.08) & (xs < x1 + self.adv * 0.08)
            fresh = 1 - float(envelopes.smoothstep((t - until) / 0.4))
            color[inside] = mix(color[inside], WHITE, 0.9 * fresh)
            if t < until + 0.18:
                power = min(1.0, (t - s) / 0.05) * (1 - max(0.0, t - until) / 0.18)
                if box is None or power >= box[2]:
                    box = (x0, max(min(x1, edge), x0 + self.adv * 0.6), power)
        a = line.mask.astype(np.float32) * (xs <= edge + self.adv * 0.05)
        strip = np.zeros((*line.mask.shape, 4), np.float32)
        if box:
            x0, x1, power = box
            s, g = self.size, self.pad
            p0 = (round(x0 + g - s * 0.16), round(self.lh * 0.5 - s * 0.66))
            p1 = (round(x1 + g + s * 0.16), round(self.lh * 0.5 + s * 0.66))
            whole, inner = np.zeros(line.mask.shape, np.uint8), np.zeros(line.mask.shape, np.uint8)
            rounded(whole, p0, p1, round(s * 0.24))
            if not self.filled:
                k = max(1, round(s * 0.055))
                rounded(inner, (p0[0] + k, p0[1] + k), (p1[0] - k, p1[1] - k), round(s * 0.20))
            fill = whole.astype(np.float32) * power - inner.astype(np.float32) * power * 0.80
            strip[..., :3] = fill[..., None] / 255 * self.accent
            strip[..., 3] = fill
            if self.filled:  # dark letters on the bright box
                lit = (xs >= x0 - 1) & (xs < x1 + 1)
                color[lit] = mix(color[lit], self.back * 0.6, power)
        k = a[..., None] / 255
        strip[..., :3] = strip[..., :3] * (1 - k) + color[None] * k
        strip[..., 3] = np.maximum(strip[..., 3], a)
        return np.clip(strip, 0, 255).astype(np.uint8), box

    def _lights(self, m: np.ndarray, f: Frame, row: int, box: tuple[float, float, float] | None) -> np.ndarray:
        """Everything that shines, at a quarter of the size: the sung word, dust in the air, sparks from the cursor."""
        w, h = self.small
        glow = np.zeros((h, w), np.uint8)  # 8 bit, because OpenCV draws smooth edges only there
        if box:
            y = row * PITCH
            p = self._at(m, [(box[0] / self.size - .1, y + .2), (box[1] / self.size + .1, y + .2),
                             (box[1] / self.size + .1, y + PITCH - .2), (box[0] / self.size - .1, y + PITCH - .2)]) / 4
            cv2.fillConvexPoly(glow, np.round(p).astype(np.int32), 200 * box[2] * (0.85 + 0.35 * f.beat), cv2.LINE_AA)
        glow = glow.astype(np.float32) / 200
        s = w / 270
        out = cv2.GaussianBlur(glow, (0, 0), 7 * s) * 0.55 + cv2.GaussianBlur(glow, (0, 0), 26 * s) * 0.9
        out *= 1 - 0.85 * np.clip(cv2.GaussianBlur(glow, (0, 0), 0.8 * s), 0, 1)  # around the word, not over it
        near, far = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        for a, b, c, d, e, g in self.dust:  # rises slowly and sways
            px = (a + 0.05 * math.sin(f.t * (0.3 + d) + 6 * e)) * w
            py = ((b - f.t * (0.012 + 0.035 * c)) % 1.0) * h
            light = (0.35 + 0.65 * math.sin(f.t * (0.5 + g) + 6 * d) ** 2) * (0.5 + 0.5 * f.energy)
            big = c > 0.72
            cv2.circle(far if big else near, (round(px * 8), round(py * 8)), round((5 if big else 1.0) * s * 8),
                       light * (40 if big else 230), -1, cv2.LINE_AA, 3)
        line = self.text[row]
        for n, (start, _, _, x1) in enumerate(line.words):
            age = f.t - start - 0.05
            if not 0 <= age < 0.8:
                continue
            for k in range(5):
                r = self.dust[(n * 5 + k * 7 + row) % len(self.dust)]
                fly = 1 - math.exp(-age * 4)
                up = (r[1] - 0.75) * 3 * fly + age * age
                q = self._at(m, [(x1 / self.size + (r[0] * 2.6 - 0.4) * fly, (row + 0.5) * PITCH + up)])[0] / 4
                if 0 <= q[0] < w and 0 <= q[1] < h:
                    cv2.circle(near, (round(q[0] * 8), round(q[1] * 8)), round((0.6 + r[2]) * s * 8),
                               255 * (1 - age / 0.8) ** 2, -1, cv2.LINE_AA, 3)
        near, far = near.astype(np.float32) / 255, far.astype(np.float32) / 255
        return out + cv2.GaussianBlur(near, (0, 0), 1.1 * s) * 1.3 + cv2.GaussianBlur(near, (0, 0), 3 * s) \
            + cv2.GaussianBlur(far, (0, 0), 2.4 * s)

    def paint(self, cells: None, f: Frame) -> np.ndarray:
        L, i, t = self.L, f.index, f.t
        m = self.matrix(i, f.downbeat)
        row = int(self.row[i])
        out = np.empty((L.H, L.W, 3), np.float32)
        out[:] = self.back * 0.22

        # the window, its title bar and the line the cursor is on
        bottom = (self.look_y[i] + 9) * PITCH
        self._fill(out, m, (-GUTTER, -TOP, RIGHT, bottom), self.back * 1.5 + 3, 1)
        self._fill(out, m, (-GUTTER, -TOP, RIGHT, -TOP + 1.7), self.back * 1.05, 1)
        self._fill(out, m, (self.tab[0], -TOP, self.tab[1], -TOP + 1.7), self.back * 1.5 + 3, 1)
        self._fill(out, m, (self.tab[0], -TOP, self.tab[1], -TOP + 0.10), self.accent, 0.8)
        self._fill(out, m, (-GUTTER, -TOP, RIGHT, -TOP + 0.05), mix(self.back, self.accent, 0.35), 0.7)
        self._paste(out, m, self.bar, -GUTTER, -TOP)
        y = float(self.look_y[i]) * PITCH
        band = mix(self.back * 1.5, self.accent, 0.5)
        self._fill(out, m, (-GUTTER, y, RIGHT, y + PITCH), band, 0.24 + 0.08 * f.beat)
        for edge in (y, y + PITCH - 0.05):
            self._fill(out, m, (-GUTTER, edge, RIGHT, edge + 0.05), self.accent, 0.28)

        box, inset = None, self.pad / self.size
        for k in range(max(0, row - 26), row + 1):
            line = self.text[k]
            if k == row or t < line.ends:
                strip, found = self._typed(line, t) if line.line.typed else (line.done, None)
                box = found if k == row else box
            else:
                strip = line.done
            self._paste(out, m, strip, -inset, k * PITCH)
            number = fonts.mask(f"{line.number:>2}", self.regular, round(self.size * 0.8), self.lh)
            a = number[..., None].astype(np.float32) / 255
            tone, strength = (WHITE, 0.85) if k == row else (self.theme["comment"], 0.6)
            self._paste(out, m, np.dstack([a * tone, a * 255]).astype(np.uint8), -2.3, k * PITCH, strength)

        x = self.text[row].cursor(t)
        typing = any(s - 0.1 <= t <= e + 0.3 for s, e, _, _ in self.text[row].words)
        if typing or t % 1.0 < 0.55:
            c = x / self.size + 0.10
            self._fill(out, m, (c, row * PITCH + 0.22, c + 0.11, (row + 1) * PITCH - 0.22), WHITE, 1)

        out = self._focus(out, m, f, row, x)
        light = cv2.resize(self._lights(m, f, row, box), (L.W, L.H), interpolation=cv2.INTER_CUBIC)
        out += light[..., None] * self.accent * 0.62
        out *= cv2.resize(self.vignette, (L.W, L.H), interpolation=cv2.INTER_LINEAR)[..., None]
        a, b = (i * 37) % 64, (i * 53) % 64
        out += self.noise[a : a + L.H, b : b + L.W]
        if t < 0.35:
            out *= 0.25 + 0.75 * t / 0.35
        done = np.clip(out, 0, 255).astype(np.uint8)
        if self.tag:
            self.tag.draw(done, f)
        if self.note:
            self.note.draw(done, f)
        return done

    def _focus(self, out: np.ndarray, m: np.ndarray, f: Frame, row: int, x: float) -> np.ndarray:
        """Light around the cursor, then blur by the distance to the cursor's depth."""
        L = self.L
        back = np.linalg.inv(m)
        p = self.grid @ back.T
        depth = 1 / np.where(np.abs(p[..., 2]) < 1e-6, 1e-6, p[..., 2])  # the same scale for every pixel of the plane
        px, py = p[..., 0] * depth, p[..., 1] * depth
        fx, fy = self.look_x[f.index], (self.look_y[f.index] + 0.5) * PITCH
        shine = np.exp(-(((px - fx - 1) / 13) ** 2 + ((py - fy) / 6.5) ** 2)).astype(np.float32)
        shine = cv2.resize(np.where(depth > 0, shine, 0), (L.W, L.H), interpolation=cv2.INTER_LINEAR)
        out *= (0.50 + 0.62 * shine)[..., None]
        out += (shine * (7 + 6 * f.energy))[..., None] * (self.accent / 255) * 2.2

        off = np.abs(depth - FAR) / FAR  # 0 at the cursor
        off = np.where(depth > 0, off, 1)
        off = np.clip((off - 0.10) / 0.42, 0, 1).astype(np.float32)
        amount = cv2.resize(off, (L.W, L.H), interpolation=cv2.INTER_LINEAR)[..., None]
        half = cv2.resize(out, (L.W // 2, L.H // 2), interpolation=cv2.INTER_AREA)
        k = L.scale
        soft = cv2.resize(cv2.GaussianBlur(half, (0, 0), max(0.6, 2.2 * k)), (L.W, L.H), interpolation=cv2.INTER_LINEAR)
        less = cv2.resize(half, (L.W // 4, L.H // 4), interpolation=cv2.INTER_AREA)
        softest = cv2.resize(cv2.GaussianBlur(less, (0, 0), max(0.6, 3.2 * k)), (L.W, L.H),
                             interpolation=cv2.INTER_LINEAR)
        first = np.clip(amount * 2, 0, 1)
        out += (soft - out) * first
        out += (softest - out) * np.clip(amount * 2 - 1, 0, 1)
        return out


SAMPLE = "We were running out of time|So leave the window open for the rain|Every little light becomes a song|Hold on"


def still(look: str, cfg: Config) -> np.ndarray:
    """What a look looks like, for the page: made-up lines, half size or less."""
    from ..compose import Clip
    from ..data import Analysis, Line, SongWords, Word
    from ..styles import resolve

    lines, t = [], 1.0
    for text in SAMPLE.split("|"):
        words = [Word(w, t + 0.3 * k, t + 0.3 * k + 0.28) for k, w in enumerate(text.split())]
        lines.append(Line(text, words))
        t = words[-1].end + 0.4
    quiet = Analysis(t + 3, 120, [], [], 1, [], [], [], [])
    clip = Clip(None, (2, 2), Fraction(30), None, 0, t + 3, SongWords(lines), quiet,
                resolve(look, sorted(editor_looks()).index(look)), "", "Your song", show_tag=False, editor=True)
    e = Editor3D(clip, cfg, 0.4)
    return e.paint(None, e.frame(round(lines[2].words[4].start * 30) + 7))


def rounded(m: np.ndarray, a: tuple[int, int], b: tuple[int, int], r: int) -> None:
    """A filled rounded box in a mask."""
    (x0, y0), (x1, y1) = a, b
    if x1 <= x0 or y1 <= y0:
        return
    r = min(r, (x1 - x0) // 2, (y1 - y0) // 2)
    cv2.rectangle(m, (x0 + r, y0), (x1 - r, y1), 255, -1)
    cv2.rectangle(m, (x0, y0 + r), (x1, y1 - r), 255, -1)
    for x, y in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(m, (x, y), r, 255, -1, cv2.LINE_AA)


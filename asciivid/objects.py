"""Finds the thing to draw when the ASCII panel shows a generated object instead of a video.

Sources, tried in this order: an uploaded image or 3D model (.glb), a 3D recipe in objects/*.yaml, a bundled 3D model
in objects/models/*.glb (named by its file), and the bundled emoji font, which knows about a
thousand things by name. An image or emoji becomes a solid, rounded shape.

"spaceship : moving into the space universe": the words after the colon ask for a scene (`SCENES`), which Gemini
picks once, when the object is saved (`pick_scene`); keywords stand in without a key or a connection.
"""

from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import yaml
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from . import model3d
from .config import ROOT, get_config
from .errors import MediaError

log = logging.getLogger(__name__)

RECIPES = ROOT / "objects"
MODELS = RECIPES / "models"
SCENES = {"flight": "after it is built, the object flies on through space: stars stream past it, planets drift by"}
FLIGHT = re.compile(r"\b(space|universe|galax\w*|cosmos|stars?|fl(y|ies|ying|ight)|warp|launch\w*|travel\w*"
                    r"|mov(e|es|ing))\b", re.IGNORECASE)
GROUP = re.compile(r"\s*(?:,|&|\+|\band\b)\s*", re.IGNORECASE)  # "rose, tulips and lily": several objects
MOST = 4  # objects in one group
MODEL_ALIASES = {"flower": "rose", "bouquet": "flower bouquet", "lilies": "lily", "blossom": "cherry blossom"}
EMOJI = ROOT / "assets" / "fonts" / "NotoColorEmoji.ttf"
NOT_THINGS = re.compile(r"selector|joiner|combining|modifier|indicator|^tag |keycap")
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
MODEL_TYPES = {".glb"}
# everyday words for emoji that Unicode calls something else
ALIASES = {
    "car": "automobile", "plane": "airplane", "bike": "bicycle", "motorbike": "motorcycle", "cake": "birthday cake",
    "mic": "microphone", "ship": "passenger ship", "boat": "sailboat", "phone": "mobile phone",
    "home": "house building", "house": "house building", "moon": "crescent moon", "sun": "sun with face",
    "heart": "heavy black heart", "planet": "ringed planet", "saturn": "ringed planet",
    "earth": "earth globe europe-africa", "world": "earth globe europe-africa", "diamond": "gem stone",
    "flame": "fire", "robot": "robot face", "star": "white medium star", "tree": "deciduous tree",
    "pumpkin": "jack-o-lantern", "drums": "drum with drumsticks", "drum": "drum with drumsticks",
    "piano": "musical keyboard", "coffee": "hot beverage", "beer": "beer mug", "wine": "wine glass",
    "burger": "hamburger", "pizza": "slice of pizza", "football": "soccer ball", "basketball": "basketball and hoop",
    "train": "steam locomotive", "gift": "wrapped present", "fish": "tropical fish", "dove": "dove of peace",
    "umbrella": "umbrella with rain drops", "note": "musical note", "cat": "cat face", "dog": "dog face",
    "lion": "lion face", "tiger": "tiger face", "bear": "bear face", "fox": "fox face", "panda": "panda face",
    "wolf": "wolf face", "unicorn": "unicorn face", "horse": "horse face", "monkey": "monkey face",
    "rabbit": "rabbit face", "lightning": "high voltage sign",
}


@dataclass(frozen=True)
class Wanted:
    """What was asked for. An image wins over the text, which is then only its name."""

    text: str = ""
    image: Path | None = None
    caption: str = ""  # empty = the recipe's own
    word_art: str = ""  # drawn with words instead of characters: lyrics, love or own; empty = characters
    word_art_text: str = ""  # the own words, one phrase per line
    scene: str = ""  # one of SCENES, chosen from the prompt after the colon; empty = built and turning on the ground


@dataclass(frozen=True)
class Found:
    label: str
    kind: str  # recipe, emoji, image, model or group
    recipe: dict[str, Any] | None = None
    picture: np.ndarray | None = None  # RGBA uint8
    caption: str = ""
    model: tuple[model3d.Piece, ...] | None = None
    credit: str = ""  # to be named next to the video
    parts: tuple[Found, ...] = ()  # a group: these stand together, built one after another
    scene: str = ""

    @property
    def steps(self) -> list[str]:
        if self.parts:
            return [f"{p.label.lower()} {s}" for p in self.parts for s in p.steps]
        if self.model:
            return [s[0] for s in model3d.steps(self.model)]
        return [s["name"] for s in self.recipe["steps"]] if self.recipe else ["outline", "shape", "colours"]


@lru_cache(maxsize=1)
def recipes() -> dict[str, dict[str, Any]]:
    return {p.stem: yaml.safe_load(p.read_text("utf-8")) for p in sorted(RECIPES.glob("*.yaml"))}


@lru_cache(maxsize=1)
def models() -> dict[str, Path]:
    """Name -> bundled 3D model. water-lily.glb is "water lily"; a plural name answers to the singular too."""
    out = {}
    for p in sorted(MODELS.glob("*.glb")):
        name = p.stem.replace("-", " ")
        out[name] = out[re.sub(r"ies$", "y", name) if name.endswith("ies") else re.sub(r"(?<=[^s])s$", "", name)] = p
    for word, name in MODEL_ALIASES.items():
        if name in out:
            out[word] = out[name]
    return out


@lru_cache(maxsize=1)
def emoji_names() -> dict[str, str]:
    """Unicode name in lower case -> character."""
    if not EMOJI.exists():
        return {}
    out = {}
    for code in TTFont(EMOJI, lazy=True).getBestCmap():
        name = unicodedata.name(chr(code), "").lower()
        if code > 0x2000 and name and not NOT_THINGS.search(name):
            out[name] = chr(code)
    return out


def _words(text: str) -> list[str]:
    words = re.findall(r"[\w'-]+", text.lower())
    while words and words[0] in ("a", "an", "the", "my", "one", "some"):
        words = words[1:]
    return words


def _emoji(phrase: str, exact: bool) -> tuple[str, str] | None:
    names = emoji_names()
    if ALIASES.get(phrase) in names:
        return phrase, names[ALIASES[phrase]]
    if phrase in names:
        return phrase, names[phrase]
    if exact:
        return None
    want = set(phrase.split())
    hits = [n for n in names if want <= set(re.findall(r"[\w'-]+", n))]
    return (phrase, names[min(hits, key=lambda n: (len(n.split()), len(n)))]) if hits else None


def _search(text: str) -> tuple[str, str, Any] | None:
    """(label, kind, recipe or character). "a big red car" ends up at "car": the last word names the thing."""
    words = _words(text)
    for i in range(len(words)):
        tail = words[i:]
        single = re.sub(r"(?<=[^s])s$", "", tail[-1])
        phrases = dict.fromkeys((" ".join(tail), " ".join([*tail[:-1], single])))
        for phrase in phrases:
            for r in recipes().values():
                if phrase in r["words"]:
                    return r["label"], "recipe", r
        for phrase in phrases:
            if phrase in models():
                return models()[phrase].stem.replace("-", " ").capitalize(), "model", models()[phrase]
        for exact in (True, False):
            for phrase in phrases:
                if hit := _emoji(phrase, exact):
                    return hit[0].capitalize(), "emoji", hit[1]
    return None


def _group(text: str) -> list[str]:
    """The names in "rose, tulips and lily"; one name for a single object."""
    return [p for p in GROUP.split(text) if p.strip()] or [text]


def _together(labels: list[str]) -> str:
    return ", ".join(labels[:-1]) + " and " + labels[-1] if len(labels) > 1 else labels[0]


def split(text: str) -> tuple[str, str]:
    """("spaceship", "moving into space") from "spaceship : moving into space"."""
    name, _, prompt = text.partition(":")
    return name.strip(), " ".join(prompt.split())


def pick_scene(prompt: str) -> str:
    """The scene a prompt asks for: a key of SCENES, or "" for the usual one."""
    if not prompt:
        return ""
    cfg = get_config().objects
    if cfg.scene_llm:
        try:
            return _ask_gemini(prompt, cfg.scene_model)
        except Exception as e:  # the keywords are good enough for the scenes there are
            log.warning("scene prompt read by keywords: %s", e)
    return "flight" if FLIGHT.search(prompt) else ""


def _ask_gemini(prompt: str, model: str) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("no GEMINI_API_KEY in .env")
    listing = "\n".join(f"- {k}: {v}" for k, v in SCENES.items())
    r = httpx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key}, timeout=40,
        json={"contents": [{"parts": [{"text": (
            "A short video shows an object drawn with ASCII characters, built part by part. The person making it "
            f"described what should happen in the video:\n\n<prompt>{prompt}</prompt>\n\nScenes the app can draw:\n"
            f"{listing}\n- none: the object stands on the ground under a starry sky and turns\n\n"
            "Choose the scene that fits the description best, or none if no scene fits.")}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": {
                "type": "OBJECT", "properties": {"scene": {"type": "STRING", "enum": [*SCENES, "none"]}},
                "required": ["scene"]}}})
    r.raise_for_status()
    scene = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])["scene"]
    return scene if scene in SCENES else ""


def look_up(text: str) -> dict[str, str] | None:
    """What a text would give, without drawing it. The prompt after a colon is passed back as it is."""
    text, prompt = split(text)
    found = _look_up(text)
    return found | {"prompt": prompt} if found and prompt else found


def _look_up(text: str) -> dict[str, str] | None:
    names = _group(text)
    if len(names) > MOST:
        return None
    if len(names) > 1:
        hits = [_search(n) for n in names]
        return {"label": _together([h[0] for h in hits]), "kind": "group"} if all(hits) else None
    hit = _search(text)
    return {"label": hit[0], "kind": hit[1]} if hit else None


def find(wanted: Wanted) -> Found:
    found = _find(replace(wanted, text=split(wanted.text)[0]))
    return replace(found, scene=wanted.scene) if wanted.scene else found


def _find(wanted: Wanted) -> Found:
    if wanted.image:
        if not wanted.image.exists():
            raise MediaError("The image of the object is no longer on disk.")
        if wanted.image.suffix.lower() in MODEL_TYPES:
            return _model(wanted.text.strip() or "3D model", wanted.image, wanted.caption)
        px = np.asarray(Image.open(wanted.image).convert("RGBA"))
        return Found(wanted.text.strip() or "Image", "image", None, px, wanted.caption.strip())
    names = _group(wanted.text)
    if len(names) > MOST:
        raise MediaError(f"At most {MOST} objects fit in one video.")
    if len(names) > 1:
        parts = tuple(find(Wanted(n)) for n in names)
        first = next((p.caption for p in parts if p.kind == "recipe" and p.caption), "")
        return Found(_together([p.label for p in parts]), "group", caption=wanted.caption.strip() or first,
                     credit="; ".join(dict.fromkeys(p.credit for p in parts if p.credit)), parts=parts)
    hit = _search(wanted.text)
    if not hit:
        raise MediaError(f"Nothing is known about “{wanted.text.strip()}”. Try a simpler word, such as “guitar”, "
                         "or upload an image of it.")
    label, kind, what = hit
    if kind == "recipe":
        caption = wanted.caption.strip() or what.get("caption", "").replace("{year}", str(date.today().year))
        return Found(label, kind, what, None, caption)
    if kind == "model":
        return _model(label, what, wanted.caption)
    return Found(label, kind, None, _draw_emoji(what), wanted.caption.strip())


def _model(label: str, path: Path, caption: str) -> Found:
    return Found(label, "model", caption=caption.strip(), model=model3d.load(path, path.stat().st_mtime),
                 credit=model3d.credit(path))


def _draw_emoji(char: str) -> np.ndarray:
    im = Image.new("RGBA", (150, 150))
    font = ImageFont.truetype(str(EMOJI), 109)  # the only size this bitmap font has
    ImageDraw.Draw(im).text((75, 75), char, font=font, embedded_color=True, anchor="mm")
    box = im.getbbox()
    return np.asarray(im.crop(box) if box else im)


def save_image(source: Path, out: Path) -> Path:
    """Store an upload as a cut-out PNG, or a 3D model as it is, next to `out`. Raises if it cannot be read. Returns
    the file written."""
    if source.suffix.lower() in MODEL_TYPES:
        model3d.load(source)  # refuses what cannot be drawn, before the song is analysed
        out = out.with_suffix(source.suffix.lower())
        out.write_bytes(source.read_bytes())
        return out
    try:
        im = ImageOps.exif_transpose(Image.open(source)).convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise MediaError("This image could not be read. Use a png, jpg or webp.") from None
    im.thumbnail((512, 512))
    px = cut_out(np.asarray(im))
    ys, xs = np.nonzero(px[..., 3] > 127)
    Image.fromarray(px[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]).save(out)
    return out


def cut_out(px: np.ndarray) -> np.ndarray:
    """RGBA with the background removed. An image that already has transparency keeps it."""
    px = px.copy()
    h, w = px.shape[:2]
    if (px[..., 3] < 128).mean() > 0.02:
        if (px[..., 3] > 127).any():
            return px
        raise MediaError("This image is completely transparent.")
    if min(h, w) < 16:
        raise MediaError("This image is too small.")
    lab = cv2.cvtColor(px[..., :3], cv2.COLOR_RGB2Lab).astype(np.float32)
    edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    far = np.linalg.norm(lab - np.median(edge, 0), axis=2)
    if np.quantile(np.linalg.norm(edge - np.median(edge, 0), axis=1), 0.85) < 14:
        # a plain background: everything of its colour that touches the border
        _, label = cv2.connectedComponents((far < 22).astype(np.uint8))
        outside = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
        mask = ~np.isin(label, outside[outside > 0])
    else:
        seg = np.zeros((h, w), np.uint8)
        m = max(2, round(min(h, w) * 0.04))
        cv2.setRNGSeed(1)
        cv2.grabCut(px[..., 2::-1].copy(), seg, (m, m, w - 2 * m, h - 2 * m), np.zeros((1, 65)), np.zeros((1, 65)), 5,
                    cv2.GC_INIT_WITH_RECT)
        mask = (seg == cv2.GC_FGD) | (seg == cv2.GC_PR_FGD)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:  # drop specks
        areas = stats[1:, cv2.CC_STAT_AREA]
        mask = np.isin(label, 1 + np.nonzero(areas > areas.max() * 0.04)[0])
    if 0.03 < mask.mean() < 0.97:
        px[..., 3] = mask * 255
    return px  # otherwise the whole picture stands there like a board

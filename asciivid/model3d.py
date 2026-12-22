"""3D models (.glb) as generated objects: read the triangles with their colours and scatter points over them.

Only what is needed to draw a model with letters: the node tree with its transforms, triangle meshes, base colour
(factor, texture or vertex colours) and whether a material is double-sided. Compressed models are refused.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .errors import MediaError

SIZE = 2.0  # the longest side of a model, in scene units
TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class Piece:
    """The triangles of one material in one node, already placed in the scene."""

    material: str
    double: bool
    origin: np.ndarray  # where the node sits: parts pop up from here
    tri: np.ndarray  # (n, 3, 3) corners
    normal: np.ndarray  # (n, 3, 3)
    color: np.ndarray  # (n, 3, 3) 0..1, used where there is no texture
    uv: np.ndarray | None  # (n, 3, 2)
    texture: np.ndarray | None  # (h, w, 3) 0..1


def _quat(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T  # stored column by column
    m = np.eye(4)
    m[:3, :3] = _quat(node.get("rotation", [0, 0, 0, 1])) * np.array(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def _srgb(linear: np.ndarray) -> np.ndarray:
    return np.clip(linear, 0, 1) ** (1 / 2.2)


def _read(path: Path) -> tuple[dict, bytes]:
    """The JSON part and the binary part of a .glb."""
    try:
        raw = path.read_bytes()
        magic, _, _ = struct.unpack_from("<4sII", raw, 0)
        if magic != b"glTF":
            raise ValueError
        length, _ = struct.unpack_from("<I4s", raw, 12)
        g = json.loads(raw[20 : 20 + length])
        rest = 20 + length + (-length % 4)
        binary = raw[rest + 8 : rest + 8 + struct.unpack_from("<I", raw, rest)[0]] if rest < len(raw) else b""
    except (OSError, ValueError, struct.error, json.JSONDecodeError):
        raise MediaError("This 3D model could not be read. Use a .glb file.") from None
    return g, binary


def credit(path: Path) -> str:
    """The credit line the model asks for (CC BY models need it next to the video), or empty."""
    asset = _read(path)[0].get("asset", {})
    return str(asset.get("extras", {}).get("credit") or asset.get("copyright") or "").strip()


@lru_cache(maxsize=4)
def load(path: Path, _mtime: float = 0.0) -> tuple[Piece, ...]:
    """All pieces, scaled so the longest side is SIZE, standing on y = 0 around the upright axis."""
    g, binary = _read(path)
    if g.get("extensionsRequired"):
        raise MediaError(f"This 3D model is compressed ({', '.join(g['extensionsRequired'])}). Export it again as a "
                         "plain .glb, without compression.")

    def view(i: int) -> tuple[bytes, int]:
        v = g["bufferViews"][i]
        if v.get("buffer", 0) != 0:
            raise MediaError("This 3D model keeps its data in other files. Use a single .glb file.")
        start = v.get("byteOffset", 0)
        return binary[start : start + v["byteLength"]], v.get("byteStride", 0)

    def accessor(i: int) -> np.ndarray:
        a = g["accessors"][i]
        kind, width = np.dtype(TYPES[a["componentType"]]), WIDTH[a["type"]]
        if "bufferView" not in a or "sparse" in a:
            raise MediaError("This 3D model uses a kind of data that is not supported. Export it as a plain .glb.")
        data, stride = view(a["bufferView"])
        stride = stride or kind.itemsize * width
        at = a.get("byteOffset", 0)
        rows = np.ndarray((a["count"], width), kind, data, at, (stride, kind.itemsize)).astype(np.float64)
        if a.get("normalized"):
            rows /= np.iinfo(kind).max
        return rows

    @lru_cache(maxsize=16)
    def texture(i: int) -> np.ndarray:
        img = g["images"][g["textures"][i]["source"]]
        data = view(img["bufferView"])[0] if "bufferView" in img else b""
        try:
            im = Image.open(io.BytesIO(data)).convert("RGB")
        except OSError:
            raise MediaError("A texture of this 3D model could not be read.") from None
        im.thumbnail((512, 512))  # letters never need more
        return np.asarray(im, np.float32) / 255

    pieces = []

    def visit(n: int, parent: np.ndarray) -> None:
        node = g["nodes"][n]
        m = parent @ _matrix(node)
        turn = np.linalg.inv(m[:3, :3]).T
        for p in g["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            if p.get("mode", 4) != 4:
                continue  # lines and points have no surface
            pos = accessor(p["attributes"]["POSITION"])
            corners = (accessor(p["indices"]).ravel().astype(int) if "indices" in p else np.arange(len(pos)))
            corners = corners[: len(corners) // 3 * 3].reshape(-1, 3)
            tri = pos[corners] @ m[:3, :3].T + m[:3, 3]
            if "NORMAL" in p["attributes"]:
                nor = accessor(p["attributes"]["NORMAL"])[corners] @ turn.T
            else:
                face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                nor = np.repeat(face[:, None], 3, 1)
            nor /= np.maximum(np.linalg.norm(nor, axis=2, keepdims=True), 1e-9)
            mat = g["materials"][p["material"]] if "material" in p else {}
            pbr = mat.get("pbrMetallicRoughness", {})
            factor = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3])
            color = np.broadcast_to(factor, tri.shape).copy()
            if "COLOR_0" in p["attributes"]:
                color = color * accessor(p["attributes"]["COLOR_0"])[:, :3][corners]
            uv, tex = None, None
            coords = f"TEXCOORD_{pbr.get('baseColorTexture', {}).get('texCoord', 0)}"
            if "baseColorTexture" in pbr and coords in p["attributes"]:
                uv = accessor(p["attributes"][coords])[corners]
                tex = texture(pbr["baseColorTexture"]["index"]) * _srgb(factor)
            pieces.append(Piece(mat.get("name") or f"part {len(pieces) + 1}", bool(mat.get("doubleSided")),
                                m[:3, 3].copy(), tri, nor, _srgb(color), uv, tex))
        for c in node.get("children", []):
            visit(c, m)

    scene = g.get("scenes", [{}])[g.get("scene", 0)] if g.get("scenes") else {"nodes": range(len(g.get("nodes", [])))}
    for n in scene.get("nodes", []):
        visit(n, np.eye(4))
    pieces = [p for p in pieces if len(p.tri)]
    if not pieces:
        raise MediaError("This 3D model has no surfaces to draw.")
    every = np.concatenate([p.tri.reshape(-1, 3) for p in pieces])
    low, high = every.min(0), every.max(0)
    k = SIZE / max(float((high - low).max()), 1e-9)
    shift = np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    for p in pieces:
        p.tri, p.origin = (p.tri - shift) * k, (p.origin - shift) * k
    return tuple(pieces)


def sample(piece: Piece, step: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points about `step` apart over the surface: positions, normals and colours."""
    a, b, c = piece.tri[:, 0], piece.tri[:, 1], piece.tri[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    r = np.random.default_rng(seed)
    count = np.floor(area / step**2 * 1.3 + r.random(len(area))).astype(int)
    which = np.repeat(np.arange(len(area)), count)
    u, v = r.random((2, len(which)))
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    w = np.stack([1 - u - v, u, v], 1)[:, :, None]  # weights of the three corners
    pos = (piece.tri[which] * w).sum(1)
    nor = (piece.normal[which] * w).sum(1)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
    if piece.texture is not None and piece.uv is not None:
        uv = (piece.uv[which] * w).sum(1) % 1.0
        h, wd = piece.texture.shape[:2]
        color = piece.texture[(uv[:, 1] * h).astype(int).clip(0, h - 1), (uv[:, 0] * wd).astype(int).clip(0, wd - 1)]
    else:
        color = (piece.color[which] * w).sum(1)
    return pos, nor, color


def _area(p: Piece) -> float:
    return float(np.linalg.norm(np.cross(p.tri[:, 1] - p.tri[:, 0], p.tri[:, 2] - p.tri[:, 0]), axis=1).sum() / 2)


def steps(pieces: tuple[Piece, ...]) -> list[tuple[str, str, float, list[Piece]]]:
    """(name, build, share, pieces): one step per material, the lowest first. A material made of many similar parts
    (petals) pops up part by part; one with a single big part (a stem) grows from the bottom."""
    groups: dict[str, list[Piece]] = {}
    for p in pieces:
        groups.setdefault(p.material, []).append(p)
    total = sum(_area(p) for p in pieces) or 1.0
    out = []
    for name, ps in sorted(groups.items(), key=lambda kv: min(float(p.tri[..., 1].min()) for p in kv[1])):
        area = np.array([_area(p) for p in ps])
        build = "grow" if area.max() > area.sum() * 0.5 else "pop"
        out.append((name.replace("_", " ").lower(), build, float(np.clip(np.sqrt(area.sum() / total) * 4, 0.6, 3)), ps))
    return out

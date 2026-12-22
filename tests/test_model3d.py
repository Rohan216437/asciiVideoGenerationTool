"""3D models (.glb) as generated objects."""

import json
import struct

import numpy as np
import pytest

from asciivid import model3d, styles
from asciivid.errors import MediaError
from asciivid.objects import Wanted, find
from asciivid.render.scene import Scene
from tests.test_app import client, work  # noqa: F401
from tests.test_ascii import frame


def glb(extra: dict | None = None) -> bytes:
    """A stem (two triangles, tall) and three petals (one triangle each, in nodes of their own, turned)."""
    stem = np.float32([[-0.05, 0, 0], [0.05, 0, 0], [0.05, 3, 0], [-0.05, 3, 0]])
    petal = np.float32([[0, 0, 0], [1, 0.2, -0.3], [1, 0.2, 0.3]])
    index = np.uint16([0, 1, 2, 0, 2, 3])
    blob = stem.tobytes() + petal.tobytes() + index.tobytes()
    blob += b"\0" * (-len(blob) % 4)
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 36},
             {"buffer": 0, "byteOffset": 84, "byteLength": 12}]
    g = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
        "materials": [{"name": "Stem", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.5, 0.1, 1]}},
                      {"name": "Petal", "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorFactor": [1, 0.3, 0.5, 1]}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 2, "material": 0}]},
                   {"primitives": [{"attributes": {"POSITION": 1}, "material": 1}]}],
        "nodes": [{"mesh": 0, "children": [1, 2, 3]}] + [
            {"mesh": 1, "translation": [0, 3, 0], "rotation": [0, np.sin(a / 2), 0, np.cos(a / 2)]}
            for a in (0, 2.1, 4.2)],
    } | (extra or {})
    text = json.dumps(g).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def test_model_is_read_placed_and_built(tmp_path):
    path = tmp_path / "f.glb"
    path.write_bytes(glb())
    pieces = model3d.load(path)
    every = np.concatenate([p.tri.reshape(-1, 3) for p in pieces])
    assert every[:, 1].min() == pytest.approx(0) and every.max(0)[1] == pytest.approx(model3d.SIZE)  # 2 high, on y = 0
    assert [(s[0], s[1], len(s[3])) for s in model3d.steps(pieces)] == [("stem", "grow", 1), ("petal", "pop", 3)]
    pos, _, color = model3d.sample(pieces[1], 0.02, 0)
    assert len(pos) > 50 and np.allclose(color, (np.array([1, 0.3, 0.5]) ** (1 / 2.2)))

    found = find(Wanted("my flower", path))
    assert (found.kind, found.label, found.steps) == ("model", "my flower", ["stem", "petal"])
    scene = Scene(found, 80, 44, 1.75, 10, np.arange(0, 20, 0.5), 120, 1, 2, 36)
    style = styles.resolve("starlight", 1)
    early, late = (int((scene.draw(frame(style, t=t)).ramp >= 2).sum()) for t in (1.0, 12.0))
    assert 0 < early < late


def test_models_that_cannot_be_drawn(tmp_path):
    for name, data in [("bad.glb", b"not a model"),
                       ("packed.glb", glb({"extensionsRequired": ["KHR_draco_mesh_compression"]}))]:
        (tmp_path / name).write_bytes(data)
        with pytest.raises(MediaError):
            model3d.load(tmp_path / name)


def test_model_upload(client, song, tmp_path):  # noqa: F811
    def create(data: bytes):
        return client.post("/api/videos", data={"lyrics": song.lrc()}, files={
            "file": ("demo.mp4", song.video.read_bytes()), "object_image": ("flower.glb", data)})

    assert create(b"junk").status_code == 422
    r = create(glb())
    assert r.status_code == 200 and r.json()["object_image"] == "object.glb"
    work()
    v = client.get(f"/api/videos/{r.json()['id']}").json()
    assert v["status"] == "awaiting_clip", v["error"]
    assert all(x["file"] for x in v["suggestions"])  # previews of the model were drawn

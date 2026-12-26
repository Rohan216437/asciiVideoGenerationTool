"""Shared fixtures. Every test runs against its own data folder; nothing touches the network."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ["ASCIIVID_DATA"] = tempfile.mkdtemp(prefix="asciivid-test-")
os.environ["FERNET_KEY"] = "MDEyMzQ1Njc4OTAxMjM0NTY3ODkwMTIzNDU2Nzg5MDE="
os.environ["ASCIIVID_ALLOWED_HOSTS"] = "testserver"

import pytest  # noqa: E402

from asciivid.config import get_config, save_overrides  # noqa: E402
from asciivid.demo import Song, make_song  # noqa: E402


@pytest.fixture(scope="session")
def song(tmp_path_factory: pytest.TempPathFactory) -> Song:
    """80 s: intro, verse, chorus (20-36 s), gap, verse, chorus (60-76 s), outro, at 120 bpm."""
    return make_song(tmp_path_factory.mktemp("song"), 80, 120, (192, 108), 12)


@pytest.fixture(scope="session")
def analysis(song: Song):
    from asciivid.analyze import analyze

    folder = song.video.parent
    return analyze(folder / "demo.wav", folder / "drums.wav", folder / "vocals.wav")


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh data folder with the slow ML stages switched off."""
    monkeypatch.setenv("ASCIIVID_DATA", str(tmp_path / "data"))
    get_config.cache_clear()
    save_overrides({"separate": {"enabled": False}, "align": {"enabled": False}, "lyrics": {"use_lrclib": False},
                    "objects": {"scene_llm": False},
                    "styles": {"preview_scale": 0.15, "preview_seconds": 0.5}, "output": {"fps": 12}})
    yield tmp_path / "data"
    get_config.cache_clear()

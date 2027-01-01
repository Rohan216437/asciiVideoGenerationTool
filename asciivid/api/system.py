"""Settings, styles, disk usage and installation checks."""

from __future__ import annotations

import importlib.util
import shutil
from datetime import timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException
from pydantic import ValidationError
from sqlmodel import select

from .. import styles
from ..config import get_config, save_overrides
from ..db import Video, now, work_dir
from ..render.codepanel import theme_css
from ..worker import is_alive
from .schemas import iso
from .videos import Db

router = APIRouter(tags=["system"])

# what the Settings page may change; everything else stays in config.yaml
EDITABLE: dict[str, set[str]] = {
    "brand": {"handle", "caption_template"},
    "layout": {"watermark", "hud"},
    "ascii": {"columns", "fit", "crop_x", "crop_y"},
    "code_panel": {"lyrics_mode", "line_numbers", "llm_pseudocode"},
    "endcard": {"enabled", "duration"},
    "clip": {"min_length", "target_length", "max_length", "auto_approve_clip"},
    "styles": {"default", "avoid_last", "learn_from_views"},
    "lifecycle": {"require_both_links", "stale_ready_days"},
    "separate": {"enabled"},
    "align": {"model"},
    "lyrics": {"use_lrclib", "whisper_model", "language"},
}


@router.get("/settings")
def settings() -> dict[str, Any]:
    cfg = get_config().model_dump()
    return {section: {k: cfg[section][k] for k in sorted(keys)} for section, keys in EDITABLE.items()}


@router.put("/settings")
def change_settings(changes: dict[str, dict[str, Any]] = Body()) -> dict[str, Any]:
    for section, values in changes.items():
        unknown = set(values) - EDITABLE.get(section, set())
        if unknown or section not in EDITABLE:
            raise HTTPException(422, f"These settings can only be changed in config.yaml: {section} {sorted(unknown)}")
    style = changes.get("styles", {}).get("default")
    if style and style != "auto" and style not in styles.presets():
        raise HTTPException(422, f"Unknown style “{style}”.")
    try:
        save_overrides(changes)
    except ValidationError as e:
        first = e.errors()[0]
        where, why = ".".join(map(str, first["loc"])), first["msg"].removeprefix("Value error, ")
        raise HTTPException(422, f"{where}: {why}") from None
    return settings()


@router.get("/styles")
def list_styles(editor: bool = False) -> list[dict[str, Any]]:
    return [{"name": s.name, "label": s.label, "description": s.description, "color_mode": s.color_mode,
             "palettes": [p.model_dump() for p in s.palettes], "effects": list(s.effects), "theme": theme_css(s)}
            for s in (styles.editor_looks() if editor else styles.presets()).values()]


def _size(folder: Path) -> int:
    total = 0
    for p in folder.rglob("*") if folder.exists() else []:
        try:
            total += p.stat().st_size if p.is_file() else 0
        except OSError:  # deleted while counting
            pass
    return total


@router.get("/system")
def system(s: Db) -> dict[str, Any]:
    cfg = get_config()
    limit = now() - timedelta(days=cfg.lifecycle.stale_ready_days)
    videos = s.exec(select(Video)).all()
    stale = [{"id": v.id, "title": v.title, "size": v.size, "rendered_at": iso(v.rendered_at)}
             for v in videos if v.status == "ready" and v.rendered_at and v.rendered_at < limit]
    free = shutil.disk_usage(cfg.data if cfg.data.exists() else cfg.data.parent)
    work = sorted(((_size(work_dir(v.id or 0)), v) for v in videos), key=lambda x: -x[0])
    return {
        "disk": {"videos": _size(cfg.data / "videos"), "work": _size(cfg.data / "work"), "free": free.free,
                 "largest": [{"id": v.id, "title": v.title, "size": n, "status": v.status} for n, v in work[:5] if n]},
        "stale": stale, "stale_days": cfg.lifecycle.stale_ready_days,
        "worker": is_alive(),
        "handle_set": cfg.brand.handle != "yourhandle",
        "tools": {
            "ffmpeg": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
            "demucs": importlib.util.find_spec("demucs") is not None,
            "stable-ts": importlib.util.find_spec("stable_whisper") is not None,
            "faster-whisper": importlib.util.find_spec("faster_whisper") is not None,
        },
    }

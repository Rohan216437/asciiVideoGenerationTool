"""Configuration: config.yaml (documented defaults) + data/settings.yaml (UI changes) + .env (secrets)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ROOT = Path(os.environ.get("ASCIIVID_ROOT", Path(__file__).resolve().parent.parent))
load_dotenv(ROOT / ".env")


# in_code: lyrics as comments in a code editor below the picture; code_only: the same without lyrics;
# full_ascii: no editor, the picture fills the whole screen
LyricsMode = Literal["in_code", "code_only", "full_ascii"]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Brand(Section):
    handle: str = "yourhandle"
    caption_template: str = "{title} - {artist}\nFollow @{handle} for more songs in letters."

    @field_validator("handle")
    @classmethod
    def _strip_at(cls, v: str) -> str:
        v = v.strip().lstrip("@")
        if not v or any(c.isspace() or c in "\"'\\{}" for c in v):
            raise ValueError("handle must be a plain Instagram handle")
        return v


class Paths(Section):
    data_dir: str = "data"


class Output(Section):
    fps: float | Literal["source"] = "source"
    fallback_fps: float = 30
    max_fps: float = 60
    crf: int = Field(18, ge=0, le=51)
    preset: str = "veryfast"
    audio_bitrate: str = "192k"
    render_threads: int = 0


class LayoutCfg(Section):
    width: int = 1080
    height: int = 1920
    ascii_height: int = 1000
    tab_height: int = 60
    background: str = "#0b0d10"
    tab_background: str = "#161a20"
    border_color: str = "#2a3038"
    border_radius: int = 34
    border_width: int = 2
    hud: bool = True
    hud_font_size: int = 22
    tab_font_size: int = 25
    watermark: bool = False
    watermark_opacity: float = 0.10
    watermark_interval: float = 4.0


class AsciiCfg(Section):
    columns: int = Field(140, ge=40, le=300)
    fit: Literal["cover", "contain"] = "cover"
    crop_x: float = Field(0.5, ge=0, le=1)
    crop_y: float = Field(0.5, ge=0, le=1)
    glyph_aspect: float = 1.75
    temporal_smoothing: float = Field(0.35, ge=0, lt=1)


class CodePanelCfg(Section):
    font: str = "JetBrainsMono"
    font_size: int = 28
    line_height: float = 1.45
    padding_left: int = 44
    line_numbers: bool = False
    bar_opacity: float = 0.18
    bar_ease: float = 0.12
    bar_anchor: float = 0.35
    lyrics_mode: LyricsMode = "in_code"
    llm_pseudocode: bool = False
    llm_model: str = "claude-opus-5-5"


class ObjectsCfg(Section):
    scene_llm: bool = True  # Gemini reads the prompt after "spaceship :" (GEMINI_API_KEY); off = keywords only
    scene_model: str = "gemini-flash-lite-latest"


class EndcardCfg(Section):
    enabled: bool = True
    duration: float = Field(3.0, ge=1.5, le=10)


class ClipWeights(Section):
    chorus: float = 1.0
    energy: float = 0.7
    vocals: float = 0.6
    length: float = 0.4
    edge_penalty: float = 0.6
    gap_penalty: float = 0.5
    word_cut_penalty: float = 0.4


class ClipCfg(Section):
    min_length: float = 30
    max_length: float = 60
    target_length: float = 45
    length_step: float = 5
    auto_approve_clip: bool = False
    audio_fade_in: float = 0.3
    lead_in: float = 0.3
    weights: ClipWeights = ClipWeights()
    max_gap: float = 5.0

    @model_validator(mode="after")
    def _ordered(self) -> ClipCfg:
        if not self.min_length <= self.target_length <= self.max_length:
            raise ValueError("the shortest, preferred and longest length must go up in that order")
        return self


class StylesCfg(Section):
    default: str = "line-flow"
    avoid_last: int = 5
    learn_from_views: bool = False
    epsilon: float = 0.3
    preview_seconds: float = 2.5
    preview_scale: float = 0.4


class LyricsCfg(Section):
    use_lrclib: bool = True
    lrclib_url: str = "https://lrclib.net"
    user_agent: str = "ascii-lyric-studio/0.1"
    whisper_model: str = "small"
    language: str = ""


class SeparateCfg(Section):
    enabled: bool = True
    model: str = "htdemucs"
    device: str = "auto"


class AlignCfg(Section):
    enabled: bool = True
    model: str = "small"
    device: str = "auto"
    min_word: float = 0.08
    low_confidence: float = 0.35
    lrc_tolerance: float = 1.5


class WorkerCfg(Section):
    concurrency: int = Field(1, ge=1, le=8)
    poll_seconds: float = 0.7


class LifecycleCfg(Section):
    require_both_links: bool = True
    stale_ready_days: int = 14


class InsightsCfg(Section):
    enabled: bool = True
    young_days: int = 7
    young_hours: int = 3
    instagram_api_version: str = "v23.0"
    youtube_redirect_uri: str = "http://localhost:8000/api/connections/youtube/callback"
    instagram_redirect_uri: str = "https://localhost:8000/api/connections/instagram/callback"
    # asked in turn while one is busy or silent
    ideas_models: list[str] = ["gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
                               "gemini-flash-latest"]


class ServerCfg(Section):
    host: str = "127.0.0.1"
    port: int = 8000


class Config(Section):
    brand: Brand = Brand()
    paths: Paths = Paths()
    output: Output = Output()
    layout: LayoutCfg = LayoutCfg()
    ascii: AsciiCfg = AsciiCfg()
    code_panel: CodePanelCfg = CodePanelCfg()
    objects: ObjectsCfg = ObjectsCfg()
    endcard: EndcardCfg = EndcardCfg()
    clip: ClipCfg = ClipCfg()
    styles: StylesCfg = StylesCfg()
    lyrics: LyricsCfg = LyricsCfg()
    separate: SeparateCfg = SeparateCfg()
    align: AlignCfg = AlignCfg()
    worker: WorkerCfg = WorkerCfg()
    lifecycle: LifecycleCfg = LifecycleCfg()
    insights: InsightsCfg = InsightsCfg()
    server: ServerCfg = ServerCfg()

    @property
    def data(self) -> Path:
        p = Path(os.environ.get("ASCIIVID_DATA", self.paths.data_dir))
        return p if p.is_absolute() else ROOT / p

    @property
    def endcard_seconds(self) -> float:
        return self.endcard.duration if self.endcard.enabled else 0.0


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    return (yaml.safe_load(path.read_text("utf-8")) or {}) if path.exists() else {}


def load_config(path: Path | None = None) -> Config:
    """Read the config fresh from disk, with UI overrides applied."""
    base = _read_yaml(path or Path(os.environ.get("ASCIIVID_CONFIG", ROOT / "config.yaml")))
    cfg = Config.model_validate(base)
    return Config.model_validate(deep_merge(base, _read_yaml(cfg.data / "settings.yaml")))


@lru_cache(maxsize=1)
def get_config() -> Config:
    return load_config()


def save_overrides(changes: dict[str, Any]) -> Config:
    """Validate and persist settings changed in the UI. config.yaml keeps its comments untouched."""
    path = get_config().data / "settings.yaml"
    merged = deep_merge(_read_yaml(path), changes)
    base = _read_yaml(Path(os.environ.get("ASCIIVID_CONFIG", ROOT / "config.yaml")))
    Config.model_validate(deep_merge(base, merged))  # raises before anything is written
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(merged, sort_keys=True, allow_unicode=True), "utf-8")
    get_config.cache_clear()
    return get_config()

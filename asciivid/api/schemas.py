"""Request bodies and the JSON shape of a video."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ..db import Video


def iso(v: Any) -> str | None:
    return v.isoformat() + "Z" if v else None


def video_out(v: Video, metrics: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    d = v.model_dump(exclude={"source", "style_params", "lyrics_text", "created_at", "rendered_at", "published_at",
                              "insights_at"})
    d |= {k: iso(getattr(v, k)) for k in ("created_at", "rendered_at", "published_at", "insights_at")}
    d["source_url"] = v.source if v.is_url else ""
    if metrics is not None:
        d["metrics"] = metrics
    return d


class ClipChoice(BaseModel):
    start: float = Field(ge=0)
    end: float
    style: str
    seed: int
    lyrics_mode: Literal["in_code", "code_only"] = "in_code"

    @model_validator(mode="after")
    def _order(self) -> ClipChoice:
        if self.end - self.start < 5:
            raise ValueError("the clip is too short")
        return self


class WordIn(BaseModel):
    text: str = Field(min_length=1, max_length=80)
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    conf: float = 1.0
    low: bool = False


class LineIn(BaseModel):
    words: list[WordIn] = Field(min_length=1)


class WordsIn(BaseModel):
    lines: list[LineIn]


class LyricsIn(BaseModel):
    lyrics: str


class ScriptIn(BaseModel):
    script: str = Field(min_length=1, max_length=100_000)


class LinksIn(BaseModel):
    youtube_url: str = ""
    instagram_url: str = ""


class DetailsIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    artist: str = Field("", max_length=200)


class RerollIn(BaseModel):
    style: str | None = None  # a specific preset, or None for three fresh ones


class TokenIn(BaseModel):
    token: str = Field(min_length=20)


class CodeIn(BaseModel):
    code: str = Field(min_length=5)

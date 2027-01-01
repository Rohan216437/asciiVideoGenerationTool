"""Request bodies and the JSON shape of a video."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

from ..config import LyricsMode
from ..db import Video


def iso(v: Any) -> str | None:
    return v.isoformat() + "Z" if v else None


def video_out(v: Video, metrics: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    d = v.model_dump(exclude={"source", "song_source", "style_params", "lyrics_text", "created_at", "rendered_at",
                              "published_at", "insights_at"})
    d |= {k: iso(getattr(v, k)) for k in ("created_at", "rendered_at", "published_at", "insights_at")}
    d["has_object"], d["only_song"] = v.has_object, v.only_song
    d["source_url"] = v.source if v.is_url else ""
    d["own_song"] = bool(v.song_source)
    d["song_url"] = v.song_source if v.song_is_url else ""
    if metrics is not None:
        d["metrics"] = metrics
    return d


Share = Annotated[float, Field(ge=0, le=1)]


class ClipChoice(BaseModel):
    start: float = Field(ge=0)
    end: float
    style: str
    seed: int
    lyrics_mode: LyricsMode = "in_code"
    video_start: float = Field(0, ge=0)  # only used with a separate song
    video_end: float = Field(0, ge=0)  # where the picture turns back; 0 = the end of the video
    tag_x: float | None = Field(None, ge=0, le=1)  # where the handle sits; both empty = its usual place
    tag_y: float | None = Field(None, ge=0, le=1)
    crop: tuple[Share, Share, Annotated[float, Field(ge=1, le=8)]] | None = None  # x, y, zoom; None = the usual
    # moved song name / beat / letters ("hud") and full-screen subtitles: x, y of the free room; left out = the usual
    places: dict[Literal["hud", "subtitles", "note"], tuple[Share, Share]] = {}
    note: str = Field("", max_length=300)  # the user's own text on the video, lines split by line breaks

    @model_validator(mode="after")
    def _order(self) -> ClipChoice:
        if self.end - self.start < 5:
            raise ValueError("the clip is too short")
        if (self.tag_x is None) != (self.tag_y is None):
            raise ValueError("the position of the handle needs both x and y")
        if self.video_end and self.video_end < self.video_start + 0.5:
            raise ValueError("the video must end at least half a second after it starts")
        return self

    @property
    def tag(self) -> tuple[float, float] | None:
        return None if self.tag_x is None or self.tag_y is None else (self.tag_x, self.tag_y)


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


class RealCodeIn(BaseModel):
    real: bool


class FlyInIn(BaseModel):
    on: bool


class ObjectIn(BaseModel):
    text: str = Field("", max_length=200)  # "spaceship : moving into space"
    caption: str = Field("", max_length=40)


class RerollIn(BaseModel):
    style: str | None = None  # a specific preset, or None for three fresh ones


class TokenIn(BaseModel):
    token: str = Field(min_length=20)
    account: str = Field(default="", pattern=r"^\s*\d*\s*$", max_length=40)  # needed for EAA… tokens


class CodeIn(BaseModel):
    code: str = Field(min_length=5)

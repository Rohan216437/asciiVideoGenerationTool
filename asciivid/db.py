"""SQLite tables and sessions, shared by the web server and the worker process."""

from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, Column, DateTime, Engine, Index, event
from sqlalchemy.exc import OperationalError
from sqlmodel import Field, Session, SQLModel, create_engine

from .config import get_config

STATUSES = ("queued", "downloading", "analyzing", "awaiting_clip", "rendering", "ready", "published", "failed")


def now() -> datetime:
    """UTC, stored without a timezone because SQLite drops it anyway."""
    return datetime.now(UTC).replace(tzinfo=None, microsecond=0)


class Video(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    title: str = ""
    artist: str = ""
    status: str = Field(default="queued", index=True)
    stage: str = ""
    progress: float = 0
    message: str = ""
    error: str = ""
    warnings: list[str] = Field(default_factory=list, sa_column=Column(JSON))

    source: str = ""
    is_url: bool = False
    song_source: str = ""  # a song that replaces the video's own sound: URL or uploaded file
    song_is_url: bool = False
    object_text: str = ""  # a generated object instead of a video; `source` is then only heard
    object_image: str = ""  # file name inside the work folder; wins over the text
    object_caption: str = ""
    word_art: str = ""  # the object is written with words: lyrics, love or own; empty = drawn in characters
    word_art_text: str = ""  # own words, one phrase per line
    object_scene: str = ""  # objects.SCENES key, chosen from the prompt when the object was saved
    editor: bool = False  # the lyrics typed in a 3D code editor; `source` is then only heard
    no_ai: bool = False  # no speech or separation models for this song
    lyrics_text: str = ""
    lyrics_source: str = ""
    duration: float = 0

    style_request: str = "auto"
    style: str = Field(default="", index=True)
    style_seed: int = 0
    style_params: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    suggestions: list[dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    clip_start: float | None = None
    clip_end: float | None = None
    clip_type: str = ""
    clip_reason: str = ""
    video_start: float = 0  # where the picture begins when the song is a separate one
    video_end: float = 0  # where it turns back; 0 = the end of the file
    tag_x: float | None = None  # where the handle sits, 0..1 of the free room; None = its usual place
    tag_y: float | None = None
    crop: list[float] | None = Field(default=None, sa_column=Column(JSON))  # x, y, zoom of the part shown
    places: dict[str, list[float]] | None = Field(default=None, sa_column=Column(JSON))  # moved "hud", "subtitles"...
    note: str = ""  # the user's own text on the video
    lyrics_mode: str = "in_code"
    real_code: bool = False  # the code panel shows this app's own source instead of the written-up script
    fly_in: bool = False  # the picture starts as large characters that fly into place (`render/flyin.py`)

    output: str = ""  # file name inside data/videos; empty once deleted
    size: int = 0
    created_at: datetime = Field(default_factory=now, sa_type=DateTime)
    rendered_at: datetime | None = Field(default=None, sa_type=DateTime)
    published_at: datetime | None = Field(default=None, sa_type=DateTime)

    youtube_url: str = ""
    youtube_id: str = ""
    instagram_url: str = ""
    instagram_code: str = ""
    instagram_id: str = ""
    insights_error: str = ""
    insights_at: datetime | None = Field(default=None, sa_type=DateTime)

    @property
    def has_object(self) -> bool:
        return bool(self.object_text or self.object_image)

    @property
    def only_song(self) -> bool:
        """`source` is a song, not a video."""
        return self.has_object or self.editor

    @property
    def tag(self) -> tuple[float, float] | None:
        return None if self.tag_x is None or self.tag_y is None else (self.tag_x, self.tag_y)


class Job(SQLModel, table=True):
    __tablename__ = "jobs"
    id: int | None = Field(default=None, primary_key=True)
    video_id: int = Field(index=True)
    kind: str  # prepare, styles, preview, render
    status: str = Field(default="queued", index=True)  # queued, running, done, failed, cancelled
    priority: int = 0  # higher first: previews jump ahead of long renders
    stage: str = ""
    progress: float = 0
    message: str = ""
    error: str = ""
    payload: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    result: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=now, sa_type=DateTime)
    started_at: datetime | None = Field(default=None, sa_type=DateTime)
    finished_at: datetime | None = Field(default=None, sa_type=DateTime)


class MetricSnapshot(SQLModel, table=True):
    __tablename__ = "metrics_snapshots"
    __table_args__ = (Index("ix_snapshot_lookup", "video_id", "platform", "metric", "captured_at"),)
    id: int | None = Field(default=None, primary_key=True)
    video_id: int
    platform: str
    metric: str
    value: float
    captured_at: datetime = Field(default_factory=now, sa_type=DateTime)


class MetricSeries(SQLModel, table=True):
    """Latest curve-shaped data per video: YouTube's daily breakdown and retention."""

    __tablename__ = "metrics_series"
    video_id: int = Field(primary_key=True)
    platform: str = Field(primary_key=True)
    kind: str = Field(primary_key=True)  # daily, retention
    data: list[dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    captured_at: datetime = Field(default_factory=now, sa_type=DateTime)


class Connection(SQLModel, table=True):
    __tablename__ = "connections"
    platform: str = Field(primary_key=True)  # youtube, instagram
    account_id: str = ""
    account_name: str = ""
    token: str = ""  # Fernet-encrypted JSON
    expires_at: datetime | None = Field(default=None, sa_type=DateTime)
    connected_at: datetime = Field(default_factory=now, sa_type=DateTime)
    refreshed_at: datetime | None = Field(default=None, sa_type=DateTime)
    status: str = "ok"  # ok, expired
    error: str = ""
    failures: int = 0  # consecutive rate limits, drives the backoff
    retry_at: datetime | None = Field(default=None, sa_type=DateTime)


@lru_cache(maxsize=4)
def _engine(path: str) -> Engine:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    e = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False, "timeout": 30})

    @event.listens_for(e, "connect")
    def _pragmas(conn: Any, _: Any) -> None:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA synchronous=NORMAL")

    SQLModel.metadata.create_all(e)
    _add_missing_columns(e)
    return e


def _add_missing_columns(e: Engine) -> None:
    """Bring a database from an earlier version up to date. create_all only ever adds whole tables."""
    with e.begin() as conn:
        for table in SQLModel.metadata.sorted_tables:
            have = {row[1] for row in conn.exec_driver_sql(f'PRAGMA table_info("{table.name}")')}
            for c in table.columns:
                if c.name in have:
                    continue
                kind = c.type.compile(e.dialect)
                default = c.default.arg if c.default is not None and c.default.is_scalar else None
                extra = "" if default is None else f" NOT NULL DEFAULT {_literal(default)}"
                try:
                    conn.exec_driver_sql(f'ALTER TABLE "{table.name}" ADD COLUMN "{c.name}" {kind}{extra}')
                except OperationalError as err:  # web server and worker start together: the other one was first
                    if "duplicate column" not in str(err):
                        raise


def _literal(v: Any) -> str:
    return "'" + v.replace("'", "''") + "'" if isinstance(v, str) else str(int(v) if isinstance(v, bool) else v)


def engine() -> Engine:
    return _engine(str(get_config().data / "studio.db"))


def session() -> Session:
    return Session(engine(), expire_on_commit=False)


def work_dir(video_id: int) -> Path:
    return get_config().data / "work" / str(video_id)


def videos_dir() -> Path:
    return get_config().data / "videos"

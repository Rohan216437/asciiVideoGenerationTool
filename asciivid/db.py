"""SQLite tables and sessions, shared by the web server and the worker process."""

from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, Column, DateTime, Engine, Index, event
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
    lyrics_mode: str = "in_code"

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
    return e


def engine() -> Engine:
    return _engine(str(get_config().data / "studio.db"))


def session() -> Session:
    return Session(engine(), expire_on_commit=False)


def work_dir(video_id: int) -> Path:
    return get_config().data / "work" / str(video_id)


def videos_dir() -> Path:
    return get_config().data / "videos"

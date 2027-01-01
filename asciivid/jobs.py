"""What each kind of job does, and the job queue on top of the `jobs` table."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import update
from sqlmodel import Session, col, select

from . import styles
from .config import get_config
from .db import Job, Video, now, session, videos_dir, work_dir
from .errors import StudioError
from .objects import Wanted
from .pipeline import Project, Request
from .text import output_name

log = logging.getLogger(__name__)
PRIORITY = {"preview": 20, "styles": 10, "render": 5, "prepare": 0}
OBJECT_STYLE = "starlight"  # made for generated objects, so it is always among their suggestions
VIDEO_JOBS = ("prepare", "render")  # these move the video's own status


def enqueue(s: Session, video: Video, kind: str, payload: dict[str, Any] | None = None) -> Job:
    """Add a job. A queued job of the same kind for the same video is replaced."""
    assert video.id
    for old in s.exec(select(Job).where(Job.video_id == video.id, Job.kind == kind, Job.status == "queued")):
        old.status = "cancelled"
        s.add(old)
    job = Job(video_id=video.id, kind=kind, payload=payload or {}, priority=PRIORITY[kind])
    s.add(job)
    s.commit()
    return job


def claim(s: Session) -> Job | None:
    """Take the next job. The conditional update makes this safe with several workers."""
    busy = select(Job.video_id).where(Job.status == "running")
    q = (select(Job).where(Job.status == "queued", col(Job.video_id).not_in(busy))
         .order_by(col(Job.priority).desc(), col(Job.id)).limit(1))
    job = s.exec(q).first()
    if not job:
        return None
    taken = s.exec(update(Job).where(col(Job.id) == job.id, col(Job.status) == "queued")
                   .values(status="running", started_at=now()))
    s.commit()
    if taken.rowcount != 1:
        return None
    s.refresh(job)
    return job


def project_for(video: Video, progress: Any = None) -> Project:
    assert video.id
    if video.only_song:  # what was given as the video is only the song
        image = work_dir(video.id) / video.object_image if video.object_image else None
        req = Request("", False, video.title, video.artist, video.lyrics_text, video.source, video.is_url,
                      Wanted(video.object_text, image, video.object_caption, video.word_art, video.word_art_text,
                             video.object_scene) if video.has_object else None,
                      video.real_code, video.fly_in, video.editor, video.no_ai)
        return Project(work_dir(video.id), get_config(), req, progress)
    req = Request(video.source, video.is_url, video.title, video.artist, video.lyrics_text, video.song_source,
                  video.song_is_url, real_code=video.real_code, fly_in=video.fly_in)
    return Project(work_dir(video.id), get_config(), req, progress)


def recent_styles(s: Session, skip: int | None = None) -> list[str]:
    q = select(Video.id, Video.style).where(Video.style != "").order_by(col(Video.id).desc()).limit(30)
    return [name for vid, name in s.exec(q) if vid != skip]


def suggest(s: Session, video: Video, exclude: list[str] | None = None) -> list[dict[str, Any]]:
    """Three styles to preview. The first is the requested preset, if there was one."""
    from .insights.stats import average_views_by_style

    cfg = get_config().styles
    first = video.style_request if video.style_request in styles.known() and not exclude else None
    views = average_views_by_style(s) if cfg.learn_from_views else None
    if video.word_art:  # the words bring their own colours, so there is one look to preview
        return [{"style": OBJECT_STYLE, "seed": random.randrange(1 << 30),
                 "label": styles.presets()[OBJECT_STYLE].label, "file": ""}]
    if video.has_object and not exclude:
        first = first or OBJECT_STYLE
    elif not video.only_song:
        exclude = [*(exclude or []), OBJECT_STYLE]
    names = [first] if first else []
    names += styles.choose(cfg, recent_styles(s, video.id), views, count=3 - len(names),
                           exclude=[*names, *(exclude or [])], editor=video.editor)
    return [{"style": n, "seed": random.randrange(1 << 30), "label": styles.known()[n].label, "file": ""}
            for n in names]


class Runner:
    """Executes one job, writing progress to the database as it goes."""

    def __init__(self, job_id: int) -> None:
        self.s = session()
        job = self.s.get(Job, job_id)
        video = self.s.get(Video, job.video_id) if job else None
        if not job or not video:
            raise LookupError(f"job {job_id} has no video")
        self.job, self.video = job, video
        self._last = 0.0

    def run(self) -> None:
        job, video = self.job, self.video
        try:
            getattr(self, job.kind)()
            job.status = "done"
            job.progress = 1
        except Exception as e:
            self.s.rollback()
            self.s.refresh(job)
            self.s.refresh(video)
            message = str(e) if isinstance(e, StudioError) else f"Unexpected problem: {e or type(e).__name__}"
            log.error("job %s (%s) failed: %s", job.id, job.kind, e, exc_info=not isinstance(e, StudioError))
            job.status, job.error = "failed", message
            if job.kind in VIDEO_JOBS:
                video.status, video.error = "failed", message
        job.finished_at = now()
        self.s.add(job)
        self.s.add(video)
        self.s.commit()
        self.s.close()

    def progress(self, stage: str, p: float, msg: str) -> None:
        job, video = self.job, self.video
        t = time.monotonic()
        if stage == job.stage and p < 1 and t - self._last < 0.4:
            return
        self._last = t
        job.stage, job.progress, job.message = stage, round(p, 4), msg
        self.s.add(job)
        if job.kind in VIDEO_JOBS:
            video.stage, video.progress, video.message = stage, round(p, 4), msg
            if job.kind == "prepare":
                video.status = "downloading" if stage in ("ingest", "song", "proxy") else "analyzing"
            self.s.add(video)
        self.s.commit()

    # -- kinds --------------------------------------------------------------------------------

    def prepare(self) -> None:
        video, cfg = self.video, get_config()
        video.error, video.status = "", "downloading"
        project = project_for(video, self.progress)
        candidates = project.prepare()
        video.title, video.artist = project.title, project.artist
        words = project.words()
        video.lyrics_source, video.warnings = words.source, project.warnings()
        video.duration = project.analysis().duration
        best = candidates[0]
        video.suggestions = suggest(self.s, video)
        if video.style and video.clip_start is not None:  # opened again: start from what was chosen last time
            last = {"style": video.style, "seed": video.style_seed, "label": styles.known()[video.style].label,
                    "file": ""} if video.style in styles.known() else None
            if last:
                video.suggestions = [last, *[x for x in video.suggestions if x["style"] != video.style]][:3]
        else:
            video.clip_start, video.clip_end = best.start, best.end
            video.clip_reason, video.clip_type = best.reason, best.clip_type
        video.stage, video.progress, video.message = "", 1, ""
        self.s.add(video)
        self.s.commit()
        if cfg.clip.auto_approve_clip:
            pick = video.suggestions[0]
            approve(self.s, video, best.start, best.end, pick["style"], pick["seed"], video.lyrics_mode,
                    video.video_start, video.tag, video.crop, video.video_end, video.places, video.note)
        else:
            video.status = "awaiting_clip"
            self.s.add(video)
            self.s.commit()
            enqueue(self.s, video, "styles")

    def styles(self) -> None:
        """Short looping previews of the suggested styles."""
        video, cfg = self.video, get_config()
        project = project_for(video)
        ready = []
        items = [dict(x) for x in video.suggestions]
        start, end = video.clip_start or 0, video.clip_end or 30
        for i, item in enumerate(items):
            name = f"previews/style-{item['style']}-{item['seed']}.mp4"
            project.preview(start, end, styles.resolve(item["style"], item["seed"]), video.lyrics_mode,
                            project.path(name), cfg.styles.preview_seconds, cfg.styles.preview_scale,
                            video_start=video.video_start, show_tag=False, crop=_crop(video.crop),
                            video_end=video.video_end, places=video.places)
            item["file"] = name
            ready.append(name)
            self.s.refresh(video)
            # a re-roll may have replaced the suggestions meanwhile; only fill in our own
            video.suggestions = [item if (x["style"], x["seed"]) == (item["style"], item["seed"]) else x
                                 for x in video.suggestions]
            self.s.add(video)
            self.s.commit()
            self.progress("styles", (i + 1) / len(items), "Drawing style previews")
        _prune(project.path("previews"))

    def preview(self) -> None:
        video, p = self.video, self.job.payload
        project = project_for(video)
        name = preview_name(p)
        out = project.path(name)
        if not out.exists():
            project.preview(p["start"], p["end"], styles.resolve(p["style"], p["seed"]), p["lyrics_mode"], out, 5, 0.5,
                            lambda f, msg: self.progress("preview", f, msg), p.get("video_start", 0),
                            show_tag=False, crop=_crop(p.get("crop")), video_end=p.get("video_end", 0),
                            places=p.get("places"))
        self.job.result = {"file": name}
        _prune(project.path("previews"), keep=out)

    def render(self) -> None:
        video = self.video
        video.status, video.error = "rendering", ""
        self.s.add(video)
        self.s.commit()
        project = project_for(video, self.progress)
        assert video.clip_start is not None and video.clip_end is not None and video.id
        style = styles.resolve(video.style, video.style_seed)
        name = output_name(video.artist, video.title, video.style, date.today())
        taken = self.s.exec(select(Video.id).where(Video.output == name, Video.id != video.id)).first()
        if taken:
            name = name.removesuffix(".mp4") + f"-{video.id}.mp4"
        out = videos_dir() / name
        info = project.render(video.clip_start, video.clip_end, style, video.lyrics_mode, out,
                              video.video_start, video.tag, _crop(video.crop), video.video_end, video.places,
                              video.note)
        if video.output and video.output != name:
            (videos_dir() / video.output).unlink(missing_ok=True)
        video.output, video.size = name, out.stat().st_size
        video.style_params = style.model_dump()
        video.rendered_at = now()
        video.warnings = project.warnings() + [
            f"Not found in the code panel, so it never lit up: {x}" for x in info["missing_lyrics"]]
        video.status, video.stage, video.progress, video.message = "ready", "", 1, ""
        self.s.add(video)
        self.s.commit()
        project.cleanup()


def _crop(v: list[float] | None) -> tuple[float, float, float] | None:
    """JSON gives a list back."""
    return (v[0], v[1], v[2]) if v else None


def preview_name(payload: dict[str, Any]) -> str:
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return f"previews/clip-{key}.mp4"


def _prune(folder: Path, limit: int = 14, keep: Path | None = None) -> None:
    files = sorted(folder.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[limit:]:
        if p != keep:
            p.unlink(missing_ok=True)


def approve(s: Session, video: Video, start: float, end: float, style: str, seed: int, mode: str,
            video_start: float = 0, tag: tuple[float, float] | None = None, crop: Any = None,
            video_end: float = 0, places: dict[str, Any] | None = None, note: str = "") -> Job:
    """Lock in clip and style, and queue the render."""
    from .clip_pick import classify

    project = project_for(video)
    info = classify(project.words(), project.analysis(), get_config(), start, end)
    video.clip_start, video.clip_end = round(start, 3), round(end, 3)
    video.clip_type, video.clip_reason = info.clip_type, info.reason
    resolved = styles.resolve(style, seed)
    video.style, video.style_seed, video.style_params = style, seed, resolved.model_dump()
    video.lyrics_mode, video.video_start, video.video_end = mode, round(video_start, 3), round(video_end, 3)
    video.tag_x, video.tag_y = tag or (None, None)
    video.crop = list(crop) if crop else None
    video.places = {k: list(v) for k, v in places.items()} if places else None
    video.note = note.strip()
    video.status, video.error, video.progress, video.stage, video.message = "rendering", "", 0, "", "Waiting to render"
    s.add(video)
    s.commit()
    for old in s.exec(select(Job).where(Job.video_id == video.id, col(Job.kind).in_(["styles", "preview"]),
                                        col(Job.status).in_(["queued", "running"]))):
        old.status = "cancelled"  # the worker stops a running one
        s.add(old)
    return enqueue(s, video, "render")

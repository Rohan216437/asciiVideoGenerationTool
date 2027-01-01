"""Creating, preparing, rendering and publishing videos."""

from __future__ import annotations

import shutil
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from sqlmodel import Session, col, delete, select

from .. import objects, styles
from ..align import postprocess
from ..clip_pick import classify
from ..compose import NOTE_AT, NOTE_SIZE, canvas, subtitle_default
from ..config import LyricsMode, get_config
from ..data import Line, SongWords, Word, read_json, write_json
from ..db import Job, MetricSeries, MetricSnapshot, Video, now, session, videos_dir, work_dir
from ..errors import StudioError
from ..ingest import check_url, split_title
from ..insights import service, stats
from ..jobs import OBJECT_STYLE, approve, enqueue, preview_name, project_for, suggest
from ..render.codepanel import theme_css
from ..render.hud import HandleTag, Hud
from .schemas import (
    ClipChoice,
    DetailsIn,
    FlyInIn,
    LinksIn,
    LyricsIn,
    ObjectIn,
    RealCodeIn,
    RerollIn,
    ScriptIn,
    WordsIn,
    video_out,
)

router = APIRouter(prefix="/videos", tags=["videos"])
VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".ts", ".flv", ".wmv"}
SONG_TYPES = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".oga", ".opus"} | VIDEO_TYPES


def db() -> Any:
    with session() as s:
        yield s


Db = Annotated[Session, Depends(db)]


def get_video(video_id: int, s: Db) -> Video:
    v = s.get(Video, video_id)
    if not v:
        raise HTTPException(404, "This video does not exist any more.")
    return v


Vid = Annotated[Video, Depends(get_video)]


def _need(v: Video, *statuses: str) -> None:
    if v.status not in statuses:
        raise HTTPException(409, f"This is not possible while the video is “{v.status.replace('_', ' ')}”.")


def _save_upload(file: UploadFile, folder: Path, song: bool = False) -> Path:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (SONG_TYPES if song else VIDEO_TYPES):
        kind, examples = ("song", "mp3, m4a, wav or flac") if song else ("video", "mp4, mov, mkv or webm")
        raise StudioError(f"“{suffix or 'This file'}” is not a supported {kind} type. Use {examples}.")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{'song-upload' if song else 'upload'}{suffix}"
    with out.open("wb") as f:
        shutil.copyfileobj(file.file, f, 1 << 20)
    if out.stat().st_size == 0:
        out.unlink()
        raise StudioError("The uploaded file is empty.")
    return out


@router.get("")
def list_videos(s: Db) -> list[dict[str, Any]]:
    metrics = stats.latest(s)
    return [video_out(v, metrics.get(v.id or 0, {})) for v in s.exec(select(Video).order_by(col(Video.id).desc()))]


@router.get("/editor/{look}.jpg")
def editor_picture(look: str) -> Response:
    """A colour set of the 3D code editor, on made-up lines."""
    if look not in styles.editor_looks():
        raise HTTPException(404, "This look does not exist.")
    import cv2

    from ..render.editor3d import still

    _, jpg = cv2.imencode(".jpg", still(look, get_config())[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@router.get("/objects")
def known_objects(q: str = "") -> dict[str, Any]:
    """What the app would draw for a text, and what it has 3D recipes for."""
    return {"found": objects.look_up(q[:200]) if q.strip() else None,
            "recipes": [r["label"] for r in objects.recipes().values()]
            + [p.stem.replace("-", " ") for p in sorted(set(objects.models().values()))]}


def _check_object(text: str) -> None:
    if not objects.look_up(text):
        raise HTTPException(422, f"Nothing is known about “{text}”. Try a simpler word, such as “guitar”, or upload an "
                                 "image of it.")


async def _save_object_image(file: UploadFile, folder: Path) -> str:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in objects.IMAGE_TYPES | objects.MODEL_TYPES:
        raise StudioError("This is not a supported file. Use a png, jpg or webp image, or a .glb 3D model.")
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / f"object-upload{suffix}"
    raw.write_bytes(await file.read())
    try:
        return (await run_in_threadpool(objects.save_image, raw, folder / "object.png")).name
    finally:
        raw.unlink(missing_ok=True)


@router.post("")
async def create_video(
    s: Db, file: Annotated[UploadFile | None, File()] = None, url: Annotated[str, Form()] = "",
    title: Annotated[str, Form()] = "", artist: Annotated[str, Form()] = "", lyrics: Annotated[str, Form()] = "",
    lyrics_file: Annotated[UploadFile | None, File()] = None, style: Annotated[str, Form()] = "",
    song_file: Annotated[UploadFile | None, File()] = None, song_url: Annotated[str, Form()] = "",
    lyrics_mode: Annotated[LyricsMode | None, Form()] = None, object_text: Annotated[str, Form()] = "",
    object_image: Annotated[UploadFile | None, File()] = None, object_caption: Annotated[str, Form()] = "",
    word_art: Annotated[Literal["", "lyrics", "love", "own"], Form()] = "",
    word_art_text: Annotated[str, Form(max_length=20_000)] = "",
    editor: Annotated[bool, Form()] = False, no_ai: Annotated[bool, Form()] = False,
) -> dict[str, Any]:
    """The sound comes from the video itself, unless a song file or link is given as well. With an object, the ASCII
    part shows that instead, and the video (or a plain song) is only heard."""
    has_file, has_song_file = bool(file and file.filename), bool(song_file and song_file.filename)
    if has_file == bool(url.strip()):
        raise HTTPException(422, "Give either a video file or a link.")
    object_text, has_image = " ".join(object_text.split())[:200], bool(object_image and object_image.filename)
    has_object = bool(object_text or has_image)
    if has_object and (has_song_file or song_url.strip()):
        raise HTTPException(422, "With a generated object there is only one song: give it as the file or link.")
    if editor and (has_object or has_song_file or song_url.strip()):
        raise HTTPException(422, "The code editor needs only one song: give it as the file or link.")
    if object_text and not has_image:
        _check_object(object_text)
    if word_art and not has_object:
        raise HTTPException(422, "Word art needs an object to write the words on.")
    if word_art == "own" and not word_art_text.strip():
        raise HTTPException(422, "Write the words, one phrase per line.")
    if has_object:
        style = style or OBJECT_STYLE
    if has_song_file and song_url.strip():
        raise HTTPException(422, "Give either a song file or a song link, not both.")
    style = style or get_config().styles.default
    if style != "auto" and style not in (styles.editor_looks() if editor else styles.presets()):
        raise HTTPException(422, f"Unknown style “{style}”.")
    if lyrics_file and lyrics_file.filename:
        raw = await lyrics_file.read(2_000_000)
        lyrics = raw.decode("utf-8-sig", errors="replace")
    v = Video(title=title.strip(), artist=artist.strip(), lyrics_text=lyrics, style_request=style,
              lyrics_mode="full_ascii" if word_art or editor else lyrics_mode or get_config().code_panel.lyrics_mode,
              object_text=object_text, object_scene=objects.pick_scene(objects.split(object_text)[1]),
              object_caption=" ".join(object_caption.split())[:40], word_art=word_art,
              word_art_text=word_art_text.strip() if word_art == "own" else "",
              editor=editor, no_ai=no_ai and editor)
    if not has_file:
        v.source, v.is_url = check_url(url), True
    if song_url.strip():
        v.song_source, v.song_is_url = check_url(song_url), True
    s.add(v)
    s.commit()
    folder = work_dir(v.id or 0)
    try:
        if has_file and file:
            v.source = str(await run_in_threadpool(_save_upload, file, folder, has_object or editor))
        if has_image and object_image:
            v.object_image = await _save_object_image(object_image, folder)
        if has_song_file and song_file:
            v.song_source = str(await run_in_threadpool(_save_upload, song_file, folder, True))
    except Exception:
        s.delete(v)
        s.commit()
        shutil.rmtree(folder, ignore_errors=True)
        raise
    # the name of the file that is heard; with links it comes from the download
    heard = song_file if has_song_file else file if has_file and not v.song_source else None
    if heard and not v.title:
        found_artist, v.title = split_title(Path(heard.filename or "").stem.replace("_", " "))
        v.artist = v.artist or found_artist
    s.add(v)
    enqueue(s, v, "prepare")
    return video_out(v)


@router.get("/{video_id}")
def one_video(v: Vid, s: Db) -> dict[str, Any]:
    return video_out(v, stats.latest(s, [v.id or 0]).get(v.id or 0, {})) | {"style_params": v.style_params}


@router.patch("/{video_id}")
def edit_details(v: Vid, s: Db, body: DetailsIn) -> dict[str, Any]:
    v.title, v.artist = body.title.strip(), body.artist.strip()
    s.add(v)
    s.commit()
    return video_out(v)


@router.delete("/{video_id}")
def delete_video(v: Vid, s: Db) -> dict[str, bool]:
    """Removes the record, its numbers and every local file. Uploads on the platforms are not touched."""
    vid = v.id or 0
    for job in s.exec(select(Job).where(Job.video_id == vid, col(Job.status).in_(["queued", "running"]))):
        job.status = "cancelled"  # the worker stops it
        s.add(job)
    for table in (MetricSnapshot, MetricSeries):
        s.exec(delete(table).where(col(table.video_id) == vid))
    if v.output:
        (videos_dir() / v.output).unlink(missing_ok=True)
    s.delete(v)
    s.commit()
    shutil.rmtree(work_dir(vid), ignore_errors=True)
    return {"ok": True}


# -- clip step -----------------------------------------------------------------------------------


@router.get("/{video_id}/clip")
def clip_data(v: Vid) -> dict[str, Any]:
    """Everything the clip picker shows."""
    p = project_for(v)
    if not p.path("candidates.json").exists():
        raise HTTPException(409, "This video has not been analysed yet.")
    an, cfg = p.analysis(), get_config()
    peaks = read_json(p.path("peaks.json")) if p.path("peaks.json").exists() else {"duration": an.duration, "peaks": []}
    return {
        "duration": an.duration, "tempo": an.tempo, "peaks": peaks["peaks"], "downbeats": an.downbeats,
        "beats": an.beats, "vocals": [round(x, 2) for x in an.vocals], "hop": an.hop,
        "has_video": p.path("sync.mp4").exists(),
        "cuts": read_json(p.path("cuts.json")) if p.path("cuts.json").exists() else [],
        "candidates": read_json(p.path("candidates.json")), "words": p.words().to_dict(),
        "has_audio": p.path("audio.m4a").exists(), "endcard": cfg.endcard_seconds,
        "video_duration": p.media()["duration"],
        # what the crop frame on the page needs: the panel's shape per layout and the usual place of the frame
        "panel": {m: canvas(cfg, m).layout.width / canvas(cfg, m).layout.ascii_height for m in get_args(LyricsMode)},
        "crop": [cfg.ascii.crop_x, cfg.ascii.crop_y],
        "note": {"size": NOTE_SIZE / cfg.layout.width, "default": NOTE_AT},  # the user's own text, drawn like the tag
        "tag": {
            "text": f"@{cfg.brand.handle}", "size": cfg.layout.hud_font_size / cfg.layout.width,
            "pad": HandleTag.PAD / cfg.layout.width, "line": HandleTag.LINE,
            "default": {m: HandleTag.default(canvas(cfg, m)) if cfg.layout.hud else None for m in get_args(LyricsMode)},
        },
        # usual places of what can be moved besides the handle, for the sliders
        "places": {"hud": {m: Hud.default(canvas(cfg, m)) if cfg.layout.hud else None for m in get_args(LyricsMode)},
                   "subtitles": subtitle_default(canvas(cfg, "full_ascii"))},
        "min_length": min(cfg.clip.min_length, an.duration), "max_length": min(cfg.clip.max_length, an.duration),
    }


@router.get("/{video_id}/describe")
def describe(v: Vid, start: float, end: float) -> dict[str, Any]:
    p = project_for(v)
    c = classify(p.words(), p.analysis(), get_config(), start, end)
    return {"reason": c.reason, "clip_type": c.clip_type, "score": c.score}


@router.put("/{video_id}/words")
def save_words(v: Vid, s: Db, body: WordsIn) -> dict[str, Any]:
    _need(v, "awaiting_clip", "ready", "failed")
    p = project_for(v)
    old = p.words()
    lines = []
    for line in body.lines:
        words = [Word(" ".join(w.text.split()), w.start, w.end, w.conf, w.low) for w in line.words if w.text.strip()]
        if words:
            lines.append(Line(" ".join(w.text for w in words), words))
    song = SongWords(lines, old.source, "edited", old.language)
    flat = list(song.words())
    if any(b.start < a.start for a, b in zip(flat, flat[1:], strict=False)):
        raise HTTPException(422, "Word start times must go up from one word to the next.")
    postprocess(flat, p.analysis().duration, get_config().align.min_word, 0.0)
    write_json(p.path("words.json"), song.to_dict())
    stages = p.stages
    if "align" in stages:
        stages["align"]["warnings"] = []
        write_json(p.path("stages.json"), stages)
    v.warnings = p.warnings()
    s.add(v)
    s.commit()
    return song.to_dict()


@router.put("/{video_id}/lyrics")
def replace_lyrics(v: Vid, s: Db, body: LyricsIn) -> dict[str, Any]:
    """New lyrics: align again, keep everything else. An empty text goes back to the automatic search."""
    _need(v, "awaiting_clip", "failed", "ready")
    v.lyrics_text = body.lyrics
    v.status, v.error = "queued", ""
    s.add(v)
    project_for(v).forget("lyrics", "align", "clip_pick")
    enqueue(s, v, "prepare")
    return video_out(v)


@router.post("/{video_id}/suggestions")
def reroll(v: Vid, s: Db, body: RerollIn) -> dict[str, Any]:
    """Fresh style suggestions, or a chosen preset with a new seed in first place."""
    _need(v, "awaiting_clip")
    current = [x["style"] for x in v.suggestions]
    if body.style:
        if body.style not in (styles.editor_looks() if v.editor else styles.presets()):
            raise HTTPException(422, f"Unknown style “{body.style}”.")
        import random

        new = {"style": body.style, "seed": random.randrange(1 << 30), "file": "",
               "label": styles.known()[body.style].label}
        v.suggestions = [new, *[x for x in v.suggestions if x["style"] != body.style]][:3]
    else:
        v.suggestions = suggest(s, v, exclude=current)
    s.add(v)
    enqueue(s, v, "styles")
    return video_out(v)


@router.put("/{video_id}/object")
def change_object(v: Vid, s: Db, body: ObjectIn) -> dict[str, Any]:
    """Draw something else. Only the pictures are made again. An empty text keeps an uploaded image."""
    _need(v, "awaiting_clip")
    text = " ".join(body.text.split())
    if not v.has_object:
        raise HTTPException(409, "This video shows its own picture.")
    if text != v.object_text or not v.object_image:
        if text or not v.object_image:
            _check_object(text)
            v.object_image = ""
        v.object_text, v.object_scene = text, objects.pick_scene(objects.split(text)[1])
    v.object_caption = " ".join(body.caption.split())
    v.suggestions = [x | {"file": ""} for x in v.suggestions]
    s.add(v)
    enqueue(s, v, "styles")
    return video_out(v)


@router.put("/{video_id}/code")
def change_code(v: Vid, s: Db, body: RealCodeIn) -> dict[str, Any]:
    """Show this app's real code in the code panel, or the script written for the song. Only the pictures are made
    again; a script edited by hand is replaced."""
    _need(v, "awaiting_clip")
    if body.real != v.real_code:
        v.real_code = body.real
        v.suggestions = [x | {"file": ""} for x in v.suggestions]
        s.add(v)
        enqueue(s, v, "styles")
    return video_out(v)


@router.put("/{video_id}/listen")
def listen(v: Vid, s: Db) -> dict[str, Any]:
    """Time the words again with the separation and speech models, for a song prepared without them."""
    _need(v, "awaiting_clip", "ready", "failed")
    if not v.no_ai:
        raise HTTPException(409, "This song was already timed by listening to it.")
    v.no_ai, v.status, v.error = False, "queued", ""
    s.add(v)
    project_for(v).forget("separate", "lyrics", "align", "analyze", "clip_pick")
    enqueue(s, v, "prepare")
    return video_out(v)


@router.put("/{video_id}/fly-in")
def change_fly_in(v: Vid, s: Db, body: FlyInIn) -> dict[str, Any]:
    """Start the picture as large characters that fly into place, or not. The style previews are made again."""
    _need(v, "awaiting_clip")
    if body.on != v.fly_in:
        v.fly_in = body.on
        v.suggestions = [x | {"file": ""} for x in v.suggestions]
        s.add(v)
        enqueue(s, v, "styles")
    return video_out(v)


@router.post("/{video_id}/preview")
def preview(v: Vid, s: Db, body: ClipChoice) -> dict[str, Any]:
    _need(v, "awaiting_clip")
    _check_clip(v, body, exact=False)
    p = project_for(v)
    # the words and a hand-edited script change the picture too
    stamp = [p.path(n).stat().st_mtime_ns for n in ("words.json", "code_panel.py") if p.path(n).exists()]
    stamp += [v.object_text, v.object_image, v.object_caption, v.word_art, v.word_art_text] if v.has_object else []
    stamp += [v.object_scene] if v.object_scene else []
    stamp += ["real code"] if v.real_code else []
    stamp += ["fly in"] if v.fly_in else []
    stamp += [v.title] if v.editor else []  # the file name and function on the screen
    stamp += ["subtitles"] if body.lyrics_mode == "full_ascii" else []  # previews made before there were any
    # previews come without the handle: the page draws it on top, so moving it needs no new preview
    payload = body.model_dump(exclude={"tag_x", "tag_y"}) | {"stamp": stamp}
    name = preview_name(payload)
    if p.path(name).exists():
        return {"file": name, "job": None}
    return {"file": None, "job": enqueue(s, v, "preview", payload).id}


def _check_clip(v: Video, c: ClipChoice, exact: bool = True) -> None:
    cfg = get_config().clip
    if c.style not in (styles.editor_looks() if v.editor else styles.presets()):
        raise HTTPException(422, f"Unknown style “{c.style}”.")
    if c.end > v.duration + 0.1:
        raise HTTPException(422, "The clip runs past the end of the song.")
    length, low = c.end - c.start, min(cfg.min_length, v.duration)
    if exact and not low - 0.05 <= length <= cfg.max_length + 0.05:
        raise HTTPException(422, f"The clip must be {low:.0f} to {cfg.max_length:.0f} seconds long.")


@router.post("/{video_id}/script")
def generate_script(v: Vid, body: ClipChoice) -> dict[str, Any]:
    """The code panel for this clip, kept as edited if it was edited."""
    _need(v, "awaiting_clip", "ready", "failed")
    _check_clip(v, body, exact=False)
    if body.lyrics_mode == "full_ascii":
        raise HTTPException(409, "A full-screen picture has no code panel.")
    p = project_for(v)
    style = styles.resolve(body.style, body.seed)
    text = p.script(round(body.start, 3), round(body.end, 3), style, body.lyrics_mode, crop=body.crop)
    return {"script": text, "edited": read_json(p.path("code_panel.json"))["edited"], "theme": theme_css(style)}


@router.put("/{video_id}/script")
def save_script(v: Vid, body: ScriptIn) -> dict[str, Any]:
    _need(v, "awaiting_clip", "ready", "failed")
    p = project_for(v)
    p.save_script(body.script)
    import ast

    try:
        ast.parse(body.script)
        note = ""
    except SyntaxError as e:
        note = f"Saved. Line {e.lineno} is not valid Python, which is fine: the code is only shown, never run."
    return {"ok": True, "note": note}


@router.delete("/{video_id}/script")
def reset_script(v: Vid) -> dict[str, bool]:
    """Throw hand edits away; the next request writes a fresh script."""
    _need(v, "awaiting_clip", "ready", "failed")
    for name in ("code_panel.py", "code_panel.json"):
        project_for(v).path(name).unlink(missing_ok=True)
    return {"ok": True}


@router.post("/{video_id}/approve")
def approve_clip(v: Vid, s: Db, body: ClipChoice) -> dict[str, Any]:
    _need(v, "awaiting_clip")
    _check_clip(v, body)
    approve(s, v, body.start, body.end, body.style, body.seed, body.lyrics_mode, body.video_start,
            body.tag, body.crop, body.video_end, body.places, body.note)
    return video_out(v)


# -- after failure or render -------------------------------------------------------------------------


@router.post("/{video_id}/retry")
def retry(v: Vid, s: Db) -> dict[str, Any]:
    """Continue where it stopped; finished stages are reused."""
    _need(v, "failed")
    last = s.exec(select(Job).where(Job.video_id == v.id, col(Job.kind).in_(["prepare", "render"]))
                  .order_by(col(Job.id).desc())).first()
    v.status, v.error, v.progress = "queued", "", 0
    s.add(v)
    enqueue(s, v, last.kind if last else "prepare")
    return video_out(v)


@router.post("/{video_id}/cancel")
def cancel(v: Vid, s: Db) -> dict[str, Any]:
    _need(v, "queued", "downloading", "analyzing", "rendering")
    for job in s.exec(select(Job).where(Job.video_id == v.id, col(Job.status).in_(["queued", "running"]))):
        job.status, job.finished_at = "cancelled", now()
        s.add(job)
    v.status, v.error = "failed", "Stopped. Press retry to continue where it left off."
    s.add(v)
    s.commit()
    return video_out(v)


@router.post("/{video_id}/reopen")
def reopen(v: Vid, s: Db) -> dict[str, Any]:
    """Back to the clip step: change clip, style or words and render again without re-aligning."""
    _need(v, "ready", "failed")
    p = project_for(v)
    if not p.path("candidates.json").exists():
        raise HTTPException(409, "The analysis has not finished, so there is nothing to choose from yet. Press retry.")
    if not v.is_url and not (p.path("song.mka").exists() if v.only_song else p.source_file()):
        raise HTTPException(409, "The original upload was deleted after the render. Upload it again first.")
    v.status, v.error = "queued", ""
    s.add(v)
    # for links this downloads the source again; alignment and analysis come from the cache
    enqueue(s, v, "prepare")
    return video_out(v)


@router.post("/{video_id}/source")
async def upload_again(v: Vid, s: Db, file: UploadFile) -> dict[str, Any]:
    _need(v, "ready", "failed")
    folder = work_dir(v.id or 0)
    old = v.duration
    path = await run_in_threadpool(_save_upload, file, folder, v.only_song)
    from ..media import probe, probe_sound

    if old and not v.song_source and abs((probe_sound if v.only_song else probe)(path).duration - old) > 1.0:
        path.unlink()
        raise StudioError("This file has a different length from the original, so the word timings would not fit.")
    v.source, v.is_url = str(path), False
    v.status, v.error = "queued", ""
    s.add(v)
    enqueue(s, v, "prepare")
    return video_out(v)


@router.post("/{video_id}/song")
async def upload_song(v: Vid, s: Db, file: UploadFile) -> dict[str, Any]:
    """The separate song as a file, after its link could not be downloaded."""
    _need(v, "failed")
    if not v.song_source or project_for(v).is_done("song"):
        raise HTTPException(409, "This video already has its song.")
    v.song_source = str(await run_in_threadpool(_save_upload, file, work_dir(v.id or 0), True))
    v.song_is_url = False
    v.status, v.error = "queued", ""
    s.add(v)
    enqueue(s, v, "prepare")
    return video_out(v)


# -- publishing ---------------------------------------------------------------------------------------


@router.post("/{video_id}/publish")
def publish(v: Vid, s: Db, body: LinksIn) -> dict[str, Any]:
    """Save the links, then delete the local mp4."""
    _need(v, "ready")
    notes = service.link(s, v, body.youtube_url, body.instagram_url)
    both = get_config().lifecycle.require_both_links
    if both and not (v.youtube_id and v.instagram_code):
        raise HTTPException(422, "Both links are needed. This can be changed on the Settings page.")
    if not (v.youtube_id or v.instagram_code):
        raise HTTPException(422, "Paste at least one link.")
    v.published_at = v.published_at or now()
    v.status = "published"
    if v.output:
        (videos_dir() / v.output).unlink(missing_ok=True)
    v.output, v.size = "", 0
    (work_dir(v.id or 0) / "song.mka").unlink(missing_ok=True)  # was only kept for another render
    s.add(v)
    s.commit()
    return video_out(v) | {"notes": notes}


@router.put("/{video_id}/links")
def change_links(v: Vid, s: Db, body: LinksIn) -> dict[str, Any]:
    """Fix or add links later. Does not delete anything."""
    _need(v, "ready", "published")
    notes = service.link(s, v, body.youtube_url, body.instagram_url)
    v.insights_at = None
    s.add(v)
    s.commit()
    return video_out(v) | {"notes": notes}


@router.get("/{video_id}/caption")
def caption(v: Vid) -> dict[str, str]:
    b = get_config().brand
    text = b.caption_template
    if v.editor:  # the usual text speaks of a picture redrawn in letters
        text = ("{title} - {artist}, typed as code.\nFollow @{handle} for more songs in code.\n"
                "#lyrics #coding #typescript")
    for key, value in {"title": v.title, "artist": v.artist or "unknown artist", "handle": b.handle}.items():
        text = text.replace("{" + key + "}", value)
    found = objects.find(project_for(v).req.object) if v.has_object else None
    if found and found.credit:  # CC BY: the model's author must be named
        text = f"{text.strip()}\n\n3D model: {found.credit}"
    return {"caption": text.strip()}


@router.get("/{video_id}/insights")
def insights(v: Vid, s: Db) -> dict[str, Any]:
    vid = v.id or 0
    curves = s.exec(select(MetricSeries).where(MetricSeries.video_id == vid))
    series = {f"{x.platform}_{x.kind}": x.data for x in curves}
    points = stats.history(s, vid)
    first = min((p[0][0] for p in points.values() if p), default=None)
    if v.published_at and first and v.published_at < first and first - v.published_at < timedelta(days=60):
        points = {k: [(v.published_at, 0.0), *p] for k, p in points.items()}  # every upload starts at zero
    return {
        "metrics": stats.latest(s, [vid]).get(vid, {}), "series": series,
        "history": {k: [{"at": t.isoformat() + "Z", "views": n} for t, n in p] for k, p in points.items()},
    }


@router.post("/{video_id}/refresh")
def refresh(v: Vid, s: Db) -> dict[str, Any]:
    _need(v, "published")
    return {"problems": service.refresh_video(s, v, force=True)}


# -- files --------------------------------------------------------------------------------------------


def _file(path: Path, kind: str, name: str | None = None) -> FileResponse:
    if not path.is_file():
        raise HTTPException(404, "This file is no longer on disk.")
    return FileResponse(path, media_type=kind, filename=name)


@router.get("/{video_id}/cover.jpg")
def cover(v: Vid) -> FileResponse:
    return _file(work_dir(v.id or 0) / "cover.jpg", "image/jpeg")


@router.get("/{video_id}/audio.m4a")
def audio(v: Vid) -> FileResponse:
    return _file(work_dir(v.id or 0) / "audio.m4a", "audio/mp4")


@router.get("/{video_id}/sync.mp4")
def sync_copy(v: Vid) -> FileResponse:
    """The light copy of the source video that the sync editor plays."""
    return _file(work_dir(v.id or 0) / "sync.mp4", "video/mp4")


@router.get("/{video_id}/video.mp4")
def video_file(v: Vid, download: bool = False) -> FileResponse:
    if not v.output:
        raise HTTPException(404, "The local file was deleted when the video was published.")
    return _file(videos_dir() / v.output, "video/mp4", v.output if download else None)


@router.get("/{video_id}/previews/{name}")
def preview_file(v: Vid, name: str) -> FileResponse:
    folder = (work_dir(v.id or 0) / "previews").resolve()
    path = (folder / name).resolve()
    if path.parent != folder or path.suffix != ".mp4":
        raise HTTPException(404, "Not found")
    return _file(path, "video/mp4")

"""Runs the stages for one video inside its work folder. Finished stages are cached on disk."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import align, analyze, audio, clip_pick, codegen, compose, ingest, lyrics, separate, sync
from .config import Config
from .data import Analysis, Candidate, SongWords, read_json, write_json
from .errors import MediaError
from .media import output_fps
from .objects import Wanted, find
from .render import wordart
from .render.codepanel import max_columns
from .styles import Style

log = logging.getLogger(__name__)

# stage -> (label, share of the progress bar)
STAGES: dict[str, tuple[str, float]] = {
    "ingest": ("Getting the video", 0.09),
    "song": ("Getting the song", 0.03),
    "proxy": ("Preparing the video for the page", 0.05),
    "audio": ("Extracting audio", 0.04),
    "separate": ("Separating vocals and drums", 0.37),
    "lyrics": ("Finding lyrics", 0.08),
    "align": ("Timing every word", 0.24),
    "analyze": ("Finding beats and sections", 0.08),
    "clip_pick": ("Choosing the best part", 0.02),
}
# lyrics with times are usually made for the original
OTHER_SPEED = re.compile(r"\b(sped|speed|slowed|nightcore|daycore)\b", re.I)
HEAVY = ("source.*", "download.*", "constant.mp4", "song-*", "audio.wav", "audio.m4a", "vocals.wav", "drums.wav",
         "upload.*", "*.part.*", "sync.mp4", "previews")

StageProgress = Callable[[str, float, str], None]  # stage, overall 0..1, message


@dataclass
class Request:
    source: str  # URL, or path of an uploaded file
    is_url: bool
    title: str = ""
    artist: str = ""
    lyrics: str = ""
    song: str = ""  # URL or uploaded file of a song that replaces the video's own sound; empty = keep that
    song_is_url: bool = False
    object: Wanted | None = None  # draw this instead of a video; `source` is then empty and the song is needed
    real_code: bool = False  # the code panel shows the app's own source of what drew the video
    fly_in: bool = False  # the picture starts as large characters that fly into place
    editor: bool = False  # the lyrics typed in a 3D code editor (`render/editor3d.py`); needs only a song
    no_ai: bool = False  # no speech or separation models: lyrics from the text or LRCLIB, words timed by rules

    @property
    def no_video(self) -> bool:
        return self.editor or self.object is not None


class Project:
    """One video's work folder."""

    def __init__(self, folder: Path, cfg: Config, request: Request, progress: StageProgress | None = None) -> None:
        self.dir, self.cfg, self.req = folder, cfg, request
        self._report = progress or (lambda *_: None)
        folder.mkdir(parents=True, exist_ok=True)

    # -- cache -----------------------------------------------------------------------------

    def path(self, name: str) -> Path:
        return self.dir / name

    @property
    def stages(self) -> dict[str, Any]:
        p = self.path("stages.json")
        return read_json(p) if p.exists() else {}

    def _outputs(self, stage: str) -> list[Path]:
        names = {
            "ingest": ["media.json"], "song": ["song.json", "song.mka"],
            "proxy": ["sync.mp4", "cuts.json"],
            "audio": ["audio.wav", "audio.m4a", "peaks.json"],
            "separate": ["vocals.wav", "drums.wav"], "lyrics": ["lyrics.json"], "align": ["words.json"],
            "analyze": ["analysis.json"], "clip_pick": ["candidates.json"],
        }[stage]
        return [self.path(n) for n in names]

    def is_done(self, stage: str) -> bool:
        if stage == "proxy" and self.req.no_video:
            return True
        if stage == "ingest" and not self.req.no_video and not self.source_file():
            return False
        if stage == "song" and not self.req.song:
            return True
        return stage in self.stages and all(p.exists() for p in self._outputs(stage))

    def forget(self, *stages: str) -> None:
        """Make stages run again next time."""
        write_json(self.path("stages.json"), {k: v for k, v in self.stages.items() if k not in stages})

    def warnings(self) -> list[str]:
        return [w for s in self.stages.values() for w in s.get("warnings", [])]

    def source_file(self) -> Path | None:
        return next((p for p in self.dir.glob("source.*") if p.is_file()), None)

    # -- results -----------------------------------------------------------------------------

    def media(self) -> dict[str, Any]:
        return read_json(self.path("media.json"))

    def words(self) -> SongWords:
        return SongWords.from_dict(read_json(self.path("words.json")))

    def analysis(self) -> Analysis:
        return Analysis.from_dict(read_json(self.path("analysis.json")))

    def candidates(self) -> list[Candidate]:
        return [Candidate(**c) for c in read_json(self.path("candidates.json"))]

    def song(self) -> dict[str, Any]:
        """Length, title and artist of what is heard: the separate song, or the video's own sound."""
        p = self.path("song.json" if self.req.song else "media.json")
        return read_json(p) if p.exists() else {}

    @property
    def title(self) -> str:
        return self.req.title or self.song().get("title") or "untitled"

    @property
    def artist(self) -> str:
        return self.req.artist or self.song().get("artist") or ""

    # -- stages --------------------------------------------------------------------------------

    def prepare(self) -> list[Candidate]:
        """Everything up to the clip candidates. Safe to call again after a failure."""
        base = 0.0
        for stage, (label, share) in STAGES.items():
            # stems are only needed to produce the small result files
            skip = stage == "separate" and all(self.is_done(s) for s in ("lyrics", "align", "analyze"))
            if not skip and not self.is_done(stage):
                self._report(stage, base, label)
                started = time.time()

                def step(p: float, msg: str = "", stage: str = stage, base: float = base, share: float = share,
                         label: str = label) -> None:
                    self._report(stage, base + share * min(max(p, 0), 1), msg or label)

                warnings = getattr(self, f"_{stage}")(step) or []
                seconds = round(time.time() - started, 1)
                write_json(self.path("stages.json"), self.stages | {stage: {"seconds": seconds, "warnings": warnings}})
                log.info("%s finished in %.1fs", stage, seconds)
            base += share
        self._report("clip_pick", 1.0, "Ready to choose a clip")
        return self.candidates()

    def restore_media(self) -> None:
        """Bring back the source and audio after they were cleaned up (for another render)."""
        for stage in ("ingest", "song", "audio"):
            if not self.is_done(stage):
                self._report(stage, 0.02, STAGES[stage][0])
                getattr(self, f"_{stage}")(lambda p, msg="", s=stage: self._report(s, 0.1 * p, msg))
                write_json(self.path("stages.json"), {stage: {"seconds": 0, "warnings": []}} | self.stages)

    def _ingest(self, step: Callable[..., None]) -> None:
        if self.req.no_video:
            if self.req.object:
                find(self.req.object)  # fails here rather than after minutes of analysis
            c = self.cfg.layout
            write_json(self.path("media.json"), {"width": c.width, "height": c.ascii_height, "fps": "30",
                                                 "duration": 0, "title": "", "artist": ""})
            return
        if not self.req.is_url and not Path(self.req.source).exists():
            raise MediaError("The original upload was deleted after the last render. Upload it again to continue.")
        got = ingest.ingest(self.req.source, self.dir, self.req.is_url, step, need_sound=not self.req.song)
        info = got.info
        write_json(self.path("media.json"), {
            "width": info.width, "height": info.height, "fps": str(info.fps), "duration": info.duration,
            "title": got.title, "artist": got.artist,
        })

    def _song(self, step: Callable[..., None]) -> None:
        info = ingest.ingest_song(self.req.song, self.dir, self.req.song_is_url, step)
        write_json(self.path("song.json"), asdict(info))

    def _proxy(self, step: Callable[..., None]) -> None:
        source, out = self.source_file(), self.path("sync.mp4")
        assert source
        sync.browser_copy(source, out, self.media()["duration"], step)
        write_json(self.path("cuts.json"), sync.find_cuts(out))

    def _audio(self, step: Callable[..., None]) -> None:
        source = self.path("song.mka") if self.req.song else self.source_file()
        assert source
        audio.extract(source, self.path("audio.wav"), self.song()["duration"], step)
        audio.browser_files(self.path("audio.wav"), self.path("audio.m4a"), self.path("peaks.json"))

    def _separate(self, step: Callable[..., None]) -> list[str]:
        cfg = self.cfg.separate
        if self.req.no_ai:
            cfg = cfg.model_copy(update={"enabled": False})
        warnings = separate.separate(self.path("audio.wav"), self.path("vocals.wav"), self.path("drums.wav"), cfg, step)
        return [] if self.req.no_ai else warnings  # chosen, so nothing to warn about

    def _lyrics(self, step: Callable[..., None]) -> None:
        found = lyrics.find(self.req.lyrics, self.artist, "" if self.title == "untitled" else self.title,
                            self.song()["duration"], lambda: self.path("vocals.wav"), self.cfg.lyrics, step,
                            listen=not self.req.no_ai)
        write_json(self.path("lyrics.json"), {
            "lines": found.lines, "times": found.times, "source": found.source,
            "words": found.words.to_dict() if found.words else None,
        })

    def _align(self, step: Callable[..., None]) -> list[str]:
        d = read_json(self.path("lyrics.json"))
        known = lyrics.Lyrics(d["lines"], d["times"], d["source"],
                              SongWords.from_dict(d["words"]) if d["words"] else None)
        vocals = self.path("vocals.wav")
        level, hop = audio.loudness(vocals)
        cfg = self.cfg.align
        if self.req.no_ai:
            cfg = cfg.model_copy(update={"enabled": False})
        song, warnings = align.align(known, vocals, level, hop, self.song()["duration"], cfg,
                                     self.cfg.lyrics.language, step)
        if self.req.no_ai and known.lines and not known.times:
            warnings = ["These lyrics have no times, so the words are only spread over the singing. Paste a timed .lrc "
                        "under “Replace lyrics”, or move the lines by hand under “Match song and lyrics”."]
        elif self.req.no_ai and OTHER_SPEED.search(self.title) and not any("adjusted" in w for w in warnings):
            warnings = ["The title says this song was sped up or slowed down. If the lyrics drift away from the "
                        "singing, press “Listen to the singing” or change their speed under “Match song and lyrics”."]
        elif self.req.no_ai:
            warnings = [w for w in warnings if not w.startswith("Low confidence")]  # estimated on purpose
        write_json(self.path("words.json"), song.to_dict())
        return warnings

    def _analyze(self, step: Callable[..., None]) -> None:
        an = analyze.analyze(self.path("audio.wav"), self.path("drums.wav"), self.path("vocals.wav"), step)
        write_json(self.path("analysis.json"), an.to_dict())

    def _clip_pick(self, step: Callable[..., None]) -> None:
        found = clip_pick.pick(self.words(), self.analysis(), self.cfg)
        write_json(self.path("candidates.json"), [asdict(c) for c in found])

    # -- script and render -----------------------------------------------------------------------

    def _script_spec(self, start: float, end: float, style: Style, mode: str,
                     crop: compose.Crop | None = None) -> codegen.ScriptSpec:
        m, an, cfg = self.media(), self.analysis(), self.cfg
        return codegen.ScriptSpec(
            title=self.title, artist=self.artist, style=style, seed=style.seed, clip=(start, end),
            lines=compose.clip_lines(self.words(), start, end, cfg.endcard_seconds, mode),
            crop=compose.crop_box((m["width"], m["height"]), cfg, crop), columns=style.columns or cfg.ascii.columns,
            tempo=an.tempo, beats=[b - start for b in an.beats if start - 5 < b < end + 5],
            fps=round(float(self.fps()), 3), endcard=cfg.endcard_seconds,
            max_cols=max_columns(cfg.code_panel, cfg.layout.width), lyrics_mode=mode,
            object=find(self.req.object) if self.req.object else None,
        )

    def script(self, start: float, end: float, style: Style, mode: str, save: bool = True,
               crop: compose.Crop | None = None) -> str:
        """The code-panel script. A version edited in the UI is kept until clip, style, crop or words change."""
        spec = self._script_spec(start, end, style, mode, crop)
        parts = [spec.title, start, end, style.model_dump(), mode, [x.text for x in spec.lines], spec.max_cols]
        if spec.object:
            parts += [spec.object.label, spec.object.steps] + ([spec.object.scene] if spec.object.scene else [])
        if crop:  # only when chosen, so older keys stay valid
            parts.append(list(crop))
        if self.req.real_code:
            parts.append("real code")
        key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        meta, file = self.path("code_panel.json"), self.path("code_panel.py")
        if meta.exists() and file.exists() and read_json(meta)["key"] == key:
            return file.read_text("utf-8")
        if self.req.real_code:
            text = codegen.real_script(spec)
        else:
            if save and self.cfg.code_panel.llm_pseudocode:
                spec.statements = codegen.llm_statements(spec, self.cfg.code_panel)
            text = codegen.build_script(spec)
        if save:
            file.write_text(text, "utf-8")
            write_json(meta, {"key": key, "edited": False})
        return text

    def save_script(self, text: str) -> None:
        """Keep an edited script for the clip it was generated for."""
        meta = self.path("code_panel.json")
        if not meta.exists():
            raise MediaError("Generate the code panel first, then edit it.")
        self.path("code_panel.py").write_text(text.replace("\r\n", "\n"), "utf-8")
        write_json(meta, read_json(meta) | {"edited": True})

    def fps(self) -> Fraction:
        o = self.cfg.output
        return output_fps(Fraction(self.media()["fps"]), o.fps, o.fallback_fps, o.max_fps)

    def clip(self, start: float, end: float, style: Style, mode: str, video_start: float = 0,
             save_script: bool = True, tag: tuple[float, float] | None = None, show_tag: bool = True,
             crop: compose.Crop | None = None, video_end: float = 0,
             places: dict[str, Any] | None = None, note: str = "") -> compose.Clip:
        """`video_start` is where the picture begins when the song comes from somewhere else, `video_end` where it
        turns back (0 = the end of the file). With the video's own sound the picture follows the sound, unless
        `video_end` picks a part of it. `tag` is where the handle sits."""
        m = self.media()
        want = self.req.object
        if self.req.editor or want and want.word_art:
            mode = "full_ascii"  # the words fill the screen
        source = None if self.req.no_video else self.source_file()
        if not source and not self.req.no_video:
            raise MediaError("The source video is no longer on disk.")
        words, an = self.words(), self.analysis()
        part = bool(self.req.song or video_end)  # the picture is not the sound's own moment
        wav = self.path("audio.wav")
        return compose.Clip(
            source=source, source_size=(m["width"], m["height"]), fps=self.fps(),
            audio=wav if wav.exists() else self.path("audio.m4a"), start=start, end=min(end, an.duration),
            words=words, analysis=clip_pick.lyric_sections(words, an), style=style,
            script="" if mode == "full_ascii" else self.script(start, end, style, mode, save_script, crop),
            title=self.title, lyrics_mode=mode,
            video_start=video_start % max(m["duration"], 0.1) if part else None, tag=tag,
            video_end=(video_end or None) if part else None, places=places or {}, note=note, fly_in=self.req.fly_in,
            show_tag=show_tag, editor=self.req.editor, crop=crop,
            object=find(self.req.object) if self.req.object else None,
            phrases=wordart.phrases(want.word_art, want.word_art_text, [x.text for x in words.clipped(start, end)],
                                    self.title) if want and want.word_art else None,
        )

    def preview(self, start: float, end: float, style: Style, mode: str, out: Path, seconds: float, scale: float,
                progress: Callable[..., None] = lambda *_: None, video_start: float = 0,
                tag: tuple[float, float] | None = None, show_tag: bool = True,
                crop: compose.Crop | None = None, video_end: float = 0, places: dict[str, Any] | None = None) -> None:
        clip = self.clip(start, end, style, mode, video_start, False, tag, show_tag, crop, video_end, places)
        compose.render(clip, self.cfg, out, scale, seconds, progress)

    def render(self, start: float, end: float, style: Style, mode: str, out: Path,
               video_start: float = 0, tag: tuple[float, float] | None = None,
               crop: compose.Crop | None = None, video_end: float = 0,
               places: dict[str, Any] | None = None, note: str = "") -> dict[str, Any]:
        """The final video plus its cover. Cleaning up is a separate step, so a failure keeps the files."""
        self.restore_media()
        if mode != "full_ascii":
            self._report("codegen", 0.1, "Writing the code panel")
        clip = self.clip(start, end, style, mode, video_start, tag=tag, crop=crop, video_end=video_end, places=places,
                         note=note)
        write_json(self.path("style.json"), style.model_dump())
        comp = compose.render(clip, self.cfg, out,
                              progress=lambda p, msg: self._report("render", 0.1 + 0.86 * p, f"Rendering {msg}"))
        self._report("finalize", 0.97, "Saving the cover")
        compose.save_cover(out, comp.cover_time(), self.path("cover.jpg"))
        return {"frames": comp.total, "fps": comp.fps, "missing_lyrics": comp.missing}

    def cleanup(self) -> None:
        """Delete the source, stems, WAV and previews. The small result files and a separate song stay."""
        for pattern in HEAVY:
            for p in self.dir.glob(pattern):
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

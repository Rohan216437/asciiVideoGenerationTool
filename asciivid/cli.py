"""Command line: render without the web app, run the servers, or check the installation."""

from __future__ import annotations

import argparse
import logging
import random
import shutil
import signal
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import get_args

from . import styles
from .config import ROOT, LyricsMode, get_config
from .errors import StudioError


def _progress(stage: str, p: float, msg: str) -> None:
    bar = "█" * int(p * 24)
    end = "\r" if sys.stdout.isatty() else "\n"
    if sys.stdout.isatty() or _progress.last != (stage, int(p * 10)):  # type: ignore[attr-defined]
        print(f"  {bar:<24} {p * 100:5.1f}%  {msg:<60.60}", end=end, flush=True)
    _progress.last = (stage, int(p * 10))  # type: ignore[attr-defined]


_progress.last = None  # type: ignore[attr-defined]


def cmd_render(a: argparse.Namespace) -> None:
    from .clip_pick import classify
    from .ingest import split_title
    from .jobs import OBJECT_STYLE
    from .objects import Wanted, pick_scene, save_image, split
    from .pipeline import Project, Request
    from .text import dashed, output_name

    cfg = get_config().model_copy(deep=True)
    if a.handle:
        cfg.brand.handle = a.handle
    is_url = a.source.startswith(("http://", "https://"))
    folder = dashed(a.source)[-50:] or "job"
    if a.song:  # the same video with another song is another job
        folder += "-with-" + dashed(a.song.rstrip("/").rsplit("/", 1)[-1])
    wants_object = bool(a.object or a.object_image)
    if wants_object:
        if a.song:
            raise StudioError("With --object there is only one song: give it as the source.")
        folder += "-as-" + dashed(a.object or Path(a.object_image).stem)
    if a.editor:
        if a.song or wants_object:
            raise StudioError("With --editor there is only a song: give it as the source.")
        folder += "-editor" + ("" if a.listen else "-no-ai")
    only_song = wants_object or a.editor
    work = Path(a.work) if a.work else cfg.data / "cli" / folder
    source = a.source
    if not is_url:  # work on a copy: ingest moves its input
        original = Path(a.source).expanduser().resolve()
        if not original.is_file():
            raise StudioError(f"No such file: {original}")
        work.mkdir(parents=True, exist_ok=True)
        copy = work / f"{'song-upload' if only_song else 'upload'}{original.suffix}"
        if not (work / "song.mka").exists() if only_song else not any(work.glob("source.*")):
            shutil.copyfile(original, copy)
        source = str(copy)
    song, song_is_url = a.song or "", (a.song or "").startswith(("http://", "https://"))
    title, artist = a.title, a.artist
    if song and not song_is_url:
        original = Path(song).expanduser().resolve()
        if not original.is_file():
            raise StudioError(f"No such file: {original}")
        work.mkdir(parents=True, exist_ok=True)
        song = str(work / f"song-upload{original.suffix}")
        if not (work / "song.mka").exists():
            shutil.copyfile(original, song)
        if not title:
            found, title = split_title(original.stem.replace("_", " "))
            artist = artist or found
    text = Path(a.lyrics).expanduser().read_text("utf-8") if a.lyrics else ""
    request = Request(source, is_url, title, artist, text, song, song_is_url, real_code=a.real_code)
    if wants_object:
        image = None
        if a.object_image:
            work.mkdir(parents=True, exist_ok=True)
            image = save_image(Path(a.object_image).expanduser(), work / "object.png")
        request = Request("", False, title, artist, text, source, is_url,
                          Wanted(a.object or "", image, a.caption or "", scene=pick_scene(split(a.object or "")[1])),
                          a.real_code)
    if a.editor:
        if not title and not is_url:
            found, title = split_title(Path(a.source).stem.replace("_", " "))
            artist = artist or found
        request = Request("", False, title, artist, text, source, is_url, editor=True, no_ai=not a.listen)
    project = Project(work, cfg, request, _progress)
    candidates = project.prepare()
    print()
    for w in project.warnings():
        print(f"  ! {w}")
    for i, c in enumerate(candidates, 1):
        print(f"  {i}. {c.start:6.1f}s to {c.end:6.1f}s  {c.reason}")
    if a.start is not None:
        start = a.start
        end = min(start + (a.length or cfg.clip.target_length), project.analysis().duration)
    else:
        best = candidates[min(a.pick, len(candidates)) - 1]
        start, end = best.start, best.end
    auto = OBJECT_STYLE if wants_object else styles.choose(cfg.styles, [], exclude=[OBJECT_STYLE])[0]
    if a.editor:
        auto = styles.choose(cfg.styles, [], editor=True)[0]
    name = a.style if a.style != "auto" else auto
    seed = a.seed if a.seed is not None else random.randrange(1 << 30)
    style = styles.resolve(name, seed)
    if a.tag and not all(0 <= v <= 1 for v in a.tag):
        raise StudioError("--tag needs two numbers from 0 to 1, for example --tag 0.5 0.1")
    tag = (a.tag[0], a.tag[1]) if a.tag else None
    mode = a.lyrics_mode or cfg.code_panel.lyrics_mode
    out = Path(a.out) if a.out else cfg.data / "videos" / output_name(project.artist, project.title, name, date.today())
    kind = classify(project.words(), project.analysis(), cfg, start, end).reason
    print(f"  Rendering {start:.1f}s to {end:.1f}s ({kind}) in style {name}, seed {seed}")
    began = time.time()
    if a.preview:
        project.preview(start, end, style, mode, out, 5, 0.5, video_start=a.video_start, tag=tag)
    else:
        info = project.render(start, end, style, mode, out, a.video_start, tag)
        print(f"\n  {info['frames']} frames in {time.time() - began:.1f}s")
        shutil.copyfile(project.path("cover.jpg"), out.with_suffix(".jpg"))
        if not a.keep:
            project.cleanup()
    print(f"  Saved {out}")


def cmd_demo(a: argparse.Namespace) -> None:
    from .demo import make_song

    folder = get_config().data / "demo"
    print("  Making a demo song...")
    song = make_song(folder, a.seconds)
    (folder / "demo.lrc").write_text(song.lrc(), "utf-8")
    args = build_parser().parse_args([
        "render", str(song.video), "--lyrics", str(folder / "demo.lrc"), "--title", "Letters", "--artist", "Demo",
        "--style", a.style, "--work", str(folder / "work"), *(["--out", a.out] if a.out else []),
    ])
    shutil.rmtree(folder / "work", ignore_errors=True)
    cmd_render(args)


def cmd_styles(_: argparse.Namespace) -> None:
    for s in styles.known().values():
        print(f"  {s.name:<18} {s.description}")


def cmd_api(a: argparse.Namespace) -> None:
    import uvicorn

    cfg = get_config()
    uvicorn.run("asciivid.api.app:app", host=a.host or cfg.server.host, port=a.port or cfg.server.port,
                reload=a.reload, log_level="info", timeout_graceful_shutdown=2)


def cmd_worker(_: argparse.Namespace) -> None:
    from .worker import main

    main()


def cmd_up(a: argparse.Namespace) -> None:
    """API + worker together, stopped together."""
    cfg = get_config()
    host, port = a.host or cfg.server.host, a.port or cfg.server.port
    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        print("  The web page is not built yet. Run: cd frontend && npm install && npm run build")
    procs = [
        subprocess.Popen([sys.executable, "-m", "asciivid.cli", "worker"]),
        subprocess.Popen([sys.executable, "-m", "asciivid.cli", "api", "--host", host, "--port", str(port)]),
    ]
    print(f"  Open http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(8)
            except subprocess.TimeoutExpired:
                p.kill()


def cmd_doctor(_: argparse.Namespace) -> None:
    import importlib.util

    ok = True
    for name in ("ffmpeg", "ffprobe"):
        path = shutil.which(name)
        ok &= bool(path)
        print(f"  {'ok     ' if path else 'MISSING'} {name:<16} {path or 'install ffmpeg, it is required'}")
    js = shutil.which("deno") or shutil.which("node")
    print(f"  {'ok     ' if js else 'missing'} {'deno or node':<16} {js or 'YouTube downloads may fail without one'}")
    for module, why in {"demucs": "stem separation", "stable_whisper": "word timings",
                        "faster_whisper": "transcription", "anthropic": "optional LLM pseudo-code"}.items():
        have = importlib.util.find_spec(module) is not None
        print(f"  {'ok     ' if have else 'missing'} {module:<16} {why}")
    if importlib.util.find_spec("torch"):
        from .separate import devices

        print(f"  ok      {'compute':<16} {devices('auto')[0]}")
    built = (ROOT / "frontend" / "dist" / "index.html").exists()
    page = "built" if built else "npm run build in frontend/"
    print(f"  {'ok     ' if built else 'missing'} {'web page':<16} {page}")
    handle = get_config().brand.handle
    print(f"  {'missing' if handle == 'yourhandle' else 'ok     '} {'handle':<16} @{handle}"
          f"{'  <- set brand.handle in config.yaml' if handle == 'yourhandle' else ''}")
    sys.exit(0 if ok else 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="asciivid", description="Song videos redrawn in letters.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(required=True, metavar="command")

    r = sub.add_parser("render", help="make a video from a file or link")
    r.add_argument("source", help="video file or URL")
    r.add_argument("--song", help="audio file, video file or URL to use instead of the video's own sound")
    r.add_argument("--object", help="draw this instead of the video, for example \"christmas tree\"")
    r.add_argument("--editor", action="store_true", help="no picture: the lyrics typed as code in a 3D editor; "
                   "the source is only a song. Uses no AI")
    r.add_argument("--listen", action="store_true", help="with --editor: time the words with the local speech model")
    r.add_argument("--object-image", help="image or .glb 3D model of the thing to draw instead of the video")
    r.add_argument("--caption", help="with --object: the line below it")
    r.add_argument("--real-code", action="store_true", help="show this app's own source in the code panel")
    r.add_argument("--video-start", type=float, default=0, help="with --song: where in the video the picture begins")
    r.add_argument("--lyrics", help="text or .lrc file")
    r.add_argument("--title", default="")
    r.add_argument("--artist", default="")
    r.add_argument("--handle")
    r.add_argument("--style", default="auto", help="preset name or auto")
    r.add_argument("--seed", type=int)
    r.add_argument("--pick", type=int, default=1, help="which suggested clip to use (1-3)")
    r.add_argument("--start", type=float, help="clip start in seconds, instead of a suggestion")
    r.add_argument("--length", type=float)
    r.add_argument("--lyrics-mode", choices=get_args(LyricsMode),
                   help="in_code, code_only (no lyrics) or full_ascii (the picture fills the screen)")
    r.add_argument("--tag", type=float, nargs=2, metavar=("X", "Y"),
                   help="where your handle sits: 0 0 = top left, 1 1 = bottom right")
    r.add_argument("--preview", action="store_true", help="only a quick 5 second preview")
    r.add_argument("--out")
    r.add_argument("--work", help="work folder (finished stages in it are reused)")
    r.add_argument("--keep", action="store_true", help="keep the source and stems afterwards")
    r.set_defaults(fn=cmd_render)

    d = sub.add_parser("demo", help="render a generated demo song")
    d.add_argument("--style", default="neon-pink-blue")
    d.add_argument("--seconds", type=float, default=80)
    d.add_argument("--out")
    d.set_defaults(fn=cmd_demo)

    sub.add_parser("styles", help="list the presets").set_defaults(fn=cmd_styles)
    sub.add_parser("doctor", help="check the installation").set_defaults(fn=cmd_doctor)
    sub.add_parser("worker", help="run the job worker").set_defaults(fn=cmd_worker)
    for name, fn, text in (("api", cmd_api, "run the web server"), ("up", cmd_up, "run web server and worker")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--host")
        s.add_argument("--port", type=int)
        s.add_argument("--reload", action="store_true")
        s.set_defaults(fn=fn)
    return p


def main() -> None:
    a = build_parser().parse_args()
    level = logging.INFO if a.verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    try:
        a.fn(a)
    except StudioError as e:
        sys.exit(f"\n  {e}")


if __name__ == "__main__":
    main()

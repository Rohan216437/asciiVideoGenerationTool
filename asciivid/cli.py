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

from . import styles
from .config import ROOT, get_config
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
    from .pipeline import Project, Request
    from .text import dashed, output_name

    cfg = get_config().model_copy(deep=True)
    if a.handle:
        cfg.brand.handle = a.handle
    is_url = a.source.startswith(("http://", "https://"))
    work = Path(a.work) if a.work else cfg.data / "cli" / (dashed(a.source)[-50:] or "job")
    source = a.source
    if not is_url:  # work on a copy: ingest moves its input
        original = Path(a.source).expanduser().resolve()
        if not original.is_file():
            raise StudioError(f"No such file: {original}")
        work.mkdir(parents=True, exist_ok=True)
        copy = work / f"upload{original.suffix}"
        if not any(work.glob("source.*")):
            shutil.copyfile(original, copy)
        source = str(copy)
    text = Path(a.lyrics).expanduser().read_text("utf-8") if a.lyrics else ""
    project = Project(work, cfg, Request(source, is_url, a.title, a.artist, text), _progress)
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
    name = a.style if a.style != "auto" else styles.choose(cfg.styles, [])[0]
    seed = a.seed if a.seed is not None else random.randrange(1 << 30)
    style = styles.resolve(name, seed)
    mode = a.lyrics_mode or cfg.code_panel.lyrics_mode
    out = Path(a.out) if a.out else cfg.data / "videos" / output_name(project.artist, project.title, name, date.today())
    kind = classify(project.words(), project.analysis(), cfg, start, end).reason
    print(f"  Rendering {start:.1f}s to {end:.1f}s ({kind}) in style {name}, seed {seed}")
    began = time.time()
    if a.preview:
        project.preview(start, end, style, mode, out, 5, 0.5)
    else:
        info = project.render(start, end, style, mode, out)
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
    for s in styles.presets().values():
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
    r.add_argument("--lyrics", help="text or .lrc file")
    r.add_argument("--title", default="")
    r.add_argument("--artist", default="")
    r.add_argument("--handle")
    r.add_argument("--style", default="auto", help="preset name or auto")
    r.add_argument("--seed", type=int)
    r.add_argument("--pick", type=int, default=1, help="which suggested clip to use (1-3)")
    r.add_argument("--start", type=float, help="clip start in seconds, instead of a suggestion")
    r.add_argument("--length", type=float)
    r.add_argument("--lyrics-mode", choices=["in_code", "code_only"])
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

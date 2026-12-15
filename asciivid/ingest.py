"""Stage 1: get the source video into the job folder, at a constant frame rate."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .errors import DownloadError, MediaError
from .media import MediaInfo, Progress, probe, quiet, run_ffmpeg


@dataclass
class Ingested:
    path: Path
    info: MediaInfo
    title: str
    artist: str


def check_url(url: str) -> str:
    url = url.strip()
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname or "." not in p.hostname:
        raise DownloadError("That does not look like a video link. Paste a full https:// address.")
    return url


def download(url: str, folder: Path, progress: Progress = quiet) -> tuple[Path, dict[str, Any]]:
    """Best quality up to 1080p with yt-dlp."""
    import yt_dlp

    def hook(d: dict[str, Any]) -> None:
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        if d["status"] == "downloading" and total:
            progress(min(0.98, d.get("downloaded_bytes", 0) / total), "Downloading")

    options: dict[str, Any] = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        "outtmpl": str(folder / "download.%(ext)s"), "merge_output_format": "mkv", "noplaylist": True,
        "quiet": True, "no_warnings": True, "noprogress": True, "progress_hooks": [hook],
        "retries": 5, "fragment_retries": 5,
    }
    runtimes = {n: {} for n in ("deno", "node") if shutil.which(n)}
    if runtimes:  # YouTube needs a JavaScript runtime
        options["js_runtimes"] = runtimes
    try:
        with yt_dlp.YoutubeDL(options) as y:
            info = y.extract_info(check_url(url), download=True)
    except yt_dlp.utils.DownloadError as e:
        reason = str(e).replace("ERROR: ", "").split("\n")[0]
        raise DownloadError(
            f"Download failed: {reason}. If the link plays in your browser, update yt-dlp "
            "(pip install -U 'yt-dlp[default]') or upload the file instead."
        ) from None
    files = [p for p in folder.glob("download.*") if p.suffix not in (".part", ".ytdl")]
    if not files:
        raise DownloadError("The download finished without a video file. Try uploading the file instead.")
    return max(files, key=lambda p: p.stat().st_size), info or {}


def split_title(text: str) -> tuple[str, str]:
    """'Artist - Title (Official Video)' -> (artist, title)."""
    import re

    noise = r"official|video|audio|lyrics?|visuali[sz]er|remaster(ed)?|hd|hq|4k|mv|m/v|full song|clip"
    clean = re.sub(rf"[\(\[][^\)\]]*\b({noise})\b[^\)\]]*[\)\]]", "", text, flags=re.I)
    clean = re.split(r"\s+\|\s+", clean)[0].strip(" -–—|")
    parts = re.split(r"\s+[-–—]\s+", clean, maxsplit=1)
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else ("", clean)


def ingest(source: str | Path, folder: Path, is_url: bool, progress: Progress = quiet) -> Ingested:
    folder.mkdir(parents=True, exist_ok=True)
    title = artist = ""
    if is_url:
        raw, meta = download(str(source), folder, progress)
        title, artist = meta.get("track") or "", meta.get("artist") or ""
        if not title:
            artist, title = split_title(meta.get("title") or "")
            artist = artist or (meta.get("uploader") or "").removesuffix(" - Topic").removesuffix("VEVO").strip()
    else:
        raw = Path(source)
        if not raw.exists():
            raise MediaError("The uploaded file is missing. Upload it again.")
    info = probe(raw)
    if not info.has_audio:
        raise MediaError("This video has no sound, so there is no song to work with.")
    if info.duration < 5:
        raise MediaError("This video is shorter than 5 seconds.")
    title, artist = title or info.title, artist or info.artist

    final = folder / f"source{raw.suffix.lower() or '.mp4'}"
    if info.variable_fps or info.rotated or not info.square_pixels:
        # render code assumes constant fps, upright and square pixels
        final = folder / "source.mp4"
        fps = min(60, round(float(info.fps)) or 30)
        tmp = folder / "constant.mp4"
        run_ffmpeg(
            ["-i", raw, "-vf", f"fps={fps},scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "16", "-c:a", "copy", tmp] if raw.suffix.lower() in (".mp4", ".mov", ".m4v")
            else ["-i", raw, "-vf", f"fps={fps},scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1", "-c:v", "libx264",
                  "-preset", "veryfast", "-crf", "16", "-c:a", "aac", "-b:a", "256k", tmp],
            "Converting to a constant frame rate", info.duration, progress,
        )
        raw.unlink(missing_ok=True)
        tmp.replace(final)
        info = probe(final)
    elif raw != final:
        raw.replace(final)
    return Ingested(final, info, title, artist)

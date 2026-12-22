"""What the sync editor needs to line a video up with a separate song: a light copy of it and its cuts."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .media import Progress, quiet, run_ffmpeg

FPS = 30


def browser_copy(video: Path, out: Path, duration: float, progress: Progress = quiet) -> None:
    """Small, silent and playable in every browser. Keyframes twice a second make jumping around quick."""
    tmp = out.with_suffix(".part.mp4")
    run_ffmpeg(
        ["-i", video, "-an", "-sn", "-vf", f"fps={FPS},scale=-2:'min(360,ih)'", "-c:v", "libx264", "-preset",
         "ultrafast", "-crf", "28", "-g", str(FPS // 2), "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
        "Preparing the video for the sync editor", duration, progress,
    )
    tmp.replace(out)


def find_cuts(video: Path, min_gap: float = 0.25) -> list[float]:
    """Seconds at which one shot ends and the next begins.

    A cut is a single jump between two frames, clearly larger than everything around it. Fast motion, flashes and
    strobes come with several such jumps and do not count.
    """
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    last, jumps = None, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        small = cv2.resize(img, (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)
        jumps.append(0.0 if last is None else float(np.abs(small - last).mean()))
        last = small
    cap.release()
    d = np.array(jumps)
    cuts: list[float] = []
    for i in np.flatnonzero(d > 12):
        around = np.concatenate([d[max(0, i - 8) : i], d[i + 1 : i + 9]])
        if len(around) and d[i] > 3 * np.median(around) + 8 and d[i] > 1.5 * around.max():
            t = float(i / fps)
            if not cuts or t - cuts[-1] >= min_gap:
                cuts.append(round(t, 3))
    return cuts

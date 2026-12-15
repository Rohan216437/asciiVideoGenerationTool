"""The worker process: runs queued jobs, each in its own child process, and refreshes insights."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from sqlmodel import select

from .config import load_config
from .db import Job, Video, now, session
from .jobs import VIDEO_JOBS, Runner, claim

log = logging.getLogger(__name__)
STALE = "The app was closed while this was running. Press retry to continue where it stopped."


def heartbeat_file() -> Path:
    return load_config().data / "worker.alive"


def is_alive() -> bool:
    """True if a worker showed up in the last seconds. The web page warns when none does."""
    try:
        return time.time() - heartbeat_file().stat().st_mtime < 15
    except OSError:
        return False


def recover() -> None:
    """Jobs left over from a crash or shutdown: previews are dropped, real work can be retried."""
    with session() as s:
        for job in s.exec(select(Job).where(Job.status == "running")):
            job.status, job.error, job.finished_at = "failed", STALE, now()
            video = s.get(Video, job.video_id)
            if video and job.kind in VIDEO_JOBS:
                video.status, video.error = "failed", STALE
                s.add(video)
            s.add(job)
        s.commit()


def _spawn(job_id: int) -> subprocess.Popen[bytes]:
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    return subprocess.Popen([sys.executable, "-m", "asciivid.worker", "--job", str(job_id)], **flags)


def _kill(p: subprocess.Popen[bytes]) -> None:
    """Stop a job together with the ffmpeg processes it started."""
    if p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        p.wait(5)
    except subprocess.TimeoutExpired:
        p.kill()


def _tick(running: dict[int, subprocess.Popen[bytes]]) -> None:
    with session() as s:
        for job_id, p in list(running.items()):
            job = s.get(Job, job_id)
            if p.poll() is None:
                if job is None or job.status == "cancelled":  # cancelled or deleted in the UI
                    _kill(p)
                    del running[job_id]
                continue
            del running[job_id]
            if job and job.status == "running":  # the child died without reporting back
                job.status, job.finished_at = "failed", now()
                job.error = "The job stopped unexpectedly. It may have run out of memory; press retry to try again."
                video = s.get(Video, job.video_id)
                if video and job.kind in VIDEO_JOBS:
                    video.status, video.error = "failed", job.error
                    s.add(video)
                s.add(job)
                s.commit()
        while len(running) < load_config().worker.concurrency:
            job = claim(s)
            if not job or job.id is None:
                break
            log.info("job %s: %s for video %s", job.id, job.kind, job.video_id)
            running[job.id] = _spawn(job.id)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its request log would contain access tokens
    recover()
    cfg = load_config()
    scheduler = None
    if cfg.insights.enabled:
        from .insights.scheduler import start

        scheduler = start()
    stop = False

    def _stop(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.info("worker ready")
    running: dict[int, subprocess.Popen[bytes]] = {}
    try:
        while not stop:
            try:
                heartbeat_file().touch()
                _tick(running)
            except Exception:
                log.exception("worker loop problem, continuing")
            time.sleep(cfg.worker.poll_seconds)
    finally:
        for p in running.values():
            _kill(p)
        recover()
        heartbeat_file().unlink(missing_ok=True)
        if scheduler:
            scheduler.shutdown(wait=False)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--job":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        Runner(int(sys.argv[2])).run()
    else:
        main()

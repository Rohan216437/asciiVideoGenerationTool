"""Periodic refresh, run inside the worker process."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from apscheduler.schedulers.background import BackgroundScheduler

from ..db import session
from . import service

log = logging.getLogger(__name__)


def _refresh() -> None:
    with session() as s:
        n = service.refresh_due(s)
        if n:
            log.info("refreshed insights of %d videos", n)


def _keep_alive() -> None:
    with session() as s:
        service.keep_alive(s)


def start() -> BackgroundScheduler:
    """Checks often and refreshes only what is due, so a laptop that slept catches up on waking."""
    sched = BackgroundScheduler(job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 3600})
    soon = datetime.now() + timedelta(seconds=20)
    sched.add_job(_refresh, "interval", minutes=10, next_run_time=soon)
    sched.add_job(_keep_alive, "interval", hours=12, next_run_time=soon)
    sched.start()
    return sched

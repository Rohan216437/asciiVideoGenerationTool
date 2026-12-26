"""Google Gemini over its REST API, with GEMINI_API_KEY from .env. Answers come back as JSON shaped by a schema."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
BUSY = {429, 500, 503}  # often one model is overloaded (or silent) while another answers


def ask(prompt: str, schema: dict[str, Any], models: list[str], timeout: float = 40) -> Any:
    """The parsed JSON answer of the first model in `models` that is not busy. `timeout` is per model."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Put GEMINI_API_KEY in .env and restart the app.")
    for i, model in enumerate(models):
        last = i == len(models) - 1
        try:
            r = httpx.post(URL.format(model), headers={"x-goog-api-key": key}, timeout=timeout, json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema}})
        except httpx.TimeoutException:
            if last:
                raise
            continue
        if r.status_code in BUSY and not last:
            continue
        r.raise_for_status()
        return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
    raise AssertionError("unreachable")

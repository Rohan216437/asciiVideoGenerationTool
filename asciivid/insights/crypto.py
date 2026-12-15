"""Tokens are encrypted before they reach the database. The key lives in .env."""

from __future__ import annotations

import json
import os
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from ..config import ROOT
from ..errors import TokenExpired


def _key() -> bytes:
    key = os.environ.get("FERNET_KEY", "").strip()
    if key:
        return key.encode()
    key = Fernet.generate_key().decode()
    path = ROOT / ".env"
    lines = path.read_text("utf-8").splitlines() if path.exists() else []
    lines = [x for x in lines if not x.startswith("FERNET_KEY=")] + [f"FERNET_KEY={key}"]
    path.write_text("\n".join(lines) + "\n", "utf-8")
    if os.name != "nt":
        path.chmod(0o600)
    os.environ["FERNET_KEY"] = key
    return key.encode()


def encrypt(data: dict[str, Any]) -> str:
    return Fernet(_key()).encrypt(json.dumps(data).encode()).decode()


def decrypt(token: str) -> dict[str, Any]:
    from dotenv import dotenv_values

    # another process may have created the key after this one started
    if not os.environ.get("FERNET_KEY"):
        os.environ["FERNET_KEY"] = dotenv_values(ROOT / ".env").get("FERNET_KEY") or ""
    try:
        return json.loads(Fernet(_key()).decrypt(token.encode()))
    except (InvalidToken, ValueError):
        raise TokenExpired("The saved login can no longer be read (FERNET_KEY changed). Connect again.") from None

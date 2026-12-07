"""Persistent Chat & thinking backend selection (local Hikari LLM vs attached subscription)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from contextlib import suppress
from pathlib import Path

from api.pydantic_models.model_store import ChatBackendConfig
from pydantic import ValidationError

log = logging.getLogger(__name__)
CHAT_BACKEND_FILENAME = "chat-backend.json"


def _backend_path() -> Path | None:
    raw = os.environ.get("HIKARI_MODEL_DIR", "").strip()
    if not raw:
        return None
    return Path(raw) / CHAT_BACKEND_FILENAME


def load_chat_backend() -> ChatBackendConfig:
    path = _backend_path()
    if path is None or not path.is_file():
        return ChatBackendConfig()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return ChatBackendConfig.model_validate(data)
    except (OSError, json.JSONDecodeError, ValidationError):
        log.warning("Ignoring invalid %s; falling back to local mode", path)
        return ChatBackendConfig()


def save_chat_backend(config: ChatBackendConfig) -> ChatBackendConfig:
    validated = ChatBackendConfig.model_validate(config.model_dump())
    path = _backend_path()
    if path is None:
        return validated
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = validated.model_dump_json(indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=".chat-backend.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink()
        raise
    return validated

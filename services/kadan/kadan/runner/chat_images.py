"""Load and normalize chat image attachments into Hikari vision data URLs."""

from __future__ import annotations

import base64
import hashlib
import logging
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
from PIL import Image, UnidentifiedImageError

from ..api.config import ServiceError
from ..api.pydantic_models.agent_runs import RunMessage, TranscriptEntry
from ..api.pydantic_models.routines import RoutineMessageEntry, RoutineTranscriptEntry

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

# Matches Hikari's /v1/chat/completions image validation bounds.
MAX_CHAT_IMAGE_BYTES = 20 * 1024 * 1024
MAX_CHAT_IMAGE_PIXELS = 16_777_216
MAX_CHAT_IMAGES_PER_MESSAGE = 16
MAX_CHAT_IMAGES_PER_CONTEXT = 8
_ASSET_FETCH_TIMEOUT = 30.0


def normalize_chat_image_bytes(raw: bytes) -> str | None:
    """Validate raster image bytes and return a PNG data URL, or None if unsupported."""
    if not raw or len(raw) > MAX_CHAT_IMAGE_BYTES:
        return None
    try:
        with Image.open(BytesIO(raw)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or width * height > MAX_CHAT_IMAGE_PIXELS:
                return None
            fmt = (img.format or "").upper()
            img.load()
            if fmt == "PNG":
                png_bytes = raw
            else:
                converted = (
                    img.convert("RGBA")
                    if img.mode in ("RGBA", "LA", "PA")
                    or (img.mode == "P" and "transparency" in img.info)
                    else img.convert("RGB")
                )
                buf = BytesIO()
                converted.save(buf, format="PNG")
                png_bytes = buf.getvalue()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None
    if not png_bytes or len(png_bytes) > MAX_CHAT_IMAGE_BYTES:
        return None
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _select_user_image_candidates(
    transcript: Sequence[TranscriptEntry | RoutineTranscriptEntry],
) -> list[UUID]:
    """Select attachment IDs from user messages, newest first, bounded per message."""
    ordered: list[UUID] = []
    seen: set[UUID] = set()
    for item in reversed(transcript):
        if not isinstance(item, (RunMessage, RoutineMessageEntry)):
            continue
        if item.role != "user" or not item.attachment_ids:
            continue
        for asset_id in item.attachment_ids[:MAX_CHAT_IMAGES_PER_MESSAGE]:
            if asset_id not in seen:
                seen.add(asset_id)
                ordered.append(asset_id)
    return ordered


async def _fetch_chat_image_data_url(
    services: LocalServices, agent_key: str, asset_id: UUID
) -> str | None:
    client = getattr(services, "client", None)
    settings = getattr(services, "settings", None)
    if client is None or settings is None or not getattr(settings, "tsuchi_url", None):
        return None
    try:
        meta = await services.json_request(
            "Tsuchi", "GET", f"/api/agents/{agent_key}/assets/{asset_id}"
        )
    except ServiceError as error:
        logger.debug(
            "Skipping chat attachment metadata lookup for %s/%s: %s",
            agent_key,
            asset_id,
            error,
        )
        return None
    if not isinstance(meta, dict):
        return None
    if (
        meta.get("id") != str(asset_id)
        or meta.get("agent_key") != agent_key
        or meta.get("deleted_at") is not None
        or meta.get("is_image") is not True
    ):
        return None
    size_bytes = meta.get("size_bytes")
    if (
        isinstance(size_bytes, bool)
        or not isinstance(size_bytes, int)
        or size_bytes <= 0
        or size_bytes > MAX_CHAT_IMAGE_BYTES
    ):
        return None

    headers = services.auth_headers() if hasattr(services, "auth_headers") else {}
    try:
        response = await client.get(
            settings.tsuchi_url + f"/api/agents/{agent_key}/assets/{asset_id}/content",
            headers=headers,
            timeout=_ASSET_FETCH_TIMEOUT,
        )
    except httpx.HTTPError as error:
        logger.warning(
            "Could not download chat image attachment %s/%s: %s",
            agent_key,
            asset_id,
            error,
        )
        return None
    if not response.is_success:
        logger.debug(
            "Chat image attachment download returned HTTP %s for %s/%s",
            response.status_code,
            agent_key,
            asset_id,
        )
        return None
    raw = response.content
    if not raw or len(raw) > MAX_CHAT_IMAGE_BYTES:
        return None
    expected_sha = meta.get("sha256")
    if (
        isinstance(expected_sha, str)
        and len(expected_sha) == 64
        and hashlib.sha256(raw).hexdigest() != expected_sha
    ):
        logger.warning(
            "Chat image attachment digest mismatch for %s/%s; skipping",
            agent_key,
            asset_id,
        )
        return None
    return normalize_chat_image_bytes(raw)


async def load_transcript_image_attachments(
    services: LocalServices,
    agent_key: str,
    transcript: Sequence[TranscriptEntry | RoutineTranscriptEntry],
    *,
    cache: dict[UUID, str | None] | None = None,
) -> dict[UUID, str]:
    """Resolve up to MAX_CHAT_IMAGES_PER_CONTEXT recent user image attachments."""
    candidates = _select_user_image_candidates(transcript)
    if not candidates:
        return {}
    resolved: dict[UUID, str] = {}
    for asset_id in candidates:
        if len(resolved) >= MAX_CHAT_IMAGES_PER_CONTEXT:
            break
        if cache is not None and asset_id in cache:
            data_url = cache[asset_id]
        else:
            data_url = await _fetch_chat_image_data_url(services, agent_key, asset_id)
            if cache is not None:
                cache[asset_id] = data_url
        if data_url:
            resolved[asset_id] = data_url
    return resolved


def user_message_content(
    text: str,
    attachment_ids: Sequence[UUID],
    image_data_urls: Mapping[UUID, str] | None,
) -> str | list[dict]:
    """Build plain text or ordered text + image_url content parts for a user turn."""
    if not attachment_ids or not image_data_urls:
        return text
    urls: list[str] = []
    for asset_id in attachment_ids:
        data_url = image_data_urls.get(asset_id)
        if data_url:
            urls.append(data_url)
            if len(urls) >= MAX_CHAT_IMAGES_PER_MESSAGE:
                break
    if not urls:
        return text
    return [
        {"type": "text", "text": text},
        *({"type": "image_url", "image_url": {"url": url}} for url in urls),
    ]

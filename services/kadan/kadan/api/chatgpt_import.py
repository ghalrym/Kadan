"""ChatGPT export streaming staging, lazy inspection, Tsuchi client, and deterministic importers.

Handles:
1. Uniform streaming `.zip` upload/staging to disk (zero multi-GB RAM buffering, host & remote parity)
   with automatic cleanup when import jobs reach a terminal state.
2. Lazy `.zip` inspection across all 5 categories (`dot_chat`, `regular_chat`, `spaces_pages`,
   `images_library`, `sites`) and `group_chats.json` room enumeration for the Dot room picker.
3. Deterministic idempotent importers for:
   - Images & library files (`library_files.json` + `conversation_asset_file_names.json` + `.dat`)
   - Space (`spaces/` + `pages/` + `granola_presentation` Yjs slide decks)
   - Regular Chat (`conversations-*.json` active `current_node` branches)
   - Sites (`sites/` metadata + `.bundle` / static extraction with zero hooks/code execution)
4. Clean modular hooks for `services/kadan/kadan/runner/` (#773) to plug in LLM folder naming,
   Dot Chat attribution/replay, and full-corpus Memory v2 learning.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import json
import mimetypes
import os
import posixpath
import re
import stat
import subprocess
import tempfile
import time
import zipfile
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import UploadFile
from pydantic import JsonValue, ValidationError

from .asset_uploads import upload_asset_stream, upload_filename
from .config import ServiceError, Settings
from .pydantic_models.assets import Asset
from .pydantic_models.chatgpt_import import (
    CHATGPT_IMPORT_CATEGORY_ORDER,
    ChatGptArchiveInspection,
    ChatGptCategoryInspection,
    ChatGptDotRoomCandidate,
    ChatGptImportCategory,
    ChatGptImportCategoryProgress,
    ChatGptImportCategorySummary,
    ChatGptImportJob,
    ChatGptImportJobCreate,
    ChatGptImportJobStatus,
    ChatGptImportJobUpdate,
    ChatGptImportLedgerBulkUpsertRequest,
    ChatGptImportLedgerBulkUpsertResponse,
    ChatGptImportLedgerEntry,
    ChatGptImportLedgerEntryInput,
    ChatGptImportLedgerKey,
    ChatGptImportLedgerLookupRequest,
    ChatGptImportLedgerLookupResponse,
    ChatGptImportSummary,
)
from .pydantic_models.regular_chat import (
    RegularChatMessageImportRequest,
    RegularChatMessageInput,
    RegularChatThreadCreate,
)
from .pydantic_models.resources import Slide
from .pydantic_models.sites import SiteCreate, SiteFileInput
from .regular_chat_client import suggest_fallback_title
from .sites import (
    DETERMINISTIC_WEB_MIME_TYPES,
    validate_site_file_path,
)
from .yjs_decoder import YjsDecodeError, decode_yjs_update, encode_yjs_map_update

if TYPE_CHECKING:
    from .services import LocalServices

__all__ = [
    "LEDGER_LIBRARY_DIRECTORY",
    "LEDGER_LIBRARY_FILE",
    "LEDGER_REGULAR_CHAT_MESSAGE",
    "LEDGER_REGULAR_CHAT_THREAD",
    "LEDGER_SITE",
    "LEDGER_SPACE_DECK",
    "LEDGER_SPACE_PAGE",
    "LEDGER_SPACE_ROOT",
    "PERSONAL_ROOT_DIRECTORY_ID",
    "CategoryImportOutcome",
    "ChatGptArchiveIndex",
    "ChatGptArchiveInspector",
    "ChatGptDeterministicImporter",
    "ChatGptImportClient",
    "ChatGptZipStaging",
    "DeterministicImportResult",
    "ExtractedChatMessage",
    "ExtractedChatThread",
    "FolderNamer",
    "SiteBundleSecurityError",
    "SpaceForest",
    "SpaceNode",
    "StagedChatGptArchive",
    "YjsDecodeError",
    "build_space_tree",
    "decode_yjs_update",
    "default_library_folder_namer",
    "encode_yjs_map_update",
    "extract_conversation_branch",
    "extract_git_bundle_files",
    "extract_granola_presentation_slides",
    "extract_space_internal_links",
    "iter_json_array_stream",
    "parse_group_chats_rooms",
    "parse_library_file_id",
    "resolve_library_file_references",
    "rewrite_space_markdown_links",
    "sanitize_site_slug",
]

# ── Constants ─────────────────────────────────────────────────────────────────

LEDGER_LIBRARY_FILE = "library_file"
LEDGER_LIBRARY_DIRECTORY = "library_directory"
LEDGER_SPACE_PAGE = "space_page"
LEDGER_SPACE_DECK = "space_deck"
LEDGER_SPACE_ROOT = "space_root"
LEDGER_REGULAR_CHAT_THREAD = "regular_chat_thread"
LEDGER_REGULAR_CHAT_MESSAGE = "regular_chat_message"
LEDGER_SITE = "site"

PERSONAL_ROOT_DIRECTORY_ID = "personal-root:v1"

ZIP_SIGNATURES: tuple[bytes, ...] = (
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"PK\x07\x08",
)
STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB chunks for streaming multi-GB .zip files
SPOOL_MAX_BYTES = 1024 * 1024  # Roll individual extracted assets to disk above 1 MiB
LEDGER_BATCH_SIZE = 2000  # Safely under Tsuchi's 5000-entry max
REGULAR_CHAT_BATCH_SIZE = 500  # Matches Tsuchi's RegularChatMessageImportRequest limit
MAX_PAGE_MARKDOWN_LENGTH = 2_000_000
MAX_MESSAGE_CONTENT_LENGTH = 1_000_000
MAX_SLIDES_PER_DECK = 100
MAX_SLIDE_TITLE_LENGTH = 2000
MAX_SLIDE_TEXT_LENGTH = 100_000
MAX_SITE_FILE_BYTES = 10 * 1024 * 1024
MAX_SITE_TOTAL_BYTES = 50 * 1024 * 1024
MAX_SITE_FILE_COUNT = 500
MAX_SUMMARY_WARNINGS = 500
MAX_UNRESOLVED_ASSETS = 2000
GIT_SUBPROCESS_TIMEOUT_SECONDS = 60

_AGENT_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_CONVERSATIONS_FILE_RE = re.compile(r"^conversations(?:-\d+)?\.json$", re.IGNORECASE)
_MEDIA_EXT_RE = re.compile(
    r"\.(dat|png|jpe?g|webp|gif|pdf|mp4|mov|mp3|wav|ogg|svg|csv|txt|docx?|xlsx?|pptx?|zip)$",
    re.IGNORECASE,
)
_SPACE_LINK_RE = re.compile(
    r"https?://(?:chatgpt\.com|chat\.openai\.com)/space/(?P<page_id>[A-Za-z0-9_-]+)(?:[?#][^\s)\]>]*)?",
    re.IGNORECASE,
)
_MARKDOWN_LINK_RE = re.compile(r"(?P<bang>!?)\[(?P<label>[^\]]*)\]\((?P<url>[^)\s]+)\)")
_LIBRARY_REF_SCHEME_RE = re.compile(
    r"^(?:library-file:|file-service://|sediment://)(?P<token>.+)$",
    re.IGNORECASE,
)
_PRIVATE_USE_MARKER_RE = re.compile(r"\ue200[^\ue201]*\ue201|\ue202")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_RESERVED_TOP_DIRS = frozenset(
    {"pages", "spaces", "sites", "dalle-generations", "files"}
)

_MIME_TO_EXTENSION: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/svg+xml": ".svg",
    "image/avif": ".avif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "text/html": ".html",
    "text/css": ".css",
    "application/json": ".json",
    "application/javascript": ".js",
    "application/zip": ".zip",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
}

_BACKLINK_EXACT_LABELS = frozenset(
    {"home", "back", "index", "top", "up", "return", "root", "main", "start"}
)
_BACKLINK_PREFIXES = ("back to ", "return to ", "go back to ")

_IGNORED_CHAT_CONTENT_TYPES = frozenset(
    {
        "thoughts",
        "reasoning_recap",
        "tether_browsing_display",
        "tether_quote",
        "system_error",
        "model_editable_context",
        "user_editable_context",
        "super_widget",
        "sonic_webpage",
        "app_pairing_content",
        "computer_output",
    }
)

_TEXT_SITE_EXTENSIONS = frozenset(
    {
        ".html",
        ".htm",
        ".css",
        ".js",
        ".mjs",
        ".cjs",
        ".json",
        ".webmanifest",
        ".map",
        ".svg",
        ".txt",
        ".md",
        ".csv",
        ".xml",
    }
)

FolderNamer = Callable[[str, list[str]], str | Awaitable[str]]
ProgressCallback = Callable[
    [ChatGptImportCategory, ChatGptImportCategoryProgress], Awaitable[None] | None
]


class SiteBundleSecurityError(ServiceError):
    """Raised when a ChatGPT site bundle contains symlinks or unsafe path traversal."""

    def __init__(self, message: str) -> None:
        super().__init__(message, 422, "unsafe_site_bundle")


# ── Timestamp & Small Utility Helpers ─────────────────────────────────────────


def _parse_timestamp(value: Any) -> datetime | None:
    """Parse an epoch float/int or ISO-8601 timestamp into an aware UTC datetime."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)):
        try:
            numeric = float(value)
            # Handle millisecond epochs cleanly.
            if numeric > 1e12:
                numeric /= 1000.0
            if numeric < 0 or numeric > 4_102_444_800:  # Year 2100 sanity guard
                return None
            return datetime.fromtimestamp(numeric, tz=UTC)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            numeric = float(text)
            return _parse_timestamp(numeric)
        except ValueError:
            pass
        try:
            normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
            parsed = datetime.fromisoformat(normalized)
            return (
                parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
            )
        except ValueError:
            return None
    return None


def _plural(count: int, singular: str, plural_word: str | None = None) -> str:
    word = singular if count == 1 else (plural_word or f"{singular}s")
    return f"{count:,} {word}"


def _truncate(text: str, max_length: int) -> str:
    if len(text) <= max_length:
        return text
    if max_length <= 1:
        return text[:max_length]
    return text[: max_length - 1].rstrip() + "…"


def _clean_title(raw: Any, fallback: str, *, max_length: int = 500) -> str:
    if isinstance(raw, str):
        cleaned = " ".join(raw.split()).strip()
        if cleaned:
            return cleaned[:max_length]
    return fallback[:max_length]


def _normalize_page_key(raw: str) -> str:
    """Normalize a ChatGPT Space page identifier for deterministic graph matching."""
    cleaned = raw.strip().strip("/")
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    return cleaned


def _page_key_variants(page_id: str) -> tuple[str, ...]:
    norm = _normalize_page_key(page_id)
    variants = [norm]
    if norm.startswith("page_"):
        variants.append(norm[len("page_") :])
    else:
        variants.append(f"page_{norm}")
    return tuple(dict.fromkeys(v for v in variants if v))


def _is_safe_archive_relative_path(raw_name: str) -> bool:
    """Return False if a raw ZIP member name attempts traversal or uses drive letters."""
    if not raw_name or "\x00" in raw_name:
        return False
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        return False
    segments = [seg for seg in normalized.split("/") if seg]
    return not any(seg in {".", ".."} for seg in segments)


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    """Detect POSIX symlinks recorded in a ZipInfo external_attr field."""
    unix_mode = info.external_attr >> 16
    return bool(unix_mode and stat.S_ISLNK(unix_mode))


def _ensure_extension(filename: str, mime_type: str | None) -> str:
    """Ensure a restored filename has an appropriate extension based on MIME type."""
    cleaned = upload_filename(filename)
    stem, ext = posixpath.splitext(cleaned)
    if ext and ext.lower() != ".dat":
        return cleaned
    if mime_type:
        base_mime = mime_type.split(";", 1)[0].strip().lower()
        guessed_ext = _MIME_TO_EXTENSION.get(base_mime) or mimetypes.guess_extension(
            base_mime, strict=False
        )
        if guessed_ext:
            if guessed_ext == ".jpe":
                guessed_ext = ".jpg"
            base_name = stem if ext.lower() == ".dat" and stem else cleaned
            return upload_filename(f"{base_name}{guessed_ext}")
    return cleaned


def _deterministic_asset_id(agent_key: str, source_id: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"kadan:chatgpt-import:{agent_key}:asset:{source_id}")


def _deterministic_slide_id(page_source_id: str, slide_key: str, index: int) -> UUID:
    return uuid5(
        NAMESPACE_URL,
        f"kadan:chatgpt-import:slide:{page_source_id}:{index}:{slide_key}",
    )


def _append_capped(target: list[str], message: str, limit: int) -> None:
    if len(target) < limit and message and message not in target:
        target.append(message)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


# ── Streaming JSON Array Reader ───────────────────────────────────────────────


def iter_json_array_stream(
    stream: io.TextIOBase, *, chunk_size: int = 256 * 1024
) -> Iterator[Any]:
    """Incrementally yield items from a top-level JSON array without loading the whole file."""
    decoder = json.JSONDecoder()
    buf = ""
    pos = 0
    eof = False

    def fill() -> bool:
        nonlocal buf, pos, eof
        if eof:
            return False
        if pos > 0:
            buf = buf[pos:]
            pos = 0
        chunk = stream.read(chunk_size)
        if not chunk:
            eof = True
            return False
        buf += chunk
        return True

    def skip_ws() -> None:
        nonlocal pos
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n":
                pos += 1
            if pos < len(buf):
                return
            if not fill():
                return

    skip_ws()
    if pos >= len(buf):
        return
    if buf[pos] != "[":
        # Fallback for small object-wrapped JSON files (e.g. {"conversations": [...]})
        rest = buf[pos:] + stream.read()
        data = json.loads(rest)
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            for key in ("conversations", "items", "data"):
                items = data.get(key)
                if isinstance(items, list):
                    yield from items
                    return
        return

    pos += 1  # consume '['
    while True:
        skip_ws()
        if pos >= len(buf):
            return
        if buf[pos] == "]":
            return
        if buf[pos] == ",":
            pos += 1
            continue
        while True:
            try:
                item, end_idx = decoder.raw_decode(buf, pos)
                pos = end_idx
                yield item
                break
            except json.JSONDecodeError:
                if not fill():
                    raise


# ── Uniform Streaming .zip Staging ────────────────────────────────────────────


@dataclass(frozen=True)
class StagedChatGptArchive:
    upload_id: UUID
    agent_key: str
    filename: str
    size_bytes: int
    sha256: str
    path: Path
    meta_path: Path
    created_at: datetime


class ChatGptZipStaging:
    """Manages chunk-streamed `.zip` uploads on disk identically on host and remote machines."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> ChatGptZipStaging:
        configured = settings.chatgpt_import_staging_dir if settings else None
        if configured and configured.strip():
            root = Path(configured.strip()).expanduser()
        else:
            root = Path(tempfile.gettempdir()) / "kadan-chatgpt-imports"
        return cls(root)

    def _agent_dir(self, agent_key: str) -> Path:
        if not _AGENT_KEY_RE.fullmatch(agent_key):
            raise ServiceError("Invalid agent key.", 422, "invalid_agent_key")
        agent_dir = (self.base_dir / agent_key).resolve()
        if not agent_dir.is_relative_to(self.base_dir):
            raise ServiceError("Invalid staging location.", 400, "invalid_path")
        return agent_dir

    def _paths_for(self, agent_key: str, upload_id: UUID) -> tuple[Path, Path]:
        agent_dir = self._agent_dir(agent_key)
        uid = str(UUID(str(upload_id)))
        zip_path = (agent_dir / f"{uid}.zip").resolve()
        meta_path = (agent_dir / f"{uid}.meta.json").resolve()
        if not zip_path.is_relative_to(agent_dir) or not meta_path.is_relative_to(
            agent_dir
        ):
            raise ServiceError("Invalid staging path.", 400, "invalid_path")
        return zip_path, meta_path

    def is_managed_path(self, candidate: str | Path | None) -> bool:
        if not candidate:
            return False
        try:
            resolved = Path(candidate).resolve()
        except (OSError, ValueError):
            return False
        return resolved.is_relative_to(self.base_dir) and resolved != self.base_dir

    async def stage_upload(
        self,
        agent_key: str,
        upload: UploadFile,
        *,
        upload_id: UUID | None = None,
    ) -> StagedChatGptArchive:
        """Stream an UploadFile directly to staged disk storage in 1 MiB chunks."""
        resolved_id = upload_id or uuid4()
        safe_name = upload_filename(upload.filename or "chatgpt-export.zip")
        if not safe_name.lower().endswith(".zip"):
            raise ServiceError(
                "Please choose a ChatGPT export .zip file.", 422, "invalid_zip"
            )

        agent_dir = self._agent_dir(agent_key)
        agent_dir.mkdir(parents=True, exist_ok=True)
        zip_path, meta_path = self._paths_for(agent_key, resolved_id)
        part_path = agent_dir / f"{resolved_id}.zip.part"

        digest = hashlib.sha256()
        total_bytes = 0
        header_buf = bytearray()

        try:
            with part_path.open("wb") as output:
                while chunk := await upload.read(STREAM_CHUNK_BYTES):
                    if len(header_buf) < 4:
                        needed = 4 - len(header_buf)
                        header_buf.extend(chunk[:needed])
                        if (
                            len(header_buf) == 4
                            and bytes(header_buf) not in ZIP_SIGNATURES
                        ):
                            raise ServiceError(
                                "That file doesn't look like a valid ChatGPT export .zip archive.",
                                422,
                                "invalid_zip",
                            )
                    total_bytes += len(chunk)
                    digest.update(chunk)
                    await asyncio.to_thread(output.write, chunk)
                await asyncio.to_thread(output.flush)

            if total_bytes == 0:
                raise ServiceError(
                    "That zip file is empty. Please choose your ChatGPT export .zip file.",
                    422,
                    "empty_zip",
                )
            if len(header_buf) < 4 or bytes(header_buf) not in ZIP_SIGNATURES:
                raise ServiceError(
                    "That file doesn't look like a valid ChatGPT export .zip archive.",
                    422,
                    "invalid_zip",
                )

            # Verify ZIP central directory lazily without decompressing member payloads.
            def _verify_central_dir(target: Path) -> None:
                try:
                    with zipfile.ZipFile(target, "r") as zf:
                        zf.infolist()
                except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError) as err:
                    raise ServiceError(
                        "Kadan couldn't open that zip archive. Make sure the download finished completely and try again.",
                        422,
                        "invalid_zip",
                    ) from err

            await asyncio.to_thread(_verify_central_dir, part_path)
            os.replace(part_path, zip_path)
            created_at = datetime.now(UTC)
            meta_payload = {
                "upload_id": str(resolved_id),
                "agent_key": agent_key,
                "filename": safe_name,
                "size_bytes": total_bytes,
                "sha256": digest.hexdigest(),
                "created_at": created_at.isoformat(),
            }
            meta_part = agent_dir / f"{resolved_id}.meta.json.part"
            meta_part.write_text(
                json.dumps(meta_payload, ensure_ascii=False), encoding="utf-8"
            )
            os.replace(meta_part, meta_path)
            return StagedChatGptArchive(
                upload_id=resolved_id,
                agent_key=agent_key,
                filename=safe_name,
                size_bytes=total_bytes,
                sha256=digest.hexdigest(),
                path=zip_path,
                meta_path=meta_path,
                created_at=created_at,
            )
        except Exception:
            self._unlink_quiet(part_path)
            self._unlink_quiet(zip_path)
            self._unlink_quiet(meta_path)
            raise

    def resolve_staged_zip(
        self, agent_key: str, upload_id: UUID
    ) -> StagedChatGptArchive:
        """Resolve an existing staged upload for an agent strictly inside staging."""
        zip_path, meta_path = self._paths_for(agent_key, upload_id)
        if not zip_path.is_file():
            raise ServiceError(
                "That uploaded export is no longer available. Please upload your ChatGPT .zip file again.",
                404,
                "staged_upload_not_found",
            )
        filename = f"{upload_id}.zip"
        sha256 = ""
        size_bytes = zip_path.stat().st_size
        created_at = datetime.fromtimestamp(zip_path.stat().st_mtime, tz=UTC)
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    filename = str(raw.get("filename") or filename)
                    sha256 = str(raw.get("sha256") or "")
                    if isinstance(raw.get("size_bytes"), int):
                        size_bytes = raw["size_bytes"]
                    parsed_created = _parse_timestamp(raw.get("created_at"))
                    if parsed_created is not None:
                        created_at = parsed_created
            except (OSError, json.JSONDecodeError):
                pass
        return StagedChatGptArchive(
            upload_id=upload_id,
            agent_key=agent_key,
            filename=filename,
            size_bytes=size_bytes,
            sha256=sha256,
            path=zip_path,
            meta_path=meta_path,
            created_at=created_at,
        )

    def delete_staged_upload(self, agent_key: str, upload_id: UUID) -> bool:
        zip_path, meta_path = self._paths_for(agent_key, upload_id)
        removed = self._unlink_quiet(zip_path)
        self._unlink_quiet(meta_path)
        return removed

    def cleanup_staged_path(self, staged_zip_path: str | Path | None) -> bool:
        """Delete a staged `.zip` and its sidecar metadata only if inside managed staging."""
        if not staged_zip_path or not self.is_managed_path(staged_zip_path):
            return False
        target = Path(staged_zip_path).resolve()
        removed = self._unlink_quiet(target)
        if target.suffix.lower() == ".zip":
            meta_candidate = target.with_suffix(".meta.json")
            if self.is_managed_path(meta_candidate):
                self._unlink_quiet(meta_candidate)
        return removed

    def cleanup_for_job(self, job: ChatGptImportJob) -> bool:
        """Clean up staged archive once a job reaches a terminal state."""
        if job.status not in {"completed", "failed"}:
            return False
        return self.cleanup_staged_path(job.staged_zip_path)

    @staticmethod
    def _unlink_quiet(path: Path) -> bool:
        for attempt in range(3):
            try:
                path.unlink()
                return True
            except FileNotFoundError:
                return False
            except PermissionError:
                # Windows may briefly hold a handle while closing; retry briefly.
                if attempt == 2:
                    return False
                time.sleep(0.05)
            except OSError:
                return False
        return False


# ── Tsuchi ChatGPT Import Client ──────────────────────────────────────────────


class ChatGptImportClient:
    """Typed async Tsuchi client wrapping `#771` ChatGPT import job & ledger routes."""

    def __init__(self, services: LocalServices) -> None:
        self.services = services
        self.staging = ChatGptZipStaging.from_settings(services.settings)

    @staticmethod
    def _jobs_path(agent_key: str, job_id: UUID | None = None) -> str:
        base = f"/api/agents/{quote(agent_key, safe='')}/chatgpt-imports"
        return base if job_id is None else f"{base}/{job_id}"

    @staticmethod
    def _ledger_path(agent_key: str) -> str:
        return f"/api/agents/{quote(agent_key, safe='')}/chatgpt-imports/ledger"

    @staticmethod
    def _parse(model_cls: Any, value: Any, label: str) -> Any:
        try:
            return model_cls.model_validate(value)
        except ValidationError as error:
            raise ServiceError(
                f"Tsuchi returned an invalid {label}.", 502, "invalid_response"
            ) from error

    @staticmethod
    def _parse_list(model_cls: Any, value: Any, label: str) -> list[Any]:
        if not isinstance(value, list):
            raise ServiceError(
                f"Tsuchi returned an invalid {label} list.", 502, "invalid_response"
            )
        return [ChatGptImportClient._parse(model_cls, item, label) for item in value]

    async def list_active_jobs(self) -> list[ChatGptImportJob]:
        raw = await self.services.json_request(
            "Tsuchi", "GET", "/api/chatgpt-imports/active"
        )
        return self._parse_list(ChatGptImportJob, raw, "ChatGPT import job")

    async def list_jobs(
        self,
        agent_key: str,
        *,
        status: ChatGptImportJobStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ChatGptImportJob]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status is not None:
            params["status"] = status
        raw = await self.services.json_request(
            "Tsuchi", "GET", self._jobs_path(agent_key), params=params
        )
        jobs = self._parse_list(ChatGptImportJob, raw, "ChatGPT import job")
        if any(job.agent_key != agent_key for job in jobs):
            raise ServiceError(
                "Tsuchi returned ChatGPT import jobs for another agent.",
                502,
                "invalid_response",
            )
        return jobs

    async def create_job(
        self, agent_key: str, value: ChatGptImportJobCreate
    ) -> ChatGptImportJob:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self._jobs_path(agent_key),
            json=value.model_dump(mode="json", exclude_none=True),
        )
        job = self._parse(ChatGptImportJob, raw, "ChatGPT import job")
        if job.agent_key != agent_key:
            raise ServiceError(
                "Tsuchi returned a ChatGPT import job for another agent.",
                502,
                "invalid_response",
            )
        return job

    async def get_job(self, agent_key: str, job_id: UUID) -> ChatGptImportJob:
        raw = await self.services.json_request(
            "Tsuchi", "GET", self._jobs_path(agent_key, job_id)
        )
        job = self._parse(ChatGptImportJob, raw, "ChatGPT import job")
        if job.agent_key != agent_key or job.id != job_id:
            raise ServiceError(
                "Tsuchi returned a ChatGPT import job outside this agent.",
                502,
                "invalid_response",
            )
        return job

    async def update_job(
        self,
        agent_key: str,
        job_id: UUID,
        value: ChatGptImportJobUpdate,
        *,
        staged_zip_path_to_cleanup: str | None = None,
    ) -> ChatGptImportJob:
        """Update a job in Tsuchi and clean up its staged `.zip` once terminal."""
        is_terminal = value.status in {"completed", "failed"}
        cleanup_candidate = staged_zip_path_to_cleanup
        if is_terminal and cleanup_candidate is None:
            try:
                existing = await self.get_job(agent_key, job_id)
                cleanup_candidate = existing.staged_zip_path
            except ServiceError:
                cleanup_candidate = None

        payload_model = value
        if (
            is_terminal
            and value.staged_zip_path is None
            and not value.clear_staged_zip_path
        ):
            payload_model = value.model_copy(update={"clear_staged_zip_path": True})

        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            self._jobs_path(agent_key, job_id),
            json=payload_model.model_dump(mode="json", exclude_none=True),
        )
        updated = self._parse(ChatGptImportJob, raw, "ChatGPT import job")
        if updated.agent_key != agent_key or updated.id != job_id:
            raise ServiceError(
                "Tsuchi returned a ChatGPT import job outside this agent.",
                502,
                "invalid_response",
            )
        if updated.status in {"completed", "failed"}:
            self.staging.cleanup_staged_path(
                cleanup_candidate or updated.staged_zip_path
            )
        return updated

    async def list_ledger(
        self,
        agent_key: str,
        *,
        source_type: str | None = None,
        source_id: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[ChatGptImportLedgerEntry]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if source_type is not None:
            params["source_type"] = source_type
        if source_id is not None:
            params["source_id"] = source_id
        raw = await self.services.json_request(
            "Tsuchi", "GET", self._ledger_path(agent_key), params=params
        )
        return self._parse_list(
            ChatGptImportLedgerEntry, raw, "ChatGPT import ledger entry"
        )

    async def lookup_ledger(
        self,
        agent_key: str,
        *,
        items: Sequence[ChatGptImportLedgerKey] | None = None,
        source_type: str | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> ChatGptImportLedgerLookupResponse:
        """Bulk-check Tsuchi's source-ID ledger, automatically chunking >2000 keys."""
        all_keys: list[ChatGptImportLedgerKey] = []
        seen: set[tuple[str, str]] = set()
        for item in items or ():
            pair = (item.source_type, item.source_id)
            if pair not in seen:
                seen.add(pair)
                all_keys.append(item)
        if source_type is not None and source_ids:
            for sid in source_ids:
                cleaned = sid.strip()
                if not cleaned:
                    continue
                pair = (source_type, cleaned)
                if pair not in seen:
                    seen.add(pair)
                    all_keys.append(
                        ChatGptImportLedgerKey(
                            source_type=source_type, source_id=cleaned
                        )
                    )
        if not all_keys:
            return ChatGptImportLedgerLookupResponse()

        entries: list[ChatGptImportLedgerEntry] = []
        missing: list[ChatGptImportLedgerKey] = []
        for start in range(0, len(all_keys), LEDGER_BATCH_SIZE):
            batch = all_keys[start : start + LEDGER_BATCH_SIZE]
            req = ChatGptImportLedgerLookupRequest(items=batch)
            raw = await self.services.json_request(
                "Tsuchi",
                "POST",
                f"{self._ledger_path(agent_key)}/lookup",
                json=req.model_dump(mode="json", exclude_none=True),
                timeout=30,
            )
            resp = self._parse(
                ChatGptImportLedgerLookupResponse, raw, "ChatGPT import ledger lookup"
            )
            entries.extend(resp.entries)
            missing.extend(resp.missing)
        return ChatGptImportLedgerLookupResponse(entries=entries, missing=missing)

    async def lookup_ledger_map(
        self, agent_key: str, source_type: str, source_ids: Sequence[str]
    ) -> dict[str, ChatGptImportLedgerEntry]:
        resp = await self.lookup_ledger(
            agent_key, source_type=source_type, source_ids=source_ids
        )
        return {entry.source_id: entry for entry in resp.entries}

    async def upsert_ledger(
        self, agent_key: str, entries: Sequence[ChatGptImportLedgerEntryInput]
    ) -> ChatGptImportLedgerBulkUpsertResponse:
        if not entries:
            return ChatGptImportLedgerBulkUpsertResponse()
        out_entries: list[ChatGptImportLedgerEntry] = []
        inserted = 0
        updated = 0
        for start in range(0, len(entries), LEDGER_BATCH_SIZE):
            batch = list(entries[start : start + LEDGER_BATCH_SIZE])
            req = ChatGptImportLedgerBulkUpsertRequest(entries=batch)
            raw = await self.services.json_request(
                "Tsuchi",
                "PUT",
                self._ledger_path(agent_key),
                json=req.model_dump(mode="json", exclude_none=True),
                timeout=30,
            )
            resp = self._parse(
                ChatGptImportLedgerBulkUpsertResponse,
                raw,
                "ChatGPT import ledger upsert",
            )
            out_entries.extend(resp.entries)
            inserted += resp.inserted
            updated += resp.updated
        return ChatGptImportLedgerBulkUpsertResponse(
            entries=out_entries, inserted=inserted, updated=updated
        )


# ── Archive Central-Directory Index ───────────────────────────────────────────


@dataclass
class ChatGptArchiveIndex:
    """Lazy normalized central-directory index of a ChatGPT export `.zip`."""

    normalized_to_info: dict[str, zipfile.ZipInfo]
    wrapper_prefix: str
    group_chats_entry: str | None = None
    conversation_entries: list[str] = field(default_factory=list)
    space_metadata_entries: dict[str, str] = field(default_factory=dict)
    page_entries: dict[str, list[str]] = field(default_factory=dict)
    library_files_entry: str | None = None
    asset_filenames_entry: str | None = None
    media_entries: list[str] = field(default_factory=list)
    site_entries: dict[str, list[str]] = field(default_factory=dict)
    unsafe_entries: list[str] = field(default_factory=list)

    @classmethod
    def from_zipfile(cls, zf: zipfile.ZipFile) -> ChatGptArchiveIndex:
        raw_files: list[tuple[str, zipfile.ZipInfo]] = []
        unsafe_entries: list[str] = []

        for info in zf.infolist():
            raw_name = info.filename
            if info.is_dir() or raw_name.endswith("/"):
                continue
            cleaned = raw_name.replace("\\", "/")
            if cleaned.startswith("__MACOSX/") or "/__MACOSX/" in cleaned:
                continue
            if not _is_safe_archive_relative_path(raw_name):
                unsafe_entries.append(raw_name)
                continue
            cleaned = cleaned.lstrip("/")
            if not cleaned:
                continue
            raw_files.append((cleaned, info))

        # Strip optional single top-level wrapper folder (e.g. "ChatGPT Export/...").
        wrapper_prefix = ""
        if raw_files:
            first_segments = {
                path.split("/", 1)[0] if "/" in path else "" for path, _ in raw_files
            }
            if len(first_segments) == 1:
                only_prefix = next(iter(first_segments))
                if only_prefix and only_prefix.lower() not in _RESERVED_TOP_DIRS:
                    wrapper_prefix = only_prefix + "/"

        normalized_to_info: dict[str, zipfile.ZipInfo] = {}
        group_chats_entry: str | None = None
        conversation_entries: list[str] = []
        space_metadata_entries: dict[str, str] = {}
        page_entries: dict[str, list[str]] = {}
        library_files_entry: str | None = None
        asset_filenames_entry: str | None = None
        media_entries: list[str] = []
        site_entries: dict[str, list[str]] = {}

        for cleaned, info in raw_files:
            norm = (
                cleaned[len(wrapper_prefix) :]
                if wrapper_prefix and cleaned.startswith(wrapper_prefix)
                else cleaned
            )
            if not norm:
                continue
            normalized_to_info[norm] = info
            lower = norm.lower()

            if lower == "group_chats.json":
                group_chats_entry = norm
                continue
            if _CONVERSATIONS_FILE_RE.match(lower):
                conversation_entries.append(norm)
                continue
            if lower.startswith("spaces/"):
                rest = norm[len("spaces/") :]
                parts = rest.split("/")
                if len(parts) >= 2 and parts[-1].lower() == "metadata.json":
                    space_metadata_entries[parts[0]] = norm
                continue
            if lower.startswith("pages/"):
                rest = norm[len("pages/") :]
                if "/" in rest:
                    page_dir = rest.split("/", 1)[0]
                    page_entries.setdefault(page_dir, []).append(norm)
                continue
            if lower == "library_files.json":
                library_files_entry = norm
                continue
            if lower == "conversation_asset_file_names.json":
                asset_filenames_entry = norm
                continue
            if lower.startswith("sites/"):
                rest = norm[len("sites/") :]
                if "/" in rest:
                    site_dir = rest.split("/", 1)[0]
                else:
                    site_dir = posixpath.splitext(rest)[0] or "site"
                site_entries.setdefault(site_dir, []).append(norm)
                continue
            if lower.startswith("dalle-generations/") or _MEDIA_EXT_RE.search(lower):
                media_entries.append(norm)

        conversation_entries.sort()
        media_entries.sort()
        for entries in page_entries.values():
            entries.sort()
        for entries in site_entries.values():
            entries.sort()

        return cls(
            normalized_to_info=normalized_to_info,
            wrapper_prefix=wrapper_prefix,
            group_chats_entry=group_chats_entry,
            conversation_entries=conversation_entries,
            space_metadata_entries=space_metadata_entries,
            page_entries=page_entries,
            library_files_entry=library_files_entry,
            asset_filenames_entry=asset_filenames_entry,
            media_entries=media_entries,
            site_entries=site_entries,
            unsafe_entries=unsafe_entries,
        )

    def read_json(self, zf: zipfile.ZipFile, norm_path: str) -> Any:
        info = self.normalized_to_info.get(norm_path)
        if info is None:
            return None
        with zf.open(info, "r") as handle:
            return json.loads(handle.read().decode("utf-8", errors="replace"))


# ── group_chats.json Parser (Shared with #773 Runner) ─────────────────────────


def _extract_group_message_text(msg: Any) -> str:
    if not isinstance(msg, dict):
        return ""
    for key in ("text", "body", "message"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip():
            return _PRIVATE_USE_MARKER_RE.sub("", val).strip()
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return _PRIVATE_USE_MARKER_RE.sub("", content).strip()
    if isinstance(content, dict):
        parts = content.get("parts")
        if isinstance(parts, list):
            texts = [
                _PRIVATE_USE_MARKER_RE.sub("", p).strip()
                for p in parts
                if isinstance(p, str) and p.strip()
            ]
            if texts:
                return "\n".join(texts)
        text_val = content.get("text")
        if isinstance(text_val, str) and text_val.strip():
            return _PRIVATE_USE_MARKER_RE.sub("", text_val).strip()
    return ""


def parse_group_chats_rooms(raw_data: Any) -> list[ChatGptDotRoomCandidate]:
    """Extract candidate Dot Chat rooms from parsed `group_chats.json` data."""
    room_items: list[Any] = []
    if isinstance(raw_data, list):
        room_items = raw_data
    elif isinstance(raw_data, dict):
        for key in ("group_chats", "chats", "rooms", "conversations", "items", "data"):
            candidate = raw_data.get(key)
            if isinstance(candidate, list):
                room_items = candidate
                break
        else:
            # Handle mapping of room_id -> room_dict
            if raw_data and all(isinstance(v, dict) for v in raw_data.values()):
                for room_key, val in raw_data.items():
                    merged = dict(val)
                    merged.setdefault("id", room_key)
                    room_items.append(merged)

    candidates: list[ChatGptDotRoomCandidate] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(room_items, start=1):
        if not isinstance(item, dict):
            continue
        raw_id = (
            item.get("gizmo_id")
            or item.get("room_id")
            or item.get("conversation_id")
            or item.get("id")
            or f"room-{idx}"
        )
        room_id = str(raw_id).strip()[:256]
        if not room_id or room_id in seen_ids:
            continue
        seen_ids.add(room_id)

        # Count substantive messages and find a preview snippet.
        messages_raw: list[Any] = []
        if isinstance(item.get("messages"), list):
            messages_raw = item["messages"]
        elif isinstance(item.get("mapping"), dict):
            extracted = extract_conversation_branch(item)
            messages_raw = [
                {
                    "text": m.content,
                    "create_time": m.created_at.timestamp() if m.created_at else None,
                }
                for m in extracted.messages
            ]

        substantive_texts: list[str] = []
        latest_ts = _parse_timestamp(
            item.get("update_time")
            or item.get("updated_at")
            or item.get("create_time")
            or item.get("created_at")
        )
        for msg in messages_raw:
            text = _extract_group_message_text(msg)
            if text:
                substantive_texts.append(text)
            if isinstance(msg, dict):
                ts = _parse_timestamp(
                    msg.get("create_time")
                    or msg.get("created_at")
                    or msg.get("timestamp")
                )
                if ts is not None and (latest_ts is None or ts > latest_ts):
                    latest_ts = ts

        message_count = (
            len(substantive_texts) if substantive_texts else len(messages_raw)
        )
        preview: str | None = None
        if substantive_texts:
            preview = _truncate(" ".join(substantive_texts[-1].split()), 160)

        raw_title = item.get("title") or item.get("name") or item.get("room_name")
        fallback_title = (
            _truncate(" ".join(substantive_texts[0].split()), 60)
            if substantive_texts
            else f"Room {idx}"
        )
        title = _clean_title(raw_title, fallback_title)

        participants = item.get("participants") or item.get("members")
        participant_count = (
            len(participants) if isinstance(participants, list) else None
        )

        candidates.append(
            ChatGptDotRoomCandidate(
                room_id=room_id,
                title=title,
                message_count=message_count,
                preview=preview,
                updated_at=latest_ts,
                participant_count=participant_count,
            )
        )

    return candidates


# ── Lazy Archive Inspector ────────────────────────────────────────────────────


class ChatGptArchiveInspector:
    """Inspects a staged ChatGPT export `.zip` lazily using central directory + targeted JSON."""

    @classmethod
    def inspect(
        cls,
        archive_path: Path,
        *,
        upload_id: UUID,
        filename: str,
        size_bytes: int | None = None,
    ) -> ChatGptArchiveInspection:
        resolved_size = (
            size_bytes if size_bytes is not None else archive_path.stat().st_size
        )
        warnings: list[str] = []
        try:
            zf = zipfile.ZipFile(archive_path, "r")
        except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError) as err:
            raise ServiceError(
                "Kadan couldn't open that zip archive. Please upload a valid ChatGPT export .zip file.",
                422,
                "invalid_zip",
            ) from err

        with zf:
            index = ChatGptArchiveIndex.from_zipfile(zf)

            # 1. Dot Chat (`group_chats.json`)
            dot_rooms: list[ChatGptDotRoomCandidate] = []
            dot_present = index.group_chats_entry is not None
            if index.group_chats_entry is not None:
                try:
                    raw_groups = index.read_json(zf, index.group_chats_entry)
                    dot_rooms = parse_group_chats_rooms(raw_groups)
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError):
                    warnings.append(
                        "group_chats.json could not be read cleanly during preview."
                    )

            dot_total_messages = sum(room.message_count for room in dot_rooms)
            dot_summary: str | None = None
            if dot_present:
                if len(dot_rooms) > 1:
                    dot_summary = _plural(len(dot_rooms), "room")
                elif dot_total_messages > 0:
                    dot_summary = _plural(dot_total_messages, "message")
                else:
                    dot_summary = "Found"

            # 2. Regular Chat (`conversations-*.json`)
            regular_chat_count = 0
            for conv_entry in index.conversation_entries:
                try:
                    info = index.normalized_to_info[conv_entry]
                    with zf.open(info, "r") as raw_stream:
                        text_stream = io.TextIOWrapper(
                            raw_stream, encoding="utf-8", errors="replace"
                        )
                        for item in iter_json_array_stream(text_stream):
                            if isinstance(item, dict):
                                regular_chat_count += 1
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError):
                    warnings.append(
                        f"{conv_entry} could not be counted cleanly during preview."
                    )
            regular_present = bool(index.conversation_entries)
            regular_summary = (
                _plural(regular_chat_count, "chat")
                if regular_chat_count > 0
                else ("Found" if regular_present else None)
            )

            # 3. Space (`spaces/` + `pages/`)
            page_count = len(index.page_entries)
            space_count = len(index.space_metadata_entries)
            deck_count = 0
            for entries in index.page_entries.values():
                meta_entry = next(
                    (e for e in entries if e.lower().endswith("/metadata.json")), None
                )
                if meta_entry is None:
                    continue
                try:
                    meta = index.read_json(zf, meta_entry)
                    if (
                        isinstance(meta, dict)
                        and meta.get("document_type") == "granola_presentation"
                    ):
                        deck_count += 1
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError):
                    pass

            spaces_present = page_count > 0 or space_count > 0
            if page_count > 0:
                spaces_summary = _plural(page_count, "page")
            elif space_count > 0:
                spaces_summary = _plural(space_count, "space")
            else:
                spaces_summary = None

            # 4. Images & library files
            library_entries_count = 0
            if index.library_files_entry is not None:
                try:
                    raw_lib = index.read_json(zf, index.library_files_entry)
                    library_entries_count = len(_extract_library_file_records(raw_lib))
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError):
                    warnings.append(
                        "library_files.json could not be read cleanly during preview."
                    )
            media_count = len(index.media_entries)
            images_count = max(library_entries_count, media_count)
            images_present = (
                index.library_files_entry is not None
                or index.asset_filenames_entry is not None
                or media_count > 0
            )
            images_summary = (
                _plural(images_count, "file")
                if images_count > 0
                else ("Found" if images_present else None)
            )

            # 5. Sites
            site_count = len(index.site_entries)
            sites_present = site_count > 0
            sites_summary = _plural(site_count, "site") if sites_present else None

        categories: dict[ChatGptImportCategory, ChatGptCategoryInspection] = {
            "dot_chat": ChatGptCategoryInspection(
                present=dot_present,
                count=dot_total_messages if len(dot_rooms) <= 1 else len(dot_rooms),
                summary=dot_summary,
                details={
                    "room_count": len(dot_rooms),
                    "total_messages": dot_total_messages,
                },
            ),
            "regular_chat": ChatGptCategoryInspection(
                present=regular_present,
                count=regular_chat_count,
                summary=regular_summary,
                details={"file_count": len(index.conversation_entries)},
            ),
            "spaces_pages": ChatGptCategoryInspection(
                present=spaces_present,
                count=page_count or space_count,
                summary=spaces_summary,
                details={
                    "space_count": space_count,
                    "page_count": page_count,
                    "deck_count": deck_count,
                },
            ),
            "images_library": ChatGptCategoryInspection(
                present=images_present,
                count=images_count,
                summary=images_summary,
                details={
                    "library_records": library_entries_count,
                    "media_entries": media_count,
                },
            ),
            "sites": ChatGptCategoryInspection(
                present=sites_present,
                count=site_count,
                summary=sites_summary,
                details={"site_count": site_count},
            ),
        }

        return ChatGptArchiveInspection(
            upload_id=upload_id,
            filename=filename,
            size_bytes=resolved_size,
            categories=categories,
            dot_rooms=dot_rooms,
            requires_dot_room_picker=len(dot_rooms) > 1,
            warnings=warnings[:200],
        )


# ── Library Files Parsing & Deterministic Folder Namer ────────────────────────


def parse_library_file_id(raw_id: Any) -> str | None:
    """Extract a canonical string ID from string or dict `id` entries in `library_files.json`."""
    if isinstance(raw_id, str):
        cleaned = raw_id.strip()
        return cleaned or None
    if isinstance(raw_id, dict):
        for key in ("id", "file_id", "asset_id", "value", "pointer"):
            candidate = raw_id.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
            if isinstance(candidate, dict):
                nested = parse_library_file_id(candidate)
                if nested:
                    return nested
    return None


def _parse_directory_id(raw_dir: Any) -> str | None:
    if raw_dir is None:
        return None
    if isinstance(raw_dir, dict):
        raw_dir = parse_library_file_id(raw_dir)
    if not isinstance(raw_dir, str):
        return None
    cleaned = raw_dir.strip()
    if not cleaned or cleaned.lower() == PERSONAL_ROOT_DIRECTORY_ID:
        return None
    return cleaned


def _extract_library_file_records(raw_data: Any) -> list[dict[str, Any]]:
    if isinstance(raw_data, list):
        return [item for item in raw_data if isinstance(item, dict)]
    if isinstance(raw_data, dict):
        for key in ("files", "items", "library_files", "data"):
            candidate = raw_data.get(key)
            if isinstance(candidate, list):
                return [item for item in candidate if isinstance(item, dict)]
        if raw_data and all(isinstance(v, dict) for v in raw_data.values()):
            records: list[dict[str, Any]] = []
            for key, val in raw_data.items():
                merged = dict(val)
                merged.setdefault("id", key)
                records.append(merged)
            return records
    return []


def default_library_folder_namer(directory_id: str, filenames: list[str]) -> str:
    """Deterministic human-readable fallback folder name when no LLM folder namer is provided."""
    # Try finding a clean shared word prefix across >=2 filenames (e.g. "Album Cover ...").
    cleaned_stems: list[list[str]] = []
    exts: Counter[str] = Counter()
    for name in filenames:
        base = posixpath.basename(name.replace("\\", "/"))
        stem, ext = posixpath.splitext(base)
        if ext:
            exts[ext.lower()] += 1
        words = [
            w
            for w in re.split(r"[\s_\-]+", stem)
            if w and not w.isdigit() and len(w) > 1
        ]
        if words:
            cleaned_stems.append(words)

    if len(cleaned_stems) >= 2:
        prefix: list[str] = []
        for idx in range(min(3, min(len(w) for w in cleaned_stems))):
            token = cleaned_stems[0][idx]
            if all(words[idx].lower() == token.lower() for words in cleaned_stems):
                prefix.append(token)
            else:
                break
        if prefix and prefix[0].lower() not in {"file", "img", "image", "doc", "asset"}:
            candidate = " ".join(w.capitalize() if w.islower() else w for w in prefix)
            if 3 <= len(candidate) <= 60:
                return candidate

    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg", ".avif"}
    audio_exts = {".mp3", ".wav", ".ogg", ".m4a", ".flac"}
    video_exts = {".mp4", ".mov", ".webm", ".mkv"}
    doc_exts = {".pdf", ".doc", ".docx", ".txt", ".md", ".csv", ".xlsx", ".pptx"}

    total = sum(exts.values())
    if total > 0:
        if sum(exts[e] for e in image_exts) / total >= 0.6:
            return "Images"
        if sum(exts[e] for e in audio_exts) / total >= 0.6:
            return "Audio Files"
        if sum(exts[e] for e in video_exts) / total >= 0.6:
            return "Videos"
        if sum(exts[e] for e in doc_exts) / total >= 0.6:
            return "Documents"

    short_suffix = hashlib.sha256(directory_id.encode("utf-8")).hexdigest()[:6]
    return f"Library Folder {short_suffix}"


@dataclass
class _LibraryFileCandidate:
    source_id: str
    filename: str
    title: str
    mime_type: str | None
    directory_id: str | None
    created_at: datetime | None
    updated_at: datetime | None
    zip_entry: str | None
    aliases: list[str] = field(default_factory=list)


def _build_zip_blob_lookup(index: ChatGptArchiveIndex) -> dict[str, str]:
    """Map exact paths, basenames, stems, and file-ID prefixes to normalized zip entries."""
    lookup: dict[str, str] = {}
    for entry in index.media_entries:
        lower = entry.lower()
        lookup.setdefault(lower, entry)
        base = posixpath.basename(entry)
        base_lower = base.lower()
        lookup.setdefault(base_lower, entry)
        stem, _ = posixpath.splitext(base)
        stem_lower = stem.lower()
        lookup.setdefault(stem_lower, entry)
        # Also index prefix before first '-' after "file-" or "file_" (e.g. file-abc123-photo.png)
        match = re.match(r"^(file[_-][A-Za-z0-9]+)(?:[-_.]|$)", base, re.IGNORECASE)
        if match:
            lookup.setdefault(match.group(1).lower(), entry)
    return lookup


def _find_blob_for_library_file(
    source_id: str,
    filename: str | None,
    aliases: Sequence[str],
    blob_lookup: Mapping[str, str],
) -> str | None:
    candidates: list[str] = [source_id, *aliases]
    if filename:
        candidates.append(filename)
    for token in candidates:
        cleaned = token.strip()
        if not cleaned:
            continue
        low = cleaned.lower()
        for key in (
            low,
            f"{low}.dat",
            posixpath.basename(low),
            posixpath.splitext(posixpath.basename(low))[0],
        ):
            if key in blob_lookup:
                return blob_lookup[key]
        # Try stripping common ChatGPT prefixes (file-service://, sediment://, fde1_).
        stripped = re.sub(
            r"^(?:library-file:|file-service://|sediment://)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        if stripped.lower() in blob_lookup:
            return blob_lookup[stripped.lower()]
    return None


def _parse_asset_filenames_map(raw_data: Any) -> dict[str, str]:
    """Parse `conversation_asset_file_names.json` into `{file_id: original_filename}`."""
    result: dict[str, str] = {}
    if isinstance(raw_data, dict):
        for k, v in raw_data.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                result[k.strip()] = v.strip()
            elif isinstance(k, str) and isinstance(v, dict):
                name = v.get("file_name") or v.get("filename") or v.get("name")
                if isinstance(name, str) and name.strip():
                    result[k.strip()] = name.strip()
    elif isinstance(raw_data, list):
        for item in raw_data:
            if not isinstance(item, dict):
                continue
            fid = parse_library_file_id(
                item.get("id") or item.get("file_id") or item.get("asset_id")
            )
            name = item.get("file_name") or item.get("filename") or item.get("name")
            if fid and isinstance(name, str) and name.strip():
                result[fid] = name.strip()
    return result


# ── Space Tree Reconstruction, Yjs Slides & Reference Resolution ──────────────


@dataclass
class SpaceNode:
    """Normalized ChatGPT Space page or presentation ready for tree reconstruction."""

    page_id: str
    title: str
    document_type: str
    markdown: str
    space_id: str | None = None
    explicit_parent_id: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    checkpoint_data: dict[str, Any] | None = None
    current_data: dict[str, Any] | None = None
    assigned_parent_id: str | None = None
    depth: int = 0


@dataclass
class SpaceForest:
    """Deterministic acyclic forest of Space pages/decks in parent-before-child order."""

    ordered_nodes: list[SpaceNode]
    nodes_by_id: dict[str, SpaceNode]
    root_page_ids: list[str]
    alias_to_canonical: dict[str, str]


def is_navigation_backlink(label: str) -> bool:
    """Return True for navigation links like `[Home]`, `[← Back]`, or `[Back to Overview]`."""
    cleaned = re.sub(r"^[\s←↑«🏠↩↶⬅️\-–—<>]+", "", label).strip().lower()
    if cleaned in _BACKLINK_EXACT_LABELS:
        return True
    return any(cleaned.startswith(prefix) for prefix in _BACKLINK_PREFIXES)


def extract_space_internal_links(markdown: str) -> list[tuple[str, str]]:
    """Return `(label, target_page_id)` pairs for ChatGPT Space links in Markdown."""
    links: list[tuple[str, str]] = []
    seen_spans: set[tuple[int, int]] = set()
    for match in _MARKDOWN_LINK_RE.finditer(markdown):
        if match.group("bang"):
            continue
        url = match.group("url")
        space_match = _SPACE_LINK_RE.match(url)
        if space_match:
            seen_spans.add(match.span("url"))
            links.append(
                (
                    match.group("label"),
                    _normalize_page_key(space_match.group("page_id")),
                )
            )
    for match in _SPACE_LINK_RE.finditer(markdown):
        if any(s <= match.start() and match.end() <= e for s, e in seen_spans):
            continue
        links.append(("", _normalize_page_key(match.group("page_id"))))
    return links


def build_space_tree(
    spaces: Sequence[dict[str, Any]],
    pages: Sequence[SpaceNode],
) -> SpaceForest:
    """Reconstruct deterministic acyclic Space → Page → Subpage trees with cycle breaking.

    Space roots and unlinked standalone pages sit directly at top-level Space (`assigned_parent_id = None`)
    with no `"Imported from ChatGPT"` wrapper folder.
    """
    nodes_by_id: dict[str, SpaceNode] = {}
    alias_to_canonical: dict[str, str] = {}
    for node in sorted(pages, key=lambda n: n.page_id):
        canonical = _normalize_page_key(node.page_id)
        node.page_id = canonical
        node.assigned_parent_id = None
        node.depth = 0
        nodes_by_id[canonical] = node
        for variant in _page_key_variants(canonical):
            alias_to_canonical.setdefault(variant, canonical)

    def resolve_page(raw_id: str | None) -> str | None:
        if not raw_id:
            return None
        for variant in _page_key_variants(raw_id):
            found = alias_to_canonical.get(variant)
            if found is not None:
                return found
        return None

    # 1. Identify Space root pages and apply Space title/emoji metadata to root pages.
    space_root_by_space_id: dict[str, str] = {}
    root_page_ids: list[str] = []
    root_set: set[str] = set()

    sorted_spaces = sorted(
        spaces,
        key=lambda s: str(s.get("id") or s.get("_dir_id") or ""),
    )
    for space in sorted_spaces:
        space_id = str(space.get("id") or space.get("_dir_id") or "").strip()
        raw_root = space.get("root_page_id")
        root_pid = resolve_page(str(raw_root)) if raw_root else None
        if root_pid is not None:
            if space_id:
                space_root_by_space_id[space_id] = root_pid
            if root_pid not in root_set:
                root_set.add(root_pid)
                root_page_ids.append(root_pid)
            # Apply Space title/emoji if the root page has a generic title.
            root_node = nodes_by_id[root_pid]
            space_title = str(space.get("title") or space.get("name") or "").strip()
            emoji = str(space.get("emoji") or space.get("icon") or "").strip()
            if space_title and (
                not root_node.title
                or root_node.title.lower() in {"untitled", "home", root_pid.lower()}
            ):
                root_node.title = (
                    f"{emoji} {space_title}".strip()
                    if emoji and not space_title.startswith(emoji)
                    else space_title
                )

    # 2. Build directed candidate parent -> child edges (excluding backlinks & self-links).
    outgoing: dict[str, list[str]] = {pid: [] for pid in nodes_by_id}
    incoming_count: dict[str, int] = {pid: 0 for pid in nodes_by_id}

    for pid, node in nodes_by_id.items():
        # Respect explicit parent_page_id when valid and not pointing to self.
        explicit_parent = resolve_page(node.explicit_parent_id)
        if (
            explicit_parent
            and explicit_parent != pid
            and pid not in root_set
            and pid not in outgoing[explicit_parent]
        ):
            outgoing[explicit_parent].append(pid)
            incoming_count[pid] += 1

        for label, raw_target in extract_space_internal_links(node.markdown):
            if is_navigation_backlink(label):
                continue
            target = resolve_page(raw_target)
            if target is None or target == pid:
                continue
            # Never make a declared Space root a child of another page.
            if target in root_set:
                continue
            if target not in outgoing[pid]:
                outgoing[pid].append(target)
                incoming_count[target] += 1

    # 3. Deterministic BFS from Space roots first.
    visited: set[str] = set()
    queue: deque[str] = deque()
    for root_pid in root_page_ids:
        visited.add(root_pid)
        nodes_by_id[root_pid].assigned_parent_id = None
        nodes_by_id[root_pid].depth = 0
        queue.append(root_pid)

    def run_bfs() -> None:
        while queue:
            current = queue.popleft()
            curr_depth = nodes_by_id[current].depth
            for child in outgoing.get(current, ()):
                if child in visited:
                    continue
                visited.add(child)
                nodes_by_id[child].assigned_parent_id = current
                nodes_by_id[child].depth = curr_depth + 1
                queue.append(child)

    run_bfs()

    # 4. Attach unvisited pages that explicitly belong to a known Space via `space_id`.
    for pid, node in sorted(nodes_by_id.items()):
        if pid in visited:
            continue
        if node.space_id and node.space_id in space_root_by_space_id:
            space_root = space_root_by_space_id[node.space_id]
            if space_root != pid:
                visited.add(pid)
                node.assigned_parent_id = space_root
                node.depth = 1
                queue.append(pid)
    run_bfs()

    # 5. Standalone pages & disconnected components: start with in-degree 0 roots.
    unvisited_roots = [
        pid
        for pid in sorted(nodes_by_id)
        if pid not in visited and incoming_count[pid] == 0
    ]
    for pid in unvisited_roots:
        visited.add(pid)
        nodes_by_id[pid].assigned_parent_id = None
        nodes_by_id[pid].depth = 0
        root_page_ids.append(pid)
        queue.append(pid)
    run_bfs()

    # 6. Any remaining nodes are in pure disconnected cycles: break deterministically
    #    by picking the earliest created (or lexicographically smallest page_id) node as root.
    while len(visited) < len(nodes_by_id):
        remaining = [pid for pid in nodes_by_id if pid not in visited]
        remaining.sort(
            key=lambda pid: (
                nodes_by_id[pid].created_at or datetime.max.replace(tzinfo=UTC),
                pid,
            )
        )
        cycle_root = remaining[0]
        visited.add(cycle_root)
        nodes_by_id[cycle_root].assigned_parent_id = None
        nodes_by_id[cycle_root].depth = 0
        root_page_ids.append(cycle_root)
        queue.append(cycle_root)
        run_bfs()

    ordered_nodes = sorted(
        nodes_by_id.values(),
        key=lambda n: (n.depth, n.assigned_parent_id or "", n.page_id),
    )
    return SpaceForest(
        ordered_nodes=ordered_nodes,
        nodes_by_id=nodes_by_id,
        root_page_ids=root_page_ids,
        alias_to_canonical=alias_to_canonical,
    )


def rewrite_space_markdown_links(
    markdown: str,
    page_id_map: Mapping[str, UUID],
    deck_page_ids: set[str] | frozenset[str] = frozenset(),
) -> str:
    """Rewrite internal `https://chatgpt.com/space/page_<id>` URLs to Kadan Space routes."""
    if not markdown or not page_id_map:
        return markdown

    def _replace(match: re.Match[str]) -> str:
        raw_pid = _normalize_page_key(match.group("page_id"))
        for variant in _page_key_variants(raw_pid):
            target_uuid = page_id_map.get(variant)
            if target_uuid is not None:
                is_deck = any(v in deck_page_ids for v in _page_key_variants(raw_pid))
                segment = "slides" if is_deck else "pages"
                return f"/space/{segment}/{target_uuid}"
        return match.group(0)

    return _SPACE_LINK_RE.sub(_replace, markdown)


@dataclass(frozen=True)
class _ResolvedAssetInfo:
    asset_id: UUID
    filename: str
    is_image: bool


def _try_decode_fde1_token(token: str) -> list[str]:
    """Attempt deterministic decoding of `fde1_` FileDrive identifiers to candidate IDs."""
    candidates: list[str] = [token]
    if token.lower().startswith("fde1_"):
        payload = token[5:]
        if payload:
            candidates.append(payload)
            padded = payload + ("=" * ((4 - len(payload) % 4) % 4))
            for alt in (b"-_", None):
                try:
                    raw = (
                        base64.b64decode(padded, altchars=alt, validate=False)
                        if alt is not None
                        else base64.b64decode(padded, validate=False)
                    )
                    decoded = raw.decode("utf-8", errors="ignore").strip("\x00 \t\r\n")
                    if decoded and decoded.isprintable():
                        candidates.append(decoded)
                        candidates.extend(
                            re.findall(
                                r"(?:file[_-][A-Za-z0-9]+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
                                decoded,
                                re.IGNORECASE,
                            )
                        )
                except ValueError:
                    pass
    return list(dict.fromkeys(c for c in candidates if c))


class _AssetLookup:
    """Deterministic multi-key lookup for imported library files."""

    def __init__(self) -> None:
        self.by_id: dict[str, _ResolvedAssetInfo] = {}
        self.by_filename: dict[str, list[_ResolvedAssetInfo]] = {}

    def register(
        self,
        source_id: str,
        asset_id: UUID,
        filename: str,
        is_image: bool,
        aliases: Sequence[str] = (),
    ) -> None:
        info = _ResolvedAssetInfo(
            asset_id=asset_id, filename=filename, is_image=is_image
        )
        for token in (source_id, *aliases):
            cleaned = token.strip()
            if not cleaned:
                continue
            for variant in _try_decode_fde1_token(cleaned):
                self.by_id[variant.lower()] = info
        if filename:
            base = posixpath.basename(filename.replace("\\", "/")).lower()
            bucket = self.by_filename.setdefault(base, [])
            if all(existing.asset_id != asset_id for existing in bucket):
                bucket.append(info)

    def resolve(
        self, raw_ref: str, *, alt_text: str | None = None
    ) -> _ResolvedAssetInfo | None:
        match = _LIBRARY_REF_SCHEME_RE.match(raw_ref.strip())
        token = match.group("token") if match else raw_ref.strip()
        token = unquote(token).split("?", 1)[0].split("#", 1)[0].strip()
        if not token:
            return None
        for candidate in _try_decode_fde1_token(token):
            found = self.by_id.get(candidate.lower())
            if found is not None:
                return found
        # Exact unambiguous filename match from alt_text or token basename.
        for name_hint in (token, alt_text or ""):
            cleaned_hint = (
                posixpath.basename(name_hint.replace("\\", "/")).strip().lower()
            )
            if cleaned_hint and cleaned_hint in self.by_filename:
                matches = self.by_filename[cleaned_hint]
                if len(matches) == 1:
                    return matches[0]
        return None


def resolve_library_file_references(
    markdown: str,
    agent_key: str,
    asset_lookup: _AssetLookup,
) -> tuple[str, list[UUID], list[str]]:
    """Resolve inline `library-file:` / `file-service://` / `sediment://` refs in Markdown.

    Matched images rewrite to `/api/agents/{agent_key}/assets/{asset_id}/content`.
    Unexported blobs cleanly preserve Markdown caption/alt text without failing the import.
    """
    if not markdown:
        return markdown, [], []

    attachment_ids: list[UUID] = []
    unresolved: list[str] = []

    def _replace_link(match: re.Match[str]) -> str:
        bang = match.group("bang")
        label = match.group("label")
        url = match.group("url")
        if not _LIBRARY_REF_SCHEME_RE.match(url):
            return match.group(0)
        resolved = asset_lookup.resolve(url, alt_text=label)
        if resolved is not None:
            if resolved.asset_id not in attachment_ids and len(attachment_ids) < 100:
                attachment_ids.append(resolved.asset_id)
            content_url = f"/api/agents/{agent_key}/assets/{resolved.asset_id}/content"
            return f"{bang}[{label}]({content_url})"
        unresolved.append(url)
        cleaned_label = label.strip()
        if bang:
            if cleaned_label:
                return f"*[Image not included in ChatGPT export: {cleaned_label}]*"
            return "*[Image not included in ChatGPT export]*"
        return cleaned_label or "*[File not included in ChatGPT export]*"

    rewritten = _MARKDOWN_LINK_RE.sub(_replace_link, markdown)
    return rewritten, attachment_ids, unresolved


# ── Granola Presentation Slide Extraction ─────────────────────────────────────


def _find_presentation_state(obj: Any, depth: int = 0) -> dict[str, Any] | None:
    if depth > 12:
        return None
    if isinstance(obj, str):
        stripped = obj.strip()
        if stripped.startswith("{") and "slidesById" in stripped:
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return None
            return _find_presentation_state(parsed, depth + 1)
        return None
    if isinstance(obj, dict):
        if "slidesById" in obj and isinstance(obj["slidesById"], dict):
            return obj
        if "slides_by_id" in obj and isinstance(obj["slides_by_id"], dict):
            return obj
        for key in ("presentationState", "presentation_state", "presentation", "deck"):
            nested = obj.get(key)
            if nested is not None:
                found = _find_presentation_state(nested, depth + 1)
                if found is not None:
                    return found
        for val in obj.values():
            found = _find_presentation_state(val, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for elem in obj:
            found = _find_presentation_state(elem, depth + 1)
            if found is not None:
                return found
    return None


def _collect_text_from_node(node: Any, depth: int = 0) -> list[str]:
    if depth > 16 or node is None:
        return []
    if isinstance(node, str):
        cleaned = node.strip()
        return [cleaned] if cleaned else []
    if isinstance(node, list):
        out: list[str] = []
        for item in node:
            out.extend(_collect_text_from_node(item, depth + 1))
        return out
    if isinstance(node, dict):
        # Prefer explicit text-bearing fields in natural order.
        out = []
        for key in (
            "text",
            "markdown",
            "content",
            "value",
            "label",
            "caption",
            "children",
            "items",
            "blocks",
        ):
            if key in node:
                out.extend(_collect_text_from_node(node[key], depth + 1))
        return out
    return []


def _extract_slide_image_ref(slide_obj: Any, depth: int = 0) -> str | None:
    if depth > 10 or slide_obj is None:
        return None
    if isinstance(slide_obj, str):
        if _LIBRARY_REF_SCHEME_RE.match(slide_obj.strip()):
            return slide_obj.strip()
        return None
    if isinstance(slide_obj, list):
        for item in slide_obj:
            found = _extract_slide_image_ref(item, depth + 1)
            if found:
                return found
        return None
    if isinstance(slide_obj, dict):
        for key in (
            "image_ref",
            "imageUrl",
            "image_url",
            "libraryFileId",
            "library_file_id",
            "fileId",
            "file_id",
            "assetId",
            "asset_id",
            "src",
            "url",
        ):
            val = slide_obj.get(key)
            if (
                isinstance(val, str)
                and val.strip()
                and (
                    _LIBRARY_REF_SCHEME_RE.match(val.strip())
                    or key
                    in {
                        "libraryFileId",
                        "library_file_id",
                        "fileId",
                        "file_id",
                        "assetId",
                        "asset_id",
                    }
                )
            ):
                return val.strip()
        for val in slide_obj.values():
            found = _extract_slide_image_ref(val, depth + 1)
            if found:
                return found
    return None


def extract_granola_presentation_slides(
    page_source_id: str,
    *,
    checkpoint_data: dict[str, Any] | None = None,
    current_data: dict[str, Any] | None = None,
    fallback_title: str = "Untitled slides",
    fallback_markdown: str = "",
    asset_lookup: _AssetLookup | None = None,
) -> tuple[list[Slide], list[str]]:
    """Decode a `granola_presentation` Yjs checkpoint into native Kadan Space `Slide`s.

    Returns `(slides, warnings)`. Gracefully falls back to `current_data` / `fallback_markdown`
    if the Yjs payload is missing or malformed.
    """
    warnings: list[str] = []
    pres_state: dict[str, Any] | None = None

    # 1. Try decoding Yjs binary state updates from checkpoint_data or current_data.
    for container in (checkpoint_data, current_data):
        if not isinstance(container, dict):
            continue
        # Direct JSON presentationState if present.
        direct = _find_presentation_state(container)
        if direct is not None:
            pres_state = direct
            break
        raw_update = (
            container.get("yjs_state_update")
            or container.get("yjsStateUpdate")
            or container.get("state_update")
            or container.get("update")
        )
        if raw_update is not None:
            try:
                decoded = decode_yjs_update(raw_update)
                pres_state = _find_presentation_state(decoded)
                if pres_state is not None:
                    break
            except YjsDecodeError as err:
                warnings.append(
                    f"Presentation {page_source_id} Yjs checkpoint could not be decoded ({err}); used text fallback."
                )

    slides: list[Slide] = []
    if pres_state is not None:
        slides_by_id = (
            pres_state.get("slidesById") or pres_state.get("slides_by_id") or {}
        )
        if isinstance(slides_by_id, dict) and slides_by_id:
            raw_order = (
                pres_state.get("slideOrder")
                or pres_state.get("slide_order")
                or pres_state.get("slideIds")
                or pres_state.get("slide_ids")
                or pres_state.get("order")
            )
            ordered_ids: list[str] = []
            if isinstance(raw_order, list):
                for sid in raw_order:
                    key = str(sid)
                    if key in slides_by_id and key not in ordered_ids:
                        ordered_ids.append(key)
            remaining_ids = [str(k) for k in slides_by_id if str(k) not in ordered_ids]

            def _slide_sort_key(sid: str) -> tuple[int, float, str]:
                raw_slide = slides_by_id.get(sid)
                if isinstance(raw_slide, dict):
                    for order_key in ("order", "index", "position", "slideIndex"):
                        val = raw_slide.get(order_key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            return (0, float(val), sid)
                return (1, 0.0, sid)

            remaining_ids.sort(key=_slide_sort_key)
            ordered_ids.extend(remaining_ids)

            for idx, sid in enumerate(ordered_ids[:MAX_SLIDES_PER_DECK]):
                raw_slide = slides_by_id.get(sid)
                if not isinstance(raw_slide, dict):
                    continue
                raw_title = (
                    raw_slide.get("title")
                    or raw_slide.get("heading")
                    or raw_slide.get("header")
                    or ""
                )
                title = (
                    " ".join(_collect_text_from_node(raw_title)).strip()
                    if not isinstance(raw_title, str)
                    else raw_title.strip()
                )
                raw_notes = (
                    raw_slide.get("notes")
                    or raw_slide.get("speakerNotes")
                    or raw_slide.get("speaker_notes")
                    or ""
                )
                notes = (
                    "\n".join(_collect_text_from_node(raw_notes)).strip()
                    if not isinstance(raw_notes, str)
                    else raw_notes.strip()
                )

                body_parts: list[str] = []
                for body_key in (
                    "subtitle",
                    "body",
                    "content",
                    "markdown",
                    "text",
                    "bullets",
                    "elements",
                    "blocks",
                ):
                    val = raw_slide.get(body_key)
                    if val is None:
                        continue
                    extracted = _collect_text_from_node(val)
                    for piece in extracted:
                        if piece and piece != title and piece not in body_parts:
                            body_parts.append(piece)

                if not title and body_parts:
                    title = body_parts.pop(0)
                body = "\n\n".join(body_parts).strip()

                image_asset_id: UUID | None = None
                image_ref = _extract_slide_image_ref(raw_slide)
                if image_ref and asset_lookup is not None:
                    resolved = asset_lookup.resolve(image_ref)
                    if resolved is not None and resolved.is_image:
                        image_asset_id = resolved.asset_id

                if image_asset_id is not None:
                    layout = "split" if body else "image"
                elif idx == 0 and len(body) <= 240:
                    layout = "title"
                else:
                    layout = "text"

                slides.append(
                    Slide(
                        id=_deterministic_slide_id(page_source_id, sid, idx),
                        layout=layout,
                        title=title[:MAX_SLIDE_TITLE_LENGTH],
                        body=body[:MAX_SLIDE_TEXT_LENGTH],
                        notes=notes[:MAX_SLIDE_TEXT_LENGTH],
                        image_asset_id=image_asset_id,
                    )
                )

    # 2. Graceful fallback when no slides decoded from Yjs.
    if not slides:
        text = fallback_markdown.strip()
        if text:
            raw_sections = [
                sec.strip() for sec in re.split(r"\n\s*---+\s*\n", text) if sec.strip()
            ]
            for idx, section in enumerate(raw_sections[:MAX_SLIDES_PER_DECK]):
                lines = [ln.strip() for ln in section.splitlines() if ln.strip()]
                slide_title = lines[0].lstrip("#").strip() if lines else fallback_title
                slide_body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
                slides.append(
                    Slide(
                        id=_deterministic_slide_id(
                            page_source_id, f"fallback-{idx}", idx
                        ),
                        layout="title"
                        if idx == 0 and len(slide_body) <= 240
                        else "text",
                        title=slide_title[:MAX_SLIDE_TITLE_LENGTH],
                        body=slide_body[:MAX_SLIDE_TEXT_LENGTH],
                        notes="",
                        image_asset_id=None,
                    )
                )
        else:
            slides.append(
                Slide(
                    id=_deterministic_slide_id(page_source_id, "empty", 0),
                    layout="title",
                    title=fallback_title[:MAX_SLIDE_TITLE_LENGTH],
                    body="",
                    notes="",
                    image_asset_id=None,
                )
            )

    return slides, warnings


# ── Regular Chat Branch Extractor ─────────────────────────────────────────────


@dataclass
class ExtractedChatMessage:
    node_id: str
    role: str  # "user" | "assistant"
    content: str
    created_at: datetime | None
    asset_refs: list[str] = field(default_factory=list)


@dataclass
class ExtractedChatThread:
    conversation_id: str
    title: str
    created_at: datetime | None
    updated_at: datetime | None
    messages: list[ExtractedChatMessage] = field(default_factory=list)


def _extract_node_message(
    node_id: str,
    node: dict[str, Any],
) -> ExtractedChatMessage | None:
    msg = node.get("message")
    if not isinstance(msg, dict):
        return None

    author = msg.get("author")
    role = author.get("role") if isinstance(author, dict) else None
    if role not in {"user", "assistant"}:
        return None

    metadata = msg.get("metadata")
    if isinstance(metadata, dict):
        if metadata.get("is_visually_hidden_from_conversation") is True:
            return None
        if metadata.get("is_user_system_message") is True:
            return None

    recipient = msg.get("recipient")
    if role == "assistant" and isinstance(recipient, str):
        rec_clean = recipient.strip().lower()
        if rec_clean and rec_clean != "all":
            return None

    content = msg.get("content")
    if not isinstance(content, dict):
        return None
    content_type = str(content.get("content_type") or "text").strip().lower()
    if content_type in _IGNORED_CHAT_CONTENT_TYPES:
        return None

    text_chunks: list[str] = []
    asset_refs: list[str] = []

    parts = content.get("parts")
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, str):
                cleaned = _PRIVATE_USE_MARKER_RE.sub("", part).strip()
                if cleaned:
                    text_chunks.append(cleaned)
            elif isinstance(part, dict):
                part_type = str(part.get("content_type") or "").strip().lower()
                if part_type in {
                    "image_asset_pointer",
                    "audio_asset_pointer",
                    "real_time_user_audio_video_asset_pointer",
                }:
                    pointer = part.get("asset_pointer")
                    if isinstance(pointer, str) and pointer.strip():
                        asset_refs.append(pointer.strip())
                    # Preserve audio/video transcription text if present.
                    for sub_key in (
                        "audio_asset_pointer",
                        "video_container_asset_pointer",
                    ):
                        sub = part.get(sub_key)
                        if isinstance(sub, dict):
                            sub_ptr = sub.get("asset_pointer")
                            if isinstance(sub_ptr, str) and sub_ptr.strip():
                                asset_refs.append(sub_ptr.strip())
                    transcript = part.get("text") or part.get("transcription")
                    if isinstance(transcript, str) and transcript.strip():
                        text_chunks.append(transcript.strip())
                elif part_type == "audio_transcription":
                    transcript = part.get("text")
                    if isinstance(transcript, str) and transcript.strip():
                        text_chunks.append(transcript.strip())
                else:
                    raw_text = part.get("text")
                    if isinstance(raw_text, str) and raw_text.strip():
                        cleaned = _PRIVATE_USE_MARKER_RE.sub("", raw_text).strip()
                        if cleaned:
                            text_chunks.append(cleaned)
    elif isinstance(content.get("text"), str):
        cleaned = _PRIVATE_USE_MARKER_RE.sub("", content["text"]).strip()
        if cleaned:
            text_chunks.append(cleaned)

    if isinstance(metadata, dict) and isinstance(metadata.get("attachments"), list):
        for att in metadata["attachments"]:
            if not isinstance(att, dict):
                continue
            att_id = parse_library_file_id(att.get("id") or att.get("file_id"))
            if att_id and att_id not in asset_refs:
                asset_refs.append(att_id)

    body = "\n\n".join(text_chunks).strip()
    if not body and not asset_refs:
        return None

    created_at = _parse_timestamp(msg.get("create_time") or msg.get("created_at"))
    return ExtractedChatMessage(
        node_id=str(msg.get("id") or node_id),
        role=role,
        content=body[:MAX_MESSAGE_CONTENT_LENGTH],
        created_at=created_at,
        asset_refs=list(dict.fromkeys(asset_refs)),
    )


def extract_conversation_branch(conversation: dict[str, Any]) -> ExtractedChatThread:
    """Follow a ChatGPT conversation's active `current_node` branch from root to leaf."""
    conv_id = str(
        conversation.get("conversation_id") or conversation.get("id") or ""
    ).strip()
    if not conv_id:
        conv_id = f"conv-{uuid4()}"

    mapping = conversation.get("mapping")
    ordered_node_ids: list[str] = []
    if isinstance(mapping, dict) and mapping:
        current_node = conversation.get("current_node")
        if not isinstance(current_node, str) or current_node not in mapping:
            # Fallback: pick leaf node with latest message create_time.
            leaves = [
                nid
                for nid, n in mapping.items()
                if isinstance(n, dict) and not n.get("children")
            ]
            candidates = leaves or list(mapping.keys())

            def _leaf_ts(nid: str) -> float:
                node = mapping.get(nid)
                if isinstance(node, dict) and isinstance(node.get("message"), dict):
                    ts = _parse_timestamp(node["message"].get("create_time"))
                    if ts is not None:
                        return ts.timestamp()
                return -1.0

            current_node = max(candidates, key=_leaf_ts)

        visited: set[str] = set()
        cursor: str | None = current_node
        while cursor and cursor in mapping and cursor not in visited:
            visited.add(cursor)
            ordered_node_ids.append(cursor)
            node = mapping.get(cursor)
            parent = node.get("parent") if isinstance(node, dict) else None
            cursor = parent if isinstance(parent, str) else None
        ordered_node_ids.reverse()

    conv_created = _parse_timestamp(
        conversation.get("create_time") or conversation.get("created_at")
    )
    conv_updated = _parse_timestamp(
        conversation.get("update_time") or conversation.get("updated_at")
    )

    messages: list[ExtractedChatMessage] = []
    last_ts = conv_created
    for nid in ordered_node_ids:
        node = mapping[nid]
        if not isinstance(node, dict):
            continue
        extracted = _extract_node_message(nid, node)
        if extracted is None:
            continue
        if extracted.created_at is None:
            extracted.created_at = last_ts
        else:
            last_ts = extracted.created_at
        messages.append(extracted)

    if conv_created is None and messages:
        conv_created = messages[0].created_at
    if conv_updated is None and messages:
        conv_updated = messages[-1].created_at
    if (
        conv_created is not None
        and conv_updated is not None
        and conv_updated < conv_created
    ):
        conv_updated = conv_created

    first_user_text = next(
        (m.content for m in messages if m.role == "user" and m.content.strip()),
        "",
    )
    fallback_title = (
        suggest_fallback_title(first_user_text) if first_user_text else "Imported chat"
    )
    title = _clean_title(conversation.get("title"), fallback_title)

    return ExtractedChatThread(
        conversation_id=conv_id,
        title=title,
        created_at=conv_created,
        updated_at=conv_updated,
        messages=messages,
    )


# ── Sites Safe Unpacking (.bundle & Static Files) ─────────────────────────────


def sanitize_site_slug(raw_name: str, fallback_seed: str) -> str:
    """Produce a valid Kadan SiteSlug (`^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$`)."""
    lowered = re.sub(r"[^a-z0-9_-]+", "-", raw_name.strip().lower())
    lowered = re.sub(r"-{2,}", "-", lowered).strip("-_")
    if len(lowered) < 2:
        digest = hashlib.sha256(fallback_seed.encode("utf-8")).hexdigest()[:8]
        lowered = f"site-{digest}"
    if len(lowered) > 64:
        lowered = lowered[:64].rstrip("-_")
    if len(lowered) < 2 or not lowered[0].isalnum() or not lowered[-1].isalnum():
        digest = hashlib.sha256(fallback_seed.encode("utf-8")).hexdigest()[:8]
        lowered = f"site-{digest}"
    return lowered


def _safe_git_env() -> dict[str, str]:
    """Minimal environment for running `git` safely on Linux and Windows with zero user config."""
    env: dict[str, str] = {}
    for key in (
        "PATH",
        "SYSTEMROOT",
        "COMSPEC",
        "WINDIR",
        "TEMP",
        "TMP",
        "PATHEXT",
    ):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ALLOW_PROTOCOL"] = "file"
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    return env


def _run_safe_git(
    args: Sequence[str],
    *,
    cwd: Path,
    hooks_dir: Path,
) -> subprocess.CompletedProcess[bytes]:
    cmd = [
        "git",
        "-c",
        f"core.hooksPath={hooks_dir}",
        "-c",
        "core.symlinks=false",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.autocrlf=false",
        "-c",
        "submodule.recurse=false",
        "-c",
        "protocol.allow=never",
        "-c",
        "protocol.file.allow=always",
        *args,
    ]
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=_safe_git_env(),
        capture_output=True,
        check=False,
        timeout=GIT_SUBPROCESS_TIMEOUT_SECONDS,
    )


def _select_static_root_prefix(raw_paths: Sequence[str]) -> str:
    """Pick the static build output root (`dist/`, `build/`, `public/`, `out/`, or root)."""
    for candidate in ("dist/", "build/", "public/", "out/"):
        matching = [p for p in raw_paths if p.startswith(candidate)]
        if any(p == f"{candidate}index.html" for p in matching):
            return candidate
    for candidate in ("dist/", "build/", "public/", "out/"):
        matching = [p for p in raw_paths if p.startswith(candidate)]
        if any(p.lower().endswith(".html") for p in matching):
            return candidate
    return ""


def _build_site_file_input(rel_path: str, payload: bytes) -> SiteFileInput:
    _, ext = posixpath.splitext(rel_path.lower())
    if ext in _TEXT_SITE_EXTENSIONS:
        try:
            text = payload.decode("utf-8")
            return SiteFileInput(path=rel_path, content=text)
        except UnicodeDecodeError:
            pass
    return SiteFileInput(
        path=rel_path,
        content_base64=base64.b64encode(payload).decode("ascii"),
    )


def _choose_site_entry_file(files: Sequence[SiteFileInput]) -> str:
    paths = [f.path for f in files]
    if "index.html" in paths:
        return "index.html"
    for path in paths:
        if path.lower().endswith(".html"):
            return path
    return paths[0]


def extract_git_bundle_files(bundle_path: Path) -> tuple[list[SiteFileInput], str]:
    """Safely unpack static site files from a git `.bundle` with ZERO hooks and ZERO checkout.

    Inspects objects directly via a bare repo + `git ls-tree -r -z` + `git cat-file blob`,
    strictly rejecting symlinks (`120000`), submodules (`160000`), and any traversal or
    Windows-unsafe paths.
    """
    with tempfile.TemporaryDirectory(prefix="kadan-site-bundle-") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        bare_dir = tmp_root / "repo.git"
        hooks_dir = tmp_root / "empty-hooks"
        bare_dir.mkdir(parents=True, exist_ok=True)
        hooks_dir.mkdir(parents=True, exist_ok=True)

        init_proc = _run_safe_git(
            ["init", "--bare", "--template=", str(bare_dir)],
            cwd=tmp_root,
            hooks_dir=hooks_dir,
        )
        if init_proc.returncode != 0:
            raise ServiceError(
                "Kadan could not prepare a temporary sandbox to unpack the site bundle.",
                500,
                "site_unpack_failed",
            )

        heads_proc = _run_safe_git(
            ["-C", str(bare_dir), "bundle", "list-heads", str(bundle_path)],
            cwd=tmp_root,
            hooks_dir=hooks_dir,
        )
        if heads_proc.returncode != 0:
            raise ServiceError(
                "This ChatGPT site bundle could not be read.",
                422,
                "invalid_site_bundle",
            )

        heads: list[tuple[str, str]] = []
        for line in heads_proc.stdout.decode("utf-8", errors="replace").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                heads.append((parts[0], parts[1]))
        if not heads:
            raise ServiceError(
                "This ChatGPT site bundle does not contain any branches.",
                422,
                "empty_site_bundle",
            )

        preferred_ref: str | None = None
        for want in ("HEAD", "refs/heads/main", "refs/heads/master"):
            for _, ref_name in heads:
                if ref_name == want:
                    preferred_ref = ref_name
                    break
            if preferred_ref:
                break
        if preferred_ref is None:
            preferred_ref = heads[0][1]

        fetch_proc = _run_safe_git(
            [
                "-C",
                str(bare_dir),
                "fetch",
                "--no-tags",
                "--no-recurse-submodules",
                str(bundle_path),
                f"{preferred_ref}:refs/imported/head",
            ],
            cwd=tmp_root,
            hooks_dir=hooks_dir,
        )
        if fetch_proc.returncode != 0:
            raise ServiceError(
                "Kadan could not unpack objects from this ChatGPT site bundle.",
                422,
                "invalid_site_bundle",
            )

        tree_proc = _run_safe_git(
            ["-C", str(bare_dir), "ls-tree", "-r", "-z", "refs/imported/head"],
            cwd=tmp_root,
            hooks_dir=hooks_dir,
        )
        if tree_proc.returncode != 0:
            raise ServiceError(
                "Kadan could not inspect files inside this ChatGPT site bundle.",
                422,
                "invalid_site_bundle",
            )

        raw_entries: list[tuple[str, str]] = []  # (path, blob_oid)
        for record in tree_proc.stdout.split(b"\x00"):
            if not record:
                continue
            tab_idx = record.find(b"\t")
            if tab_idx < 0:
                continue
            meta_bytes = record[:tab_idx]
            path_str = record[tab_idx + 1 :].decode("utf-8", errors="strict")
            meta_parts = meta_bytes.decode("ascii", errors="strict").split()
            if len(meta_parts) != 3:
                continue
            mode, obj_type, oid = meta_parts
            if mode == "120000":
                raise SiteBundleSecurityError(
                    f"Site bundle contains a disallowed symlink: '{path_str}'."
                )
            if mode == "160000":
                raise SiteBundleSecurityError(
                    f"Site bundle contains a disallowed git submodule: '{path_str}'."
                )
            if obj_type != "blob":
                continue
            # Validate raw path before prefix stripping to block traversal anywhere in the repo.
            try:
                validate_site_file_path(path_str)
            except ServiceError as err:
                raise SiteBundleSecurityError(
                    f"Site bundle contains an unsafe file path '{path_str}': {err}"
                ) from err
            raw_entries.append((path_str, oid))

        if not raw_entries:
            raise ServiceError(
                "This ChatGPT site bundle contains no files.", 422, "empty_site_bundle"
            )

        prefix = _select_static_root_prefix([p for p, _ in raw_entries])
        selected: list[tuple[str, str]] = []
        for path_str, oid in raw_entries:
            if prefix:
                if not path_str.startswith(prefix):
                    continue
                rel = path_str[len(prefix) :]
            else:
                if path_str.startswith(("node_modules/", ".git/")):
                    continue
                rel = path_str
            try:
                safe_rel = validate_site_file_path(rel)
            except ServiceError as err:
                raise SiteBundleSecurityError(
                    f"Site bundle contains an unsafe file path '{rel}': {err}"
                ) from err
            selected.append((safe_rel, oid))

        if not selected:
            raise ServiceError(
                "This ChatGPT site bundle contains no publishable static files.",
                422,
                "empty_site_bundle",
            )
        if len(selected) > MAX_SITE_FILE_COUNT:
            raise ServiceError(
                f"Site bundle exceeds the {MAX_SITE_FILE_COUNT}-file limit.",
                422,
                "site_too_large",
            )

        files: list[SiteFileInput] = []
        total_bytes = 0
        for rel_path, oid in sorted(selected, key=lambda item: item[0]):
            blob_proc = _run_safe_git(
                ["-C", str(bare_dir), "cat-file", "blob", oid],
                cwd=tmp_root,
                hooks_dir=hooks_dir,
            )
            if blob_proc.returncode != 0:
                raise ServiceError(
                    f"Could not read '{rel_path}' from site bundle.",
                    422,
                    "invalid_site_bundle",
                )
            payload = blob_proc.stdout
            if len(payload) > MAX_SITE_FILE_BYTES:
                raise ServiceError(
                    f"Site file '{rel_path}' exceeds the 10 MiB per-file limit.",
                    422,
                    "site_file_too_large",
                )
            total_bytes += len(payload)
            if total_bytes > MAX_SITE_TOTAL_BYTES:
                raise ServiceError(
                    "Site bundle exceeds the 50 MiB total size limit.",
                    422,
                    "site_too_large",
                )
            files.append(_build_site_file_input(rel_path, payload))

        return files, _choose_site_entry_file(files)


def _extract_direct_zip_site_files(
    zf: zipfile.ZipFile,
    index: ChatGptArchiveIndex,
    site_dir: str,
    entries: Sequence[str],
) -> tuple[list[SiteFileInput], str]:
    """Safely extract direct static site files from a zip's `sites/<site_dir>/` subtree."""
    site_prefix = f"sites/{site_dir}/"
    raw_members: list[tuple[str, zipfile.ZipInfo]] = []

    for norm in entries:
        info = index.normalized_to_info[norm]
        if _is_zip_symlink(info):
            raise SiteBundleSecurityError(
                f"Site archive contains a disallowed symlink: '{norm}'."
            )
        if not norm.startswith(site_prefix):
            continue
        rel = norm[len(site_prefix) :]
        lower_rel = rel.lower()
        if lower_rel in {
            "project.json",
            "metadata.json",
            "site.json",
            "deployments.json",
            "deployment.json",
        } or lower_rel.endswith(".bundle"):
            continue
        try:
            safe_rel = validate_site_file_path(rel)
        except ServiceError as err:
            raise SiteBundleSecurityError(
                f"Site archive contains an unsafe file path '{rel}': {err}"
            ) from err
        raw_members.append((safe_rel, info))

    # Also inspect raw unsafe_entries belonging to this site to reject traversal explicitly.
    for raw_unsafe in index.unsafe_entries:
        cleaned = raw_unsafe.replace("\\", "/").lstrip("/")
        if index.wrapper_prefix and cleaned.startswith(index.wrapper_prefix):
            cleaned = cleaned[len(index.wrapper_prefix) :]
        if cleaned.startswith(site_prefix):
            raise SiteBundleSecurityError(
                f"Site archive contains an unsafe path traversal entry: '{raw_unsafe}'."
            )

    if not raw_members:
        raise ServiceError(
            f"Site '{site_dir}' contains no publishable static files.",
            422,
            "empty_site_bundle",
        )

    prefix = _select_static_root_prefix([p for p, _ in raw_members])
    files: list[SiteFileInput] = []
    total_bytes = 0
    for rel, info in sorted(raw_members, key=lambda item: item[0]):
        if prefix:
            if not rel.startswith(prefix):
                continue
            final_rel = rel[len(prefix) :]
        else:
            final_rel = rel
        safe_final = validate_site_file_path(final_rel)
        if info.file_size > MAX_SITE_FILE_BYTES:
            raise ServiceError(
                f"Site file '{safe_final}' exceeds the 10 MiB per-file limit.",
                422,
                "site_file_too_large",
            )
        with zf.open(info, "r") as handle:
            payload = handle.read(MAX_SITE_FILE_BYTES + 1)
        if len(payload) > MAX_SITE_FILE_BYTES:
            raise ServiceError(
                f"Site file '{safe_final}' exceeds the 10 MiB per-file limit.",
                422,
                "site_file_too_large",
            )
        total_bytes += len(payload)
        if total_bytes > MAX_SITE_TOTAL_BYTES:
            raise ServiceError(
                "Site exceeds the 50 MiB total size limit.", 422, "site_too_large"
            )
        files.append(_build_site_file_input(safe_final, payload))
        if len(files) > MAX_SITE_FILE_COUNT:
            raise ServiceError(
                f"Site exceeds the {MAX_SITE_FILE_COUNT}-file limit.",
                422,
                "site_too_large",
            )

    if not files:
        raise ServiceError(
            f"Site '{site_dir}' contains no publishable static files.",
            422,
            "empty_site_bundle",
        )
    return files, _choose_site_entry_file(files)


# ── Deterministic Importer Orchestration ──────────────────────────────────────


@dataclass
class CategoryImportOutcome:
    category: ChatGptImportCategory
    imported: int = 0
    skipped: int = 0
    failed: int = 0
    total: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    unresolved_assets: list[str] = field(default_factory=list)
    imported_kadan_ids: list[str] = field(default_factory=list)
    skipped_kadan_ids: list[str] = field(default_factory=list)

    def to_summary(self) -> ChatGptImportCategorySummary:
        return ChatGptImportCategorySummary(
            imported=self.imported,
            skipped=self.skipped,
            failed=self.failed,
        )

    def to_progress(
        self, *, status: str = "completed"
    ) -> ChatGptImportCategoryProgress:
        return ChatGptImportCategoryProgress(
            status=status,  # type: ignore[arg-type]
            total_items=self.total,
            processed_items=self.imported + self.skipped + self.failed,
            imported_items=self.imported,
            skipped_items=self.skipped,
            failed_items=self.failed,
        )


@dataclass
class DeterministicImportResult:
    outcomes: dict[ChatGptImportCategory, CategoryImportOutcome] = field(
        default_factory=dict
    )
    summary: ChatGptImportSummary = field(default_factory=ChatGptImportSummary)


class ChatGptDeterministicImporter:
    """Idempotent deterministic importer for Images/Library, Space, Regular Chat, and Sites.

    Designed to be invoked either directly or by `services/kadan/kadan/runner/` (#773)
    with a custom LLM `folder_namer` and live progress callback.
    """

    def __init__(self, services: LocalServices) -> None:
        self.services = services

    async def _load_existing_asset_lookup(self, agent_key: str) -> _AssetLookup:
        lookup = _AssetLookup()
        offset = 0
        page_size = 500
        while True:
            entries = await self.services.chatgpt_imports.list_ledger(
                agent_key,
                source_type=LEDGER_LIBRARY_FILE,
                limit=page_size,
                offset=offset,
            )
            for entry in entries:
                try:
                    asset_uuid = UUID(entry.kadan_id)
                except ValueError:
                    continue
                meta = entry.metadata if isinstance(entry.metadata, dict) else {}
                filename = str(meta.get("filename") or "")
                is_image = bool(meta.get("is_image", False))
                raw_aliases = meta.get("aliases")
                aliases = (
                    [str(a) for a in raw_aliases if isinstance(a, str)]
                    if isinstance(raw_aliases, list)
                    else []
                )
                lookup.register(
                    entry.source_id, asset_uuid, filename, is_image, aliases=aliases
                )
            if len(entries) < page_size:
                break
            offset += len(entries)
        return lookup

    # ── 1. Images & Library Files Importer ────────────────────────────────────

    async def import_images_library(
        self,
        agent_key: str,
        archive_path: Path,
        *,
        folder_namer: FolderNamer | None = None,
        asset_lookup: _AssetLookup | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> CategoryImportOutcome:
        outcome = CategoryImportOutcome(category="images_library")
        namer: FolderNamer = folder_namer or default_library_folder_namer
        lookup = (
            asset_lookup
            if asset_lookup is not None
            else await self._load_existing_asset_lookup(agent_key)
        )

        with zipfile.ZipFile(archive_path, "r") as zf:
            index = ChatGptArchiveIndex.from_zipfile(zf)
            blob_lookup = _build_zip_blob_lookup(index)
            asset_filenames: dict[str, str] = {}
            if index.asset_filenames_entry is not None:
                try:
                    asset_filenames = _parse_asset_filenames_map(
                        index.read_json(zf, index.asset_filenames_entry)
                    )
                except (json.JSONDecodeError, UnicodeDecodeError):
                    _append_capped(
                        outcome.warnings,
                        "conversation_asset_file_names.json could not be parsed.",
                        MAX_SUMMARY_WARNINGS,
                    )

            candidates: list[_LibraryFileCandidate] = []
            seen_source_ids: set[str] = set()
            matched_zip_entries: set[str] = set()

            # A. Records from `library_files.json`
            if index.library_files_entry is not None:
                try:
                    raw_lib = index.read_json(zf, index.library_files_entry)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raw_lib = []
                    _append_capped(
                        outcome.warnings,
                        "library_files.json could not be parsed.",
                        MAX_SUMMARY_WARNINGS,
                    )
                for rec in _extract_library_file_records(raw_lib):
                    source_id = parse_library_file_id(
                        rec.get("id") or rec.get("file_id") or rec.get("asset_id")
                    )
                    if not source_id or source_id in seen_source_ids:
                        continue
                    seen_source_ids.add(source_id)
                    aliases: list[str] = []
                    for alias_key in (
                        "file_id",
                        "asset_id",
                        "pointer",
                        "file_drive_id",
                    ):
                        alt = parse_library_file_id(rec.get(alias_key))
                        if alt and alt != source_id and alt not in aliases:
                            aliases.append(alt)

                    mime_type = (
                        rec.get("mime_type")
                        or rec.get("content_type")
                        or rec.get("media_type")
                    )
                    mime_str = (
                        str(mime_type).strip()
                        if isinstance(mime_type, str) and mime_type.strip()
                        else None
                    )
                    raw_name = (
                        rec.get("file_name")
                        or rec.get("filename")
                        or rec.get("name")
                        or asset_filenames.get(source_id)
                        or source_id
                    )
                    filename = _ensure_extension(str(raw_name), mime_str)
                    title = _clean_title(rec.get("title") or filename, filename)
                    directory_id = _parse_directory_id(rec.get("directory_id"))
                    created_at = _parse_timestamp(
                        rec.get("created_at") or rec.get("create_time")
                    )
                    updated_at = (
                        _parse_timestamp(
                            rec.get("updated_at") or rec.get("update_time")
                        )
                        or created_at
                    )
                    zip_entry = _find_blob_for_library_file(
                        source_id, filename, aliases, blob_lookup
                    )
                    if zip_entry is not None:
                        matched_zip_entries.add(zip_entry)
                    candidates.append(
                        _LibraryFileCandidate(
                            source_id=source_id,
                            filename=filename,
                            title=title,
                            mime_type=mime_str,
                            directory_id=directory_id,
                            created_at=created_at,
                            updated_at=updated_at,
                            zip_entry=zip_entry,
                            aliases=aliases,
                        )
                    )

            # B. Standalone `.dat` / media blobs in the zip not listed in `library_files.json`
            for entry in index.media_entries:
                if entry in matched_zip_entries:
                    continue
                base = posixpath.basename(entry)
                stem, ext = posixpath.splitext(base)
                match = re.match(
                    r"^(file[_-][A-Za-z0-9]+)(?:[-_.]|$)", base, re.IGNORECASE
                )
                source_id = match.group(1) if match else entry
                if source_id in seen_source_ids:
                    continue
                seen_source_ids.add(source_id)
                mapped_name = (
                    asset_filenames.get(source_id)
                    or asset_filenames.get(stem)
                    or asset_filenames.get(base)
                )
                raw_name = mapped_name or base
                guessed_mime = DETERMINISTIC_WEB_MIME_TYPES.get(ext.lower())
                filename = _ensure_extension(raw_name, guessed_mime)
                info = index.normalized_to_info[entry]
                try:
                    entry_dt = datetime(*info.date_time, tzinfo=UTC)
                except ValueError:
                    entry_dt = None
                aliases = list(dict.fromkeys([entry, base, stem]))
                candidates.append(
                    _LibraryFileCandidate(
                        source_id=source_id,
                        filename=filename,
                        title=_clean_title(filename, filename),
                        mime_type=guessed_mime,
                        directory_id=None,  # Top-level Space
                        created_at=entry_dt,
                        updated_at=entry_dt,
                        zip_entry=entry,
                        aliases=aliases,
                    )
                )

            outcome.total = len(candidates)
            if not candidates:
                if on_progress is not None:
                    await _maybe_await(
                        on_progress("images_library", outcome.to_progress())
                    )
                return outcome

            # Bulk-check Tsuchi ledger for already-imported library files & directories.
            existing_files = await self.services.chatgpt_imports.lookup_ledger_map(
                agent_key,
                LEDGER_LIBRARY_FILE,
                [c.source_id for c in candidates],
            )
            directory_buckets: dict[str, list[str]] = {}
            for cand in candidates:
                if cand.directory_id is not None:
                    directory_buckets.setdefault(cand.directory_id, []).append(
                        cand.filename
                    )
            existing_dirs = await self.services.chatgpt_imports.lookup_ledger_map(
                agent_key,
                LEDGER_LIBRARY_DIRECTORY,
                list(directory_buckets.keys()),
            )
            dir_folder_ids: dict[str, UUID] = {}
            for dir_id, entry in existing_dirs.items():
                try:
                    dir_folder_ids[dir_id] = UUID(entry.kadan_id)
                except ValueError:
                    pass

            # Create Space folders for new non-root directory_ids using pluggable folder_namer.
            new_dir_ledger: list[ChatGptImportLedgerEntryInput] = []
            for dir_id, filenames in sorted(directory_buckets.items()):
                if dir_id in dir_folder_ids:
                    continue
                # Only create a folder if at least one candidate in this bucket has a blob
                # and is not yet imported.
                needs_folder = any(
                    c.directory_id == dir_id
                    and c.zip_entry is not None
                    and c.source_id not in existing_files
                    for c in candidates
                )
                if not needs_folder:
                    continue
                raw_folder_name = await _maybe_await(namer(dir_id, filenames))
                folder_name = _clean_title(
                    raw_folder_name, default_library_folder_namer(dir_id, filenames)
                )
                created_folder = await self.services.space.create_folder(
                    agent_key, folder_name, parent_id=None
                )
                dir_folder_ids[dir_id] = created_folder.id
                new_dir_ledger.append(
                    ChatGptImportLedgerEntryInput(
                        source_type=LEDGER_LIBRARY_DIRECTORY,
                        source_id=dir_id,
                        kadan_id=str(created_folder.id),
                        metadata={
                            "folder_name": folder_name,
                            "sample_filenames": filenames[:20],
                        },
                    )
                )
            if new_dir_ledger:
                await self.services.chatgpt_imports.upsert_ledger(
                    agent_key, new_dir_ledger
                )

            # Stream-upload each unimported file into Kadan Space / Tsuchi asset storage.
            ledger_to_upsert: list[ChatGptImportLedgerEntryInput] = []
            for cand in candidates:
                existing = existing_files.get(cand.source_id)
                if existing is not None:
                    outcome.skipped += 1
                    outcome.skipped_kadan_ids.append(existing.kadan_id)
                    try:
                        meta = (
                            existing.metadata
                            if isinstance(existing.metadata, dict)
                            else {}
                        )
                        lookup.register(
                            cand.source_id,
                            UUID(existing.kadan_id),
                            str(meta.get("filename") or cand.filename),
                            bool(meta.get("is_image", False)),
                            aliases=cand.aliases,
                        )
                    except ValueError:
                        pass
                    continue

                if cand.zip_entry is None:
                    _append_capped(
                        outcome.unresolved_assets,
                        f"{cand.source_id} ({cand.filename})",
                        MAX_UNRESOLVED_ASSETS,
                    )
                    outcome.skipped += 1
                    continue

                folder_id = (
                    dir_folder_ids.get(cand.directory_id)
                    if cand.directory_id is not None
                    else None
                )
                asset_id = _deterministic_asset_id(agent_key, cand.source_id)
                info = index.normalized_to_info[cand.zip_entry]
                if _is_zip_symlink(info):
                    _append_capped(
                        outcome.warnings,
                        f"Skipped symlinked file '{cand.filename}' in export archive.",
                        MAX_SUMMARY_WARNINGS,
                    )
                    outcome.skipped += 1
                    continue

                try:
                    asset = await self._stream_zip_member_as_asset(
                        zf=zf,
                        info=info,
                        agent_key=agent_key,
                        asset_id=asset_id,
                        filename=cand.filename,
                        title=cand.title,
                        folder_id=folder_id,
                    )
                except ServiceError as err:
                    outcome.failed += 1
                    _append_capped(
                        outcome.errors,
                        f"Could not import file '{cand.filename}': {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                    continue

                outcome.imported += 1
                outcome.imported_kadan_ids.append(str(asset.id))
                lookup.register(
                    cand.source_id,
                    asset.id,
                    asset.filename,
                    asset.is_image,
                    aliases=cand.aliases,
                )
                meta_payload: dict[str, JsonValue] = {
                    "filename": asset.filename,
                    "title": asset.title,
                    "media_type": asset.media_type,
                    "is_image": asset.is_image,
                    "directory_id": cand.directory_id,
                    "folder_id": str(folder_id) if folder_id else None,
                    "aliases": cand.aliases[:16],
                }
                if cand.created_at is not None:
                    meta_payload["source_created_at"] = cand.created_at.isoformat()
                ledger_to_upsert.append(
                    ChatGptImportLedgerEntryInput(
                        source_type=LEDGER_LIBRARY_FILE,
                        source_id=cand.source_id,
                        kadan_id=str(asset.id),
                        source_updated_at=cand.updated_at,
                        metadata=meta_payload,
                    )
                )

                if on_progress is not None and (
                    (outcome.imported + outcome.skipped + outcome.failed) % 25 == 0
                ):
                    await _maybe_await(
                        on_progress(
                            "images_library",
                            outcome.to_progress(status="running"),
                        )
                    )

            if ledger_to_upsert:
                await self.services.chatgpt_imports.upsert_ledger(
                    agent_key, ledger_to_upsert
                )

        if on_progress is not None:
            await _maybe_await(on_progress("images_library", outcome.to_progress()))
        return outcome

    async def _stream_zip_member_as_asset(
        self,
        *,
        zf: zipfile.ZipFile,
        info: zipfile.ZipInfo,
        agent_key: str,
        asset_id: UUID,
        filename: str,
        title: str,
        folder_id: UUID | None,
    ) -> Asset:
        """Copy one zip member in 64 KiB chunks into a disk-spooled file and upload."""
        with tempfile.SpooledTemporaryFile(
            max_size=SPOOL_MAX_BYTES, mode="w+b"
        ) as spool:

            def _copy_entry() -> None:
                with zf.open(info, "r") as src:
                    while chunk := src.read(64 * 1024):
                        spool.write(chunk)
                spool.seek(0)

            await asyncio.to_thread(_copy_entry)
            return await upload_asset_stream(
                self.services,
                agent_key,
                asset_id,
                spool,
                filename,
                title=title,
                folder_id=folder_id,
            )

    # ── 2. Space Importer (`spaces/` + `pages/` + `granola_presentation`) ────

    async def import_spaces_pages(
        self,
        agent_key: str,
        archive_path: Path,
        *,
        asset_lookup: _AssetLookup | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> CategoryImportOutcome:
        outcome = CategoryImportOutcome(category="spaces_pages")
        lookup = (
            asset_lookup
            if asset_lookup is not None
            else await self._load_existing_asset_lookup(agent_key)
        )

        with zipfile.ZipFile(archive_path, "r") as zf:
            index = ChatGptArchiveIndex.from_zipfile(zf)

            spaces: list[dict[str, Any]] = []
            for space_dir, meta_path in sorted(index.space_metadata_entries.items()):
                try:
                    raw_meta = index.read_json(zf, meta_path)
                    if isinstance(raw_meta, dict):
                        merged = dict(raw_meta)
                        merged.setdefault("_dir_id", space_dir)
                        spaces.append(merged)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    _append_capped(
                        outcome.warnings,
                        f"Space metadata '{meta_path}' could not be parsed.",
                        MAX_SUMMARY_WARNINGS,
                    )

            page_nodes: list[SpaceNode] = []
            for page_dir, entries in sorted(index.page_entries.items()):
                node = self._load_space_page_node(zf, index, page_dir, entries, outcome)
                if node is not None:
                    page_nodes.append(node)

        forest = build_space_tree(spaces, page_nodes)
        outcome.total = len(forest.ordered_nodes)
        if not forest.ordered_nodes:
            if on_progress is not None:
                await _maybe_await(on_progress("spaces_pages", outcome.to_progress()))
            return outcome

        # Bulk-check Tsuchi ledger for existing pages & decks.
        page_ids = [n.page_id for n in forest.ordered_nodes]
        existing_pages = await self.services.chatgpt_imports.lookup_ledger_map(
            agent_key, LEDGER_SPACE_PAGE, page_ids
        )
        existing_decks = await self.services.chatgpt_imports.lookup_ledger_map(
            agent_key, LEDGER_SPACE_DECK, page_ids
        )

        page_id_to_kadan: dict[str, UUID] = {}
        deck_page_ids: set[str] = set()
        for node in forest.ordered_nodes:
            if node.document_type == "granola_presentation":
                deck_page_ids.update(_page_key_variants(node.page_id))
            existing = existing_decks.get(node.page_id) or existing_pages.get(
                node.page_id
            )
            if existing is not None:
                try:
                    uid = UUID(existing.kadan_id)
                    for variant in _page_key_variants(node.page_id):
                        page_id_to_kadan[variant] = uid
                except ValueError:
                    pass

        # Pass 1: Create Space items in topological order (parents before children).
        created_pages_for_link_rewrite: list[
            tuple[SpaceNode, UUID, int, str, str, list[UUID]]
        ] = []
        ledger_to_upsert: list[ChatGptImportLedgerEntryInput] = []

        for node in forest.ordered_nodes:
            existing = existing_decks.get(node.page_id) or existing_pages.get(
                node.page_id
            )
            if existing is not None:
                outcome.skipped += 1
                outcome.skipped_kadan_ids.append(existing.kadan_id)
                continue

            parent_uuid: UUID | None = None
            if node.assigned_parent_id is not None:
                parent_uuid = page_id_to_kadan.get(node.assigned_parent_id)

            try:
                if node.document_type == "granola_presentation":
                    slides, slide_warnings = extract_granola_presentation_slides(
                        node.page_id,
                        checkpoint_data=node.checkpoint_data,
                        current_data=node.current_data,
                        fallback_title=node.title,
                        fallback_markdown=node.markdown,
                        asset_lookup=lookup,
                    )
                    for warn in slide_warnings:
                        _append_capped(outcome.warnings, warn, MAX_SUMMARY_WARNINGS)
                    slide_attachments = list(
                        dict.fromkeys(
                            s.image_asset_id
                            for s in slides
                            if s.image_asset_id is not None
                        )
                    )[:100]
                    created = await self.services.space.create_slides(
                        agent_key,
                        node.title,
                        slides,
                        parent_id=parent_uuid,
                        attachment_ids=slide_attachments or None,
                    )
                    ledger_type = LEDGER_SPACE_DECK
                else:
                    resolved_md, attachment_ids, unresolved = (
                        resolve_library_file_references(
                            node.markdown, agent_key, lookup
                        )
                    )
                    for ref in unresolved:
                        _append_capped(
                            outcome.unresolved_assets, ref, MAX_UNRESOLVED_ASSETS
                        )
                    rewritten_md = rewrite_space_markdown_links(
                        resolved_md, page_id_to_kadan, deck_page_ids
                    )[:MAX_PAGE_MARKDOWN_LENGTH]
                    created = await self.services.space.create_page(
                        agent_key,
                        node.title,
                        rewritten_md,
                        parent_uuid,
                        attachment_ids=attachment_ids or None,
                    )
                    ledger_type = LEDGER_SPACE_PAGE
                    if _SPACE_LINK_RE.search(rewritten_md):
                        created_pages_for_link_rewrite.append(
                            (
                                node,
                                created.id,
                                created.version,
                                resolved_md,
                                rewritten_md,
                                attachment_ids,
                            )
                        )
            except ServiceError as err:
                outcome.failed += 1
                _append_capped(
                    outcome.errors,
                    f"Could not import Space item '{node.title}': {err}",
                    MAX_SUMMARY_WARNINGS,
                )
                continue

            for variant in _page_key_variants(node.page_id):
                page_id_to_kadan[variant] = created.id
            outcome.imported += 1
            outcome.imported_kadan_ids.append(str(created.id))
            ledger_to_upsert.append(
                ChatGptImportLedgerEntryInput(
                    source_type=ledger_type,
                    source_id=node.page_id,
                    kadan_id=str(created.id),
                    source_updated_at=node.updated_at,
                    metadata={
                        "title": node.title,
                        "document_type": node.document_type,
                        "parent_page_id": node.assigned_parent_id,
                        "space_id": node.space_id,
                    },
                )
            )
            if on_progress is not None and (
                (outcome.imported + outcome.skipped + outcome.failed) % 20 == 0
            ):
                await _maybe_await(
                    on_progress("spaces_pages", outcome.to_progress(status="running"))
                )

        # Pass 2: Rewrite forward / cross-branch internal Space links now that all IDs are known.
        for (
            node,
            page_uuid,
            version,
            resolved_md,
            pass1_md,
            attachment_ids,
        ) in created_pages_for_link_rewrite:
            final_md = rewrite_space_markdown_links(
                resolved_md, page_id_to_kadan, deck_page_ids
            )[:MAX_PAGE_MARKDOWN_LENGTH]
            if final_md == pass1_md:
                continue
            try:
                await self.services.space.update_page(
                    agent_key,
                    page_uuid,
                    node.title,
                    final_md,
                    version,
                    attachment_ids=attachment_ids or None,
                )
            except ServiceError as err:
                _append_capped(
                    outcome.warnings,
                    f"Could not update internal links on '{node.title}': {err}",
                    MAX_SUMMARY_WARNINGS,
                )

        if ledger_to_upsert:
            await self.services.chatgpt_imports.upsert_ledger(
                agent_key, ledger_to_upsert
            )

        if on_progress is not None:
            await _maybe_await(on_progress("spaces_pages", outcome.to_progress()))
        return outcome

    def _load_space_page_node(
        self,
        zf: zipfile.ZipFile,
        index: ChatGptArchiveIndex,
        page_dir: str,
        entries: Sequence[str],
        outcome: CategoryImportOutcome,
    ) -> SpaceNode | None:
        meta_entry = next(
            (e for e in entries if e.lower().endswith("/metadata.json")), None
        )
        current_entry = next(
            (e for e in entries if e.lower().endswith("/content/current.json")), None
        )
        checkpoint_entries = sorted(
            e
            for e in entries
            if "/content/checkpoints/" in e.lower() and e.lower().endswith(".json")
        )

        meta: dict[str, Any] = {}
        if meta_entry is not None:
            try:
                loaded = index.read_json(zf, meta_entry)
                if isinstance(loaded, dict):
                    meta = loaded
            except (json.JSONDecodeError, UnicodeDecodeError):
                _append_capped(
                    outcome.warnings,
                    f"Page metadata '{meta_entry}' could not be parsed.",
                    MAX_SUMMARY_WARNINGS,
                )

        current: dict[str, Any] | None = None
        if current_entry is not None:
            try:
                loaded_curr = index.read_json(zf, current_entry)
                if isinstance(loaded_curr, dict):
                    current = loaded_curr
            except (json.JSONDecodeError, UnicodeDecodeError):
                _append_capped(
                    outcome.warnings,
                    f"Page content '{current_entry}' could not be parsed.",
                    MAX_SUMMARY_WARNINGS,
                )

        checkpoint: dict[str, Any] | None = None
        if checkpoint_entries:
            # Prefer the latest checkpoint deterministically.
            for ckpt_path in reversed(checkpoint_entries):
                try:
                    loaded_ckpt = index.read_json(zf, ckpt_path)
                    if isinstance(loaded_ckpt, dict):
                        checkpoint = loaded_ckpt
                        break
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

        page_id = _normalize_page_key(str(meta.get("id") or page_dir))
        projection = (
            current.get("projection")
            if isinstance(current, dict) and isinstance(current.get("projection"), dict)
            else {}
        )
        raw_title = (
            projection.get("title")
            or meta.get("title")
            or (current.get("title") if isinstance(current, dict) else None)
            or page_id
        )
        title = _clean_title(raw_title, page_id)

        raw_markdown = (
            projection.get("markdown")
            or projection.get("materialized_search_text")
            or projection.get("content")
            or (current.get("markdown") if isinstance(current, dict) else None)
            or (
                current.get("materialized_search_text")
                if isinstance(current, dict)
                else None
            )
            or (checkpoint.get("markdown") if isinstance(checkpoint, dict) else None)
            or (
                checkpoint.get("materialized_search_text")
                if isinstance(checkpoint, dict)
                else None
            )
            or ""
        )
        markdown = raw_markdown if isinstance(raw_markdown, str) else ""

        document_type = str(
            meta.get("document_type")
            or (current.get("document_type") if isinstance(current, dict) else None)
            or "page"
        ).strip()
        space_id = (
            str(meta.get("space_id")).strip()
            if meta.get("space_id") is not None
            else None
        )
        explicit_parent = (
            str(meta.get("parent_page_id") or meta.get("parent_id")).strip()
            if (meta.get("parent_page_id") or meta.get("parent_id"))
            else None
        )
        created_at = _parse_timestamp(meta.get("created_at") or meta.get("create_time"))
        updated_at = (
            _parse_timestamp(meta.get("updated_at") or meta.get("update_time"))
            or created_at
        )

        return SpaceNode(
            page_id=page_id,
            title=title,
            document_type=document_type,
            markdown=markdown,
            space_id=space_id,
            explicit_parent_id=explicit_parent,
            created_at=created_at,
            updated_at=updated_at,
            checkpoint_data=checkpoint,
            current_data=current,
        )

    # ── 3. Regular Chat Importer (`conversations-*.json` → Chats API #784) ───

    async def import_regular_chat(
        self,
        agent_key: str,
        archive_path: Path,
        *,
        asset_lookup: _AssetLookup | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> CategoryImportOutcome:
        outcome = CategoryImportOutcome(category="regular_chat")
        lookup = (
            asset_lookup
            if asset_lookup is not None
            else await self._load_existing_asset_lookup(agent_key)
        )

        with zipfile.ZipFile(archive_path, "r") as zf:
            index = ChatGptArchiveIndex.from_zipfile(zf)
            if not index.conversation_entries:
                if on_progress is not None:
                    await _maybe_await(
                        on_progress("regular_chat", outcome.to_progress())
                    )
                return outcome

            for conv_entry in index.conversation_entries:
                info = index.normalized_to_info[conv_entry]
                # Stream conversations from each shard in manageable batches so RAM stays flat.
                batch: list[ExtractedChatThread] = []
                try:
                    with zf.open(info, "r") as raw_stream:
                        text_stream = io.TextIOWrapper(
                            raw_stream, encoding="utf-8", errors="replace"
                        )
                        for raw_conv in iter_json_array_stream(text_stream):
                            if not isinstance(raw_conv, dict):
                                continue
                            extracted = extract_conversation_branch(raw_conv)
                            if not extracted.messages:
                                continue
                            batch.append(extracted)
                            if len(batch) >= 100:
                                await self._import_regular_chat_batch(
                                    agent_key, batch, lookup, outcome, on_progress
                                )
                                batch.clear()
                except (json.JSONDecodeError, UnicodeDecodeError) as err:
                    outcome.failed += 1
                    _append_capped(
                        outcome.errors,
                        f"Could not parse '{conv_entry}': {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                if batch:
                    await self._import_regular_chat_batch(
                        agent_key, batch, lookup, outcome, on_progress
                    )
                    batch.clear()

        if on_progress is not None:
            await _maybe_await(on_progress("regular_chat", outcome.to_progress()))
        return outcome

    async def _import_regular_chat_batch(
        self,
        agent_key: str,
        threads: Sequence[ExtractedChatThread],
        lookup: _AssetLookup,
        outcome: CategoryImportOutcome,
        on_progress: ProgressCallback | None,
    ) -> None:
        outcome.total += len(threads)
        thread_ids = [t.conversation_id for t in threads]
        msg_keys = [
            f"{t.conversation_id}:{m.node_id}" for t in threads for m in t.messages
        ]

        existing_threads = await self.services.chatgpt_imports.lookup_ledger_map(
            agent_key, LEDGER_REGULAR_CHAT_THREAD, thread_ids
        )
        existing_msgs = await self.services.chatgpt_imports.lookup_ledger_map(
            agent_key, LEDGER_REGULAR_CHAT_MESSAGE, msg_keys
        )

        ledger_to_upsert: list[ChatGptImportLedgerEntryInput] = []

        for thread in threads:
            existing_thread_entry = existing_threads.get(thread.conversation_id)
            unimported_messages = [
                m
                for m in thread.messages
                if f"{thread.conversation_id}:{m.node_id}" not in existing_msgs
            ]

            if existing_thread_entry is not None and not unimported_messages:
                outcome.skipped += 1
                outcome.skipped_kadan_ids.append(existing_thread_entry.kadan_id)
                continue

            try:
                if existing_thread_entry is not None:
                    kadan_thread_id = UUID(existing_thread_entry.kadan_id)
                else:
                    created = await self.services.regular_chat.create_thread(
                        agent_key,
                        RegularChatThreadCreate(
                            title=thread.title,
                            external_source="chatgpt",
                            external_id=thread.conversation_id,
                            created_at=thread.created_at,
                            updated_at=thread.updated_at,
                        ),
                    )
                    kadan_thread_id = created.thread.id
                    ledger_to_upsert.append(
                        ChatGptImportLedgerEntryInput(
                            source_type=LEDGER_REGULAR_CHAT_THREAD,
                            source_id=thread.conversation_id,
                            kadan_id=str(kadan_thread_id),
                            source_updated_at=thread.updated_at,
                            metadata={"title": thread.title},
                        )
                    )

                msg_inputs: list[
                    tuple[str, ExtractedChatMessage, RegularChatMessageInput]
                ] = []
                for msg in unimported_messages:
                    att_ids: list[UUID] = []
                    for ref in msg.asset_refs:
                        resolved = lookup.resolve(ref)
                        if resolved is not None:
                            if resolved.asset_id not in att_ids and len(att_ids) < 100:
                                att_ids.append(resolved.asset_id)
                        else:
                            _append_capped(
                                outcome.unresolved_assets, ref, MAX_UNRESOLVED_ASSETS
                            )
                    content = msg.content
                    if not content and not att_ids:
                        content = "[Attachment not included in ChatGPT export]"
                    msg_key = f"{thread.conversation_id}:{msg.node_id}"
                    msg_inputs.append(
                        (
                            msg_key,
                            msg,
                            RegularChatMessageInput(
                                role=msg.role,  # type: ignore[arg-type]
                                content=content,
                                created_at=msg.created_at,
                                attachment_ids=att_ids,
                                external_id=msg.node_id,
                            ),
                        )
                    )

                for start in range(0, len(msg_inputs), REGULAR_CHAT_BATCH_SIZE):
                    chunk = msg_inputs[start : start + REGULAR_CHAT_BATCH_SIZE]
                    batch_resp = await self.services.regular_chat.import_messages(
                        agent_key,
                        kadan_thread_id,
                        RegularChatMessageImportRequest(
                            messages=[item[2] for item in chunk]
                        ),
                    )
                    by_ext_id = {
                        saved.external_id: saved
                        for saved in batch_resp.messages
                        if saved.external_id
                    }
                    for msg_key, orig_msg, _ in chunk:
                        saved = by_ext_id.get(orig_msg.node_id)
                        if saved is not None:
                            ledger_to_upsert.append(
                                ChatGptImportLedgerEntryInput(
                                    source_type=LEDGER_REGULAR_CHAT_MESSAGE,
                                    source_id=msg_key,
                                    kadan_id=str(saved.id),
                                    source_updated_at=orig_msg.created_at,
                                    metadata={
                                        "thread_id": str(kadan_thread_id),
                                        "role": orig_msg.role,
                                    },
                                )
                            )

                outcome.imported += 1
                outcome.imported_kadan_ids.append(str(kadan_thread_id))
            except (ServiceError, ValueError) as err:
                outcome.failed += 1
                _append_capped(
                    outcome.errors,
                    f"Could not import chat '{thread.title}': {err}",
                    MAX_SUMMARY_WARNINGS,
                )

        if ledger_to_upsert:
            await self.services.chatgpt_imports.upsert_ledger(
                agent_key, ledger_to_upsert
            )
        if on_progress is not None:
            await _maybe_await(
                on_progress("regular_chat", outcome.to_progress(status="running"))
            )

    # ── 4. Sites Importer (`sites/` → native Kadan Sites API #779) ───────────

    async def import_sites(
        self,
        agent_key: str,
        archive_path: Path,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> CategoryImportOutcome:
        outcome = CategoryImportOutcome(category="sites")

        with zipfile.ZipFile(archive_path, "r") as zf:
            index = ChatGptArchiveIndex.from_zipfile(zf)
            outcome.total = len(index.site_entries)
            if not index.site_entries:
                if on_progress is not None:
                    await _maybe_await(on_progress("sites", outcome.to_progress()))
                return outcome

            site_meta_by_dir: dict[str, dict[str, Any]] = {}
            source_id_by_dir: dict[str, str] = {}
            for site_dir, entries in sorted(index.site_entries.items()):
                meta = self._load_site_metadata(zf, index, entries)
                site_meta_by_dir[site_dir] = meta
                source_id_by_dir[site_dir] = str(
                    meta.get("id") or meta.get("project_id") or site_dir
                ).strip()

            existing_sites = await self.services.chatgpt_imports.lookup_ledger_map(
                agent_key, LEDGER_SITE, list(source_id_by_dir.values())
            )
            ledger_to_upsert: list[ChatGptImportLedgerEntryInput] = []

            for site_dir, entries in sorted(index.site_entries.items()):
                meta = site_meta_by_dir[site_dir]
                source_id = source_id_by_dir[site_dir]
                existing = existing_sites.get(source_id)
                if existing is not None:
                    outcome.skipped += 1
                    outcome.skipped_kadan_ids.append(existing.kadan_id)
                    continue

                title = _clean_title(meta.get("title") or meta.get("name"), site_dir)
                description = str(meta.get("description") or "").strip()[:4000]
                base_slug = sanitize_site_slug(
                    str(meta.get("slug") or meta.get("name") or title), source_id
                )
                updated_at = _parse_timestamp(
                    meta.get("updated_at")
                    or meta.get("update_time")
                    or meta.get("created_at")
                )

                bundle_entries = [e for e in entries if e.lower().endswith(".bundle")]
                site_prefix = f"sites/{site_dir}/"
                try:
                    for raw_unsafe in index.unsafe_entries:
                        cleaned_unsafe = raw_unsafe.replace("\\", "/").lstrip("/")
                        if index.wrapper_prefix and cleaned_unsafe.startswith(
                            index.wrapper_prefix
                        ):
                            cleaned_unsafe = cleaned_unsafe[len(index.wrapper_prefix) :]
                        if cleaned_unsafe.startswith(site_prefix):
                            raise SiteBundleSecurityError(
                                f"Site archive contains an unsafe path traversal entry: '{raw_unsafe}'."
                            )
                    if bundle_entries:
                        bundle_entry = bundle_entries[-1]
                        bundle_info = index.normalized_to_info[bundle_entry]
                        if _is_zip_symlink(bundle_info):
                            raise SiteBundleSecurityError(
                                f"Site bundle '{bundle_entry}' is a disallowed symlink."
                            )
                        with tempfile.TemporaryDirectory(
                            prefix="kadan-site-zip-"
                        ) as stage_dir:
                            staged_bundle = Path(stage_dir) / "repo.bundle"
                            with (
                                zf.open(bundle_info, "r") as src,
                                staged_bundle.open("wb") as dst,
                            ):
                                while chunk := src.read(64 * 1024):
                                    dst.write(chunk)
                            files, entry_file = await asyncio.to_thread(
                                extract_git_bundle_files, staged_bundle
                            )
                    else:
                        files, entry_file = await asyncio.to_thread(
                            _extract_direct_zip_site_files,
                            zf,
                            index,
                            site_dir,
                            entries,
                        )

                    created_site = await self._create_site_with_unique_slug(
                        agent_key=agent_key,
                        base_slug=base_slug,
                        source_id=source_id,
                        title=title,
                        description=description,
                        entry_file=entry_file,
                        files=files,
                    )
                except ServiceError as err:
                    outcome.failed += 1
                    _append_capped(
                        outcome.errors,
                        f"Could not import site '{title}': {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                    continue

                outcome.imported += 1
                outcome.imported_kadan_ids.append(str(created_site.id))
                ledger_to_upsert.append(
                    ChatGptImportLedgerEntryInput(
                        source_type=LEDGER_SITE,
                        source_id=source_id,
                        kadan_id=str(created_site.id),
                        source_updated_at=updated_at,
                        metadata={
                            "slug": created_site.slug,
                            "title": created_site.title,
                            "version_id": (
                                str(created_site.current_version_id)
                                if created_site.current_version_id
                                else None
                            ),
                        },
                    )
                )
                if on_progress is not None:
                    await _maybe_await(
                        on_progress("sites", outcome.to_progress(status="running"))
                    )

            if ledger_to_upsert:
                await self.services.chatgpt_imports.upsert_ledger(
                    agent_key, ledger_to_upsert
                )

        if on_progress is not None:
            await _maybe_await(on_progress("sites", outcome.to_progress()))
        return outcome

    @staticmethod
    def _load_site_metadata(
        zf: zipfile.ZipFile,
        index: ChatGptArchiveIndex,
        entries: Sequence[str],
    ) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for wanted in ("project.json", "metadata.json", "site.json", "deployment.json"):
            entry = next(
                (e for e in entries if posixpath.basename(e).lower() == wanted), None
            )
            if entry is None:
                continue
            try:
                loaded = index.read_json(zf, entry)
                if isinstance(loaded, dict):
                    merged.update(loaded)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
        return merged

    async def _create_site_with_unique_slug(
        self,
        *,
        agent_key: str,
        base_slug: str,
        source_id: str,
        title: str,
        description: str,
        entry_file: str,
        files: list[SiteFileInput],
    ):
        short_hash = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:6]
        slug_candidates = [
            base_slug,
            sanitize_site_slug(f"{base_slug}-{short_hash}", source_id),
            *(
                sanitize_site_slug(f"{base_slug}-{i}", f"{source_id}:{i}")
                for i in range(2, 10)
            ),
        ]
        last_error: ServiceError | None = None
        for candidate_slug in dict.fromkeys(slug_candidates):
            try:
                return await self.services.sites.create_site(
                    agent_key,
                    SiteCreate(
                        slug=candidate_slug,
                        title=title,
                        description=description,
                        summary="Imported from ChatGPT",
                        entry_file=entry_file,
                        source="import",
                        files=files,
                    ),
                )
            except ServiceError as err:
                if err.status == 409:
                    last_error = err
                    continue
                raise
        assert last_error is not None
        raise last_error

    # ── Runner Handoff Orchestrator ───────────────────────────────────────────

    async def import_job(
        self,
        agent_key: str,
        job: ChatGptImportJob,
        *,
        folder_namer: FolderNamer | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> DeterministicImportResult:
        """Run all selected deterministic categories for an import job in dependency order.

        Imports `images_library` first so `spaces_pages` and `regular_chat` resolve asset
        references deterministically. Leaves `dot_chat` and full-corpus Memory v2 learning
        for `services/kadan/kadan/runner/` (#773).
        """
        if not job.staged_zip_path:
            raise ServiceError(
                "This import job does not have a staged archive.",
                409,
                "missing_staged_archive",
            )
        archive_path = Path(job.staged_zip_path)
        if not archive_path.is_file():
            raise ServiceError(
                "The staged ChatGPT export file is missing.",
                404,
                "staged_upload_not_found",
            )

        selected = set(job.selected_categories)
        asset_lookup = await self._load_existing_asset_lookup(agent_key)
        outcomes: dict[ChatGptImportCategory, CategoryImportOutcome] = {}

        # Always run `images_library` before `spaces_pages` and `regular_chat`.
        ordered_deterministic: tuple[ChatGptImportCategory, ...] = (
            "images_library",
            "spaces_pages",
            "regular_chat",
            "sites",
        )
        for category in ordered_deterministic:
            if category not in selected:
                continue
            if category == "images_library":
                outcomes[category] = await self.import_images_library(
                    agent_key,
                    archive_path,
                    folder_namer=folder_namer,
                    asset_lookup=asset_lookup,
                    on_progress=on_progress,
                )
            elif category == "spaces_pages":
                outcomes[category] = await self.import_spaces_pages(
                    agent_key,
                    archive_path,
                    asset_lookup=asset_lookup,
                    on_progress=on_progress,
                )
            elif category == "regular_chat":
                outcomes[category] = await self.import_regular_chat(
                    agent_key,
                    archive_path,
                    asset_lookup=asset_lookup,
                    on_progress=on_progress,
                )
            elif category == "sites":
                outcomes[category] = await self.import_sites(
                    agent_key,
                    archive_path,
                    on_progress=on_progress,
                )

        summary = self.build_summary(outcomes)
        return DeterministicImportResult(outcomes=outcomes, summary=summary)

    @staticmethod
    def build_summary(
        outcomes: Mapping[ChatGptImportCategory, CategoryImportOutcome],
    ) -> ChatGptImportSummary:
        imported_total = 0
        skipped_total = 0
        failed_total = 0
        warnings: list[str] = []
        errors: list[str] = []
        unresolved: list[str] = []
        per_cat: dict[ChatGptImportCategory, ChatGptImportCategorySummary] = {}

        for cat in CHATGPT_IMPORT_CATEGORY_ORDER:
            out = outcomes.get(cat)
            if out is None:
                continue
            per_cat[cat] = out.to_summary()
            imported_total += out.imported
            skipped_total += out.skipped
            failed_total += out.failed
            for w in out.warnings:
                _append_capped(warnings, w, MAX_SUMMARY_WARNINGS)
            for e in out.errors:
                _append_capped(errors, e, MAX_SUMMARY_WARNINGS)
            for u in out.unresolved_assets:
                _append_capped(unresolved, u, MAX_UNRESOLVED_ASSETS)

        return ChatGptImportSummary(
            imported_count=imported_total,
            skipped_count=skipped_total,
            failed_count=failed_total,
            categories=per_cat,
            warnings=warnings,
            errors=errors,
            unresolved_assets=unresolved,
        )

"""First-class Kadan Sites tools for authoring, publishing, versioning, and state sync."""

from __future__ import annotations

import asyncio
import base64
import binascii
import errno
import os
import stat
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import Field, JsonValue, field_validator, model_validator

from ...api.config import ServiceError
from ...api.pydantic_models.sites import (
    SITE_STATE_MAX_KEY_LENGTH,
    Site,
    SiteCreate,
    SiteFileInput,
    SiteRollback,
    SiteSlug,
    SiteStateKeyPut,
    SiteStatePatch,
    SiteStatePut,
    SiteUpdate,
    SiteVersion,
    SiteVersionCreate,
    SiteVersionDetail,
)
from ...api.sites import (
    SITE_MAX_PATH_DEPTH,
    SITE_MAX_PATH_LENGTH,
    SITE_MAX_SEGMENT_BYTES,
    WINDOWS_FORBIDDEN_CHARS,
    WINDOWS_RESERVED_DEVICE_NAMES,
)
from .base import Arguments, conversation_tool

DEFAULT_SITE_MAX_FILE_BYTES = 10 * 1024 * 1024
DEFAULT_SITE_MAX_TOTAL_BYTES = 50 * 1024 * 1024
DEFAULT_SITE_MAX_FILE_COUNT = 500
DEFAULT_READ_FILE_MAX_CHARS = 64_000

_WINDOWS_REPARSE_POINT_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


# ── Tool argument schemas ────────────────────────────────────────────────────


class ListSitesArguments(Arguments):
    query: str = Field(default="", max_length=200)

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        return value.strip()


class _SiteTargetArguments(Arguments):
    site_id: UUID | None = None
    slug: SiteSlug | None = None

    @model_validator(mode="after")
    def require_site_target(self) -> Self:
        if self.site_id is None and self.slug is None:
            raise ValueError("Provide either 'slug' or 'site_id'.")
        return self


class CreateSiteArguments(Arguments):
    slug: SiteSlug
    title: str = Field(min_length=1, max_length=200, pattern=r"\S")
    files: dict[str, str] | None = None
    binary_files: dict[str, str] | None = None
    description: str = Field(default="", max_length=4000)
    summary: str = Field(default="", max_length=2000)
    entry_file: str = Field(
        default="index.html", min_length=1, max_length=SITE_MAX_PATH_LENGTH
    )

    @field_validator("title")
    @classmethod
    def strip_title(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Title cannot be blank.")
        return stripped

    @model_validator(mode="after")
    def require_non_empty_files(self) -> Self:
        total = len(self.files or {}) + len(self.binary_files or {})
        if total == 0:
            raise ValueError(
                "Provide at least one file in 'files' or 'binary_files' (including the entry file)."
            )
        return self


class UpdateSiteArguments(_SiteTargetArguments):
    title: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    new_slug: SiteSlug | None = None
    files: dict[str, str] | None = None
    binary_files: dict[str, str] | None = None
    summary: str = Field(default="", max_length=2000)
    entry_file: str = Field(
        default="index.html", min_length=1, max_length=SITE_MAX_PATH_LENGTH
    )

    @field_validator("title")
    @classmethod
    def strip_optional_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Title cannot be blank.")
        return stripped

    @model_validator(mode="after")
    def require_some_update(self) -> Self:
        has_metadata = (
            self.title is not None
            or self.description is not None
            or self.new_slug is not None
        )
        has_file_args = self.files is not None or self.binary_files is not None
        if not has_metadata and not has_file_args:
            raise ValueError(
                "Provide metadata fields (title, description, new_slug) or files to publish."
            )
        if has_file_args and (
            len(self.files or {}) + len(self.binary_files or {}) == 0
        ):
            raise ValueError("A published site version must include at least one file.")
        return self


class PublishSiteDirectoryArguments(_SiteTargetArguments):
    directory: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    title: str | None = Field(default=None, max_length=200)
    description: str = Field(default="", max_length=4000)
    summary: str = Field(default="", max_length=2000)
    entry_file: str = Field(
        default="index.html", min_length=1, max_length=SITE_MAX_PATH_LENGTH
    )
    source: Literal["work", "agent"] = "work"

    @field_validator("directory")
    @classmethod
    def strip_directory(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Directory path cannot be blank.")
        return stripped

    @field_validator("title")
    @classmethod
    def strip_optional_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Title cannot be blank.")
        return stripped


class GetSiteArguments(_SiteTargetArguments):
    include_files: bool = Field(default=True, strict=True)
    include_versions: bool = Field(default=True, strict=True)
    version_id: UUID | None = None
    version_number: int | None = Field(default=None, ge=1, strict=True)
    read_file: str | None = Field(
        default=None, min_length=1, max_length=SITE_MAX_PATH_LENGTH
    )
    max_file_chars: int = Field(default=DEFAULT_READ_FILE_MAX_CHARS, ge=256, le=200_000)

    @model_validator(mode="after")
    def reject_conflicting_version_targets(self) -> Self:
        if self.version_id is not None and self.version_number is not None:
            raise ValueError("Provide at most one of 'version_id' or 'version_number'.")
        return self


class RollbackSiteArguments(_SiteTargetArguments):
    version_number: int | None = Field(default=None, ge=1, strict=True)
    version_id: UUID | None = None

    @model_validator(mode="after")
    def require_single_version_target(self) -> Self:
        if (self.version_number is None) == (self.version_id is None):
            raise ValueError("Provide exactly one of 'version_number' or 'version_id'.")
        return self


class DeleteSiteArguments(_SiteTargetArguments):
    pass


class ReadSiteStateArguments(_SiteTargetArguments):
    key: str | None = Field(
        default=None, min_length=1, max_length=SITE_STATE_MAX_KEY_LENGTH
    )


class WriteSiteStateArguments(_SiteTargetArguments):
    action: Literal["set", "patch", "delete", "replace", "clear"] = "patch"
    key: str | None = Field(
        default=None, min_length=1, max_length=SITE_STATE_MAX_KEY_LENGTH
    )
    value: JsonValue = None
    values: dict[str, JsonValue] | None = None
    delete_keys: list[str] | None = None
    expected_revision: int | None = Field(default=None, ge=0, strict=True)

    @staticmethod
    def _validate_state_key_name(raw_key: str) -> None:
        if not raw_key or len(raw_key) > SITE_STATE_MAX_KEY_LENGTH:
            raise ValueError(
                f"State keys must be between 1 and {SITE_STATE_MAX_KEY_LENGTH} characters."
            )

    @model_validator(mode="after")
    def validate_action_payload(self) -> Self:
        if self.values is not None:
            for k in self.values:
                self._validate_state_key_name(k)
        if self.delete_keys is not None:
            for k in self.delete_keys:
                self._validate_state_key_name(k)

        if self.action == "set":
            if self.key is None:
                raise ValueError("action='set' requires 'key'.")
            if self.values is not None or self.delete_keys is not None:
                raise ValueError(
                    "action='set' does not accept 'values' or 'delete_keys'."
                )
        elif self.action == "patch":
            if self.key is not None or self.value is not None:
                raise ValueError("action='patch' does not accept 'key' or 'value'.")
            if not (self.values or self.delete_keys):
                raise ValueError(
                    "action='patch' requires non-empty 'values' or 'delete_keys'."
                )
        elif self.action == "delete":
            if self.values is not None or self.value is not None:
                raise ValueError("action='delete' does not accept 'values' or 'value'.")
            has_single = self.key is not None
            has_multi = bool(self.delete_keys)
            if has_single == has_multi:
                raise ValueError(
                    "action='delete' requires either 'key' or non-empty 'delete_keys'."
                )
        elif self.action == "replace":
            if (
                self.key is not None
                or self.value is not None
                or self.delete_keys is not None
            ):
                raise ValueError(
                    "action='replace' only accepts 'values' (and optional 'expected_revision')."
                )
            if self.values is None:
                raise ValueError("action='replace' requires 'values'.")
        elif self.action == "clear" and (
            self.key is not None
            or self.value is not None
            or self.values is not None
            or self.delete_keys is not None
        ):
            raise ValueError(
                "action='clear' does not accept 'key', 'value', 'values', or 'delete_keys'."
            )
        return self


# ── Cross-platform path, symlink, and bundle validation ──────────────────────


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _validate_path_segment(segment: str, context_path: str) -> None:
    if not segment:
        raise ValueError(
            f"Site path '{context_path}' cannot contain empty path segments ('//')."
        )
    if segment in {".", ".."}:
        raise ValueError(
            f"Site path '{context_path}' cannot contain '.' or '..' traversal segments."
        )
    if len(segment.encode("utf-8")) > SITE_MAX_SEGMENT_BYTES:
        raise ValueError(
            f"Site path segment '{segment}' exceeds {SITE_MAX_SEGMENT_BYTES} bytes."
        )
    if any(ch in WINDOWS_FORBIDDEN_CHARS for ch in segment):
        raise ValueError(
            f"Site path '{context_path}' contains a character forbidden on Windows ({segment!r})."
        )
    if segment.endswith((" ", ".")):
        raise ValueError(
            f"Site path segment '{segment}' cannot end with a space or dot."
        )
    base_name = segment.split(".", 1)[0].rstrip(" ").upper()
    if base_name in WINDOWS_RESERVED_DEVICE_NAMES:
        raise ValueError(
            f"Site path segment '{segment}' uses a Windows reserved device name."
        )


def validate_site_relative_path(raw_path: str) -> str:
    """Validate a POSIX-relative site asset path for both Linux and Windows safety."""
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("Site file path cannot be empty.")
    if len(raw_path) > SITE_MAX_PATH_LENGTH:
        raise ValueError(
            f"Site file path exceeds the {SITE_MAX_PATH_LENGTH}-character limit."
        )
    if "\x00" in raw_path:
        raise ValueError("Site file path cannot contain NUL bytes.")
    if _has_control_chars(raw_path):
        raise ValueError("Site file path cannot contain control characters.")
    if "\\" in raw_path:
        raise ValueError(
            f"Site file path '{raw_path}' must use forward slashes ('/') and cannot contain backslashes."
        )
    if raw_path.startswith("/") or raw_path.endswith("/"):
        raise ValueError(
            f"Site file path '{raw_path}' must be relative without leading or trailing slashes."
        )

    segments = raw_path.split("/")
    if len(segments) > SITE_MAX_PATH_DEPTH:
        raise ValueError(
            f"Site file path '{raw_path}' exceeds maximum depth of {SITE_MAX_PATH_DEPTH} segments."
        )
    for segment in segments:
        _validate_path_segment(segment, raw_path)
    return "/".join(segments)


def _is_reparse_point_or_symlink(path: Path, st: os.stat_result | None = None) -> bool:
    if path.is_symlink():
        return True
    info = st if st is not None else os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        return True
    attrs = getattr(info, "st_file_attributes", 0)
    return bool(attrs and (attrs & _WINDOWS_REPARSE_POINT_ATTR))


def _validate_directory_argument(directory: str) -> Path:
    if not isinstance(directory, str) or not directory.strip():
        raise ValueError("Directory path cannot be empty.")
    if "\x00" in directory or _has_control_chars(directory):
        raise ValueError("Directory path contains invalid control or NUL characters.")
    # Reject explicit '..' traversal components on both POSIX and Windows separators.
    normalized_parts = directory.replace("\\", "/").split("/")
    if any(part == ".." for part in normalized_parts):
        raise ValueError(
            "Directory path cannot contain '..' parent traversal segments."
        )
    return Path(directory)


def _check_bundle_invariants(
    *,
    entry_file: str,
    seen_folded: dict[str, str],
    dir_prefixes_folded: set[str],
    paths: set[str],
) -> None:
    for folded, original in seen_folded.items():
        if folded in dir_prefixes_folded:
            raise ValueError(
                f"Site path '{original}' conflicts with a directory of the same name."
            )
    if entry_file not in paths:
        raise ValueError(f"Entry file '{entry_file}' was not found in the site files.")


def prepare_inline_site_files(
    files: dict[str, str] | None,
    binary_files: dict[str, str] | None = None,
    *,
    entry_file: str = "index.html",
    max_file_bytes: int = DEFAULT_SITE_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_SITE_MAX_TOTAL_BYTES,
    max_file_count: int = DEFAULT_SITE_MAX_FILE_COUNT,
) -> tuple[str, list[SiteFileInput], int]:
    """Validate an inline file map before sending it to Tsuchi."""
    normalized_entry = validate_site_relative_path(entry_file)
    text_items = list((files or {}).items())
    binary_items = list((binary_files or {}).items())
    total_count = len(text_items) + len(binary_items)
    if total_count == 0:
        raise ValueError("A site version must include at least one file.")
    if total_count > max_file_count:
        raise ValueError(
            f"Site bundle exceeds the maximum of {max_file_count} files ({total_count} provided)."
        )

    seen_folded: dict[str, str] = {}
    dir_prefixes_folded: set[str] = set()
    prepared: list[SiteFileInput] = []
    paths: set[str] = set()
    total_bytes = 0

    def register_path(raw_path: str) -> str:
        rel_path = validate_site_relative_path(raw_path)
        folded = rel_path.casefold()
        if folded in seen_folded:
            raise ValueError(
                f"Site bundle contains colliding paths '{seen_folded[folded]}' and '{rel_path}'."
            )
        seen_folded[folded] = rel_path
        paths.add(rel_path)
        parts = rel_path.split("/")
        for idx in range(1, len(parts)):
            dir_prefixes_folded.add("/".join(parts[:idx]).casefold())
        return rel_path

    for raw_path, text_content in text_items:
        rel_path = register_path(raw_path)
        if not isinstance(text_content, str):
            raise TypeError(f"Site file '{rel_path}' text content must be a string.")
        encoded = text_content.encode("utf-8")
        size = len(encoded)
        if size > max_file_bytes:
            raise ValueError(
                f"Site file '{rel_path}' exceeds the {max_file_bytes}-byte per-file limit ({size} bytes)."
            )
        total_bytes += size
        if total_bytes > max_total_bytes:
            raise ValueError(
                f"Site bundle exceeds the {max_total_bytes}-byte total size limit."
            )
        prepared.append(SiteFileInput(path=rel_path, content=text_content))

    for raw_path, b64_content in binary_items:
        rel_path = register_path(raw_path)
        if not isinstance(b64_content, str):
            raise TypeError(
                f"Site binary file '{rel_path}' must be a base64-encoded string."
            )
        try:
            decoded = base64.b64decode(b64_content, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError(
                f"Site binary file '{rel_path}' contains invalid base64 data."
            ) from error
        size = len(decoded)
        if size > max_file_bytes:
            raise ValueError(
                f"Site file '{rel_path}' exceeds the {max_file_bytes}-byte per-file limit ({size} bytes)."
            )
        total_bytes += size
        if total_bytes > max_total_bytes:
            raise ValueError(
                f"Site bundle exceeds the {max_total_bytes}-byte total size limit."
            )
        prepared.append(SiteFileInput(path=rel_path, content_base64=b64_content))

    _check_bundle_invariants(
        entry_file=normalized_entry,
        seen_folded=seen_folded,
        dir_prefixes_folded=dir_prefixes_folded,
        paths=paths,
    )
    prepared.sort(key=lambda item: item.path)
    return normalized_entry, prepared, total_bytes


def _read_regular_file_nofollow(
    file_path: Path,
    rel_path: str,
    *,
    max_file_bytes: int,
) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(file_path, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(
                f"Symlinks are not allowed in site directories: '{rel_path}'."
            ) from None
        raise ValueError(
            f"Could not read site file '{rel_path}': {error.strerror or error}"
        ) from error

    try:
        fstat = os.fstat(fd)
        if not stat.S_ISREG(fstat.st_mode):
            raise ValueError(
                f"Unsupported non-regular file in site directory: '{rel_path}'."
            )
        if fstat.st_size > max_file_bytes:
            raise ValueError(
                f"Site file '{rel_path}' exceeds the {max_file_bytes}-byte per-file limit "
                f"({fstat.st_size} bytes)."
            )
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read(max_file_bytes + 1)
    finally:
        if fd != -1:
            os.close(fd)

    if len(data) > max_file_bytes:
        raise ValueError(
            f"Site file '{rel_path}' exceeds the {max_file_bytes}-byte per-file limit."
        )
    return data


def _encode_file_bytes(rel_path: str, data: bytes) -> SiteFileInput:
    if b"\x00" not in data:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is not None:
            return SiteFileInput(path=rel_path, content=text)
    return SiteFileInput(
        path=rel_path,
        content_base64=base64.b64encode(data).decode("ascii"),
    )


def collect_site_directory_files(
    directory: str,
    *,
    entry_file: str = "index.html",
    max_file_bytes: int = DEFAULT_SITE_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_SITE_MAX_TOTAL_BYTES,
    max_file_count: int = DEFAULT_SITE_MAX_FILE_COUNT,
) -> tuple[str, list[SiteFileInput], int]:
    """Walk a static build directory with strict Linux + Windows safety checks."""
    normalized_entry = validate_site_relative_path(entry_file)
    root = _validate_directory_argument(directory)

    try:
        root_lstat = os.lstat(root)
    except FileNotFoundError:
        raise ValueError(f"Directory does not exist: '{directory}'.") from None
    except OSError as error:
        raise ValueError(
            f"Could not inspect directory '{directory}': {error.strerror or error}"
        ) from error

    if _is_reparse_point_or_symlink(root, root_lstat):
        raise ValueError(
            f"Symlinks and junctions are not allowed as the site root directory: '{directory}'."
        )
    if not stat.S_ISDIR(root_lstat.st_mode):
        raise ValueError(f"Path is not a directory: '{directory}'.")

    root_resolved = root.resolve(strict=True)
    seen_folded: dict[str, str] = {}
    dir_prefixes_folded: set[str] = set()
    paths: set[str] = set()
    prepared: list[SiteFileInput] = []
    total_bytes = 0

    stack: list[tuple[Path, tuple[str, ...]]] = [(root, ())]
    while stack:
        current_dir, rel_parts = stack.pop()
        try:
            with os.scandir(current_dir) as entries_iter:
                entries = sorted(entries_iter, key=lambda item: item.name)
        except OSError as error:
            rel_label = "/".join(rel_parts) or directory
            raise ValueError(
                f"Could not list directory '{rel_label}': {error.strerror or error}"
            ) from error

        # Push subdirectories in reverse sorted order so stack pops in deterministic order.
        subdirs: list[tuple[Path, tuple[str, ...]]] = []
        for entry in entries:
            entry_path = Path(entry.path)
            rel_display = "/".join((*rel_parts, entry.name))
            try:
                entry_lstat = os.lstat(entry.path)
            except OSError as error:
                raise ValueError(
                    f"Could not inspect '{rel_display}': {error.strerror or error}"
                ) from error

            if entry.is_symlink() or _is_reparse_point_or_symlink(
                entry_path, entry_lstat
            ):
                raise ValueError(
                    f"Symlinks and junctions are not allowed in site directories: '{rel_display}'."
                )

            if stat.S_ISDIR(entry_lstat.st_mode):
                if len(rel_parts) + 1 > SITE_MAX_PATH_DEPTH:
                    raise ValueError(
                        f"Site directory '{rel_display}' exceeds maximum depth of {SITE_MAX_PATH_DEPTH}."
                    )
                _validate_path_segment(entry.name, rel_display)
                resolved_subdir = entry_path.resolve(strict=True)
                if not resolved_subdir.is_relative_to(root_resolved):
                    raise ValueError(
                        f"Directory '{rel_display}' escapes the site root directory."
                    )
                dir_prefixes_folded.add(rel_display.casefold())
                subdirs.append((entry_path, (*rel_parts, entry.name)))
                continue

            if not stat.S_ISREG(entry_lstat.st_mode):
                raise ValueError(
                    f"Unsupported non-regular file in site directory: '{rel_display}'."
                )

            rel_path = validate_site_relative_path(rel_display)
            folded = rel_path.casefold()
            if folded in seen_folded:
                raise ValueError(
                    f"Site directory contains case-colliding paths "
                    f"'{seen_folded[folded]}' and '{rel_path}'."
                )

            if len(prepared) + 1 > max_file_count:
                raise ValueError(
                    f"Site directory exceeds the maximum of {max_file_count} files."
                )
            if entry_lstat.st_size > max_file_bytes:
                raise ValueError(
                    f"Site file '{rel_path}' exceeds the {max_file_bytes}-byte per-file limit "
                    f"({entry_lstat.st_size} bytes)."
                )
            if total_bytes + entry_lstat.st_size > max_total_bytes:
                raise ValueError(
                    f"Site directory exceeds the {max_total_bytes}-byte total size limit."
                )

            resolved_file = entry_path.resolve(strict=True)
            if not resolved_file.is_relative_to(root_resolved):
                raise ValueError(
                    f"Site file '{rel_path}' escapes the site root directory."
                )

            data = _read_regular_file_nofollow(
                entry_path, rel_path, max_file_bytes=max_file_bytes
            )
            total_bytes += len(data)
            if total_bytes > max_total_bytes:
                raise ValueError(
                    f"Site directory exceeds the {max_total_bytes}-byte total size limit."
                )

            seen_folded[folded] = rel_path
            paths.add(rel_path)
            parts = rel_path.split("/")
            for idx in range(1, len(parts)):
                dir_prefixes_folded.add("/".join(parts[:idx]).casefold())
            prepared.append(_encode_file_bytes(rel_path, data))

        stack.extend(reversed(subdirs))

    if not prepared:
        raise ValueError(f"Site directory '{directory}' contains no files.")

    _check_bundle_invariants(
        entry_file=normalized_entry,
        seen_folded=seen_folded,
        dir_prefixes_folded=dir_prefixes_folded,
        paths=paths,
    )
    prepared.sort(key=lambda item: item.path)
    return normalized_entry, prepared, total_bytes


# ── Formatting & client helpers ──────────────────────────────────────────────


def _is_lease_lost(error: ServiceError) -> bool:
    return error.status == 409 and error.code == "lease_lost"


def _sites_client(conversation: Any):
    return getattr(conversation.runs.services, "sites", None)


def _site_path(slug: str) -> str:
    return f"/sites/{slug}/"


def _format_version(version: SiteVersion | SiteVersionDetail) -> dict[str, Any]:
    formatted: dict[str, Any] = {
        "id": str(version.id),
        "version_number": version.version_number,
        "summary": version.summary,
        "entry_file": version.entry_file,
        "file_count": version.file_count,
        "total_bytes": version.total_bytes,
        "source": version.source,
        "created_at": version.created_at.isoformat(),
    }
    if isinstance(version, SiteVersionDetail):
        formatted["files"] = [
            {
                "path": entry.path,
                "size_bytes": entry.size_bytes,
                "media_type": entry.media_type,
                "sha256": entry.sha256,
            }
            for entry in version.files
        ]
    return formatted


def _format_site(site: Site) -> dict[str, Any]:
    return {
        "id": str(site.id),
        "slug": site.slug,
        "title": site.title,
        "description": site.description,
        "path": _site_path(site.slug),
        "active_version": (
            site.current_version.version_number
            if site.current_version is not None
            else None
        ),
        "current_version_id": (
            str(site.current_version_id) if site.current_version_id else None
        ),
        "current_version": (
            _format_version(site.current_version)
            if site.current_version is not None
            else None
        ),
        "state_revision": site.state_revision,
        "created_at": site.created_at.isoformat(),
        "updated_at": site.updated_at.isoformat(),
    }


async def _resolve_site(
    sites_client: Any,
    agent_key: str,
    *,
    site_id: UUID | None,
    slug: str | None,
) -> Site:
    if site_id is not None:
        site = await sites_client.get_site(site_id, agent_key=agent_key)
        if slug is not None and site.slug != slug:
            raise ServiceError(
                f"Site {site_id} has slug '{site.slug}', not '{slug}'.",
                409,
                "site_mismatch",
            )
        return site
    assert slug is not None
    return await sites_client.get_site_by_slug(slug, agent_key=agent_key)


# ── Sites tools ──────────────────────────────────────────────────────────────


@conversation_tool
async def list_sites(args: ListSitesArguments, conversation) -> dict:
    """List this agent's Sites with slug, title, active version, /sites/{slug}/ path, and last updated timestamp."""
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "list_sites", "error": "Sites are unavailable."}
    try:
        items = await sites_client.list_sites(conversation.run.agent_key, q=args.query)
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        return {"tool": "list_sites", "error": str(error)}
    formatted = [_format_site(item) for item in items]
    return {
        "tool": "list_sites",
        "sites": formatted,
        "count": len(formatted),
    }


@conversation_tool
async def create_site(args: CreateSiteArguments, conversation) -> dict:
    """Create a new Kadan Site from an inline file map (for example index.html, CSS, JS, JSON, SVG) with source='agent'.

    Author sites with relative asset paths ('./...'), responsive mobile-first layouts
    that work cleanly on phones over Tailscale, and window.kadanSite (get, getAll, set,
    patch, delete, subscribe) instead of localStorage for synced interactive state.
    """
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "create_site", "error": "Sites are unavailable."}
    if getattr(conversation, "replayed", False):
        return {
            "tool": "create_site",
            "created": False,
            "replayed": True,
            "error": (
                "The runner restarted before site creation reported a result. "
                "Call list_sites or get_site to check whether the site was already created before retrying."
            ),
        }
    await conversation.runs.owned(conversation.run)
    try:
        entry_file, file_inputs, total_bytes = prepare_inline_site_files(
            args.files,
            args.binary_files,
            entry_file=args.entry_file,
        )
    except (ValueError, TypeError) as error:
        return {"tool": "create_site", "error": str(error)}

    payload = SiteCreate(
        slug=args.slug,
        title=args.title,
        description=args.description,
        summary=args.summary,
        entry_file=entry_file,
        source="agent",
        files=file_inputs,
    )
    try:
        created = await sites_client.create_site(conversation.run.agent_key, payload)
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        return {"tool": "create_site", "error": str(error)}
    return {
        "tool": "create_site",
        "created": True,
        "site": _format_site(created),
        "path": _site_path(created.slug),
        "file_count": len(file_inputs),
        "total_bytes": total_bytes,
    }


@conversation_tool
async def update_site(args: UpdateSiteArguments, conversation) -> dict:
    """Update a site's metadata and/or publish a new version from an inline file map (source='agent').

    When publishing files, provide the full bundle (such as index.html and its relative
    './...' assets) along with a plain-language summary. Use window.kadanSite instead of
    localStorage for interactive state synced with the user's phone over Tailscale.
    """
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "update_site", "error": "Sites are unavailable."}
    has_files = args.files is not None or args.binary_files is not None
    if has_files and getattr(conversation, "replayed", False):
        return {
            "tool": "update_site",
            "updated": False,
            "replayed": True,
            "error": (
                "The runner restarted before this site update reported a result. "
                "Call get_site to inspect the active version before retrying."
            ),
        }
    await conversation.runs.owned(conversation.run)

    entry_file = args.entry_file
    file_inputs: list[SiteFileInput] | None = None
    total_bytes: int | None = None
    if has_files:
        try:
            entry_file, file_inputs, total_bytes = prepare_inline_site_files(
                args.files,
                args.binary_files,
                entry_file=args.entry_file,
            )
        except (ValueError, TypeError) as error:
            return {"tool": "update_site", "error": str(error)}

    agent_key = conversation.run.agent_key
    try:
        site = await _resolve_site(
            sites_client, agent_key, site_id=args.site_id, slug=args.slug
        )
        metadata_fields: dict[str, Any] = {}
        if args.title is not None:
            metadata_fields["title"] = args.title
        if args.description is not None:
            metadata_fields["description"] = args.description
        if args.new_slug is not None:
            metadata_fields["slug"] = args.new_slug
        if metadata_fields:
            site = await sites_client.update_site(
                site.id,
                SiteUpdate(**metadata_fields),
                agent_key=agent_key,
            )

        published_version: SiteVersionDetail | None = None
        if file_inputs is not None:
            published_version = await sites_client.publish_version(
                site.id,
                SiteVersionCreate(
                    summary=args.summary,
                    entry_file=entry_file,
                    source="agent",
                    files=file_inputs,
                    activate=True,
                ),
                agent_key=agent_key,
            )
            site = await sites_client.get_site(site.id, agent_key=agent_key)
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        return {"tool": "update_site", "error": str(error)}

    result: dict[str, Any] = {
        "tool": "update_site",
        "updated": True,
        "site": _format_site(site),
        "path": _site_path(site.slug),
    }
    if published_version is not None:
        result["version"] = _format_version(published_version)
        result["file_count"] = len(file_inputs or [])
        result["total_bytes"] = total_bytes
    return result


@conversation_tool
async def publish_site_directory(
    args: PublishSiteDirectoryArguments, conversation
) -> dict:
    """Publish a built static directory (such as a Work thread's dist/ folder) to a Kadan Site.

    Validates all paths, symlinks, Windows reserved names, file sizes, and file counts
    before upload. Updates an existing site by site_id or slug, or creates a new site
    when slug does not exist yet and title is provided.
    """
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "publish_site_directory", "error": "Sites are unavailable."}
    if getattr(conversation, "replayed", False):
        return {
            "tool": "publish_site_directory",
            "published": False,
            "replayed": True,
            "error": (
                "The runner restarted before directory publish reported a result. "
                "Call get_site or list_sites to inspect the active version before retrying."
            ),
        }
    await conversation.runs.owned(conversation.run)

    try:
        entry_file, file_inputs, total_bytes = await asyncio.to_thread(
            collect_site_directory_files,
            args.directory,
            entry_file=args.entry_file,
        )
    except ValueError as error:
        return {"tool": "publish_site_directory", "error": str(error)}

    agent_key = conversation.run.agent_key
    created_new = False
    published_version: SiteVersionDetail | None = None

    try:
        if args.site_id is not None:
            site = await _resolve_site(
                sites_client, agent_key, site_id=args.site_id, slug=args.slug
            )
            published_version = await sites_client.publish_version(
                site.id,
                SiteVersionCreate(
                    summary=args.summary,
                    entry_file=entry_file,
                    source=args.source,
                    files=file_inputs,
                    activate=True,
                ),
                agent_key=agent_key,
            )
            site = await sites_client.get_site(site.id, agent_key=agent_key)
        else:
            assert args.slug is not None
            try:
                existing = await sites_client.get_site_by_slug(
                    args.slug, agent_key=agent_key
                )
            except ServiceError as lookup_error:
                if _is_lease_lost(lookup_error):
                    raise
                if lookup_error.status != 404:
                    raise
                existing = None

            if existing is None:
                if not args.title:
                    return {
                        "tool": "publish_site_directory",
                        "error": (
                            f"Site '{args.slug}' does not exist yet. "
                            "Provide a 'title' to create it when publishing this directory."
                        ),
                    }
                site = await sites_client.create_site(
                    agent_key,
                    SiteCreate(
                        slug=args.slug,
                        title=args.title,
                        description=args.description,
                        summary=args.summary,
                        entry_file=entry_file,
                        source=args.source,
                        files=file_inputs,
                    ),
                )
                created_new = True
            else:
                published_version = await sites_client.publish_version(
                    existing.id,
                    SiteVersionCreate(
                        summary=args.summary,
                        entry_file=entry_file,
                        source=args.source,
                        files=file_inputs,
                        activate=True,
                    ),
                    agent_key=agent_key,
                )
                site = await sites_client.get_site(existing.id, agent_key=agent_key)
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        return {"tool": "publish_site_directory", "error": str(error)}

    result: dict[str, Any] = {
        "tool": "publish_site_directory",
        "published": True,
        "created": created_new,
        "source": args.source,
        "site": _format_site(site),
        "path": _site_path(site.slug),
        "file_count": len(file_inputs),
        "total_bytes": total_bytes,
    }
    if published_version is not None:
        result["version"] = _format_version(published_version)
    return result


@conversation_tool
async def get_site(args: GetSiteArguments, conversation) -> dict:
    """Inspect a site's metadata, version history, file list, or read a specific text file."""
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "get_site", "error": "Sites are unavailable."}

    read_rel_path: str | None = None
    if args.read_file is not None:
        try:
            read_rel_path = validate_site_relative_path(args.read_file)
        except ValueError as error:
            return {"tool": "get_site", "error": str(error)}

    agent_key = conversation.run.agent_key
    try:
        site = await _resolve_site(
            sites_client, agent_key, site_id=args.site_id, slug=args.slug
        )
        versions: list[SiteVersion] | None = None
        if args.include_versions or args.version_number is not None:
            versions = await sites_client.list_versions(site.id, agent_key=agent_key)

        target_version_id = args.version_id
        if args.version_number is not None:
            matched = next(
                (
                    v
                    for v in (versions or [])
                    if v.version_number == args.version_number
                ),
                None,
            )
            if matched is None:
                return {
                    "tool": "get_site",
                    "error": (
                        f"Version {args.version_number} was not found for site '{site.slug}'."
                    ),
                }
            target_version_id = matched.id

        files_payload: list[dict[str, Any]] | None = None
        if args.include_files:
            if target_version_id is not None:
                entries = await sites_client.list_version_files(
                    site.id, target_version_id, agent_key=agent_key
                )
            elif site.current_version_id is not None:
                entries = await sites_client.list_current_files(
                    site.id, agent_key=agent_key
                )
            else:
                entries = []
            files_payload = [
                {
                    "path": entry.path,
                    "size_bytes": entry.size_bytes,
                    "media_type": entry.media_type,
                    "sha256": entry.sha256,
                }
                for entry in entries
            ]

        file_content_payload: dict[str, Any] | None = None
        if read_rel_path is not None:
            raw_bytes, media_type = await sites_client.read_file(
                site.id,
                read_rel_path,
                version_id=target_version_id,
                agent_key=agent_key,
            )
            decoded_text: str | None = None
            if b"\x00" not in raw_bytes:
                try:
                    decoded_text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    decoded_text = None
            if decoded_text is None:
                file_content_payload = {
                    "path": read_rel_path,
                    "media_type": media_type,
                    "size_bytes": len(raw_bytes),
                    "is_binary": True,
                    "truncated": False,
                    "content": None,
                }
            else:
                truncated = len(decoded_text) > args.max_file_chars
                file_content_payload = {
                    "path": read_rel_path,
                    "media_type": media_type,
                    "size_bytes": len(raw_bytes),
                    "is_binary": False,
                    "truncated": truncated,
                    "content": decoded_text[: args.max_file_chars],
                }
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        return {"tool": "get_site", "error": str(error)}

    result: dict[str, Any] = {
        "tool": "get_site",
        "site": _format_site(site),
        "path": _site_path(site.slug),
    }
    if files_payload is not None:
        result["files"] = files_payload
    if args.include_versions and versions is not None:
        result["versions"] = [_format_version(item) for item in versions]
    if file_content_payload is not None:
        result["file"] = file_content_payload
    return result


@conversation_tool
async def rollback_site(args: RollbackSiteArguments, conversation) -> dict:
    """Revert a site to an earlier retained version by version_number or version_id."""
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "rollback_site", "error": "Sites are unavailable."}
    await conversation.runs.owned(conversation.run)
    agent_key = conversation.run.agent_key
    try:
        site = await _resolve_site(
            sites_client, agent_key, site_id=args.site_id, slug=args.slug
        )
        updated = await sites_client.rollback_site(
            site.id,
            SiteRollback(
                version_id=args.version_id,
                version_number=args.version_number,
            ),
            agent_key=agent_key,
        )
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        return {"tool": "rollback_site", "error": str(error)}
    return {
        "tool": "rollback_site",
        "rolled_back": True,
        "site": _format_site(updated),
        "path": _site_path(updated.slug),
    }


@conversation_tool
async def delete_site(args: DeleteSiteArguments, conversation) -> dict:
    """Permanently delete a site, its versions, and its saved state when the user asks."""
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "delete_site", "error": "Sites are unavailable."}
    await conversation.runs.owned(conversation.run)
    agent_key = conversation.run.agent_key
    try:
        site = await _resolve_site(
            sites_client, agent_key, site_id=args.site_id, slug=args.slug
        )
        await sites_client.delete_site(site.id, agent_key=agent_key)
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        if error.status == 404 and getattr(conversation, "replayed", False):
            return {
                "tool": "delete_site",
                "site_id": str(args.site_id) if args.site_id else None,
                "slug": args.slug,
                "deleted": True,
            }
        return {"tool": "delete_site", "error": str(error)}
    return {
        "tool": "delete_site",
        "site_id": str(site.id),
        "slug": site.slug,
        "deleted": True,
    }


@conversation_tool
async def read_site_state(args: ReadSiteStateArguments, conversation) -> dict:
    """Read a site's synced key-value state (all keys or one specific key)."""
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "read_site_state", "error": "Sites are unavailable."}
    agent_key = conversation.run.agent_key
    try:
        site = await _resolve_site(
            sites_client, agent_key, site_id=args.site_id, slug=args.slug
        )
        if args.key is not None:
            try:
                entry = await sites_client.get_state_key(
                    site.id, args.key, agent_key=agent_key
                )
            except ServiceError as key_error:
                if _is_lease_lost(key_error):
                    raise
                if key_error.status == 404:
                    return {
                        "tool": "read_site_state",
                        "site_id": str(site.id),
                        "slug": site.slug,
                        "key": args.key,
                        "found": False,
                        "value": None,
                        "revision": site.state_revision,
                    }
                raise
            return {
                "tool": "read_site_state",
                "site_id": str(site.id),
                "slug": site.slug,
                "key": entry.key,
                "found": True,
                "value": entry.value,
                "revision": entry.revision,
                "size_bytes": entry.size_bytes,
                "updated_at": entry.updated_at.isoformat(),
            }
        snapshot = await sites_client.get_state(site.id, agent_key=agent_key)
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        return {"tool": "read_site_state", "error": str(error)}
    return {
        "tool": "read_site_state",
        "site_id": str(site.id),
        "slug": site.slug,
        "revision": snapshot.revision,
        "updated_at": (
            snapshot.updated_at.isoformat() if snapshot.updated_at else None
        ),
        "key_count": snapshot.key_count,
        "total_bytes": snapshot.total_bytes,
        "values": snapshot.values,
    }


@conversation_tool
async def write_site_state(args: WriteSiteStateArguments, conversation) -> dict:
    """Update a site's synced key-value state (set, patch, delete, replace, or clear) so changes sync live with the user's devices."""
    sites_client = _sites_client(conversation)
    if sites_client is None:
        return {"tool": "write_site_state", "error": "Sites are unavailable."}
    await conversation.runs.owned(conversation.run)
    agent_key = conversation.run.agent_key
    try:
        site = await _resolve_site(
            sites_client, agent_key, site_id=args.site_id, slug=args.slug
        )
        if args.action == "set":
            assert args.key is not None
            entry = await sites_client.put_state_key(
                site.id,
                args.key,
                SiteStateKeyPut(
                    value=args.value,
                    expected_revision=args.expected_revision,
                ),
                agent_key=agent_key,
            )
            return {
                "tool": "write_site_state",
                "action": "set",
                "site_id": str(site.id),
                "slug": site.slug,
                "key": entry.key,
                "value": entry.value,
                "revision": entry.revision,
                "size_bytes": entry.size_bytes,
                "updated_at": entry.updated_at.isoformat(),
            }

        if args.action == "patch":
            snapshot = await sites_client.patch_state(
                site.id,
                SiteStatePatch(
                    values=args.values or {},
                    delete_keys=args.delete_keys or [],
                    expected_revision=args.expected_revision,
                ),
                agent_key=agent_key,
            )
            return {
                "tool": "write_site_state",
                "action": "patch",
                "site_id": str(site.id),
                "slug": site.slug,
                "revision": snapshot.revision,
                "updated_at": (
                    snapshot.updated_at.isoformat() if snapshot.updated_at else None
                ),
                "key_count": snapshot.key_count,
                "total_bytes": snapshot.total_bytes,
                "values": snapshot.values,
            }

        if args.action == "delete":
            if args.key is not None:
                deleted = await sites_client.delete_state_key(
                    site.id,
                    args.key,
                    expected_revision=args.expected_revision,
                    agent_key=agent_key,
                )
                return {
                    "tool": "write_site_state",
                    "action": "delete",
                    "site_id": str(site.id),
                    "slug": site.slug,
                    "key": deleted.key,
                    "deleted": deleted.deleted,
                    "revision": deleted.revision,
                    "updated_at": (
                        deleted.updated_at.isoformat() if deleted.updated_at else None
                    ),
                }
            snapshot = await sites_client.patch_state(
                site.id,
                SiteStatePatch(
                    values={},
                    delete_keys=args.delete_keys or [],
                    expected_revision=args.expected_revision,
                ),
                agent_key=agent_key,
            )
            return {
                "tool": "write_site_state",
                "action": "delete",
                "site_id": str(site.id),
                "slug": site.slug,
                "deleted_keys": list(args.delete_keys or []),
                "revision": snapshot.revision,
                "updated_at": (
                    snapshot.updated_at.isoformat() if snapshot.updated_at else None
                ),
                "key_count": snapshot.key_count,
                "total_bytes": snapshot.total_bytes,
                "values": snapshot.values,
            }

        if args.action == "replace":
            snapshot = await sites_client.put_state(
                site.id,
                SiteStatePut(
                    values=args.values or {},
                    expected_revision=args.expected_revision,
                ),
                agent_key=agent_key,
            )
            return {
                "tool": "write_site_state",
                "action": "replace",
                "site_id": str(site.id),
                "slug": site.slug,
                "revision": snapshot.revision,
                "updated_at": (
                    snapshot.updated_at.isoformat() if snapshot.updated_at else None
                ),
                "key_count": snapshot.key_count,
                "total_bytes": snapshot.total_bytes,
                "values": snapshot.values,
            }

        snapshot = await sites_client.clear_state(
            site.id,
            expected_revision=args.expected_revision,
            agent_key=agent_key,
        )
        return {
            "tool": "write_site_state",
            "action": "clear",
            "site_id": str(site.id),
            "slug": site.slug,
            "revision": snapshot.revision,
            "updated_at": (
                snapshot.updated_at.isoformat() if snapshot.updated_at else None
            ),
            "key_count": snapshot.key_count,
            "total_bytes": snapshot.total_bytes,
            "values": snapshot.values,
        }
    except ServiceError as error:
        if _is_lease_lost(error):
            raise
        return {"tool": "write_site_state", "error": str(error)}


TOOLS = [
    list_sites,
    create_site,
    update_site,
    publish_site_directory,
    get_site,
    rollback_site,
    delete_site,
    read_site_state,
    write_site_state,
]

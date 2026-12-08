from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import mimetypes
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path
from uuid import UUID, uuid4

from .config import StorageError
from .models import SiteFileEntry, SiteFileInput, SiteVersionDetail

DEFAULT_SITE_MAX_FILE_BYTES = 10 * 1024 * 1024
DEFAULT_SITE_MAX_TOTAL_BYTES = 50 * 1024 * 1024
DEFAULT_SITE_MAX_FILE_COUNT = 500
DEFAULT_SITE_MAX_RETAINED_VERSIONS = 20

SITE_MAX_PATH_LENGTH = 512
SITE_MAX_PATH_DEPTH = 32
SITE_MAX_SEGMENT_BYTES = 255

WINDOWS_RESERVED_DEVICE_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(10)),
        *(f"LPT{i}" for i in range(10)),
        "COM\u00b9",
        "COM\u00b2",
        "COM\u00b3",
        "LPT\u00b9",
        "LPT\u00b2",
        "LPT\u00b3",
    }
)

WINDOWS_FORBIDDEN_CHARS = frozenset('<>:"|?*')

DETERMINISTIC_WEB_MIME_TYPES: dict[str, str] = {
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".cjs": "application/javascript",
    ".json": "application/json",
    ".webmanifest": "application/manifest+json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".wasm": "application/wasm",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".xml": "application/xml",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}


def guess_site_media_type(path: str) -> str:
    """Return a deterministic web MIME type independent of host OS registry."""
    lower = path.lower()
    dot = lower.rfind(".")
    if dot != -1:
        ext = lower[dot:]
        if ext in DETERMINISTIC_WEB_MIME_TYPES:
            return DETERMINISTIC_WEB_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(path, strict=False)
    return guessed or "application/octet-stream"


def validate_site_file_path(raw_path: str) -> str:
    """Validate and return a POSIX-normalized relative path safe on Linux and Windows.

    Rejects empty paths, NUL bytes, control characters, backslashes, leading/trailing
    or duplicate slashes, `.` and `..` segments, drive letters/colons/ADS, Windows
    illegal characters, trailing spaces/dots on segments, and Windows-reserved device
    names (e.g., CON, NUL, PRN, AUX, COM1..COM9, LPT1..LPT9).
    """
    if not isinstance(raw_path, str) or not raw_path:
        raise StorageError("Site file path cannot be empty", 422)
    if len(raw_path) > SITE_MAX_PATH_LENGTH:
        raise StorageError(
            f"Site file path exceeds the {SITE_MAX_PATH_LENGTH}-character limit", 422
        )
    if "\x00" in raw_path:
        raise StorageError("Site file path cannot contain NUL bytes", 422)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise StorageError("Site file path cannot contain control characters", 422)
    if "\\" in raw_path:
        raise StorageError(
            "Site file path must use forward slashes ('/') and cannot contain backslashes",
            422,
        )
    if raw_path.startswith("/") or raw_path.endswith("/"):
        raise StorageError(
            "Site file path must be relative without leading or trailing slashes", 422
        )

    segments = raw_path.split("/")
    if len(segments) > SITE_MAX_PATH_DEPTH:
        raise StorageError(
            f"Site file path exceeds maximum depth of {SITE_MAX_PATH_DEPTH} segments",
            422,
        )

    for segment in segments:
        if not segment:
            raise StorageError(
                "Site file path cannot contain empty path segments ('//')", 422
            )
        if segment in {".", ".."}:
            raise StorageError(
                "Site file path cannot contain '.' or '..' traversal segments", 422
            )
        if len(segment.encode("utf-8")) > SITE_MAX_SEGMENT_BYTES:
            raise StorageError(
                f"Site file path segment exceeds {SITE_MAX_SEGMENT_BYTES} bytes", 422
            )
        if any(ch in WINDOWS_FORBIDDEN_CHARS for ch in segment):
            raise StorageError(
                f"Site file path segment '{segment}' contains a forbidden character",
                422,
            )
        if segment.endswith((" ", ".")):
            raise StorageError(
                f"Site file path segment '{segment}' cannot end with a space or dot",
                422,
            )
        base_name = segment.split(".", 1)[0].rstrip(" ").upper()
        if base_name in WINDOWS_RESERVED_DEVICE_NAMES:
            raise StorageError(
                f"Site file path segment '{segment}' uses a reserved Windows device name",
                422,
            )

    return "/".join(segments)


def _decode_file_payload(item: SiteFileInput) -> bytes:
    if item.content is not None:
        return item.content.encode("utf-8")
    assert item.content_base64 is not None
    try:
        return base64.b64decode(item.content_base64, validate=True)
    except (binascii.Error, ValueError) as error:
        raise StorageError(
            f"Site file '{item.path}' has invalid base64 content", 422
        ) from error


def prepare_site_bundle(
    files: list[SiteFileInput],
    entry_file: str = "index.html",
    *,
    max_file_bytes: int = DEFAULT_SITE_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_SITE_MAX_TOTAL_BYTES,
    max_file_count: int = DEFAULT_SITE_MAX_FILE_COUNT,
) -> tuple[str, list[tuple[SiteFileEntry, bytes]], int]:
    """Validate every path, payload, collision, and size cap for a site version."""
    normalized_entry = validate_site_file_path(entry_file)
    if not files:
        raise StorageError("A site version must include at least one file", 422)
    if len(files) > max_file_count:
        raise StorageError(
            f"Site bundle exceeds the maximum of {max_file_count} files", 413
        )

    seen_folded: dict[str, str] = {}
    dir_prefixes_folded: set[str] = set()
    prepared: list[tuple[SiteFileEntry, bytes]] = []
    total_bytes = 0

    for item in files:
        rel_path = validate_site_file_path(item.path)
        folded = rel_path.casefold()
        if folded in seen_folded:
            raise StorageError(
                f"Site bundle contains colliding paths '{seen_folded[folded]}' and '{rel_path}'",
                422,
            )
        seen_folded[folded] = rel_path

        parts = rel_path.split("/")
        for idx in range(1, len(parts)):
            dir_prefixes_folded.add("/".join(parts[:idx]).casefold())

        raw_bytes = _decode_file_payload(item)
        size = len(raw_bytes)
        if size > max_file_bytes:
            raise StorageError(
                f"Site file '{rel_path}' exceeds the {max_file_bytes}-byte per-file limit",
                413,
            )
        total_bytes += size
        if total_bytes > max_total_bytes:
            raise StorageError(
                f"Site bundle exceeds the {max_total_bytes}-byte total size limit", 413
            )

        entry = SiteFileEntry(
            path=rel_path,
            size_bytes=size,
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
            media_type=guess_site_media_type(rel_path),
        )
        prepared.append((entry, raw_bytes))

    for folded, original in seen_folded.items():
        if folded in dir_prefixes_folded:
            raise StorageError(
                f"Site bundle path '{original}' conflicts with a directory of the same name",
                422,
            )

    if normalized_entry not in {entry.path for entry, _ in prepared}:
        raise StorageError(
            f"Entry file '{normalized_entry}' was not found in the site bundle", 422
        )

    prepared.sort(key=lambda pair: pair[0].path)
    return normalized_entry, prepared, total_bytes


def _fsync_dir(directory: Path) -> None:
    if hasattr(os, "O_DIRECTORY"):
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _handle_remove_readonly(func, path, exc_info) -> None:
    # Ensure Windows read-only files inside a site bundle can always be cleaned up.
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    func(path)


def _check_no_symlink_chain(root: Path, parts: tuple[str, ...]) -> Path:
    if root.is_symlink():
        raise StorageError("Symlinks are not permitted in site storage", 400)
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise StorageError("Symlinks are not permitted in site bundles", 400)
    return current


class SiteBundleStorage:
    """Durable, cross-platform static bundle storage under `<data_dir>/sites/`."""

    def __init__(
        self,
        data_dir: Path,
        *,
        max_file_bytes: int = DEFAULT_SITE_MAX_FILE_BYTES,
        max_total_bytes: int = DEFAULT_SITE_MAX_TOTAL_BYTES,
        max_file_count: int = DEFAULT_SITE_MAX_FILE_COUNT,
    ):
        self.data_dir = data_dir
        self.sites_dir = data_dir / "sites"
        self.temp_dir = data_dir / "temporary"
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.max_file_count = max_file_count

    def initialize(self) -> None:
        self.sites_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def site_dir(self, site_id: UUID) -> Path:
        return self.sites_dir / str(UUID(str(site_id)))

    def versions_dir(self, site_id: UUID) -> Path:
        return self.site_dir(site_id) / "versions"

    def version_dir(self, site_id: UUID, version_id: UUID) -> Path:
        return self.versions_dir(site_id) / str(UUID(str(version_id)))

    def prepare_bundle(
        self,
        files: list[SiteFileInput],
        entry_file: str = "index.html",
    ) -> tuple[str, list[tuple[SiteFileEntry, bytes]], int]:
        return prepare_site_bundle(
            files,
            entry_file,
            max_file_bytes=self.max_file_bytes,
            max_total_bytes=self.max_total_bytes,
            max_file_count=self.max_file_count,
        )

    def write_version_bundle(
        self,
        site_id: UUID,
        version_id: UUID,
        prepared_files: list[tuple[SiteFileEntry, bytes]],
    ) -> Path:
        """Atomically stage and commit an immutable version bundle to disk."""
        self.initialize()
        versions_parent = self.versions_dir(site_id)
        _check_no_symlink_chain(
            self.sites_dir,
            (str(UUID(str(site_id))), "versions", str(UUID(str(version_id)))),
        )
        versions_parent.mkdir(parents=True, exist_ok=True)
        target_dir = self.version_dir(site_id, version_id)
        if target_dir.exists() or target_dir.is_symlink():
            raise StorageError("Site version directory already exists", 409)

        stage_dir = Path(
            tempfile.mkdtemp(prefix=f"site-stage-{uuid4().hex}-", dir=self.temp_dir)
        )
        try:
            stage_root_resolved = stage_dir.resolve(strict=True)
            for entry, raw_bytes in prepared_files:
                rel_path = validate_site_file_path(entry.path)
                parts = tuple(rel_path.split("/"))
                destination = _check_no_symlink_chain(stage_dir, parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                resolved_parent = destination.parent.resolve(strict=True)
                if not resolved_parent.is_relative_to(stage_root_resolved):
                    raise StorageError("Site file path escapes bundle directory", 400)
                with destination.open("wb") as handle:
                    handle.write(raw_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
            os.replace(stage_dir, target_dir)
            _fsync_dir(versions_parent)
            return target_dir
        except Exception:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, onexc=_handle_remove_readonly)
            raise

    def read_version_file(
        self, site_id: UUID, version_id: UUID, raw_rel_path: str
    ) -> tuple[bytes, str]:
        """Read a single file from an immutable version bundle, rejecting symlinks."""
        rel_path = validate_site_file_path(raw_rel_path)
        parts = tuple(rel_path.split("/"))
        version_root = _check_no_symlink_chain(
            self.sites_dir,
            (str(UUID(str(site_id))), "versions", str(UUID(str(version_id)))),
        )
        if not version_root.is_dir():
            raise StorageError("Site version bundle is missing on disk", 404)

        target = _check_no_symlink_chain(version_root, parts)
        if target.is_symlink():
            raise StorageError("Symlinks are not permitted in site bundles", 400)
        if not target.exists():
            raise StorageError(f"Site file '{rel_path}' not found", 404)
        if not target.is_file():
            raise StorageError(f"Site path '{rel_path}' is not a regular file", 404)

        resolved_root = version_root.resolve(strict=True)
        resolved_target = target.resolve(strict=True)
        if not resolved_target.is_relative_to(resolved_root):
            raise StorageError("Site file path escapes bundle directory", 400)

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(target, flags)
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise StorageError(
                    "Symlinks are not permitted in site bundles", 400
                ) from None
            if error.errno == errno.ENOENT:
                raise StorageError(f"Site file '{rel_path}' not found", 404) from None
            raise

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise StorageError(f"Site path '{rel_path}' is not a regular file", 404)
            with os.fdopen(fd, "rb") as handle:
                fd = -1
                data = handle.read()
        finally:
            if fd != -1:
                os.close(fd)

        return data, guess_site_media_type(rel_path)

    def delete_version_bundle(self, site_id: UUID, version_id: UUID) -> None:
        target = self.version_dir(site_id, version_id)
        if target.is_symlink():
            target.unlink(missing_ok=True)
            return
        if target.exists():
            if not target.resolve(strict=True).is_relative_to(
                self.sites_dir.resolve(strict=True)
            ):
                raise StorageError("Site version path escapes sites directory", 400)
            shutil.rmtree(target, onexc=_handle_remove_readonly)

    def delete_site_bundles(self, site_id: UUID) -> None:
        target = self.site_dir(site_id)
        if target.is_symlink():
            target.unlink(missing_ok=True)
            return
        if target.exists():
            if not target.resolve(strict=True).is_relative_to(
                self.sites_dir.resolve(strict=True)
            ):
                raise StorageError("Site path escapes sites directory", 400)
            shutil.rmtree(target, onexc=_handle_remove_readonly)

    def export_version_to_zip(
        self,
        archive: zipfile.ZipFile,
        site_id: UUID,
        version: SiteVersionDetail,
    ) -> None:
        """Write every file of a retained site version into an export ZIP archive."""
        prefix = f"sites/{site_id}/versions/{version.id}"
        for entry in version.files:
            rel_path = validate_site_file_path(entry.path)
            try:
                data, _ = self.read_version_file(site_id, version.id, rel_path)
            except StorageError as error:
                if error.status_code == 404:
                    raise StorageError(
                        f"Stored file '{rel_path}' is missing for site {site_id} version {version.id}; export stopped",
                        500,
                    ) from None
                raise
            if len(data) != entry.size_bytes or (
                hashlib.sha256(data).hexdigest() != entry.sha256
            ):
                raise StorageError(
                    f"Stored file '{rel_path}' failed integrity check for site {site_id} version {version.id}; export stopped",
                    500,
                )
            archive.writestr(f"{prefix}/{rel_path}", data)

    def extract_version_from_zip(
        self,
        archive: zipfile.ZipFile,
        site_id: UUID,
        version: SiteVersionDetail,
    ) -> list[tuple[SiteFileEntry, bytes]]:
        """Safely read and verify a site version's files from a backup ZIP archive."""
        if len(version.files) > self.max_file_count:
            raise StorageError(
                f"Backup site version {version.id} exceeds maximum file count ({self.max_file_count})",
                413,
            )
        if not version.files:
            raise StorageError(f"Backup site version {version.id} has no files", 422)

        prefix = f"sites/{site_id}/versions/{version.id}"
        prepared: list[tuple[SiteFileEntry, bytes]] = []
        seen_folded: dict[str, str] = {}
        dir_prefixes_folded: set[str] = set()
        total_bytes = 0
        normalized_entry = validate_site_file_path(version.entry_file)

        for entry in version.files:
            rel_path = validate_site_file_path(entry.path)
            folded = rel_path.casefold()
            if folded in seen_folded:
                raise StorageError(
                    f"Backup site version {version.id} contains colliding paths '{rel_path}'",
                    422,
                )
            seen_folded[folded] = rel_path
            parts = rel_path.split("/")
            for idx in range(1, len(parts)):
                dir_prefixes_folded.add("/".join(parts[:idx]).casefold())

            member_name = f"{prefix}/{rel_path}"
            try:
                info = archive.getinfo(member_name)
            except KeyError as error:
                raise StorageError(
                    f"Backup archive is missing site file '{member_name}'", 422
                ) from error

            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise StorageError(
                    f"Backup archive entry '{member_name}' is a symlink, which is not allowed",
                    422,
                )
            if info.file_size > self.max_file_bytes:
                raise StorageError(
                    f"Backup site file '{rel_path}' exceeds the {self.max_file_bytes}-byte limit",
                    413,
                )
            with archive.open(info, "r") as stream:
                data = stream.read(self.max_file_bytes + 1)
            if len(data) > self.max_file_bytes:
                raise StorageError(
                    f"Backup site file '{rel_path}' exceeds the {self.max_file_bytes}-byte limit",
                    413,
                )
            total_bytes += len(data)
            if total_bytes > self.max_total_bytes:
                raise StorageError(
                    f"Backup site version {version.id} exceeds the {self.max_total_bytes}-byte total limit",
                    413,
                )
            digest = hashlib.sha256(data).hexdigest()
            if len(data) != entry.size_bytes or digest != entry.sha256:
                raise StorageError(
                    f"Backup site file '{rel_path}' failed integrity verification", 422
                )
            verified_entry = SiteFileEntry(
                path=rel_path,
                size_bytes=len(data),
                sha256=digest,
                media_type=entry.media_type or guess_site_media_type(rel_path),
            )
            prepared.append((verified_entry, data))

        for folded, original in seen_folded.items():
            if folded in dir_prefixes_folded:
                raise StorageError(
                    f"Backup site path '{original}' conflicts with a directory of the same name",
                    422,
                )
        if normalized_entry not in {item.path for item, _ in prepared}:
            raise StorageError(
                f"Backup site version {version.id} is missing entry file '{normalized_entry}'",
                422,
            )

        prepared.sort(key=lambda pair: pair[0].path)
        return prepared

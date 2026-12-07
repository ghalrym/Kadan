import errno
import hashlib
import json
import mimetypes
import os
import tempfile
import time
import warnings
import wave
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4, uuid5

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from kadan_tracing import traced
from PIL import Image, UnidentifiedImageError

from .config import StorageError
from .models import Asset, ImageJob, Metadata, PluginJob, utc_now
from .repository import Repository

RASTER_MEDIA_TYPES = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}


def classify_media(path: Path, filename: str) -> tuple[str, bool]:
    """Only successfully parsed raster images become image-library entries."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                media_type = RASTER_MEDIA_TYPES.get(image.format or "")
                if media_type:
                    image.verify()
                    return media_type, True
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        pass
    guessed = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    # A filename cannot promote an unverified raster or WAV file to inline media.
    if guessed.startswith("image/") and guessed != "image/svg+xml":
        guessed = "application/octet-stream"
    if guessed in {"audio/x-wav", "audio/wav", "audio/vnd.wave"}:
        try:
            with wave.open(str(path), "rb") as audio:
                if audio.getnchannels() > 0 and audio.getframerate() > 0:
                    audio.readframes(1)
                    return "audio/wav", False
        except (wave.Error, EOFError, OSError):
            pass
        guessed = "application/octet-stream"
    return guessed, False


def safe_filename(filename: str | None) -> str:
    # Retain the basename as display metadata only; storage never uses it.
    name = (filename or "attachment").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(character for character in name if character.isprintable())[
        :255
    ].strip()
    return name if name not in {"", ".", ".."} else "attachment"


def inline_media(asset: Asset) -> bool:
    return asset.is_image or asset.media_type == "audio/wav"


class FileStorage:
    def __init__(self, repository: Repository, max_upload_bytes: int | None = None):
        self.repository = repository
        self.max_upload_bytes = max_upload_bytes
        self.blob_dir = repository.data_dir / "files"
        self.temp_dir = repository.data_dir / "temporary"

    def initialize(self) -> None:
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def blob_path(self, asset_id: UUID) -> Path:
        return self.blob_dir / str(UUID(str(asset_id)))

    @contextmanager
    def _image_upload_lock(
        self, job_id: UUID, *, blocking: bool = True
    ) -> Iterator[bool]:
        # Keep the inode across restarts and replays; unlinking permits two locks
        # for the same job. A crashed uploader releases its lock automatically.
        with (self.temp_dir / f"image-{job_id}.lock").open("a+b") as lock:
            try:
                if os.name == "nt":
                    lock.seek(0)
                    while True:
                        try:
                            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                            break
                        except OSError as error:
                            if error.errno not in (
                                errno.EACCES,
                                errno.EAGAIN,
                                errno.EDEADLK,
                            ):
                                raise
                            if not blocking:
                                raise BlockingIOError from error
                            time.sleep(0.05)
                else:
                    fcntl.flock(
                        lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
                    )
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                if os.name == "nt":
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def resolve_image_upload(self, key: str, job_id: UUID) -> ImageJob:
        with self._image_upload_lock(job_id, blocking=False) as acquired:
            if not acquired:
                return self.repository.get_image_job(key, job_id)
            return self.repository.fail_image_upload(key, job_id)

    def resolve_plugin_upload(self, key: str, job_id: UUID) -> PluginJob:
        with self._image_upload_lock(job_id, blocking=False) as acquired:
            if not acquired:
                return self.repository.get_plugin_job(key, job_id)
            return self.repository.fail_plugin_upload(key, job_id)

    @traced("kadan.storage.upload")
    def upload(
        self,
        key: str,
        source: BinaryIO,
        filename: str | None,
        metadata: Metadata,
        asset_id: UUID | None = None,
        image_job_id: UUID | None = None,
        plugin_job_id: UUID | None = None,
    ) -> Asset:
        if image_job_id is not None and plugin_job_id is not None:
            raise StorageError("Asset upload cannot reference two jobs", 409)
        if image_job_id is None and plugin_job_id is None:
            return self._upload(key, source, filename, metadata, asset_id)
        if image_job_id is not None:
            with self._image_upload_lock(image_job_id):
                job = self.repository.get_image_job(key, image_job_id)
                if job.upload_status not in {"pending", "completed"}:
                    raise StorageError("This image upload is closed", 409)
                if asset_id != uuid5(job.id, "image"):
                    raise StorageError(
                        "Image uploads require their reserved artwork", 409
                    )
                try:
                    return self._upload(
                        key, source, filename, metadata, asset_id, image_job_id
                    )
                except Exception:
                    self.repository.fail_image_upload(key, image_job_id)
                    raise
        assert plugin_job_id is not None
        with self._image_upload_lock(plugin_job_id):
            plugin_job = self.repository.get_plugin_job(key, plugin_job_id)
            if plugin_job.upload_status not in {"pending", "completed"}:
                raise StorageError("This plugin upload is closed", 409)
            if asset_id != uuid5(plugin_job.id, "asset"):
                raise StorageError(
                    "Plugin uploads require their reserved asset ID", 409
                )
            try:
                return self._upload(
                    key,
                    source,
                    filename,
                    metadata,
                    asset_id,
                    plugin_job_id=plugin_job_id,
                )
            except Exception:
                self.repository.fail_plugin_upload(key, plugin_job_id)
                raise

    def _upload(
        self,
        key: str,
        source: BinaryIO,
        filename: str | None,
        metadata: Metadata,
        asset_id: UUID | None = None,
        image_job_id: UUID | None = None,
        plugin_job_id: UUID | None = None,
    ) -> Asset:
        self.repository.get_agent(key)
        asset_id = asset_id or uuid4()
        target = self.blob_path(asset_id)
        digest, size = hashlib.sha256(), 0
        descriptor, name = tempfile.mkstemp(prefix="upload-", dir=self.temp_dir)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as output:
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    if (
                        self.max_upload_bytes is not None
                        and size > self.max_upload_bytes
                    ):
                        limit = (
                            f"{self.max_upload_bytes // (1024 * 1024)} MiB"
                            if self.max_upload_bytes >= 1024 * 1024
                            else f"{self.max_upload_bytes} byte"
                        )
                        raise StorageError(
                            f"Upload exceeds the {limit} limit",
                            413,
                        )
                    digest.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            filename = safe_filename(filename)
            media_type, is_image = classify_media(temporary, filename)
            now = utc_now()
            asset = Asset(
                **metadata.model_dump(),
                id=asset_id,
                agent_key=key,
                filename=filename,
                media_type=media_type,
                is_image=is_image,
                size_bytes=size,
                sha256=digest.hexdigest(),
                version=1,
                created_at=now,
                updated_at=now,
            )
            try:
                os.link(temporary, target)
            except FileExistsError:
                with target.open("rb") as existing:
                    if (
                        hashlib.file_digest(existing, "sha256").hexdigest()
                        != asset.sha256
                    ):
                        raise StorageError(
                            "This asset ID already contains different artwork", 409
                        ) from None
            if hasattr(os, "O_DIRECTORY"):
                directory_descriptor = os.open(
                    self.blob_dir, os.O_RDONLY | os.O_DIRECTORY
                )
                try:
                    os.fsync(directory_descriptor)
                finally:
                    os.close(directory_descriptor)
            # Retain a published immutable blob if the database write fails. A
            # retry with the same ID/content can finish registration after a crash.
            if image_job_id is not None:
                return self.repository.create_asset(asset, image_job_id=image_job_id)
            if plugin_job_id is not None:
                return self.repository.create_asset(asset, plugin_job_id=plugin_job_id)
            return self.repository.create_asset(asset)
        finally:
            temporary.unlink(missing_ok=True)

    @traced("kadan.storage.delete_agent")
    def delete_agent(self, key: str) -> None:
        asset_ids = self.repository.delete_agent(key)
        for asset_id in asset_ids:
            self.blob_path(asset_id).unlink(missing_ok=True)

    @traced("kadan.storage.export")
    def export(self, key: str) -> Path:
        descriptor, filename = tempfile.mkstemp(
            prefix="export-", suffix=".zip", dir=self.temp_dir
        )
        os.close(descriptor)
        path = Path(filename)
        try:
            # The read transaction fixes metadata while immutable files are copied.
            with self.repository.connect() as db:
                manifest = self.repository.export_manifest(db, key)
                with zipfile.ZipFile(
                    path, "w", compression=zipfile.ZIP_DEFLATED
                ) as archive:
                    archive.writestr(
                        "manifest.json",
                        json.dumps(
                            manifest.model_dump(mode="json"),
                            ensure_ascii=False,
                            indent=2,
                        ),
                    )
                    for asset in manifest.assets:
                        asset_id = asset.id
                        blob = self.blob_path(asset_id)
                        if not blob.is_file():
                            raise StorageError(
                                f"Stored file is missing for asset {asset_id}; export stopped",
                                500,
                            )
                        archive.write(blob, f"files/{asset_id}")
            return path
        except Exception:
            path.unlink(missing_ok=True)
            raise

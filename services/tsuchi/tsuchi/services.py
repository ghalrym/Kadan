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
from .models import (
    Asset,
    ExportManifest,
    ImageJob,
    Metadata,
    PluginJob,
    Site,
    SiteCreate,
    SiteFileEntry,
    SiteVersionCreate,
    SiteVersionDetail,
    utc_now,
)
from .repository import Repository
from .site_storage import (
    DEFAULT_SITE_MAX_FILE_BYTES,
    DEFAULT_SITE_MAX_FILE_COUNT,
    DEFAULT_SITE_MAX_RETAINED_VERSIONS,
    DEFAULT_SITE_MAX_TOTAL_BYTES,
    SiteBundleStorage,
)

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
    def __init__(
        self,
        repository: Repository,
        max_upload_bytes: int | None = None,
        *,
        site_max_file_bytes: int = DEFAULT_SITE_MAX_FILE_BYTES,
        site_max_total_bytes: int = DEFAULT_SITE_MAX_TOTAL_BYTES,
        site_max_file_count: int = DEFAULT_SITE_MAX_FILE_COUNT,
        site_max_retained_versions: int = DEFAULT_SITE_MAX_RETAINED_VERSIONS,
    ):
        self.repository = repository
        self.max_upload_bytes = max_upload_bytes
        self.blob_dir = repository.data_dir / "files"
        self.temp_dir = repository.data_dir / "temporary"
        self.site_max_retained_versions = site_max_retained_versions
        self.sites = SiteBundleStorage(
            repository.data_dir,
            max_file_bytes=site_max_file_bytes,
            max_total_bytes=site_max_total_bytes,
            max_file_count=site_max_file_count,
        )

    def initialize(self) -> None:
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.sites.initialize()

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
        for site_id in getattr(asset_ids, "site_ids", ()):
            self.sites.delete_site_bundles(site_id)

    def create_site(self, agent_key: str, value: SiteCreate) -> Site:
        if value.files is None:
            return self.repository.create_site(
                agent_key,
                slug=value.slug,
                title=value.title,
                description=value.description,
            )
        self.repository.get_agent(agent_key)
        entry_file, prepared, total_bytes = self.sites.prepare_bundle(
            value.files, value.entry_file
        )
        site_id = uuid4()
        version_id = uuid4()
        self.sites.write_version_bundle(site_id, version_id, prepared)
        try:
            return self.repository.create_site(
                agent_key,
                site_id=site_id,
                slug=value.slug,
                title=value.title,
                description=value.description,
                initial_version=(
                    version_id,
                    value.summary,
                    entry_file,
                    value.source,
                    [entry for entry, _ in prepared],
                    total_bytes,
                ),
            )
        except Exception:
            self.sites.delete_site_bundles(site_id)
            raise

    def publish_site_version(
        self,
        site_id: UUID,
        value: SiteVersionCreate,
        *,
        agent_key: str | None = None,
        max_retained_versions: int | None = None,
    ) -> SiteVersionDetail:
        self.repository.get_site(site_id, agent_key=agent_key)
        entry_file, prepared, total_bytes = self.sites.prepare_bundle(
            value.files, value.entry_file
        )
        version_id = uuid4()
        self.sites.write_version_bundle(site_id, version_id, prepared)
        retention_limit = (
            max_retained_versions
            if max_retained_versions is not None
            else self.site_max_retained_versions
        )
        try:
            _, version_detail, pruned_ids = self.repository.publish_site_version(
                site_id,
                version_id=version_id,
                summary=value.summary,
                entry_file=entry_file,
                source=value.source,
                files=[entry for entry, _ in prepared],
                total_bytes=total_bytes,
                activate=value.activate,
                max_retained_versions=retention_limit,
                agent_key=agent_key,
            )
        except Exception:
            self.sites.delete_version_bundle(site_id, version_id)
            raise
        for pruned_id in pruned_ids:
            self.sites.delete_version_bundle(site_id, pruned_id)
        return version_detail

    def prune_site_versions(
        self,
        site_id: UUID,
        max_retained_versions: int,
        *,
        agent_key: str | None = None,
    ) -> list[UUID]:
        pruned_ids = self.repository.prune_site_versions(
            site_id, max_retained_versions, agent_key=agent_key
        )
        for pruned_id in pruned_ids:
            self.sites.delete_version_bundle(site_id, pruned_id)
        return pruned_ids

    def read_site_file(
        self,
        site_id: UUID,
        rel_path: str,
        *,
        version_id: UUID | None = None,
        agent_key: str | None = None,
    ) -> tuple[bytes, str]:
        if version_id is None:
            site = self.repository.get_site(site_id, agent_key=agent_key)
            if site.current_version_id is None:
                raise StorageError("Site has no active version", 404)
            resolved_version_id = site.current_version_id
        else:
            version = self.repository.get_site_version(
                site_id, version_id, agent_key=agent_key
            )
            resolved_version_id = version.id
        return self.sites.read_version_file(site_id, resolved_version_id, rel_path)

    def delete_site(self, site_id: UUID, *, agent_key: str | None = None) -> None:
        deleted_id = self.repository.delete_site(site_id, agent_key=agent_key)
        self.sites.delete_site_bundles(deleted_id)

    def restore_sites_from_archive(
        self, agent_key: str, archive_path: Path
    ) -> list[Site]:
        """Validate and restore all Sites (metadata, version bundles, state) from a backup ZIP."""
        self.repository.get_agent(agent_key)
        try:
            with zipfile.ZipFile(archive_path, "r") as archive:
                try:
                    raw_manifest = archive.read("manifest.json")
                except KeyError as error:
                    raise StorageError(
                        "Backup archive is missing manifest.json", 422
                    ) from error
                manifest = ExportManifest.model_validate_json(raw_manifest)
                extracted_bundles: list[
                    tuple[UUID, UUID, list[tuple[SiteFileEntry, bytes]]]
                ] = []
                for exported_site in manifest.sites:
                    site_id = exported_site.site.id
                    for version in exported_site.versions:
                        prepared = self.sites.extract_version_from_zip(
                            archive, site_id, version
                        )
                        extracted_bundles.append((site_id, version.id, prepared))
        except zipfile.BadZipFile as error:
            raise StorageError("Backup archive is not a valid ZIP file", 422) from error

        # Check for existing site ID / slug conflicts before writing any files to disk.
        existing_sites = self.repository.list_sites(agent_key)
        existing_slugs = {s.slug for s in existing_sites}
        for exported_site in manifest.sites:
            if exported_site.site.slug in existing_slugs:
                raise StorageError(
                    f"A site with slug '{exported_site.site.slug}' already exists for this agent",
                    409,
                )
            try:
                self.repository.get_site(exported_site.site.id)
            except StorageError as err:
                if err.status_code != 404:
                    raise
            else:
                raise StorageError(
                    f"Site '{exported_site.site.id}' already exists", 409
                )

        written_versions: list[tuple[UUID, UUID]] = []
        created_site_dirs: list[UUID] = []
        restored_sites: list[Site] = []
        try:
            for site_id, version_id, prepared in extracted_bundles:
                site_dir_existed = self.sites.site_dir(site_id).exists()
                self.sites.write_version_bundle(site_id, version_id, prepared)
                written_versions.append((site_id, version_id))
                if not site_dir_existed and site_id not in created_site_dirs:
                    created_site_dirs.append(site_id)
            for exported_site in manifest.sites:
                restored = self.repository.restore_exported_site(
                    agent_key, exported_site
                )
                restored_sites.append(restored)
            return restored_sites
        except Exception:
            for restored in restored_sites:
                try:
                    self.repository.delete_site(restored.id, agent_key=agent_key)
                except StorageError:
                    pass
            for site_id, version_id in written_versions:
                self.sites.delete_version_bundle(site_id, version_id)
            for site_id in created_site_dirs:
                self.sites.delete_site_bundles(site_id)
            raise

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
                    for exported_site in manifest.sites:
                        for version in exported_site.versions:
                            self.sites.export_version_to_zip(
                                archive, exported_site.site.id, version
                            )
            return path
        except Exception:
            path.unlink(missing_ok=True)
            raise

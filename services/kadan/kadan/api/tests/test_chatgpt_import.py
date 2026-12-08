"""Unit tests for ChatGPT export streaming staging, inspection, importers, and API routes."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import stat
import subprocess
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from kadan.api import asset_uploads
from kadan.api.chatgpt_import import (
    LEDGER_LIBRARY_DIRECTORY,
    LEDGER_LIBRARY_FILE,
    LEDGER_REGULAR_CHAT_MESSAGE,
    LEDGER_SITE,
    ChatGptArchiveInspector,
    ChatGptDeterministicImporter,
    ChatGptImportClient,
    ChatGptZipStaging,
    SiteBundleSecurityError,
    SpaceNode,
    _AssetLookup,
    build_space_tree,
    decode_yjs_update,
    default_library_folder_namer,
    encode_yjs_map_update,
    extract_conversation_branch,
    extract_git_bundle_files,
    extract_granola_presentation_slides,
    iter_json_array_stream,
    parse_group_chats_rooms,
    parse_library_file_id,
    resolve_library_file_references,
    rewrite_space_markdown_links,
    sanitize_site_slug,
)
from kadan.api.config import ServiceError, Settings
from kadan.api.pydantic_models.assets import Asset
from kadan.api.pydantic_models.chatgpt_import import (
    ChatGptImportJob,
    ChatGptImportJobCreate,
    ChatGptImportJobUpdate,
    ChatGptImportLedgerBulkUpsertResponse,
    ChatGptImportLedgerEntry,
    ChatGptImportLedgerEntryInput,
    ChatGptImportLedgerKey,
    ChatGptImportProgress,
    ChatGptImportSummary,
)
from kadan.api.pydantic_models.regular_chat import (
    RegularChatMessage,
    RegularChatMessageImportRequest,
    RegularChatMessageImportResult,
    RegularChatThread,
    RegularChatThreadCreate,
    RegularChatThreadWriteResult,
)
from kadan.api.pydantic_models.resources import Deck, ResourceKind, Slide
from kadan.api.pydantic_models.sites import (
    Site,
    SiteCreate,
    SiteVersion,
)
from kadan.api.pydantic_models.space import SpaceItem, SpacePage
from kadan.api.server import create_app

NOW = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC)
# Minimal valid 1x1 PNG bytes for raster image testing (zero inference).
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00"
    b"\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


# ── In-Memory Fake Kadan/Tsuchi Backend ───────────────────────────────────────


class FakeChatGptBackend:
    """In-memory fake of Tsuchi + Space/RegularChat/Sites clients for pure unit tests."""

    def __init__(self, staging_dir: Path, *, agent_key: str = "kadan") -> None:
        self.settings = Settings(chatgpt_import_staging_dir=str(staging_dir))
        self.agent_key = agent_key
        self.staging = ChatGptZipStaging(staging_dir)

        self.jobs: dict[UUID, ChatGptImportJob] = {}
        self.ledger: dict[tuple[str, str], ChatGptImportLedgerEntry] = {}
        self.assets: dict[UUID, tuple[Asset, bytes]] = {}
        self.folders: dict[UUID, SpaceItem] = {}
        self.pages: dict[UUID, tuple[SpaceItem, str, list[UUID]]] = {}
        self.decks: dict[UUID, tuple[SpaceItem, list[Slide], list[UUID]]] = {}
        self.threads: dict[UUID, RegularChatThread] = {}
        self.thread_by_ext: dict[tuple[str, str], UUID] = {}
        self.messages_by_thread: dict[UUID, list[RegularChatMessage]] = {}
        self.sites_by_id: dict[UUID, tuple[Site, SiteCreate]] = {}
        self.taken_slugs: set[str] = set()

        self.chatgpt_imports = _FakeImportClient(self)
        self.space = _FakeSpaceClient(self)
        self.regular_chat = _FakeRegularChatClient(self)
        self.regular_chat_turns = SimpleNamespace(close=self._noop_async)
        self.owner_auth = SimpleNamespace(status=self._owner_auth_status)
        self.sites = _FakeSitesClient(self)

    @staticmethod
    async def _noop_async() -> None:
        return None

    @staticmethod
    async def _owner_auth_status() -> dict[str, Any]:
        return {"configured": False, "password_updated_at": None}

    async def agent(self, key: str):
        if key != self.agent_key:
            raise ServiceError("Agent not found.", 404, "not_found")
        return SimpleNamespace(key=key, name="Kadan")

    async def json_request(self, service: str, method: str, path: str, **kwargs):
        assert service == "Tsuchi"
        if method == "POST" and path == f"/api/agents/{self.agent_key}/assets":
            name, stream, _ = kwargs["files"]["file"]
            payload = stream.read()
            asset_id = UUID(kwargs["data"]["asset_id"])
            title = kwargs["data"]["title"]
            folder_raw = kwargs["data"].get("folder_id")
            folder_id = UUID(folder_raw) if folder_raw else None
            is_png = payload.startswith(b"\x89PNG\r\n\x1a\n")
            media_type = "image/png" if is_png else "application/octet-stream"
            asset = Asset(
                id=asset_id,
                agent_key=self.agent_key,
                title=title,
                filename=name,
                media_type=media_type,
                size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                is_image=is_png,
                folder_id=folder_id,
                version=1,
                created_at=NOW,
                updated_at=NOW,
                deleted_at=None,
            )
            self.assets[asset_id] = (asset, payload)
            return asset.model_dump(mode="json")
        raise AssertionError(f"Unexpected json_request: {method} {path}")


class _FakeImportClient:
    def __init__(self, backend: FakeChatGptBackend) -> None:
        self.backend = backend
        self.staging = backend.staging

    async def create_job(
        self, agent_key: str, value: ChatGptImportJobCreate
    ) -> ChatGptImportJob:
        job_id = value.id or uuid4()
        job = ChatGptImportJob(
            id=job_id,
            agent_key=agent_key,
            status="queued",
            selected_categories=value.selected_categories,
            selected_dot_room_id=value.selected_dot_room_id,
            staged_zip_path=value.staged_zip_path,
            source_filename=value.source_filename,
            progress=value.progress or ChatGptImportProgress(),
            checkpoint=value.checkpoint,
            summary=ChatGptImportSummary(),
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.backend.jobs[job_id] = job
        return job

    async def get_job(self, agent_key: str, job_id: UUID) -> ChatGptImportJob:
        job = self.backend.jobs.get(job_id)
        if job is None or job.agent_key != agent_key:
            raise ServiceError("ChatGPT import job not found", 404, "not_found")
        return job

    async def list_jobs(
        self,
        agent_key: str,
        *,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ChatGptImportJob]:
        jobs = [j for j in self.backend.jobs.values() if j.agent_key == agent_key]
        if status is not None:
            jobs = [j for j in jobs if j.status == status]
        return jobs[offset : offset + limit]

    async def update_job(
        self,
        agent_key: str,
        job_id: UUID,
        value: ChatGptImportJobUpdate,
        *,
        staged_zip_path_to_cleanup: str | None = None,
    ) -> ChatGptImportJob:
        current = await self.get_job(agent_key, job_id)
        cleanup_target = staged_zip_path_to_cleanup or current.staged_zip_path
        next_status = value.status or current.status
        clear_staged = value.clear_staged_zip_path or next_status in {
            "completed",
            "failed",
        }
        updated = current.model_copy(
            update={
                "status": next_status,
                "staged_zip_path": None if clear_staged else current.staged_zip_path,
                "progress": value.progress or current.progress,
                "summary": value.summary or current.summary,
                "error": value.error if value.error is not None else current.error,
                "version": current.version + 1,
                "completed_at": NOW if next_status in {"completed", "failed"} else None,
            }
        )
        self.backend.jobs[job_id] = updated
        if updated.status in {"completed", "failed"}:
            self.staging.cleanup_staged_path(cleanup_target)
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
        items = [
            e
            for e in self.backend.ledger.values()
            if e.agent_key == agent_key
            and (source_type is None or e.source_type == source_type)
            and (source_id is None or e.source_id == source_id)
        ]
        return items[offset : offset + limit]

    async def lookup_ledger_map(
        self, agent_key: str, source_type: str, source_ids: list[str]
    ) -> dict[str, ChatGptImportLedgerEntry]:
        found: dict[str, ChatGptImportLedgerEntry] = {}
        for sid in source_ids:
            entry = self.backend.ledger.get((source_type, sid))
            if entry is not None and entry.agent_key == agent_key:
                found[sid] = entry
        return found

    async def upsert_ledger(
        self, agent_key: str, entries: list[ChatGptImportLedgerEntryInput]
    ) -> ChatGptImportLedgerBulkUpsertResponse:
        out: list[ChatGptImportLedgerEntry] = []
        inserted = 0
        updated = 0
        for item in entries:
            key = (item.source_type, item.source_id)
            if key in self.backend.ledger:
                updated += 1
            else:
                inserted += 1
            saved = ChatGptImportLedgerEntry(
                agent_key=agent_key,
                source_type=item.source_type,
                source_id=item.source_id,
                kadan_id=item.kadan_id,
                source_updated_at=item.source_updated_at,
                metadata=item.metadata,
                created_at=NOW,
                updated_at=NOW,
            )
            self.backend.ledger[key] = saved
            out.append(saved)
        return ChatGptImportLedgerBulkUpsertResponse(
            entries=out, inserted=inserted, updated=updated
        )


class _FakeSpaceClient:
    def __init__(self, backend: FakeChatGptBackend) -> None:
        self.backend = backend

    @staticmethod
    def _item(item_type: str, title: str, parent_id: UUID | None) -> SpaceItem:
        return SpaceItem(
            id=uuid4(),
            type=item_type,  # type: ignore[arg-type]
            title=title,
            parent_id=parent_id,
            pinned=False,
            filename=None,
            media_type=None,
            size_bytes=None,
            version=1,
            created_at=NOW,
            updated_at=NOW,
            deleted_at=None,
        )

    async def create_folder(
        self, key: str, title: str, parent_id: UUID | None
    ) -> SpaceItem:
        item = self._item("folder", title, parent_id)
        self.backend.folders[item.id] = item
        return item

    async def create_page(
        self,
        key: str,
        title: str,
        markdown: str,
        parent_id: UUID | None,
        *,
        attachment_ids: list[UUID] | None = None,
    ) -> SpaceItem:
        item = self._item("page", title, parent_id)
        self.backend.pages[item.id] = (item, markdown, list(attachment_ids or ()))
        return item

    async def update_page(
        self,
        key: str,
        page_id: UUID,
        title: str,
        markdown: str,
        expected_version: int,
        *,
        attachment_ids: list[UUID] | None = None,
    ) -> SpacePage:
        item, _, prev_att = self.backend.pages[page_id]
        assert item.version == expected_version
        updated = item.model_copy(update={"title": title, "version": item.version + 1})
        self.backend.pages[page_id] = (
            updated,
            markdown,
            list(attachment_ids) if attachment_ids is not None else prev_att,
        )
        return SpacePage(**updated.model_dump(), markdown=markdown)

    async def create_slides(
        self,
        key: str,
        title: str,
        slides: list[Slide],
        parent_id: UUID | None = None,
        *,
        attachment_ids: list[UUID] | None = None,
    ) -> SpaceItem:
        # Validate Deck schema & raster-image rule just like Tsuchi.
        Deck(schema_version=1, width=1920, height=1080, slides=slides)
        for slide in slides:
            if slide.image_asset_id is not None:
                asset, _ = self.backend.assets[slide.image_asset_id]
                assert asset.is_image, "Slide image must be a verified raster image"
        item = self._item("slides", title, parent_id)
        self.backend.decks[item.id] = (item, list(slides), list(attachment_ids or ()))
        return item


class _FakeRegularChatClient:
    def __init__(self, backend: FakeChatGptBackend) -> None:
        self.backend = backend

    async def create_thread(
        self, key: str, value: RegularChatThreadCreate
    ) -> RegularChatThreadWriteResult:
        if value.external_source and value.external_id:
            ext_key = (value.external_source, value.external_id)
            if ext_key in self.backend.thread_by_ext:
                existing = self.backend.threads[self.backend.thread_by_ext[ext_key]]
                return RegularChatThreadWriteResult(thread=existing, created=False)
        tid = value.id or uuid4()
        thread = RegularChatThread(
            id=tid,
            agent_key=key,
            title=value.title,
            external_source=value.external_source,
            external_id=value.external_id,
            version=1,
            created_at=value.created_at or NOW,
            updated_at=value.updated_at or NOW,
        )
        self.backend.threads[tid] = thread
        self.backend.messages_by_thread[tid] = []
        if value.external_source and value.external_id:
            self.backend.thread_by_ext[(value.external_source, value.external_id)] = tid
        return RegularChatThreadWriteResult(thread=thread, created=True)

    async def import_messages(
        self, key: str, thread_id: UUID, value: RegularChatMessageImportRequest
    ) -> RegularChatMessageImportResult:
        thread = self.backend.threads[thread_id]
        bucket = self.backend.messages_by_thread[thread_id]
        existing_by_ext = {m.external_id: m for m in bucket if m.external_id}
        returned: list[RegularChatMessage] = []
        created_count = 0
        existing_count = 0
        for msg_in in value.messages:
            if msg_in.external_id and msg_in.external_id in existing_by_ext:
                returned.append(existing_by_ext[msg_in.external_id])
                existing_count += 1
                continue
            saved = RegularChatMessage(
                id=msg_in.id or uuid4(),
                thread_id=thread_id,
                agent_key=key,
                seq=len(bucket) + 1,
                role=msg_in.role,
                content=msg_in.content,
                created_at=msg_in.created_at or NOW,
                attachment_ids=msg_in.attachment_ids,
                sources=msg_in.sources,
                external_id=msg_in.external_id,
            )
            bucket.append(saved)
            if saved.external_id:
                existing_by_ext[saved.external_id] = saved
            returned.append(saved)
            created_count += 1
        updated_thread = thread.model_copy(
            update={"message_count": len(bucket), "version": thread.version + 1}
        )
        self.backend.threads[thread_id] = updated_thread
        return RegularChatMessageImportResult(
            thread=updated_thread,
            messages=returned,
            created_count=created_count,
            existing_count=existing_count,
        )


class _FakeSitesClient:
    def __init__(self, backend: FakeChatGptBackend) -> None:
        self.backend = backend

    async def create_site(self, agent_key: str, value: SiteCreate) -> Site:
        if value.slug in self.backend.taken_slugs:
            raise ServiceError("Slug already in use.", 409, "slug_conflict")
        self.backend.taken_slugs.add(value.slug)
        site_id = uuid4()
        version_id = uuid4()
        files = value.files or []
        version = SiteVersion(
            id=version_id,
            site_id=site_id,
            version_number=1,
            summary=value.summary,
            entry_file=value.entry_file,
            file_count=len(files),
            total_bytes=sum(
                len(f.content.encode("utf-8"))
                if f.content is not None
                else len(base64.b64decode(f.content_base64 or ""))
                for f in files
            ),
            source=value.source,
            created_at=NOW,
        )
        site = Site(
            id=site_id,
            agent_key=agent_key,
            slug=value.slug,
            title=value.title,
            description=value.description,
            current_version_id=version_id,
            current_version=version,
            created_at=NOW,
            updated_at=NOW,
        )
        self.backend.sites_by_id[site_id] = (site, value)
        return site


# ── Helpers for Creating Synthetic Archives & Git Bundles ─────────────────────


def _write_zip(path: Path, entries: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            payload = data.encode("utf-8") if isinstance(data, str) else data
            zf.writestr(name, payload)
    return path


def _make_git_bundle(
    dest_bundle: Path,
    files: dict[str, bytes | str],
    *,
    symlinks: dict[str, str] | None = None,
) -> Path:
    """Create a real git `.bundle` containing the given files (and optional symlinks)."""
    with tempfile.TemporaryDirectory(prefix="test-git-bundle-") as tmp:
        repo = Path(tmp) / "src"
        repo.mkdir()
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }

        def git(*args: str) -> None:
            res = subprocess.run(
                ["git", *args],
                cwd=str(repo),
                env=env,
                capture_output=True,
                check=False,
            )
            assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")

        git("init", "-b", "main")
        for rel, content in files.items():
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, str):
                target.write_text(content, encoding="utf-8")
            else:
                target.write_bytes(content)
        git("add", "-A")
        if symlinks:
            # Inject 120000 symlink entries directly into the git index (works on Linux & Windows!).
            for rel, link_target in symlinks.items():
                proc = subprocess.run(
                    ["git", "hash-object", "-w", "--stdin"],
                    cwd=str(repo),
                    env=env,
                    input=link_target.encode("utf-8"),
                    capture_output=True,
                    check=True,
                )
                oid = proc.stdout.decode("ascii").strip()
                git("update-index", "--add", "--cacheinfo", f"120000,{oid},{rel}")
        git("commit", "-m", "Initial site")
        git("bundle", "create", str(dest_bundle), "HEAD", "refs/heads/main")
    return dest_bundle


# ── 1. Streaming .zip Staging, Cleanup & Upload Cap Tests ─────────────────────


def test_no_hardcoded_100mb_upload_cap_in_asset_uploads():
    assert asset_uploads.MAX_UPLOAD_BYTES is None


def test_streaming_zip_staging_chunks_and_cleanup_on_terminal_job(tmp_path: Path):
    archive = _write_zip(tmp_path / "export.zip", {"group_chats.json": "[]"})
    raw_bytes = archive.read_bytes()

    class ChunkedReader:
        def __init__(self, data: bytes) -> None:
            self.buf = io.BytesIO(data)
            self.read_calls = 0

        def read(self, size: int = -1) -> bytes:
            self.read_calls += 1
            return self.buf.read(min(size, 64) if size > 0 else 64)

        def close(self) -> None:
            self.buf.close()

    staging = ChatGptZipStaging(tmp_path / "staging")
    reader = ChunkedReader(raw_bytes)
    upload = UploadFile(reader, filename="my-export.zip")

    staged = asyncio.run(staging.stage_upload("kadan", upload))
    assert reader.read_calls >= 2
    assert staged.path.is_file()
    assert staged.meta_path.is_file()
    assert staged.size_bytes == len(raw_bytes)
    assert staged.sha256 == hashlib.sha256(raw_bytes).hexdigest()
    assert staged.path.is_relative_to(staging.base_dir)

    # Resolve strictly inside staging.
    resolved = staging.resolve_staged_zip("kadan", staged.upload_id)
    assert resolved.path == staged.path
    assert resolved.filename == "my-export.zip"

    # Terminal update cleans up staged .zip and sidecar; non-terminal keeps it.
    backend = FakeChatGptBackend(tmp_path / "staging")
    job = asyncio.run(
        backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["regular_chat"],
                staged_zip_path=str(staged.path),
                source_filename=staged.filename,
            ),
        )
    )
    asyncio.run(
        backend.chatgpt_imports.update_job(
            "kadan", job.id, ChatGptImportJobUpdate(status="running")
        )
    )
    assert staged.path.is_file()

    completed = asyncio.run(
        backend.chatgpt_imports.update_job(
            "kadan", job.id, ChatGptImportJobUpdate(status="completed")
        )
    )
    assert completed.status == "completed"
    assert completed.staged_zip_path is None
    assert not staged.path.exists()
    assert not staged.meta_path.exists()

    # Never deletes unmanaged files outside staging dir.
    unmanaged = tmp_path / "keep-me.zip"
    unmanaged.write_bytes(raw_bytes)
    assert staging.cleanup_staged_path(unmanaged) is False
    assert unmanaged.is_file()


def test_staging_rejects_non_zip_empty_and_corrupt_archives(tmp_path: Path):
    staging = ChatGptZipStaging(tmp_path / "staging")

    # Wrong extension
    with pytest.raises(ServiceError) as err:
        asyncio.run(
            staging.stage_upload(
                "kadan", UploadFile(io.BytesIO(b"hello"), filename="notes.txt")
            )
        )
    assert err.value.status == 422

    # Non-ZIP magic bytes
    with pytest.raises(ServiceError) as err:
        asyncio.run(
            staging.stage_upload(
                "kadan",
                UploadFile(io.BytesIO(b"NOT_A_ZIP_HEADER"), filename="fake.zip"),
            )
        )
    assert err.value.status == 422

    # Empty .zip
    with pytest.raises(ServiceError) as err:
        asyncio.run(
            staging.stage_upload(
                "kadan", UploadFile(io.BytesIO(b""), filename="empty.zip")
            )
        )
    assert err.value.status == 422

    # Valid magic header but truncated/corrupt central directory
    with pytest.raises(ServiceError) as err:
        asyncio.run(
            staging.stage_upload(
                "kadan",
                UploadFile(io.BytesIO(b"PK\x03\x04truncated"), filename="bad.zip"),
            )
        )
    assert err.value.status == 422

    # Ensure no leftover .part or .zip files remain in staging.
    agent_dir = tmp_path / "staging" / "kadan"
    if agent_dir.exists():
        assert list(agent_dir.iterdir()) == []


# ── 2. Lazy Archive Inspection & Multi-Room group_chats.json ──────────────────


def test_inspector_detects_all_5_categories_and_multi_room_dot_picker(tmp_path: Path):
    group_chats = [
        {
            "gizmo_id": "room-dot-1",
            "title": "Dot & Me",
            "participants": ["user", "dot"],
            "messages": [
                {"id": "m1", "text": "Morning Dot!", "create_time": 1700000000},
                {
                    "id": "m2",
                    "text": "Ready for today's sprint.",
                    "create_time": 1700000060,
                },
            ],
        },
        {
            "gizmo_id": "room-group-2",
            "title": "Weekend Trip",
            "participants": ["alice", "bob", "dot"],
            "messages": [
                {"id": "m3", "text": "Booked the cabin!", "create_time": 1700001000},
            ],
        },
    ]
    conversations = [
        {
            "conversation_id": "conv-1",
            "title": "Python Tips",
            "current_node": "n2",
            "mapping": {
                "n1": {"id": "n1", "parent": None, "children": ["n2"], "message": None},
                "n2": {
                    "id": "n2",
                    "parent": "n1",
                    "children": [],
                    "message": {
                        "id": "n2",
                        "author": {"role": "user"},
                        "content": {"content_type": "text", "parts": ["Hi"]},
                    },
                },
            },
        }
    ]
    archive = _write_zip(
        tmp_path / "wrapped.zip",
        {
            "ChatGPT Data Export/group_chats.json": json.dumps(group_chats),
            "ChatGPT Data Export/conversations-000.json": json.dumps(conversations),
            "ChatGPT Data Export/spaces/space_1/metadata.json": json.dumps(
                {"id": "space_1", "title": "HQ", "root_page_id": "page_root"}
            ),
            "ChatGPT Data Export/pages/page_root/metadata.json": json.dumps(
                {"id": "page_root", "title": "HQ", "document_type": "page"}
            ),
            "ChatGPT Data Export/pages/page_deck/metadata.json": json.dumps(
                {
                    "id": "page_deck",
                    "title": "Pitch",
                    "document_type": "granola_presentation",
                }
            ),
            "ChatGPT Data Export/library_files.json": json.dumps(
                [{"id": "file-1", "file_name": "cover.png", "mime_type": "image/png"}]
            ),
            "ChatGPT Data Export/file-1.dat": TINY_PNG,
            "ChatGPT Data Export/sites/my-app/project.json": json.dumps(
                {"id": "site-1", "name": "My App"}
            ),
            "ChatGPT Data Export/sites/my-app/dist/index.html": "<h1>Hello</h1>",
            "__MACOSX/._group_chats.json": b"junk",
        },
    )

    uid = uuid4()
    inspection = ChatGptArchiveInspector.inspect(
        archive, upload_id=uid, filename="wrapped.zip"
    )
    assert inspection.upload_id == uid
    assert inspection.requires_dot_room_picker is True
    assert len(inspection.dot_rooms) == 2
    assert inspection.dot_rooms[0].room_id == "room-dot-1"
    assert inspection.dot_rooms[0].message_count == 2
    assert "sprint" in (inspection.dot_rooms[0].preview or "")
    assert inspection.dot_rooms[1].participant_count == 3

    assert inspection.categories["dot_chat"].present is True
    assert inspection.categories["regular_chat"].present is True
    assert inspection.categories["regular_chat"].count == 1
    assert inspection.categories["spaces_pages"].present is True
    assert inspection.categories["spaces_pages"].count == 2
    assert inspection.categories["spaces_pages"].details["deck_count"] == 1
    assert inspection.categories["images_library"].present is True
    assert inspection.categories["images_library"].count == 1
    assert inspection.categories["sites"].present is True
    assert inspection.categories["sites"].count == 1


def test_parse_group_chats_rooms_handles_wrapper_objects_and_mapping_rooms():
    raw = {
        "group_chats": [
            {
                "id": "room-a",
                "name": "Solo Dot",
                "current_node": "leaf",
                "mapping": {
                    "root": {
                        "id": "root",
                        "parent": None,
                        "children": ["leaf"],
                        "message": None,
                    },
                    "leaf": {
                        "id": "leaf",
                        "parent": "root",
                        "children": [],
                        "message": {
                            "id": "leaf",
                            "author": {"role": "user"},
                            "create_time": 1700000500,
                            "content": {"content_type": "text", "parts": ["Hey Dot!"]},
                        },
                    },
                },
            }
        ]
    }
    rooms = parse_group_chats_rooms(raw)
    assert len(rooms) == 1
    assert rooms[0].room_id == "room-a"
    assert rooms[0].title == "Solo Dot"
    assert rooms[0].message_count == 1
    assert rooms[0].preview == "Hey Dot!"


# ── 3. Kadan API Routes Tests ─────────────────────────────────────────────────


def test_chatgpt_import_routes_upload_inspect_start_list_and_no_cancel(tmp_path: Path):
    backend = FakeChatGptBackend(tmp_path / "staging")
    app = create_app(backend.settings)
    with TestClient(app) as client:
        app.state.services = backend

        archive = _write_zip(
            tmp_path / "multi-room.zip",
            {
                "group_chats.json": json.dumps(
                    [
                        {
                            "gizmo_id": "dot-main",
                            "title": "Dot",
                            "messages": [{"text": "Hi"}],
                        },
                        {
                            "gizmo_id": "friends",
                            "title": "Friends",
                            "messages": [{"text": "Yo"}],
                        },
                    ]
                ),
                "conversations-000.json": "[]",
            },
        )

        # Upload & inspect
        resp = client.post(
            "/api/agents/kadan/chatgpt-imports/uploads",
            files={"file": ("export.zip", archive.read_bytes(), "application/zip")},
        )
        assert resp.status_code == 201
        inspected = resp.json()
        assert inspected["requires_dot_room_picker"] is True
        assert len(inspected["dot_rooms"]) == 2
        upload_id = inspected["upload_id"]

        # Re-inspect staged upload
        recheck = client.get(f"/api/agents/kadan/chatgpt-imports/uploads/{upload_id}")
        assert recheck.status_code == 200
        assert recheck.json()["upload_id"] == upload_id

        # Starting Dot Chat without picking a room fails with 422
        missing_room = client.post(
            "/api/agents/kadan/chatgpt-imports",
            json={
                "upload_id": upload_id,
                "selected_categories": ["dot_chat", "regular_chat"],
            },
        )
        assert missing_room.status_code == 422
        assert missing_room.json()["code"] == "dot_room_required"

        # Starting with unknown room ID fails with 422
        bad_room = client.post(
            "/api/agents/kadan/chatgpt-imports",
            json={
                "upload_id": upload_id,
                "selected_categories": ["dot_chat"],
                "selected_dot_room_id": "nonexistent",
            },
        )
        assert bad_room.status_code == 422
        assert bad_room.json()["code"] == "invalid_dot_room"

        # Starting with valid room ID succeeds
        started = client.post(
            "/api/agents/kadan/chatgpt-imports",
            json={
                "upload_id": upload_id,
                "selected_categories": ["dot_chat", "regular_chat"],
                "selected_dot_room_id": "dot-main",
            },
        )
        assert started.status_code == 201
        job_data = started.json()
        job_id = job_data["id"]
        assert job_data["status"] == "queued"
        assert job_data["selected_dot_room_id"] == "dot-main"
        assert job_data["source_filename"] == "export.zip"

        # List & get job
        listed = client.get("/api/agents/kadan/chatgpt-imports")
        assert listed.status_code == 200
        assert len(listed.json()) == 1
        assert listed.json()[0]["id"] == job_id

        fetched = client.get(f"/api/agents/kadan/chatgpt-imports/{job_id}")
        assert fetched.status_code == 200
        assert fetched.json()["id"] == job_id

        # Verify no cancel endpoint exists on jobs
        cancel_post = client.post(f"/api/agents/kadan/chatgpt-imports/{job_id}/cancel")
        assert cancel_post.status_code in {404, 405}
        cancel_del = client.delete(f"/api/agents/kadan/chatgpt-imports/{job_id}")
        assert cancel_del.status_code in {404, 405}

        # Discard unstarted upload works cleanly
        archive2 = _write_zip(tmp_path / "single.zip", {"conversations-000.json": "[]"})
        up2 = client.post(
            "/api/agents/kadan/chatgpt-imports/uploads",
            files={"file": ("single.zip", archive2.read_bytes(), "application/zip")},
        )
        assert up2.status_code == 201
        uid2 = up2.json()["upload_id"]
        disc = client.delete(f"/api/agents/kadan/chatgpt-imports/uploads/{uid2}")
        assert disc.status_code == 204
        gone = client.get(f"/api/agents/kadan/chatgpt-imports/uploads/{uid2}")
        assert gone.status_code == 404


# ── 4. Space Tree Reconstruction, Cycle Breaking & Yjs Slides ─────────────────


def test_space_tree_reconstructs_hierarchy_breaks_backlinks_and_cycles():
    spaces = [
        {
            "id": "sp_main",
            "title": "Product Wiki",
            "emoji": "📚",
            "root_page_id": "page_root",
        }
    ]
    pages = [
        SpaceNode(
            page_id="page_root",
            title="Home",
            document_type="page",
            markdown=(
                "See [Roadmap](https://chatgpt.com/space/page_roadmap) and "
                "[Notes](https://chatgpt.com/space/page_notes)."
            ),
        ),
        SpaceNode(
            page_id="page_roadmap",
            title="Roadmap",
            document_type="page",
            markdown=(
                "[Home](https://chatgpt.com/space/page_root)\n"
                "[Q1 Deck](https://chatgpt.com/space/page_q1)\n"
                "[Notes](https://chatgpt.com/space/page_notes)"
            ),
        ),
        SpaceNode(
            page_id="page_notes",
            title="Notes",
            document_type="page",
            markdown=(
                "[← Back](https://chatgpt.com/space/page_root)\n"
                "[Roadmap](https://chatgpt.com/space/page_roadmap)"  # mutual link cycle!
            ),
        ),
        SpaceNode(
            page_id="page_q1",
            title="Q1 Presentation",
            document_type="granola_presentation",
            markdown="",
        ),
        SpaceNode(
            page_id="page_standalone",
            title="Standalone Scratchpad",
            document_type="page",
            markdown="Just a top-level note.",
        ),
        # Disconnected pure cycle: cyc_a <-> cyc_b
        SpaceNode(
            page_id="page_cyc_a",
            title="Cycle A",
            document_type="page",
            markdown="[B](https://chatgpt.com/space/page_cyc_b)",
            created_at=datetime(2025, 1, 1, tzinfo=UTC),
        ),
        SpaceNode(
            page_id="page_cyc_b",
            title="Cycle B",
            document_type="page",
            markdown="[A](https://chatgpt.com/space/page_cyc_a)",
            created_at=datetime(2025, 1, 2, tzinfo=UTC),
        ),
    ]

    forest = build_space_tree(spaces, pages)
    by_id = forest.nodes_by_id

    # Space root gets Space emoji+title and sits at top level (NO wrapper folder!)
    assert by_id["page_root"].title == "📚 Product Wiki"
    assert by_id["page_root"].assigned_parent_id is None
    assert by_id["page_roadmap"].assigned_parent_id == "page_root"
    assert by_id["page_notes"].assigned_parent_id == "page_root"
    assert by_id["page_q1"].assigned_parent_id == "page_roadmap"
    assert by_id["page_standalone"].assigned_parent_id is None

    # Pure disconnected cycle deterministically breaks at earliest created page
    assert by_id["page_cyc_a"].assigned_parent_id is None
    assert by_id["page_cyc_b"].assigned_parent_id == "page_cyc_a"

    # Topological order: every child appears after its parent
    order_index = {node.page_id: idx for idx, node in enumerate(forest.ordered_nodes)}
    for node in forest.ordered_nodes:
        if node.assigned_parent_id is not None:
            assert order_index[node.assigned_parent_id] < order_index[node.page_id]


def test_granola_presentation_yjs_binary_decoder_and_fallback():
    asset_id = uuid4()
    lookup = _AssetLookup()
    lookup.register("file-hero", asset_id, "hero.png", is_image=True)

    yjs_payload = encode_yjs_map_update(
        "presentationState",
        {
            "slideOrder": ["s1", "s2"],
            "slidesById": {
                "s2": {
                    "title": "Architecture",
                    "elements": [
                        {"type": "text", "text": "Streaming ZIP staging"},
                        {"type": "bullet", "text": "Native Kadan Space decks"},
                    ],
                    "speakerNotes": "Explain Windows and Linux parity.",
                    "imageUrl": "library-file:file-hero",
                },
                "s1": {
                    "title": "Kadan Launch",
                    "subtitle": "Local-first AI companion",
                    "notes": "Welcome everyone!",
                },
            },
        },
    )
    decoded = decode_yjs_update(base64.b64encode(yjs_payload).decode("ascii"))
    assert "presentationState" in decoded
    assert decoded["presentationState"]["slideOrder"] == ["s1", "s2"]

    slides, warnings = extract_granola_presentation_slides(
        "page_deck_1",
        checkpoint_data={
            "yjs_state_update": base64.b64encode(yjs_payload).decode("ascii")
        },
        fallback_title="Deck",
        asset_lookup=lookup,
    )
    assert warnings == []
    assert len(slides) == 2
    assert slides[0].title == "Kadan Launch"
    assert slides[0].body == "Local-first AI companion"
    assert slides[0].notes == "Welcome everyone!"
    assert slides[0].layout == "title"
    assert slides[1].title == "Architecture"
    assert "Streaming ZIP staging" in slides[1].body
    assert "Native Kadan Space decks" in slides[1].body
    assert slides[1].notes == "Explain Windows and Linux parity."
    assert slides[1].image_asset_id == asset_id
    assert slides[1].layout == "split"

    # Graceful fallback when Yjs payload is corrupt
    fallback_slides, fallback_warnings = extract_granola_presentation_slides(
        "page_deck_bad",
        checkpoint_data={
            "yjs_state_update": base64.b64encode(b"\xff\xff\xff").decode("ascii")
        },
        fallback_title="Fallback Deck",
        fallback_markdown="# Slide One\nFirst body\n---\n# Slide Two\nSecond body",
    )
    assert len(fallback_warnings) == 1
    assert len(fallback_slides) == 2
    assert fallback_slides[0].title == "Slide One"
    assert fallback_slides[1].title == "Slide Two"


def test_library_file_reference_resolution_and_space_link_rewriting():
    asset_id = uuid4()
    lookup = _AssetLookup()
    lookup.register("file-abc123", asset_id, "diagram.png", is_image=True)
    fde1_encoded = "fde1_" + base64.urlsafe_b64encode(b"file-abc123").decode(
        "ascii"
    ).rstrip("=")

    md = (
        f"![Architecture](library-file:{fde1_encoded})\n"
        "![Missing Photo](library-file:fde1_unexported_999)\n"
        "[Child](https://chatgpt.com/space/page_child)\n"
        "[Deck](https://chatgpt.com/space/page_deck)"
    )
    resolved_md, att_ids, unresolved = resolve_library_file_references(
        md, "kadan", lookup
    )
    assert att_ids == [asset_id]
    assert (
        f"![Architecture](/api/agents/kadan/assets/{asset_id}/content)" in resolved_md
    )
    assert "Image not included in ChatGPT export: Missing Photo" in resolved_md
    assert unresolved == ["library-file:fde1_unexported_999"]

    child_uuid = uuid4()
    deck_uuid = uuid4()
    final_md = rewrite_space_markdown_links(
        resolved_md,
        {"page_child": child_uuid, "page_deck": deck_uuid},
        deck_page_ids={"page_deck"},
    )
    assert f"[Child](/space/pages/{child_uuid})" in final_md
    assert f"[Deck](/space/slides/{deck_uuid})" in final_md


# ── 5. Library Files (str & dict ids, personal-root vs directory_id) ──────────


def test_parse_library_file_id_and_default_folder_namer():
    assert parse_library_file_id("file-123") == "file-123"
    assert parse_library_file_id({"id": "file-456"}) == "file-456"
    assert parse_library_file_id({"file_id": "file-789"}) == "file-789"
    assert parse_library_file_id(None) is None

    assert (
        default_library_folder_namer(
            "dir-1", ["album_cover_01.png", "album_cover_02.png"]
        )
        == "Album Cover"
    )
    assert (
        default_library_folder_namer("dir-2", ["a.png", "b.jpg", "c.webp"]) == "Images"
    )
    assert (
        default_library_folder_namer("dir-3", ["report.pdf", "notes.docx"])
        == "Documents"
    )


def test_library_files_importer_handles_str_and_dict_ids_root_and_buckets(
    tmp_path: Path,
):
    backend = FakeChatGptBackend(tmp_path / "staging")
    importer = ChatGptDeterministicImporter(backend)

    library_json = [
        {
            "id": "file-root-str",
            "file_name": "avatar",
            "mime_type": "image/png",
            "directory_id": "personal-root:v1",
            "created_at": 1700000100,
        },
        {
            "id": {"id": "file-bucket-dict"},
            "file_name": "poster.png",
            "mime_type": "image/png",
            "directory_id": "dir-unnamed-99",
            "created_at": 1700000200,
        },
        {
            "id": "file-missing-blob",
            "file_name": "not-exported.pdf",
            "mime_type": "application/pdf",
            "directory_id": None,
        },
    ]
    archive = _write_zip(
        tmp_path / "lib.zip",
        {
            "library_files.json": json.dumps(library_json),
            "file-root-str.dat": TINY_PNG,
            "user-xyz/file-bucket-dict.dat": TINY_PNG,
        },
    )

    namer_calls: list[tuple[str, list[str]]] = []

    async def custom_namer(dir_id: str, filenames: list[str]) -> str:
        namer_calls.append((dir_id, filenames))
        return "Poster Artwork"

    outcome = asyncio.run(
        importer.import_images_library("kadan", archive, folder_namer=custom_namer)
    )
    assert outcome.imported == 2
    assert outcome.skipped == 1  # missing blob skipped with unresolved note
    assert outcome.failed == 0
    assert any("file-missing-blob" in item for item in outcome.unresolved_assets)

    assert namer_calls == [("dir-unnamed-99", ["poster.png"])]
    assert len(backend.folders) == 1
    folder = next(iter(backend.folders.values()))
    assert folder.title == "Poster Artwork"
    assert folder.parent_id is None

    # Verify root file went to top-level Space with restored .png extension, and bucketed file went into folder
    assets_by_name = {asset.filename: asset for asset, _ in backend.assets.values()}
    assert "avatar.png" in assets_by_name
    assert assets_by_name["avatar.png"].folder_id is None
    assert "poster.png" in assets_by_name
    assert assets_by_name["poster.png"].folder_id == folder.id

    # Verify ledger persisted both library_directory and library_file mappings
    assert (LEDGER_LIBRARY_DIRECTORY, "dir-unnamed-99") in backend.ledger
    assert backend.ledger[(LEDGER_LIBRARY_DIRECTORY, "dir-unnamed-99")].kadan_id == str(
        folder.id
    )
    assert (LEDGER_LIBRARY_FILE, "file-root-str") in backend.ledger
    assert (LEDGER_LIBRARY_FILE, "file-bucket-dict") in backend.ledger


# ── 6. Regular Chat Branch Extraction & Streaming Parser ──────────────────────


def test_iter_json_array_stream_and_conversation_branch_filtering():
    conversations = [
        {
            "conversation_id": "conv-branch-1",
            "title": "Design Review",
            "create_time": 1700000000,
            "update_time": 1700000300,
            "current_node": "n_final",
            "mapping": {
                "n_root": {
                    "id": "n_root",
                    "parent": None,
                    "children": ["n_sys"],
                    "message": None,
                },
                "n_sys": {
                    "id": "n_sys",
                    "parent": "n_root",
                    "children": ["n_u1"],
                    "message": {
                        "id": "n_sys",
                        "author": {"role": "system"},
                        "content": {"content_type": "text", "parts": ["System prompt"]},
                    },
                },
                "n_u1": {
                    "id": "n_u1",
                    "parent": "n_sys",
                    "children": ["n_abandoned", "n_tool_call"],
                    "message": {
                        "id": "n_u1",
                        "author": {"role": "user"},
                        "create_time": 1700000010,
                        "content": {
                            "content_type": "multimodal_text",
                            "parts": [
                                {
                                    "content_type": "image_asset_pointer",
                                    "asset_pointer": "file-service://file-img1",
                                },
                                "Check this screenshot\ue200cite\ue201",
                            ],
                        },
                    },
                },
                "n_abandoned": {
                    "id": "n_abandoned",
                    "parent": "n_u1",
                    "children": [],
                    "message": {
                        "id": "n_abandoned",
                        "author": {"role": "assistant"},
                        "content": {
                            "content_type": "text",
                            "parts": ["Abandoned sibling branch"],
                        },
                    },
                },
                "n_tool_call": {
                    "id": "n_tool_call",
                    "parent": "n_u1",
                    "children": ["n_tool_out"],
                    "message": {
                        "id": "n_tool_call",
                        "author": {"role": "assistant"},
                        "recipient": "python",
                        "content": {"content_type": "code", "text": "print(1)"},
                    },
                },
                "n_tool_out": {
                    "id": "n_tool_out",
                    "parent": "n_tool_call",
                    "children": ["n_thoughts"],
                    "message": {
                        "id": "n_tool_out",
                        "author": {"role": "tool"},
                        "content": {"content_type": "execution_output", "text": "1"},
                    },
                },
                "n_thoughts": {
                    "id": "n_thoughts",
                    "parent": "n_tool_out",
                    "children": ["n_final"],
                    "message": {
                        "id": "n_thoughts",
                        "author": {"role": "assistant"},
                        "content": {
                            "content_type": "thoughts",
                            "parts": ["Internal CoT"],
                        },
                    },
                },
                "n_final": {
                    "id": "n_final",
                    "parent": "n_thoughts",
                    "children": [],
                    "message": {
                        "id": "n_final",
                        "author": {"role": "assistant"},
                        "recipient": "all",
                        "create_time": 1700000050,
                        "content": {
                            "content_type": "text",
                            "parts": ["Looks super clean!"],
                        },
                    },
                },
            },
        }
    ]
    raw_json = json.dumps(conversations)
    streamed = list(iter_json_array_stream(io.StringIO(raw_json), chunk_size=32))
    assert len(streamed) == 1

    thread = extract_conversation_branch(streamed[0])
    assert thread.conversation_id == "conv-branch-1"
    assert thread.title == "Design Review"
    assert len(thread.messages) == 2
    assert thread.messages[0].role == "user"
    assert thread.messages[0].content == "Check this screenshot"
    assert thread.messages[0].asset_refs == ["file-service://file-img1"]
    assert thread.messages[1].role == "assistant"
    assert thread.messages[1].content == "Looks super clean!"


# ── 7. Sites .bundle Unpack & Strict Security Rejection ───────────────────────


def test_sites_git_bundle_unpacks_dist_static_files_and_handles_slug_collision(
    tmp_path: Path,
):
    bundle_path = _make_git_bundle(
        tmp_path / "site.bundle",
        {
            "package.json": '{"name":"demo"}',
            "src/main.ts": "console.log('dev');",
            "dist/index.html": "<!doctype html><html><body>Hi</body></html>",
            "dist/assets/app.js": "console.log('prod');",
            "dist/assets/logo.png": TINY_PNG,
        },
    )
    files, entry = extract_git_bundle_files(bundle_path)
    assert entry == "index.html"
    paths = [f.path for f in files]
    assert paths == ["assets/app.js", "assets/logo.png", "index.html"]
    by_path = {f.path: f for f in files}
    assert by_path["index.html"].content is not None
    assert by_path["assets/logo.png"].content_base64 == base64.b64encode(
        TINY_PNG
    ).decode("ascii")

    # End-to-end import_sites with slug collision fallback
    backend = FakeChatGptBackend(tmp_path / "staging")
    backend.taken_slugs.add("budget-tracker")
    importer = ChatGptDeterministicImporter(backend)
    archive = _write_zip(
        tmp_path / "sites.zip",
        {
            "sites/proj_1/project.json": json.dumps(
                {
                    "id": "proj_1",
                    "name": "Budget Tracker",
                    "description": "Tracks spending",
                }
            ),
            "sites/proj_1/repo.bundle": bundle_path.read_bytes(),
        },
    )
    outcome = asyncio.run(importer.import_sites("kadan", archive))
    assert outcome.imported == 1
    assert outcome.failed == 0
    site, create_req = next(iter(backend.sites_by_id.values()))
    assert create_req.source == "import"
    assert site.slug.startswith("budget-tracker-")
    assert site.title == "Budget Tracker"
    assert (LEDGER_SITE, "proj_1") in backend.ledger


def test_sites_git_bundle_rejects_symlinks_and_windows_reserved_names(tmp_path: Path):
    # Symlink inside git bundle must be rejected!
    symlink_bundle = _make_git_bundle(
        tmp_path / "symlink.bundle",
        {"dist/index.html": "<h1>ok</h1>"},
        symlinks={"dist/secret": "/etc/passwd"},
    )
    with pytest.raises(SiteBundleSecurityError, match="symlink"):
        extract_git_bundle_files(symlink_bundle)

    # Windows-reserved device name inside git bundle must be rejected on Linux AND Windows!
    reserved_bundle = _make_git_bundle(
        tmp_path / "reserved.bundle",
        {"dist/index.html": "<h1>ok</h1>", "dist/CON.html": "<h1>bad</h1>"},
    )
    with pytest.raises(SiteBundleSecurityError, match="unsafe file path"):
        extract_git_bundle_files(reserved_bundle)

    assert sanitize_site_slug("My Cool Site!!", "seed") == "my-cool-site"
    assert sanitize_site_slug("___", "seed").startswith("site-")


def test_sites_direct_zip_rejects_symlink_and_path_traversal(tmp_path: Path):
    backend = FakeChatGptBackend(tmp_path / "staging")
    importer = ChatGptDeterministicImporter(backend)

    # 1. Path traversal entry in zip under sites/
    traversal_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal_zip, "w") as zf:
        zf.writestr(
            "sites/evil/project.json", json.dumps({"id": "evil", "name": "Evil"})
        )
        zf.writestr("sites/evil/dist/index.html", "<h1>hi</h1>")
        zf.writestr("sites/evil/../../escape.txt", "pwned")

    outcome = asyncio.run(importer.import_sites("kadan", traversal_zip))
    assert outcome.imported == 0
    assert outcome.failed == 1
    assert any("traversal" in err.lower() for err in outcome.errors)

    # 2. POSIX symlink in zip under sites/
    symlink_zip = tmp_path / "zip-symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        zf.writestr("sites/sym/project.json", json.dumps({"id": "sym", "name": "Sym"}))
        info = zipfile.ZipInfo("sites/sym/dist/link.html")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")

    outcome2 = asyncio.run(importer.import_sites("kadan", symlink_zip))
    assert outcome2.imported == 0
    assert outcome2.failed == 1
    assert any("symlink" in err.lower() for err in outcome2.errors)


# ── 8. Full Pipeline & Monthly Re-Import Idempotency + Windows Paths ──────────


def test_full_import_job_and_monthly_reimport_idempotency_and_windows_paths(
    tmp_path: Path,
):
    backend = FakeChatGptBackend(tmp_path / "staging")
    importer = ChatGptDeterministicImporter(backend)

    yjs_deck = encode_yjs_map_update(
        "presentationState",
        {
            "slideOrder": ["slide-1"],
            "slidesById": {
                "slide-1": {"title": "Monthly Review", "body": "All metrics green"}
            },
        },
    )
    bundle_path = _make_git_bundle(
        tmp_path / "app.bundle",
        {"dist/index.html": "<h1>Dashboard</h1>"},
    )
    fde1_ref = "fde1_" + base64.urlsafe_b64encode(b"file-img-1").decode("ascii").rstrip(
        "="
    )

    def build_export_zip(dest: Path, *, month_two: bool = False) -> Path:
        conv_mapping: dict[str, Any] = {
            "r": {"id": "r", "parent": None, "children": ["u1"], "message": None},
            "u1": {
                "id": "u1",
                "parent": "r",
                "children": ["a1"],
                "message": {
                    "id": "u1",
                    "author": {"role": "user"},
                    "create_time": 1700000100,
                    "content": {
                        "content_type": "multimodal_text",
                        "parts": [
                            {
                                "content_type": "image_asset_pointer",
                                "asset_pointer": "file-service://file-img-1",
                            },
                            "First month prompt",
                        ],
                    },
                },
            },
            "a1": {
                "id": "a1",
                "parent": "u1",
                "children": ["u2"] if month_two else [],
                "message": {
                    "id": "a1",
                    "author": {"role": "assistant"},
                    "create_time": 1700000120,
                    "content": {"content_type": "text", "parts": ["First month reply"]},
                },
            },
        }
        current_node = "a1"
        if month_two:
            conv_mapping["u2"] = {
                "id": "u2",
                "parent": "a1",
                "children": [],
                "message": {
                    "id": "u2",
                    "author": {"role": "user"},
                    "create_time": 1702600000,
                    "content": {
                        "content_type": "text",
                        "parts": ["Month two follow-up!"],
                    },
                },
            }
            current_node = "u2"

        lib_files = [
            {
                "id": "file-img-1",
                "file_name": "chart.png",
                "mime_type": "image/png",
                "directory_id": "dir-charts",
            }
        ]
        entries: dict[str, bytes | str] = {
            # Mix Windows backslashes to verify Windows + Linux archive path parity!
            "Export\\library_files.json": json.dumps(lib_files),
            "Export\\file-img-1.dat": TINY_PNG,
            "Export\\spaces\\sp1\\metadata.json": json.dumps(
                {"id": "sp1", "title": "Main Space", "root_page_id": "page_home"}
            ),
            "Export\\pages\\page_home\\metadata.json": json.dumps(
                {"id": "page_home", "title": "Main Space", "document_type": "page"}
            ),
            "Export\\pages\\page_home\\content\\current.json": json.dumps(
                {
                    "projection": {
                        "title": "Main Space",
                        "materialized_search_text": (
                            f"![Chart](library-file:{fde1_ref})\n"
                            "See [Slides](https://chatgpt.com/space/page_slides)"
                        ),
                    }
                }
            ),
            "Export\\pages\\page_slides\\metadata.json": json.dumps(
                {
                    "id": "page_slides",
                    "title": "Monthly Deck",
                    "document_type": "granola_presentation",
                }
            ),
            "Export\\pages\\page_slides\\content\\checkpoints\\0001.json": json.dumps(
                {"yjs_state_update": base64.b64encode(yjs_deck).decode("ascii")}
            ),
            "Export\\conversations-000.json": json.dumps(
                [
                    {
                        "conversation_id": "conv-1",
                        "title": "Ongoing Chat",
                        "create_time": 1700000000,
                        "update_time": 1702600000 if month_two else 1700000120,
                        "current_node": current_node,
                        "mapping": conv_mapping,
                    }
                ]
            ),
            "Export\\sites\\dash\\project.json": json.dumps(
                {"id": "site-dash", "name": "Dashboard"}
            ),
            "Export\\sites\\dash\\repo.bundle": bundle_path.read_bytes(),
            # Unsafe Windows drive entry should be safely ignored in index
            "C:\\Windows\\win.ini": "ignored",
        }
        if month_two:
            lib_files.append(
                {
                    "id": {"id": "file-img-2"},
                    "file_name": "chart2.png",
                    "mime_type": "image/png",
                    "directory_id": "dir-charts",
                }
            )
            entries["Export\\library_files.json"] = json.dumps(lib_files)
            entries["Export\\file-img-2.dat"] = TINY_PNG
        return _write_zip(dest, entries)

    namer_calls: list[str] = []

    def tracking_namer(dir_id: str, filenames: list[str]) -> str:
        namer_calls.append(dir_id)
        return "Charts"

    # ── Month 1 import ──
    zip1 = build_export_zip(tmp_path / "month1.zip", month_two=False)
    job1 = asyncio.run(
        backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=[
                    "dot_chat",
                    "regular_chat",
                    "spaces_pages",
                    "images_library",
                    "sites",
                ],
                staged_zip_path=str(zip1),
                source_filename="month1.zip",
            ),
        )
    )
    res1 = asyncio.run(importer.import_job("kadan", job1, folder_namer=tracking_namer))
    assert res1.outcomes["images_library"].imported == 1
    assert res1.outcomes["spaces_pages"].imported == 2
    assert res1.outcomes["regular_chat"].imported == 1
    assert res1.outcomes["sites"].imported == 1
    assert "dot_chat" not in res1.outcomes  # Handled by #773 runner!
    assert namer_calls == ["dir-charts"]

    # Verify Space page resolved both the library image AND the forward link to the slide deck!
    page_item, page_md, page_atts = next(iter(backend.pages.values()))
    deck_item, deck_slides, _ = next(iter(backend.decks.values()))
    asset_id = next(iter(backend.assets.keys()))
    assert page_item.parent_id is None
    assert deck_item.parent_id == page_item.id
    assert page_atts == [asset_id]
    assert f"/api/agents/kadan/assets/{asset_id}/content" in page_md
    assert f"/space/slides/{deck_item.id}" in page_md
    assert deck_slides[0].title == "Monthly Review"

    # Verify Regular Chat message mapped the image_asset_pointer attachment!
    thread_id = next(iter(backend.threads.keys()))
    msgs_m1 = backend.messages_by_thread[thread_id]
    assert len(msgs_m1) == 2
    assert msgs_m1[0].attachment_ids == [asset_id]

    # ── Month 2 re-import ──
    zip2 = build_export_zip(tmp_path / "month2.zip", month_two=True)
    job2 = asyncio.run(
        backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=[
                    "regular_chat",
                    "spaces_pages",
                    "images_library",
                    "sites",
                ],
                staged_zip_path=str(zip2),
                source_filename="month2.zip",
            ),
        )
    )
    res2 = asyncio.run(importer.import_job("kadan", job2, folder_namer=tracking_namer))
    # Library: 1 skipped (chart.png), 1 newly imported (chart2.png) into the EXACT SAME folder!
    assert res2.outcomes["images_library"].skipped == 1
    assert res2.outcomes["images_library"].imported == 1
    assert namer_calls == [
        "dir-charts"
    ]  # Namer NOT called again — folder reused from ledger!
    assert len(backend.folders) == 1
    folder_id = next(iter(backend.folders.keys()))
    assert all(asset.folder_id == folder_id for asset, _ in backend.assets.values())

    # Space & Sites: 100% skipped!
    assert res2.outcomes["spaces_pages"].imported == 0
    assert res2.outcomes["spaces_pages"].skipped == 2
    assert res2.outcomes["sites"].imported == 0
    assert res2.outcomes["sites"].skipped == 1

    # Regular Chat: thread reused and ONLY the 1 new message appended!
    assert res2.outcomes["regular_chat"].imported == 1
    assert len(backend.threads) == 1
    msgs_m2 = backend.messages_by_thread[thread_id]
    assert len(msgs_m2) == 3
    assert msgs_m2[2].content == "Month two follow-up!"
    assert (LEDGER_REGULAR_CHAT_MESSAGE, "conv-1:u2") in backend.ledger

    # Third identical re-import skips everything!
    job3 = asyncio.run(
        backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=[
                    "regular_chat",
                    "spaces_pages",
                    "images_library",
                    "sites",
                ],
                staged_zip_path=str(zip2),
                source_filename="month2.zip",
            ),
        )
    )
    res3 = asyncio.run(importer.import_job("kadan", job3, folder_namer=tracking_namer))
    assert res3.summary.imported_count == 0
    assert (
        res3.summary.skipped_count == 6
    )  # 2 files + 2 space items + 1 thread + 1 site
    assert res3.summary.failed_count == 0


def test_chatgpt_import_client_chunks_large_ledger_requests(tmp_path: Path):
    calls: list[tuple[str, str, int]] = []

    class StubServices:
        def __init__(self) -> None:
            self.settings = Settings(chatgpt_import_staging_dir=str(tmp_path))

        async def json_request(self, service: str, method: str, path: str, **kwargs):
            payload = kwargs.get("json", {})
            if path.endswith("/lookup"):
                items = payload["items"]
                calls.append((method, path, len(items)))
                return {"entries": [], "missing": items}
            if method == "PUT" and path.endswith("/ledger"):
                entries = payload["entries"]
                calls.append((method, path, len(entries)))
                return {"entries": [], "inserted": len(entries), "updated": 0}
            raise AssertionError(f"Unexpected call: {method} {path}")

    client = ChatGptImportClient(StubServices())  # type: ignore[arg-type]
    keys = [
        ChatGptImportLedgerKey(source_type=LEDGER_LIBRARY_FILE, source_id=f"f-{i}")
        for i in range(4500)
    ]
    resp = asyncio.run(client.lookup_ledger("kadan", items=keys))
    assert len(resp.missing) == 4500
    # 4500 keys split into batches of 2000, 2000, 500
    assert [count for _, _, count in calls] == [2000, 2000, 500]


def test_yjs_decoder_respects_delete_set_and_overwritten_map_entries():
    from kadan.api.yjs_decoder import (
        _CONTENT_ANY,
        _CONTENT_STRING,
        _CONTENT_TYPE,
        _TYPE_TEXT,
        _Lib0Writer,
    )

    # Construct a Yjs v1 update with:
    # - root YMap "presentationState"
    # - key "title": old value "Old Title" (clock 0, deleted) overwritten by "New Title" (clock 1, origin=(1,0))
    # - key "body": YText (clock 2) with "Hello " (clock 3..8) + "BAD" (clock 9..11, deleted) + "World" (clock 12..16)
    structs: list[bytes] = []

    # clock 0: old title in root map "presentationState"
    w = _Lib0Writer()
    w.write_uint8(_CONTENT_ANY | 0x20)
    w.write_var_uint(1)
    w.write_var_string("presentationState")
    w.write_var_string("title")
    w.write_var_uint(1)
    w.write_any("Old Title")
    structs.append(w.to_bytes())

    # clock 1: new title overwriting clock 0 via origin=(1, 0)
    w = _Lib0Writer()
    w.write_uint8(_CONTENT_ANY | 0x80)
    w.write_var_uint(1)
    w.write_var_uint(0)
    w.write_var_uint(1)
    w.write_any("New Title")
    structs.append(w.to_bytes())

    # clock 2: YText for "body"
    w = _Lib0Writer()
    w.write_uint8(_CONTENT_TYPE | 0x20)
    w.write_var_uint(1)
    w.write_var_string("presentationState")
    w.write_var_string("body")
    w.write_var_uint(_TYPE_TEXT)
    structs.append(w.to_bytes())

    # clock 3..8 (len 6): "Hello "
    w = _Lib0Writer()
    w.write_uint8(_CONTENT_STRING)
    w.write_var_uint(0)
    w.write_var_uint(1)
    w.write_var_uint(2)
    w.write_var_string("Hello ")
    structs.append(w.to_bytes())

    # clock 9..11 (len 3): "BAD" (will be deleted in DeleteSet)
    w = _Lib0Writer()
    w.write_uint8(_CONTENT_STRING | 0x80)
    w.write_var_uint(1)
    w.write_var_uint(8)
    w.write_var_string("BAD")
    structs.append(w.to_bytes())

    # clock 12..16 (len 5): "World"
    w = _Lib0Writer()
    w.write_uint8(_CONTENT_STRING | 0x80)
    w.write_var_uint(1)
    w.write_var_uint(11)
    w.write_var_string("World")
    structs.append(w.to_bytes())

    out = _Lib0Writer()
    out.write_var_uint(1)  # 1 client
    out.write_var_uint(len(structs))
    out.write_var_uint(1)  # client id = 1
    out.write_var_uint(0)  # starting clock = 0
    for chunk in structs:
        out._buf.extend(chunk)
    # DeleteSet: client 1 deleted clock 0 (len 1) and clock 9 (len 3)
    out.write_var_uint(1)
    out.write_var_uint(1)
    out.write_var_uint(2)
    out.write_var_uint(0)
    out.write_var_uint(1)
    out.write_var_uint(9)
    out.write_var_uint(3)

    decoded = decode_yjs_update(out.to_bytes())
    assert decoded["presentationState"]["title"] == "New Title"
    assert decoded["presentationState"]["body"] == "Hello World"


def test_single_dot_room_auto_selected_on_start_route(tmp_path: Path):
    backend = FakeChatGptBackend(tmp_path / "staging")
    app = create_app(backend.settings)
    with TestClient(app) as client:
        app.state.services = backend
        archive = _write_zip(
            tmp_path / "single-room.zip",
            {
                "group_chats.json": json.dumps(
                    [
                        {
                            "gizmo_id": "only-dot-room",
                            "title": "Dot",
                            "messages": [{"text": "Hi"}],
                        }
                    ]
                )
            },
        )
        up = client.post(
            "/api/agents/kadan/chatgpt-imports/uploads",
            files={"file": ("single.zip", archive.read_bytes(), "application/zip")},
        )
        assert up.status_code == 201
        assert up.json()["requires_dot_room_picker"] is False

        started = client.post(
            "/api/agents/kadan/chatgpt-imports",
            json={
                "upload_id": up.json()["upload_id"],
                "selected_categories": ["dot_chat"],
            },
        )
        assert started.status_code == 201
        assert started.json()["selected_dot_room_id"] == "only-dot-room"


def test_chatgpt_import_client_terminal_update_cleans_staged_zip(tmp_path: Path):
    staging = ChatGptZipStaging(tmp_path / "staging")
    archive = _write_zip(tmp_path / "src.zip", {"conversations-000.json": "[]"})
    staged = asyncio.run(
        staging.stage_upload(
            "kadan", UploadFile(io.BytesIO(archive.read_bytes()), filename="src.zip")
        )
    )
    assert staged.path.is_file()
    job_id = uuid4()
    seen_payloads: list[dict[str, Any]] = []

    class StubServices:
        def __init__(self) -> None:
            self.settings = Settings(
                chatgpt_import_staging_dir=str(tmp_path / "staging")
            )

        async def json_request(self, service: str, method: str, path: str, **kwargs):
            if method == "GET":
                return {
                    "id": str(job_id),
                    "agent_key": "kadan",
                    "status": "running",
                    "selected_categories": ["regular_chat"],
                    "staged_zip_path": str(staged.path),
                    "source_filename": "src.zip",
                    "version": 1,
                    "created_at": NOW.isoformat(),
                    "updated_at": NOW.isoformat(),
                }
            if method == "PUT":
                seen_payloads.append(kwargs["json"])
                return {
                    "id": str(job_id),
                    "agent_key": "kadan",
                    "status": "failed",
                    "selected_categories": ["regular_chat"],
                    "staged_zip_path": None,
                    "source_filename": "src.zip",
                    "error": "Import failed",
                    "version": 2,
                    "created_at": NOW.isoformat(),
                    "updated_at": NOW.isoformat(),
                    "completed_at": NOW.isoformat(),
                }
            raise AssertionError(f"Unexpected call: {method} {path}")

    client = ChatGptImportClient(StubServices())  # type: ignore[arg-type]
    updated = asyncio.run(
        client.update_job(
            "kadan",
            job_id,
            ChatGptImportJobUpdate(status="failed", error="Import failed"),
        )
    )
    assert updated.status == "failed"
    assert seen_payloads[0]["clear_staged_zip_path"] is True
    assert not staged.path.exists()
    assert not staged.meta_path.exists()


def test_space_client_create_slides_payload():
    from kadan.api.space_client import SpaceClient

    recorded: list[tuple[str, str, dict[str, Any] | None]] = []
    parent_id = uuid4()
    deck_id = uuid4()
    img_id = uuid4()

    class StubServices:
        async def json_request(self, service: str, method: str, path: str, **kwargs):
            recorded.append((method, path, kwargs.get("json")))
            if method == "GET" and path.endswith(str(parent_id)):
                return {
                    "id": str(parent_id),
                    "agent_key": "kadan",
                    "kind": ResourceKind.SPACE.value,
                    "title": "Parent",
                    "markdown": "",
                    "version": 1,
                    "created_at": NOW.isoformat(),
                    "updated_at": NOW.isoformat(),
                    "deleted_at": None,
                }
            if method == "POST":
                body = kwargs["json"]
                return {
                    "id": str(deck_id),
                    "agent_key": "kadan",
                    "kind": ResourceKind.DECK.value,
                    "title": body["title"],
                    "parent_id": body["parent_id"],
                    "deck": body["deck"],
                    "attachment_ids": body.get("attachment_ids", []),
                    "version": 1,
                    "created_at": NOW.isoformat(),
                    "updated_at": NOW.isoformat(),
                    "deleted_at": None,
                }
            raise AssertionError(f"Unexpected call: {method} {path}")

    space = SpaceClient(StubServices())  # type: ignore[arg-type]
    slide = Slide(
        id=uuid4(),
        layout="split",
        title="Overview",
        body="Details",
        notes="Speaker note",
        image_asset_id=img_id,
    )
    item = asyncio.run(
        space.create_slides(
            "kadan",
            "My Deck",
            [slide],
            parent_id=parent_id,
            attachment_ids=[img_id],
        )
    )
    assert item.id == deck_id
    assert item.type == "slides"
    assert item.parent_id == parent_id
    post_call = next(payload for method, _, payload in recorded if method == "POST")
    assert post_call is not None
    assert post_call["kind"] == "deck"
    assert post_call["deck"]["width"] == 1920
    assert post_call["deck"]["height"] == 1080
    assert post_call["attachment_ids"] == [str(img_id)]

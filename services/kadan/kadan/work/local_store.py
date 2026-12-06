"""Local SQLite Work mirror, offline runner, and reconnect sync for Kadan Desktop.

Mounts Tsuchi in-process via ``httpx.ASGITransport`` so Kadan Desktop can keep
all local Work projects, threads, runs, activity, and external coding harnesses
(Codex, Claude Code, Antigravity, Grok) working when Kadan Server is offline,
then reconcile changes back to Kadan Server idempotently once reconnected.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import platform
import socket
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

from ..api.config import ServiceError, Settings
from ..api.pydantic_models.work import (
    WorkHarnessPublic,
    WorkMachineHeartbeat,
    WorkMachineRegister,
    WorkMachineRole,
    WorkSyncActivityInput,
    WorkSyncImportRequest,
    WorkSyncProjectInput,
    WorkSyncRequest,
    WorkSyncRunInput,
    WorkSyncThreadInput,
)
from ..api.services import LocalServices
from .registry import HarnessRegistry
from .runner import WorkRunner

logger = logging.getLogger(__name__)


def normalize_server_key(active_host: str | None) -> str:
    """Return a stable filesystem-safe key isolating local mirrors per server."""
    raw = (active_host or "").strip().rstrip("/")
    if not raw:
        return "local"
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    parsed = urlsplit(raw)
    host = (parsed.hostname or "").lower()
    scheme = (parsed.scheme or "http").lower()
    port = parsed.port
    default_port = (scheme == "http" and port == 80) or (
        scheme == "https" and port == 443
    )
    netloc = f"{host}:{port}" if port and not default_port else host
    canonical = f"{scheme}://{netloc}{parsed.path.rstrip('/')}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _import_tsuchi_factory():
    """Import Tsuchi's Settings and create_app, adding sibling services/tsuchi if needed."""
    try:
        from tsuchi.config import Settings as TsuchiSettings
        from tsuchi.main import create_app as create_tsuchi_app

        return TsuchiSettings, create_tsuchi_app
    except ImportError:
        sibling = Path(__file__).resolve().parents[3] / "tsuchi"
        if sibling.is_dir() and str(sibling) not in sys.path:
            sys.path.insert(0, str(sibling))
        from tsuchi.config import Settings as TsuchiSettings
        from tsuchi.main import create_app as create_tsuchi_app

        return TsuchiSettings, create_tsuchi_app


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    mode = 0o600
    fd = os.open(str(tmp), flags, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        with suppress(OSError):
            tmp.unlink()
        raise


class WorkSyncJournal:
    """Durable record of offline Work mutations waiting to sync to Kadan Server."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.dirty_projects: set[str] = set()
        self.dirty_threads: set[str] = set()
        self.deleted_projects: set[str] = set()
        self.deleted_threads: set[str] = set()
        self.settings_dirty: bool = False
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning(
                "Could not read Work sync journal at %s; starting fresh.", self.path
            )
            return
        if not isinstance(data, dict):
            return
        self.dirty_projects = set(data.get("dirty_projects") or ())
        self.dirty_threads = set(data.get("dirty_threads") or ())
        self.deleted_projects = set(data.get("deleted_projects") or ())
        self.deleted_threads = set(data.get("deleted_threads") or ())
        self.settings_dirty = bool(data.get("settings_dirty", False))

    def _save(self) -> None:
        _write_private_json(
            self.path,
            {
                "dirty_projects": sorted(self.dirty_projects),
                "dirty_threads": sorted(self.dirty_threads),
                "deleted_projects": sorted(self.deleted_projects),
                "deleted_threads": sorted(self.deleted_threads),
                "settings_dirty": self.settings_dirty,
            },
        )

    @property
    def has_changes(self) -> bool:
        return bool(
            self.dirty_projects
            or self.dirty_threads
            or self.deleted_projects
            or self.deleted_threads
            or self.settings_dirty
        )

    def mark_project(self, project_id: UUID | str) -> None:
        key = str(project_id)
        self.deleted_projects.discard(key)
        self.dirty_projects.add(key)
        self._save()

    def mark_thread(self, thread_id: UUID | str) -> None:
        key = str(thread_id)
        self.deleted_threads.discard(key)
        self.dirty_threads.add(key)
        self._save()

    def mark_project_deleted(self, project_id: UUID | str) -> None:
        key = str(project_id)
        self.dirty_projects.discard(key)
        self.deleted_projects.add(key)
        self._save()

    def mark_thread_deleted(self, thread_id: UUID | str) -> None:
        key = str(thread_id)
        self.dirty_threads.discard(key)
        self.deleted_threads.add(key)
        self._save()

    def mark_settings_dirty(self) -> None:
        self.settings_dirty = True
        self._save()

    def clear_synced(
        self,
        *,
        projects: set[str],
        threads: set[str],
        deleted_projects: set[str],
        deleted_threads: set[str],
        settings_synced: bool,
    ) -> None:
        self.dirty_projects.difference_update(projects)
        self.dirty_threads.difference_update(threads)
        self.deleted_projects.difference_update(deleted_projects)
        self.deleted_threads.difference_update(deleted_threads)
        if settings_synced:
            self.settings_dirty = False
        self._save()


class LocalWorkStore:
    """In-process Tsuchi Work store, local runner, and server sync coordinator."""

    LOCAL_HEARTBEAT_INTERVAL = 10.0

    def __init__(
        self,
        base_dir: Path,
        *,
        server_key: str,
        machine_id: UUID,
        machine_role: WorkMachineRole,
        hostname: str,
        os_name: str,
        app_version: str = "",
        hikari_url: str = "http://127.0.0.1:8000",
        local_api_url: str | None = None,
        local_host_auth_token: str | None = None,
        start_runner: bool = True,
        registry: HarnessRegistry | None = None,
    ) -> None:
        self.data_dir = base_dir / server_key
        self.server_key = server_key
        self.machine_id = machine_id
        self.machine_role: WorkMachineRole = machine_role
        self.hostname = hostname or socket.gethostname() or "This computer"
        self.os_name = os_name or {"Windows": "windows", "Darwin": "macos"}.get(
            platform.system(), "linux"
        )
        self.app_version = app_version
        self.hikari_url = hikari_url
        self.local_api_url = local_api_url
        self.local_host_auth_token = local_host_auth_token
        self.start_runner = start_runner
        self._registry = registry
        self.journal = WorkSyncJournal(self.data_dir / "sync-journal.json")
        self._tsuchi_app: Any = None
        self._lifespan_cm: Any = None
        self._client: httpx.AsyncClient | None = None
        self.services: LocalServices | None = None
        self.runner: WorkRunner | None = None
        self._last_heartbeat: float = 0.0
        self._sync_lock = asyncio.Lock()
        self._opened = False

    @property
    def active_runs(self) -> int:
        return self.runner.active_runs if self.runner is not None else 0

    @property
    def dirty_sync_pending(self) -> bool:
        return self.journal.has_changes

    async def open(self) -> None:
        if self._opened:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(self.data_dir, 0o700)
        TsuchiSettings, create_tsuchi_app = _import_tsuchi_factory()
        tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=self.data_dir))
        lifespan_cm = tsuchi_app.router.lifespan_context(tsuchi_app)
        await lifespan_cm.__aenter__()
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app),
            base_url="http://local-tsuchi",
            timeout=httpx.Timeout(60, connect=5),
            follow_redirects=False,
            trust_env=False,
        )
        local_settings = Settings(
            tsuchi_url="http://local-tsuchi",
            hikari_url=self.hikari_url,
            kadan_server_url=None,
            local_api_url=self.local_api_url,
            local_host_auth_token=self.local_host_auth_token,
            local_work_dir=str(self.data_dir.parent),
            machine_id=str(self.machine_id),
            machine_role=self.machine_role,
            machine_hostname=self.hostname,
            machine_os=self.os_name,  # type: ignore[arg-type]
            app_version=self.app_version,
            offline_mode=True,
        )
        services = LocalServices(client, local_settings)
        if self._registry is not None:
            services.work.registry = self._registry
        runner = WorkRunner(services, machine_id=self.machine_id, resolve_host=False)
        self._tsuchi_app = tsuchi_app
        self._lifespan_cm = lifespan_cm
        self._client = client
        self.services = services
        self.runner = runner
        self._opened = True

        await self.ensure_local_machine_online(force=True)
        # Resume any unfinished local runs queued while offline across restarts.
        if self.start_runner:
            with suppress(ServiceError):
                active = await services.json_request(
                    "Tsuchi",
                    "GET",
                    "/api/work/runs",
                    params={"machine_id": str(self.machine_id), "active_only": "true"},
                )
                if active:
                    runner.start()

    async def close(self) -> None:
        if not self._opened:
            return
        self._opened = False
        if self.runner is not None:
            await self.runner.close()
            self.runner = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._lifespan_cm is not None:
            await self._lifespan_cm.__aexit__(None, None, None)
            self._lifespan_cm = None
        self._tsuchi_app = None
        self.services = None

    def ensure_runner_started(self) -> None:
        if self.start_runner and self.runner is not None:
            self.runner.accepting_runs = True
            self.runner.start()

    def pause_local_claims(self) -> None:
        if self.runner is not None:
            self.runner.accepting_runs = False

    async def ensure_local_machine_online(
        self,
        *,
        harnesses: list[WorkHarnessPublic] | None = None,
        force: bool = False,
    ) -> None:
        if self.services is None:
            return
        now = time.monotonic()
        if (
            not force
            and harnesses is None
            and (now - self._last_heartbeat) < self.LOCAL_HEARTBEAT_INTERVAL
        ):
            return
        try:
            await self.services.work.heartbeat_machine(
                self.machine_id,
                WorkMachineHeartbeat(
                    os=self.os_name,  # type: ignore[arg-type]
                    hostname=self.hostname,
                    app_version=self.app_version,
                    harnesses=harnesses,
                ),
                upstream=False,
            )
        except ServiceError as exc:
            if exc.status != 404:
                raise
            await self.services.work.register_machine(
                WorkMachineRegister(
                    id=self.machine_id,
                    role=self.machine_role,
                    os=self.os_name,  # type: ignore[arg-type]
                    hostname=self.hostname,
                    app_version=self.app_version,
                    harnesses=harnesses,
                ),
                upstream=False,
            )
        self._last_heartbeat = time.monotonic()

    async def sync_to_server(self, upstream_services: LocalServices) -> bool:
        """Push dirty offline Work mutations to Kadan Server once local turns settle."""
        if self.services is None:
            return True
        if not self.journal.has_changes:
            return True
        if self.active_runs > 0:
            return False

        async with self._sync_lock:
            if not self.journal.has_changes:
                return True
            if self.active_runs > 0:
                return False

            # Snapshot the current dirty sets before calling upstream so concurrent
            # local mutations made while the HTTP request is in flight stay dirty.
            dirty_projects = set(self.journal.dirty_projects)
            dirty_threads = set(self.journal.dirty_threads)
            deleted_projects = set(self.journal.deleted_projects)
            deleted_threads = set(self.journal.deleted_threads)
            settings_dirty = self.journal.settings_dirty

            local_snap = await self.services.work.get_sync_snapshot(
                self.machine_id, include_activity=True, upstream=False
            )
            project_by_id = {str(p.id): p for p in local_snap.projects}
            thread_by_id = {str(t.id): t for t in local_snap.threads}

            selected_threads = [
                thread_by_id[tid] for tid in dirty_threads if tid in thread_by_id
            ]
            selected_thread_ids = {t.id for t in selected_threads}

            # Include any project referenced by a dirty thread so server path remapping works.
            needed_project_ids = set(dirty_projects) | {
                str(t.project_id) for t in selected_threads
            }
            selected_projects = [
                project_by_id[pid] for pid in needed_project_ids if pid in project_by_id
            ]
            selected_runs = [
                r for r in local_snap.runs if r.thread_id in selected_thread_ids
            ]
            selected_activity = [
                a for a in local_snap.activity if a.thread_id in selected_thread_ids
            ]

            payload = WorkSyncRequest(
                machine_id=self.machine_id,
                projects=[
                    WorkSyncProjectInput(
                        id=p.id,
                        title=p.title,
                        root_path=p.root_path,
                        created_at=p.created_at,
                        updated_at=p.updated_at,
                    )
                    for p in selected_projects
                ],
                threads=[
                    WorkSyncThreadInput(
                        id=t.id,
                        client_request_id=t.client_request_id,
                        project_id=t.project_id,
                        title=t.title,
                        harness=t.harness,
                        model=t.model,
                        model_options=t.model_options,
                        run_status=t.run_status,
                        bucket=t.bucket,
                        snoozed_until=t.snoozed_until,
                        origin_agent_key=t.origin_agent_key,
                        origin_conversation_id=t.origin_conversation_id,
                        origin_run_id=t.origin_run_id,
                        origin_participant_id=t.origin_participant_id,
                        parent_thread_id=t.parent_thread_id,
                        parent_run_id=t.parent_run_id,
                        subagent_role=t.subagent_role,
                        subagent_depth=t.subagent_depth,
                        harness_session_id=t.harness_session_id,
                        pending_requests=t.pending_requests,
                        error=t.error,
                        created_at=t.created_at,
                        updated_at=t.updated_at,
                    )
                    for t in selected_threads
                ],
                runs=[
                    WorkSyncRunInput(
                        id=r.id,
                        thread_id=r.thread_id,
                        ordinal=r.ordinal,
                        client_request_id=r.client_request_id,
                        mode=r.mode,
                        prompt=r.prompt,
                        images=r.images,
                        status=r.status,
                        error=r.error,
                        final_message=r.final_message,
                        wakeup_delivered=r.wakeup_delivered,
                        created_at=r.created_at,
                        updated_at=r.updated_at,
                    )
                    for r in selected_runs
                ],
                activity=[
                    WorkSyncActivityInput(
                        id=a.id,
                        thread_id=a.thread_id,
                        position=a.position,
                        run_id=a.run_id,
                        kind=a.kind,
                        text=a.text,
                        data=a.data,
                        created_at=a.created_at,
                    )
                    for a in selected_activity
                ],
                deleted_thread_ids=[UUID(tid) for tid in deleted_threads],
                deleted_project_ids=[UUID(pid) for pid in deleted_projects],
                settings=local_snap.settings if settings_dirty else None,
            )

            await upstream_services.work.sync_machine(payload, upstream=True)
            self.journal.clear_synced(
                projects=dirty_projects,
                threads=dirty_threads,
                deleted_projects=deleted_projects,
                deleted_threads=deleted_threads,
                settings_synced=settings_dirty,
            )
            return True

    async def refresh_mirror(self, upstream_services: LocalServices) -> bool:
        """Pull this computer's Work snapshot from Kadan Server into the local SQLite mirror."""
        if self.services is None:
            return False
        async with self._sync_lock:
            snap = await upstream_services.work.get_sync_snapshot(
                self.machine_id, include_activity=True, upstream=True
            )
            preserve_projects = [UUID(pid) for pid in self.journal.dirty_projects]
            preserve_threads = [UUID(tid) for tid in self.journal.dirty_threads]
            await self.services.work.import_sync_snapshot(
                WorkSyncImportRequest(
                    snapshot=snap,
                    preserve_project_ids=preserve_projects,
                    preserve_thread_ids=preserve_threads,
                )
            )
            await self.ensure_local_machine_online(force=True)
            return True

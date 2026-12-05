"""Local Work sidecar server & WorkRunner for the Kadan desktop app.

Runs on the user's computer (spawned by the `kadan` app) so that:
- Project folder browsing and validation inspect the user's local computer.
- Coding harnesses (Codex, Claude Code, Antigravity, Grok, and Inkling tool loops)
  execute locally on the user's computer against their local folders and CLI sign-ins.
- Durable Work state (projects, threads, runs, activity, saved harness settings)
  and Inkling 2 Mini inference talk to the active Kadan Server's Tsuchi and Hikari APIs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import platform
import socket
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from ..api.config import ServiceError, Settings
from ..api.pydantic_models.work import (
    WorkHarnessPublic,
    WorkMachineCommand,
    WorkMachineCommandResult,
    WorkMachineHeartbeat,
    WorkMachineRegister,
    WorkMachineRole,
)
from ..api.routes import work as work_routes
from ..api.services import LocalServices
from .client import LEGACY_HOST_MACHINE_ID
from .filesystem import browse_directory, inspect_directory
from .lifetime import SidecarLifetime
from .local_store import LocalWorkStore, normalize_server_key
from .runner import WorkRunner

logger = logging.getLogger(__name__)


_RECONNECT_FIELDS = (
    "tsuchi_url",
    "hikari_url",
    "kadan_server_url",
    "machine_id",
    "machine_role",
    "local_auth_token",
    "session_cookie",
    "device_token",
)


def _needs_reconnect(old: Settings, updated: Settings, *, auth_revoked: bool) -> bool:
    for field in _RECONNECT_FIELDS:
        old_value = getattr(old, field)
        new_value = getattr(updated, field)
        if old_value == new_value:
            continue
        if field == "local_auth_token" and not auth_revoked and old_value and new_value:
            # Host mode rotates its per-launch local token on app restart.
            # LocalServices.auth_headers reads settings dynamically, so rotating
            # in place preserves active harness turns on the same Host server.
            continue
        return True
    return False


class UpstreamUpdateRequest(BaseModel):
    active_host: str
    session_cookie: str | None = None
    local_auth_token: str | None = None
    local_api_url: str | None = None
    local_host_auth_token: str | None = None
    device_token: str | None = None
    machine_id: UUID | None = None
    machine_role: WorkMachineRole = "host"
    app_version: str = ""


def _ensure_cli_paths_in_env() -> None:
    """Include common user CLI directories when launched from a GUI/systemd session."""
    home = Path.home()
    extra = [
        home / ".local" / "share" / "mise" / "shims",
        home / ".local" / "bin",
        home / ".cargo" / "bin",
        Path("/usr/local/bin"),
    ]
    current = os.environ.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    seen = set(parts)
    for candidate in extra:
        text = str(candidate)
        if candidate.is_dir() and text not in seen:
            parts.append(text)
            seen.add(text)
    if parts:
        os.environ["PATH"] = os.pathsep.join(parts)


def derive_upstream_urls(active_host: str) -> tuple[str, str]:
    base = active_host.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    return f"{base}/tsuchi", f"{base}/hikari"


class DesktopWorkPresence:
    HEARTBEAT_SECONDS = 10
    HARNESS_REFRESH_SECONDS = 30
    SYNC_INTERVAL_SECONDS = 20

    def __init__(
        self,
        services: LocalServices,
        *,
        start_runner: bool,
        local_store: LocalWorkStore | None = None,
    ):
        self.services = services
        self.local_store = local_store
        config = services.settings
        self.machine_id = UUID(config.machine_id) if config.machine_id else None
        self.runner = WorkRunner(
            services, machine_id=self.machine_id, resolve_host=self.machine_id is None
        )
        self.start_runner = start_runner
        self.auth_revoked = False
        self.registered = asyncio.Event()
        self.refresh = asyncio.Event()
        self.sync_now = asyncio.Event()
        self.harnesses: list[WorkHarnessPublic] = []
        self.first_snapshot = asyncio.Event()
        self.tasks: list[asyncio.Task] = []

    def start(self) -> None:
        if self.machine_id is None:
            if self.start_runner and not self.services.settings.kadan_server_url:
                self.runner.start()
            return
        self.tasks.append(asyncio.create_task(self.run_harness_probes()))
        self.tasks.append(asyncio.create_task(self.run_presence()))
        if self.services.settings.kadan_server_url:
            self.tasks.append(asyncio.create_task(self.run_commands()))
        if self.local_store is not None:
            self.tasks.append(asyncio.create_task(self.run_sync_loop()))

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()
        try:
            if self.registered.is_set() and not self.auth_revoked:
                await self.services.work.offline_machine(self.machine_id, upstream=True)
        except ServiceError as exc:
            logger.warning("Could not mark this Work computer offline: %s", exc)
        finally:
            await self.runner.close()

    async def handle_auth_error(self, exc: ServiceError) -> bool:
        if exc.status != 401:
            return False
        if self.auth_revoked:
            return True
        self.auth_revoked = True
        self.registered.clear()
        await self.runner.close()
        return True

    async def run_harness_probes(self) -> None:
        while not self.auth_revoked:
            self.refresh.clear()
            try:
                self.harnesses = await self.services.work.probe_harnesses(snapshot=True)
            except ServiceError as exc:
                if await self.handle_auth_error(exc):
                    return
                logger.warning("Could not refresh Work coding assistants: %s", exc)
            finally:
                self.first_snapshot.set()
            try:
                await asyncio.wait_for(
                    self.refresh.wait(), self.HARNESS_REFRESH_SECONDS
                )
            except TimeoutError:
                pass

    async def run_presence(self) -> None:
        settings = self.services.settings
        machine_id = self.machine_id
        assert machine_id is not None
        hostname = settings.machine_hostname or socket.gethostname() or "This computer"
        os_name = settings.machine_os or {"Windows": "windows", "Darwin": "macos"}.get(
            platform.system(), "linux"
        )
        try:
            await asyncio.wait_for(self.first_snapshot.wait(), timeout=2)
        except TimeoutError:
            pass
        was_registered = False
        while not self.auth_revoked:
            try:
                if not self.registered.is_set():
                    await self.services.work.register_machine(
                        WorkMachineRegister(
                            id=machine_id,
                            role=settings.machine_role,
                            os=os_name,
                            hostname=hostname,
                            app_version=settings.app_version,
                            harnesses=self.harnesses,
                        ),
                        upstream=True,
                    )
                    if self.auth_revoked:
                        return
                    self.registered.set()
                    if was_registered:
                        self.refresh.set()
                    was_registered = True
                    self.sync_now.set()
                    if self.start_runner:
                        self.runner.start()
                else:
                    await self.services.work.heartbeat_machine(
                        machine_id,
                        WorkMachineHeartbeat(harnesses=self.harnesses),
                        upstream=True,
                    )
            except ServiceError as exc:
                if await self.handle_auth_error(exc):
                    return
                if exc.status in {404, 502, 503, 504}:
                    self.registered.clear()
                logger.warning("Could not update Work computer presence: %s", exc)
            await asyncio.sleep(self.HEARTBEAT_SECONDS)

    async def sync_once(self) -> dict[str, bool | int]:
        if self.local_store is None:
            return {"synced": True, "mirrored": False, "local_active_runs": 0}
        synced = True
        mirrored = False
        if self.local_store.dirty_sync_pending:
            self.local_store.pause_local_claims()
            synced = await self.local_store.sync_to_server(self.services)
        if synced:
            mirrored = await self.local_store.refresh_mirror(self.services)
        return {
            "synced": synced,
            "mirrored": mirrored,
            "local_active_runs": self.local_store.active_runs,
        }

    async def run_sync_loop(self) -> None:
        assert self.local_store is not None
        while not self.auth_revoked:
            await self.registered.wait()
            if self.auth_revoked:
                return
            self.sync_now.clear()
            delay = self.SYNC_INTERVAL_SECONDS
            try:
                outcome = await self.sync_once()
                if not outcome["synced"]:
                    # An offline local turn is still active; check again shortly.
                    delay = 1.0
            except ServiceError as exc:
                if await self.handle_auth_error(exc):
                    return
                if exc.status in {502, 503, 504}:
                    self.registered.clear()
                logger.warning("Could not sync local Work mirror: %s", exc)
            try:
                await asyncio.wait_for(self.sync_now.wait(), delay)
            except TimeoutError:
                pass

    async def run_commands(self) -> None:
        assert self.machine_id is not None
        path = f"/api/work/machines/{self.machine_id}/commands"
        while not self.auth_revoked:
            await self.registered.wait()
            if self.auth_revoked:
                return
            try:
                raw = await self.services.json_request("Kadan", "GET", path, timeout=30)
                if raw is None:
                    continue
                command = WorkMachineCommand.model_validate(raw)
                reply = await self.execute_command(command)
                try:
                    await self.services.json_request(
                        "Kadan",
                        "POST",
                        f"{path}/{command.id}/result",
                        json=reply.model_dump(mode="json", exclude_none=True),
                    )
                except ServiceError as exc:
                    if exc.status != 404:
                        raise
            except ServiceError as exc:
                if await self.handle_auth_error(exc):
                    return
                logger.warning(
                    "Could not receive or complete a Work folder request: %s", exc
                )
                await asyncio.sleep(self.HEARTBEAT_SECONDS)

    @staticmethod
    async def execute_command(command: WorkMachineCommand) -> WorkMachineCommandResult:
        path = command.payload.get("path")
        try:
            if command.kind == "inspect_directory":
                if not isinstance(path, str) or not path.strip():
                    raise ServiceError(
                        "Choose a project folder.", 422, "folder_required"
                    )
                result = await inspect_directory(path)
            else:
                result = await browse_directory(path if isinstance(path, str) else None)
            return WorkMachineCommandResult(ok=True, result=result)
        except ServiceError as exc:
            return WorkMachineCommandResult(
                ok=False, error=str(exc), error_code=exc.code, status=exc.status
            )


_SIDECAR_CONTROL_PREFIXES = (
    "/api/work/health",
    "/api/work/upstream",
    "/api/work/lifetime",
    "/api/work/sync",
)

_LOOPBACK_OWNER_AUTH = {
    "authenticated": True,
    "is_local": True,
    "configured": False,
    "session_id": None,
    "auth_method": "loopback",
    "password_updated_at": None,
}


def _open_local_store_config(
    base_dir: Path | None,
    settings: Settings,
    *,
    start_runner: bool,
) -> LocalWorkStore | None:
    if base_dir is None or not settings.machine_id:
        return None
    active_host = (
        settings.kadan_server_url.removesuffix("/kadan")
        if settings.kadan_server_url
        else settings.tsuchi_url.removesuffix("/tsuchi")
    )
    return LocalWorkStore(
        base_dir,
        server_key=normalize_server_key(active_host),
        machine_id=UUID(settings.machine_id),
        machine_role=settings.machine_role,
        hostname=settings.machine_hostname or socket.gethostname() or "This computer",
        os_name=settings.machine_os
        or {"Windows": "windows", "Darwin": "macos"}.get(platform.system(), "linux"),
        app_version=settings.app_version,
        hikari_url=settings.hikari_url,
        local_api_url=settings.local_api_url,
        local_host_auth_token=settings.local_host_auth_token,
        start_runner=start_runner,
    )


def _total_active_runs(app: FastAPI) -> int:
    presence: DesktopWorkPresence = app.state.work_presence
    local_store: LocalWorkStore | None = getattr(app.state, "local_store", None)
    return presence.runner.active_runs + (
        local_store.active_runs if local_store is not None else 0
    )


async def _record_local_mutation(
    request: Request, response: Response, local_store: LocalWorkStore
) -> Response:
    method = request.method.upper()
    if method not in {"POST", "PUT", "DELETE"} or not (
        200 <= response.status_code < 300
    ):
        return response
    parts = [p for p in request.url.path.split("/") if p]
    # Expected prefix: ["api", "work", ...]
    if len(parts) < 3 or parts[0] != "api" or parts[1] != "work":
        return response
    resource = parts[2]
    if resource == "settings" and method == "PUT":
        local_store.journal.mark_settings_dirty()
        return response
    if resource == "projects":
        if method == "POST" and len(parts) == 3:
            body = b"".join([chunk async for chunk in response.body_iterator])
            with suppress(ValueError, KeyError, TypeError):
                created_id = json.loads(body).get("id")
                if created_id:
                    local_store.journal.mark_project(created_id)
            return Response(
                content=body,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type,
            )
        if len(parts) == 4:
            if method == "PUT":
                local_store.journal.mark_project(parts[3])
            elif method == "DELETE":
                local_store.journal.mark_project_deleted(parts[3])
        return response
    if resource == "threads":
        if method == "POST" and len(parts) == 3:
            body = b"".join([chunk async for chunk in response.body_iterator])
            with suppress(ValueError, KeyError, TypeError):
                created_id = json.loads(body).get("id")
                if created_id:
                    local_store.journal.mark_thread(created_id)
            local_store.ensure_runner_started()
            return Response(
                content=body,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type,
            )
        if len(parts) >= 4:
            thread_id = parts[3]
            if method == "DELETE" and len(parts) == 4:
                local_store.journal.mark_thread_deleted(thread_id)
            else:
                local_store.journal.mark_thread(thread_id)
                if len(parts) == 5 and parts[4] == "runs" and method == "POST":
                    local_store.ensure_runner_started()
    return response


def create_desktop_work_app(
    settings: Settings | None = None,
    *,
    start_runner: bool = True,
    http_client: httpx.AsyncClient | None = None,
    lifetime: SidecarLifetime | None = None,
    request_exit: Callable[[], None] | None = None,
    local_work_dir: Path | None = None,
) -> FastAPI:
    """Create the sidecar app.

    With `lifetime`, the sidecar outlives the Kadan app for a bounded time and
    calls `request_exit` when it should stop. Without it, the app owns the process.
    """
    config = settings or Settings()
    resolved_local_dir = local_work_dir or (
        Path(config.local_work_dir) if config.local_work_dir else None
    )
    if (
        config.machine_id is None
        and config.machine_role == "host"
        and urlsplit(config.kadan_server_url or config.tsuchi_url).hostname
        in {"localhost", "127.0.0.1", "::1"}
    ):
        config = config.model_copy(update={"machine_id": str(LEGACY_HOST_MACHINE_ID)})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(120, connect=5),
            follow_redirects=False,
            trust_env=False,
        )
        services = LocalServices(client, config)
        local_store = _open_local_store_config(
            resolved_local_dir, config, start_runner=start_runner
        )
        if local_store is not None:
            await local_store.open()
        app.state.services = services
        app.state.local_store = local_store
        app.state.local_work_dir = resolved_local_dir
        app.state.upstream_lock = asyncio.Lock()
        presence = DesktopWorkPresence(
            services, start_runner=start_runner, local_store=local_store
        )
        app.state.work_presence = presence
        services.work.on_harness_change = presence.refresh.set
        presence.start()
        watchdog = (
            asyncio.create_task(watch_lifetime(app), name="kadan-work-lifetime")
            if lifetime is not None
            else None
        )
        try:
            yield
        finally:
            if watchdog is not None:
                watchdog.cancel()
                await asyncio.gather(watchdog, return_exceptions=True)
            async with app.state.upstream_lock:
                await app.state.work_presence.close()
                if app.state.local_store is not None:
                    await app.state.local_store.close()
                    app.state.local_store = None
            if owns_client:
                await client.aclose()

    async def watch_lifetime(app: FastAPI) -> None:
        assert lifetime is not None
        while True:
            presence = app.state.work_presence
            local_store: LocalWorkStore | None = app.state.local_store
            active = _total_active_runs(app)
            leaving = lifetime.should_exit(active)
            presence.runner.accepting_runs = lifetime.accepting_runs
            if (
                local_store is not None
                and local_store.runner is not None
                and not lifetime.accepting_runs
            ):
                local_store.runner.accepting_runs = False
            if leaving:
                logger.info("Kadan Work is stopping (%s).", lifetime.state)
                if request_exit is not None:
                    request_exit()
                return
            await asyncio.sleep(lifetime.CHECK_SECONDS)

    app = FastAPI(title="Kadan Work", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def route_local_work_mode(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/work/") and not path.startswith(
            _SIDECAR_CONTROL_PREFIXES
        ):
            local_store: LocalWorkStore | None = getattr(
                request.app.state, "local_store", None
            )
            presence: DesktopWorkPresence | None = getattr(
                request.app.state, "work_presence", None
            )
            header_mode = request.headers.get("x-kadan-work-mode", "").strip().lower()
            use_local = False
            if local_store is not None and local_store.services is not None:
                if header_mode == "local":
                    use_local = True
                elif header_mode != "upstream":
                    registered = bool(presence and presence.registered.is_set())
                    use_local = (
                        not registered
                        or local_store.active_runs > 0
                        or local_store.dirty_sync_pending
                    )
            if use_local:
                assert local_store is not None and local_store.services is not None
                request.state.work_services = local_store.services
                request.scope["kadan_owner_auth"] = _LOOPBACK_OWNER_AUTH
                await local_store.ensure_local_machine_online()
                response = await call_next(request)
                return await _record_local_mutation(request, response, local_store)
        return await call_next(request)

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, error: ServiceError):
        return JSONResponse(
            {"detail": str(error), "code": error.code}, status_code=error.status
        )

    @app.get("/api/work/health")
    async def work_health(request: Request):
        services: LocalServices = request.app.state.services
        presence: DesktopWorkPresence = request.app.state.work_presence
        local_store: LocalWorkStore | None = getattr(
            request.app.state, "local_store", None
        )
        local_active = local_store.active_runs if local_store is not None else 0
        upstream_active = presence.runner.active_runs
        return {
            "status": "ok",
            "mode": "desktop",
            "machine_id": services.settings.machine_id,
            "tsuchi_url": services.settings.tsuchi_url,
            "hikari_url": services.settings.hikari_url,
            "auth_revoked": presence.auth_revoked,
            "app_version": services.settings.app_version,
            "instance_id": lifetime.instance_id if lifetime else None,
            "lifetime": lifetime.state if lifetime else None,
            "active_runs": upstream_active + local_active,
            "upstream_active_runs": upstream_active,
            "local_active_runs": local_active,
            "local_store_enabled": local_store is not None,
            "dirty_sync_pending": (
                local_store.dirty_sync_pending if local_store is not None else False
            ),
            "registered_upstream": presence.registered.is_set(),
        }

    @app.post("/api/work/sync/now")
    async def sync_now(request: Request):
        presence: DesktopWorkPresence = request.app.state.work_presence
        return await presence.sync_once()

    if lifetime is not None:

        def lifetime_status(request: Request) -> dict:
            presence: DesktopWorkPresence = request.app.state.work_presence
            local_store: LocalWorkStore | None = getattr(
                request.app.state, "local_store", None
            )
            presence.runner.accepting_runs = lifetime.accepting_runs
            if (
                local_store is not None
                and local_store.runner is not None
                and not lifetime.accepting_runs
            ):
                local_store.runner.accepting_runs = False
            return {
                "lifetime": lifetime.state,
                "active_runs": _total_active_runs(request.app),
            }

        @app.post("/api/work/lifetime/lease")
        async def renew_lease(request: Request):
            lifetime.renew()
            return lifetime_status(request)

        @app.post("/api/work/lifetime/retire")
        async def retire(request: Request):
            lifetime.retire()
            status = lifetime_status(request)
            if lifetime.should_exit(status["active_runs"]) and request_exit is not None:
                request_exit()
            return status

        @app.post("/api/work/lifetime/stop")
        async def stop(request: Request):
            lifetime.stop()
            status = lifetime_status(request)
            if request_exit is not None:
                request_exit()
            return status

    @app.put("/api/work/upstream")
    async def update_upstream(request: Request, body: UpstreamUpdateRequest):
        tsuchi_url, hikari_url = derive_upstream_urls(body.active_host)
        services: LocalServices = request.app.state.services
        async with request.app.state.upstream_lock:
            old = services.settings
            previous = request.app.state.work_presence
            changes = body.model_dump(
                mode="json", exclude_unset=True, exclude={"active_host"}
            )
            server_url = tsuchi_url.removesuffix("/tsuchi") + "/kadan"
            if old.kadan_server_url != server_url:
                # Credentials belong to the old server unless replaced explicitly.
                if old.kadan_server_url:
                    for key in ("local_auth_token", "session_cookie", "device_token"):
                        changes.setdefault(key, None)
                if old.machine_id == str(LEGACY_HOST_MACHINE_ID) and urlsplit(
                    server_url
                ).hostname not in {"localhost", "127.0.0.1", "::1"}:
                    changes.setdefault("machine_id", None)
            if previous.auth_revoked and any(
                key in changes and changes[key] != getattr(old, key)
                for key in ("session_cookie", "local_auth_token")
            ):
                changes.setdefault("device_token", None)
            updated = Settings.model_validate(
                {
                    **old.model_dump(),
                    **changes,
                    "tsuchi_url": tsuchi_url,
                    "hikari_url": hikari_url,
                    "kadan_server_url": server_url,
                }
            )
            if _needs_reconnect(old, updated, auth_revoked=previous.auth_revoked):
                await previous.close()
                current_store: LocalWorkStore | None = request.app.state.local_store
                next_server_key = normalize_server_key(body.active_host)
                next_machine_id = (
                    UUID(updated.machine_id) if updated.machine_id else None
                )
                if current_store is not None and (
                    current_store.server_key != next_server_key
                    or current_store.machine_id != next_machine_id
                ):
                    await current_store.close()
                    current_store = None
                if current_store is None:
                    current_store = _open_local_store_config(
                        request.app.state.local_work_dir,
                        updated,
                        start_runner=start_runner,
                    )
                    if current_store is not None:
                        await current_store.open()
                request.app.state.local_store = current_store
                services = LocalServices(services.client, updated)
                presence = DesktopWorkPresence(
                    services, start_runner=start_runner, local_store=current_store
                )
                services.work.on_harness_change = presence.refresh.set
                if lifetime is not None:
                    presence.runner.accepting_runs = lifetime.accepting_runs
                request.app.state.services = services
                request.app.state.work_presence = presence
                presence.start()
            elif updated != old:
                # Metadata updates (app_version) and Host local_auth_token rotation
                # must not cancel active runs.
                services.settings = updated
        return {
            "status": "ok",
            "tsuchi_url": tsuchi_url,
            "hikari_url": hikari_url,
        }

    app.include_router(work_routes.router)
    return app


def main() -> None:
    _ensure_cli_paths_in_env()
    parser = argparse.ArgumentParser(description="Kadan local Work sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("KADAN_WORK_PORT", "8645"))
    )
    parser.add_argument(
        "--active-host", default=os.environ.get("KADAN_ACTIVE_HOST", "")
    )
    parser.add_argument(
        "--machine-id", type=UUID, default=os.environ.get("KADAN_MACHINE_ID")
    )
    parser.add_argument(
        "--machine-role",
        choices=("host", "remote"),
        default=os.environ.get("KADAN_MACHINE_ROLE"),
    )
    parser.add_argument("--app-version", default=os.environ.get("KADAN_APP_VERSION"))
    parser.add_argument(
        "--device-token", default=os.environ.get("KADAN_WORK_DEVICE_TOKEN")
    )
    parser.add_argument(
        "--local-work-dir", default=os.environ.get("KADAN_LOCAL_WORK_DIR")
    )
    parser.add_argument(
        "--owner-lease",
        action="store_true",
        help="Stop when the Kadan app stops renewing its lease.",
    )
    parser.add_argument("--instance-id", default="")
    args = parser.parse_args()

    kwargs = {
        field: str(value)
        for field in (
            "machine_id",
            "machine_role",
            "app_version",
            "device_token",
            "local_work_dir",
        )
        if (value := getattr(args, field)) is not None
    }
    if args.active_host.strip():
        tsuchi_url, hikari_url = derive_upstream_urls(args.active_host)
        kwargs["tsuchi_url"] = tsuchi_url
        kwargs["hikari_url"] = hikari_url
        kwargs["kadan_server_url"] = tsuchi_url.removesuffix("/tsuchi") + "/kadan"
    settings = Settings(**kwargs)
    server: uvicorn.Server | None = None

    def request_exit() -> None:
        if server is not None:
            server.should_exit = True

    app = create_desktop_work_app(
        settings,
        start_runner=True,
        lifetime=SidecarLifetime(args.instance_id) if args.owner_lease else None,
        request_exit=request_exit,
    )
    server = uvicorn.Server(
        uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    )
    server.run()


if __name__ == "__main__":
    main()

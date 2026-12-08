"""Unit tests for the desktop Work sidecar's offline SQLite store, Inkling Not connected state, and reconnect sync."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[4]
for extra in (ROOT / "services" / "tsuchi", ROOT / "services" / "kadan"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from tsuchi.config import Settings as TsuchiSettings
from tsuchi.main import create_app as create_tsuchi_app

from kadan.api.config import Settings as KadanSettings
from kadan.api.pydantic_models.work import WorkMachineRegister
from kadan.api.server import create_app as create_kadan_app
from kadan.work.contract import (
    HarnessAdapter,
    HarnessAuthStatus,
    HarnessAvailability,
    HarnessModelInfo,
    HarnessSession,
    NormalizedEvent,
    SessionConfig,
)
from kadan.work.desktop_server import create_desktop_work_app
from kadan.work.inkling_adapter import InklingHarnessAdapter
from kadan.work.local_store import normalize_server_key
from kadan.work.registry import HarnessRegistry


class _StubSession(HarnessSession):
    def __init__(self, session_id: str) -> None:
        self._session_id = session_id

    @property
    def session_id(self) -> str | None:
        return self._session_id

    async def start_turn(
        self, prompt: str, *, images=None
    ) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id=self._session_id)
        yield NormalizedEvent(
            kind="assistant_message", text=f"Handled locally: {prompt}"
        )
        yield NormalizedEvent(kind="turn_completed")

    async def steer(self, prompt: str) -> bool:
        return False

    async def interrupt(self) -> None:
        return None

    async def respond_pending(self, request_id: str, response: dict) -> None:
        return None

    async def close(self) -> None:
        return None


class _StubCodexAdapter(HarnessAdapter):
    harness_id = "codex"
    display_name = "Codex"
    description = "Local Codex stub"

    async def check_availability(self, services) -> HarnessAvailability:
        return HarnessAvailability(
            harness_id="codex",
            display_name="Codex",
            description="Local Codex stub",
            installed=True,
            binary_path="/usr/bin/codex",
            auth=HarnessAuthStatus(
                status="ready",
                login_method="device_code",
                account_label="local-cli",
                message="Ready",
            ),
            auth_source="local",
            models=[HarnessModelInfo(id="gpt-5-codex", label="GPT-5 Codex")],
            default_model="gpt-5-codex",
        )

    async def start_sign_in(self, services, payload=None) -> HarnessAuthStatus:
        return HarnessAuthStatus(status="ready")

    async def sign_in_status(self, services) -> HarnessAuthStatus:
        return HarnessAuthStatus(status="ready")

    async def submit_sign_in(self, services, payload) -> HarnessAuthStatus:
        return HarnessAuthStatus(status="ready")

    async def sign_out(self, services) -> HarnessAuthStatus:
        return HarnessAuthStatus(status="sign_in_required")

    async def open_session(self, config: SessionConfig, services) -> HarnessSession:
        return _StubSession(config.harness_session_id or "stub-codex-session-1")


class _FailingTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Kadan Server is powered off", request=request)


class _RoutedServerTransport(httpx.AsyncBaseTransport):
    """Routes /kadan/* to Kadan API and /tsuchi/* to Tsuchi with a live online toggle."""

    def __init__(self, kadan_app, tsuchi_app) -> None:
        self.kadan_transport = httpx.ASGITransport(app=kadan_app)
        self.tsuchi_transport = httpx.ASGITransport(app=tsuchi_app)
        self.online = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not self.online:
            raise httpx.ConnectError("Kadan Server is powered off", request=request)
        path = request.url.path
        if path.startswith("/kadan"):
            stripped = path.removeprefix("/kadan") or "/"
            rewritten = httpx.Request(
                request.method,
                request.url.copy_with(path=stripped),
                headers=request.headers,
                content=request.content,
            )
            return await self.kadan_transport.handle_async_request(rewritten)
        if path.startswith("/tsuchi"):
            stripped = path.removeprefix("/tsuchi") or "/"
            rewritten = httpx.Request(
                request.method,
                request.url.copy_with(path=stripped),
                headers=request.headers,
                content=request.content,
            )
            return await self.tsuchi_transport.handle_async_request(rewritten)
        return httpx.Response(404, json={"detail": "not found"})


def _stub_registry() -> HarnessRegistry:
    reg = HarnessRegistry()
    reg.register(InklingHarnessAdapter())
    reg.register(_StubCodexAdapter())
    return reg


def test_normalize_server_key_isolates_distinct_servers():
    assert normalize_server_key("http://192.168.1.50:8000/") == normalize_server_key(
        "192.168.1.50:8000"
    )
    assert normalize_server_key("https://kadan.example:443/") == normalize_server_key(
        "https://Kadan.Example"
    )
    assert normalize_server_key("http://192.168.1.50:8000") != normalize_server_key(
        "http://192.168.1.51:8000"
    )
    assert normalize_server_key("") == "local"


@pytest.mark.anyio
async def test_inkling_reports_not_connected_when_offline_or_models_stopped():
    adapter = InklingHarnessAdapter()

    offline_services = SimpleNamespace(settings=SimpleNamespace(offline_mode=True))
    offline = await adapter.check_availability(offline_services)  # type: ignore[arg-type]
    assert offline.auth.status == "not_connected"
    assert "Not connected" in offline.auth.message

    class _StoppedWorkerServices:
        settings = SimpleNamespace(offline_mode=False)

        async def json_request(self, service, method, path, **kwargs):
            return {
                "selected_model_id": "inkling-2-mini-iq4-nl",
                "models": [
                    {
                        "id": "inkling-2-mini-iq4-nl",
                        "capabilities": ["language"],
                        "status": "complete",
                        "inference_available": False,
                    }
                ],
            }

    stopped = await adapter.check_availability(_StoppedWorkerServices())  # type: ignore[arg-type]
    assert stopped.auth.status == "not_connected"
    assert "stopped" in stopped.auth.message.lower()


@pytest.mark.anyio
async def test_offline_work_runs_locally_and_syncs_on_reconnect(tmp_path, monkeypatch):
    import kadan.work.runner as runner_mod

    monkeypatch.setattr(runner_mod, "RECONCILE_SECONDS", 0.02)
    machine_id = uuid4()
    local_repo = tmp_path / "my-project"
    local_repo.mkdir()
    local_work_dir = tmp_path / "local-work"

    # Set up a real Kadan Server (Kadan API + Server Tsuchi), starting OFFLINE.
    server_tsuchi = create_tsuchi_app(
        TsuchiSettings(data_dir=tmp_path / "server-tsuchi")
    )
    async with (
        server_tsuchi.router.lifespan_context(server_tsuchi),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server_tsuchi),
            base_url="http://server-tsuchi",
        ) as server_tsuchi_client,
    ):
        server_kadan = create_kadan_app(
            KadanSettings(
                tsuchi_url="http://server-tsuchi",
                hikari_url="http://server-hikari",
            )
        )
        routed = _RoutedServerTransport(server_kadan, server_tsuchi)
        async with (
            server_kadan.router.lifespan_context(server_kadan),
            httpx.AsyncClient(transport=routed) as upstream_client,
        ):
            server_kadan.state.services.client = server_tsuchi_client
            desktop_app = create_desktop_work_app(
                KadanSettings(
                    tsuchi_url="http://127.0.0.1:8000/tsuchi",
                    hikari_url="http://127.0.0.1:8000/hikari",
                    kadan_server_url="http://127.0.0.1:8000/kadan",
                    machine_id=str(machine_id),
                    machine_role="remote",
                    machine_hostname="work-laptop",
                    machine_os="linux",
                ),
                start_runner=True,
                http_client=upstream_client,
                local_work_dir=local_work_dir,
            )
            async with (
                desktop_app.router.lifespan_context(desktop_app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=desktop_app),
                    base_url="http://desktop-work",
                ) as api,
            ):
                # Inject stub registry (Inkling + local Codex stub) so no real CLI executes.
                desktop_app.state.local_store.services.work.registry = _stub_registry()

                health = (await api.get("/api/work/health")).json()
                assert health["local_store_enabled"] is True
                assert health["registered_upstream"] is False
                assert health["dirty_sync_pending"] is False

                # Harnesses report Inkling as not_connected and Codex as ready.
                harnesses = (
                    await api.get(
                        "/api/work/harnesses",
                        headers={"X-Kadan-Work-Mode": "local"},
                    )
                ).json()
                by_id = {h["id"]: h for h in harnesses}
                assert by_id["kadan"]["auth"]["status"] == "not_connected"
                assert by_id["codex"]["auth"]["status"] == "ready"

                # Local project creation works while Kadan Server is offline.
                proj_resp = await api.post(
                    "/api/work/projects",
                    json={"root_path": str(local_repo), "title": "My Project"},
                    headers={"X-Kadan-Work-Mode": "local"},
                )
                assert proj_resp.status_code == 201, proj_resp.text
                project_id = proj_resp.json()["id"]

                # Launching Inkling offline is rejected cleanly.
                bad = await api.post(
                    "/api/work/threads",
                    json={
                        "project_id": project_id,
                        "harness": "inkling",
                        "prompt": "Try Inkling",
                    },
                    headers={"X-Kadan-Work-Mode": "local"},
                )
                assert bad.status_code == 422
                assert bad.json()["code"] == "harness_unavailable_on_machine"

                # Launching Codex offline creates the thread and runs the turn locally.
                local_runner = desktop_app.state.local_store.runner
                turn_released = asyncio.Event()
                orig_execute_run = local_runner._execute_run
                orig_reconcile = local_runner.reconcile_once
                turn_finished = False

                async def track_execute_run(*args, **kwargs):
                    nonlocal turn_finished
                    try:
                        return await orig_execute_run(*args, **kwargs)
                    finally:
                        turn_finished = True

                async def track_reconcile(*args, **kwargs):
                    result = await orig_reconcile(*args, **kwargs)
                    if turn_finished and local_runner.active_runs == 0:
                        turn_released.set()
                    return result

                local_runner._execute_run = track_execute_run  # type: ignore[method-assign]
                local_runner.reconcile_once = track_reconcile  # type: ignore[method-assign]
                try:
                    created_resp = await api.post(
                        "/api/work/threads",
                        json={
                            "project_id": project_id,
                            "harness": "codex",
                            "model": "gpt-5-codex",
                            "prompt": "Fix offline bug",
                        },
                        headers={"X-Kadan-Work-Mode": "local"},
                    )
                    assert created_resp.status_code == 201, created_resp.text
                    thread_id = created_resp.json()["id"]

                    # Wait for the local WorkRunner to complete the stub turn and release it.
                    await asyncio.wait_for(turn_released.wait(), timeout=3.0)
                finally:
                    local_runner._execute_run = orig_execute_run  # type: ignore[method-assign]
                    local_runner.reconcile_once = orig_reconcile  # type: ignore[method-assign]

                detail = (
                    await api.get(
                        f"/api/work/threads/{thread_id}",
                        headers={"X-Kadan-Work-Mode": "local"},
                    )
                ).json()
                assert local_runner.active_runs == 0

                assert detail["thread"]["run_status"] == "completed"
                assert detail["thread"]["harness_session_id"] == "stub-codex-session-1"
                assert any(
                    a["kind"] == "assistant_message"
                    and "Handled locally: Fix offline bug" in a["text"]
                    for a in detail["activity"]
                )
                assert (await api.get("/api/work/health")).json()[
                    "dirty_sync_pending"
                ] is True

                # Simulate an active local turn blocking premature sync.
                busy_tid = uuid4()
                local_runner._active[busy_tid] = SimpleNamespace(
                    run=SimpleNamespace(id=uuid4()),
                    cancelled=False,
                    session=None,
                    task=None,
                )
                routed.online = True
                # Register machine on Kadan Server as presence would upon reconnect.
                await desktop_app.state.services.work.register_machine(
                    WorkMachineRegister(
                        id=machine_id,
                        role="remote",
                        os="linux",
                        hostname="work-laptop",
                    ),
                    upstream=True,
                )
                blocked_sync = (await api.post("/api/work/sync/now")).json()
                assert blocked_sync["synced"] is False
                assert blocked_sync["local_active_runs"] == 1

                # Once the active local turn finishes, sync pushes offline work to Kadan Server.
                local_runner._active.pop(busy_tid, None)
                done_sync = (await api.post("/api/work/sync/now")).json()
                assert done_sync["synced"] is True
                assert done_sync["mirrored"] is True
                assert (await api.get("/api/work/health")).json()[
                    "dirty_sync_pending"
                ] is False

                # Verify Kadan Server's Tsuchi now has the offline project, thread, run, and activity.
                server_projects = (
                    await server_tsuchi_client.get(
                        f"/api/work/projects?machine_id={machine_id}"
                    )
                ).json()
                assert len(server_projects) == 1
                assert server_projects[0]["id"] == project_id

                server_thread = (
                    await server_tsuchi_client.get(f"/api/work/threads/{thread_id}")
                ).json()
                assert server_thread["harness_session_id"] == "stub-codex-session-1"
                assert server_thread["run_status"] == "completed"

                server_activity = (
                    await server_tsuchi_client.get(
                        f"/api/work/threads/{thread_id}/activity"
                    )
                ).json()
                assert any(
                    "Handled locally: Fix offline bug" in item["text"]
                    for item in server_activity
                )


@pytest.mark.anyio
async def test_switching_servers_isolates_local_work_mirrors(tmp_path):
    machine_id = uuid4()
    local_repo = tmp_path / "repo-a"
    local_repo.mkdir()
    local_work_dir = tmp_path / "mirrors"

    async with httpx.AsyncClient(transport=_FailingTransport()) as failing_client:
        desktop_app = create_desktop_work_app(
            KadanSettings(
                tsuchi_url="http://10.0.0.1:8000/tsuchi",
                hikari_url="http://10.0.0.1:8000/hikari",
                kadan_server_url="http://10.0.0.1:8000/kadan",
                machine_id=str(machine_id),
                machine_role="remote",
                machine_hostname="laptop",
                machine_os="linux",
            ),
            start_runner=False,
            http_client=failing_client,
            local_work_dir=local_work_dir,
        )
        async with (
            desktop_app.router.lifespan_context(desktop_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=desktop_app),
                base_url="http://desktop-work",
            ) as api,
        ):
            r = await api.post(
                "/api/work/projects",
                json={"root_path": str(local_repo), "title": "Server A Project"},
                headers={"X-Kadan-Work-Mode": "local"},
            )
            assert r.status_code == 201
            assert (
                len(
                    (
                        await api.get(
                            "/api/work/projects", headers={"X-Kadan-Work-Mode": "local"}
                        )
                    ).json()
                )
                == 1
            )

            # Switch to Server B: Server A's offline project must not appear under Server B.
            retarget = await api.put(
                "/api/work/upstream",
                json={
                    "active_host": "http://10.0.0.2:8000",
                    "machine_id": str(machine_id),
                    "machine_role": "remote",
                },
            )
            assert retarget.status_code == 200
            projects_b = (
                await api.get(
                    "/api/work/projects", headers={"X-Kadan-Work-Mode": "local"}
                )
            ).json()
            assert projects_b == []

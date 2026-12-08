"""Unit tests for the desktop Work sidecar's offline SQLite store, Inkling Not connected state, and reconnect sync."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[4]
for extra in (ROOT / "services" / "tsuchi", ROOT / "services" / "kadan"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from kadan.api.config import Settings as KadanSettings
from kadan.api.pydantic_models.work import (
    WorkActivityItem,
    WorkMachine,
    WorkMachineRegister,
    WorkProject,
    WorkRun,
    WorkSyncImportRequest,
    WorkSyncRequest,
    WorkSyncResponse,
    WorkSyncSnapshot,
    WorkThread,
)
from kadan.work.contract import (
    HarnessAdapter,
    HarnessAuthStatus,
    HarnessAvailability,
    HarnessModelInfo,
    HarnessSession,
    NormalizedEvent,
    SessionConfig,
)
from kadan.work.desktop_server import DesktopWorkPresence, create_desktop_work_app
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


class _FakeUpstreamTransport(httpx.AsyncBaseTransport):
    """In-memory fake for Kadan Server's upstream Work sync/presence endpoints."""

    def __init__(self) -> None:
        self.online = False
        self.machine: WorkMachine | None = None
        self.sync_requests: list[WorkSyncRequest] = []
        self.projects: list[WorkProject] = []
        self.threads: list[WorkThread] = []
        self.runs: list[WorkRun] = []
        self.activity: list[WorkActivityItem] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not self.online:
            raise httpx.ConnectError("Kadan Server is powered off", request=request)
        path = request.url.path
        now = datetime.now(UTC)
        if request.method == "POST" and path == "/kadan/api/work/machines":
            reg = WorkMachineRegister.model_validate(json.loads(request.content))
            self.machine = WorkMachine(
                **reg.model_dump(exclude={"display_name", "harnesses"}),
                display_name=reg.display_name or reg.hostname or "work-laptop",
                harnesses=reg.harnesses or [],
                status="online",
                online=True,
                last_seen_at=now,
                created_at=now,
                updated_at=now,
                version=1,
            )
            return httpx.Response(200, json=self.machine.model_dump(mode="json"))
        if request.method == "POST" and path == "/kadan/api/work/sync":
            payload = WorkSyncRequest.model_validate(json.loads(request.content))
            self.sync_requests.append(payload)
            self.projects = [
                WorkProject(
                    id=p.id,
                    machine_id=payload.machine_id,
                    title=p.title,
                    root_path=p.root_path,
                    version=2,
                    created_at=p.created_at,
                    updated_at=p.updated_at,
                )
                for p in payload.projects
            ]
            self.threads = [
                WorkThread(
                    **t.model_dump(),
                    machine_id=payload.machine_id,
                    version=2,
                )
                for t in payload.threads
            ]
            self.runs = [
                WorkRun(
                    **r.model_dump(),
                    machine_id=payload.machine_id,
                    version=2,
                )
                for r in payload.runs
            ]
            self.activity = [
                WorkActivityItem(**a.model_dump()) for a in payload.activity
            ]
            for thread in payload.threads:
                next_pos = (
                    max(
                        (a.position for a in self.activity if a.thread_id == thread.id),
                        default=0,
                    )
                    + 1
                )
                self.activity.append(
                    WorkActivityItem(
                        id=f"server-sync-{thread.id}",
                        thread_id=thread.id,
                        position=next_pos,
                        run_id=None,
                        kind="status",
                        text="Synced from server",
                        created_at=now,
                    )
                )
            resp = WorkSyncResponse(
                synced_project_ids=[p.id for p in payload.projects],
                synced_thread_ids=[t.id for t in payload.threads],
                synced_run_ids=[r.id for r in payload.runs],
                synced_activity_count=len(payload.activity),
                deleted_thread_ids=list(payload.deleted_thread_ids),
                deleted_project_ids=list(payload.deleted_project_ids),
            )
            return httpx.Response(200, json=resp.model_dump(mode="json"))
        if request.method == "GET" and path == "/kadan/api/work/sync/snapshot":
            snap = WorkSyncSnapshot(
                machine=self.machine,
                projects=list(self.projects),
                threads=list(self.threads),
                runs=list(self.runs),
                activity=list(self.activity),
                snapshot_at=now,
            )
            return httpx.Response(200, json=snap.model_dump(mode="json"))
        return httpx.Response(
            404, json={"detail": f"unexpected {request.method} {path}"}
        )


def _stub_registry() -> HarnessRegistry:
    reg = HarnessRegistry()
    reg.register(InklingHarnessAdapter())
    reg.register(_StubCodexAdapter())
    return reg


async def _run_local_codex_turn(
    desktop_app,
    api: httpx.AsyncClient,
    local_repo: Path,
    prompt: str = "Fix offline bug",
) -> tuple[str, str]:
    proj_resp = await api.post(
        "/api/work/projects",
        json={"root_path": str(local_repo), "title": "My Project"},
        headers={"X-Kadan-Work-Mode": "local"},
    )
    assert proj_resp.status_code == 201, proj_resp.text
    project_id = proj_resp.json()["id"]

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
                "prompt": prompt,
            },
            headers={"X-Kadan-Work-Mode": "local"},
        )
        assert created_resp.status_code == 201, created_resp.text
        thread_id = created_resp.json()["id"]
        await asyncio.wait_for(turn_released.wait(), timeout=3.0)
    finally:
        local_runner._execute_run = orig_execute_run  # type: ignore[method-assign]
        local_runner.reconcile_once = orig_reconcile  # type: ignore[method-assign]

    return project_id, thread_id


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
async def test_offline_work_runs_locally_and_rejects_inkling(tmp_path, monkeypatch):
    import kadan.work.runner as runner_mod

    monkeypatch.setattr(runner_mod, "RECONCILE_SECONDS", 0.02)
    machine_id = uuid4()
    local_repo = tmp_path / "my-project"
    local_repo.mkdir()
    local_work_dir = tmp_path / "local-work"

    async with httpx.AsyncClient(transport=_FailingTransport()) as upstream_client:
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
            desktop_app.state.local_store.services.work.registry = _stub_registry()

            health = (await api.get("/api/work/health")).json()
            assert health["local_store_enabled"] is True
            assert health["registered_upstream"] is False
            assert health["dirty_sync_pending"] is False

            harnesses = (
                await api.get(
                    "/api/work/harnesses",
                    headers={"X-Kadan-Work-Mode": "local"},
                )
            ).json()
            by_id = {h["id"]: h for h in harnesses}
            assert by_id["kadan"]["auth"]["status"] == "not_connected"
            assert by_id["codex"]["auth"]["status"] == "ready"

            project_id, thread_id = await _run_local_codex_turn(
                desktop_app, api, local_repo
            )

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

            detail = (
                await api.get(
                    f"/api/work/threads/{thread_id}",
                    headers={"X-Kadan-Work-Mode": "local"},
                )
            ).json()
            assert desktop_app.state.local_store.runner.active_runs == 0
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


@pytest.mark.anyio
async def test_sync_defers_while_local_run_is_active_and_replays_on_reconnect(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(DesktopWorkPresence, "start", lambda self: None)
    machine_id = uuid4()
    local_repo = tmp_path / "my-project"
    local_repo.mkdir()
    local_work_dir = tmp_path / "local-work"

    upstream = _FakeUpstreamTransport()
    async with httpx.AsyncClient(transport=upstream) as upstream_client:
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
            start_runner=False,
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
            # Seed completed offline project, thread, run, and assistant activity directly.
            now = datetime.now(UTC)
            project_id = uuid4()
            thread_id = uuid4()
            run_id = uuid4()
            local_store = desktop_app.state.local_store
            seeded = WorkSyncSnapshot(
                machine=None,
                projects=[
                    WorkProject(
                        id=project_id,
                        machine_id=machine_id,
                        title="My Project",
                        root_path=str(local_repo),
                        version=1,
                        created_at=now,
                        updated_at=now,
                    )
                ],
                threads=[
                    WorkThread(
                        id=thread_id,
                        project_id=project_id,
                        machine_id=machine_id,
                        title="Fix offline bug",
                        harness="codex",
                        model="gpt-5-codex",
                        run_status="completed",
                        harness_session_id="stub-codex-session-1",
                        version=1,
                        created_at=now,
                        updated_at=now,
                    )
                ],
                runs=[
                    WorkRun(
                        id=run_id,
                        machine_id=machine_id,
                        thread_id=thread_id,
                        ordinal=1,
                        prompt="Fix offline bug",
                        status="completed",
                        final_message="Handled locally: Fix offline bug",
                        version=1,
                        created_at=now,
                        updated_at=now,
                    )
                ],
                activity=[
                    WorkActivityItem(
                        id=f"run-{run_id}-assistant",
                        thread_id=thread_id,
                        position=1,
                        run_id=run_id,
                        kind="assistant_message",
                        text="Handled locally: Fix offline bug",
                        created_at=now,
                    )
                ],
                snapshot_at=now,
            )
            await local_store.services.work.import_sync_snapshot(
                WorkSyncImportRequest(snapshot=seeded)
            )
            local_store.journal.mark_project(project_id)
            local_store.journal.mark_thread(thread_id)
            assert (await api.get("/api/work/health")).json()[
                "dirty_sync_pending"
            ] is True

            # While a local turn is active, sync defers and sends no upstream payload.
            busy_runner = SimpleNamespace(active_runs=1)
            local_store.runner = busy_runner
            try:
                upstream.online = True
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
                assert upstream.sync_requests == []

                # Once the active local turn finishes, sync replays offline state upstream
                # and refreshes the local mirror from the acknowledged upstream snapshot.
                busy_runner.active_runs = 0
                done_sync = (await api.post("/api/work/sync/now")).json()
            finally:
                local_store.runner = None
            assert done_sync["synced"] is True
            assert done_sync["mirrored"] is True
            assert (await api.get("/api/work/health")).json()[
                "dirty_sync_pending"
            ] is False

            assert len(upstream.sync_requests) == 1
            replayed = upstream.sync_requests[0]
            assert replayed.machine_id == machine_id
            assert [p.id for p in replayed.projects] == [project_id]
            assert len(replayed.threads) == 1
            assert replayed.threads[0].id == thread_id
            assert replayed.threads[0].harness_session_id == "stub-codex-session-1"
            assert replayed.threads[0].run_status == "completed"
            assert len(replayed.runs) == 1
            assert replayed.runs[0].id == run_id
            assert replayed.runs[0].thread_id == thread_id
            assert replayed.runs[0].status == "completed"
            assert any(
                item.kind == "assistant_message"
                and "Handled locally: Fix offline bug" in item.text
                for item in replayed.activity
            )

            # Confirm the local mirror reflects the server-acknowledged snapshot
            # (server-assigned version 2 plus the new server-side activity item).
            mirrored_projects = (
                await api.get(
                    "/api/work/projects",
                    headers={"X-Kadan-Work-Mode": "local"},
                )
            ).json()
            assert [p["id"] for p in mirrored_projects] == [str(project_id)]
            assert mirrored_projects[0]["version"] == 2

            mirrored_detail = (
                await api.get(
                    f"/api/work/threads/{thread_id}",
                    headers={"X-Kadan-Work-Mode": "local"},
                )
            ).json()
            assert mirrored_detail["thread"]["id"] == str(thread_id)
            assert mirrored_detail["thread"]["version"] == 2
            assert (
                mirrored_detail["thread"]["harness_session_id"]
                == "stub-codex-session-1"
            )
            assert mirrored_detail["thread"]["run_status"] == "completed"
            assert [r["id"] for r in mirrored_detail["runs"]] == [str(run_id)]
            assert mirrored_detail["runs"][0]["version"] == 2
            assert any(
                item["kind"] == "assistant_message"
                and "Handled locally: Fix offline bug" in item["text"]
                for item in mirrored_detail["activity"]
            )
            assert any(
                item["id"] == f"server-sync-{thread_id}"
                and item["kind"] == "status"
                and item["text"] == "Synced from server"
                for item in mirrored_detail["activity"]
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

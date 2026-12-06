"""Unit coverage for Work presence, machine routing, and owner device credentials."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import Request, Response

from kadan.api.config import ServiceError, Settings
from kadan.api.owner_auth import OwnerAuthContext
from kadan.api.pydantic_models.agent_runs import AgentRun
from kadan.api.pydantic_models.work import (
    WorkHarnessAuthPublic,
    WorkHarnessModelInfo,
    WorkHarnessPublic,
    WorkMachine,
    WorkMachineCommandResult,
    WorkProject,
    WorkProjectCreate,
    WorkRun,
    WorkRunCreate,
    WorkThread,
    WorkThreadCreate,
    WorkThreadOrganizeRequest,
    WorkThreadPatch,
)
from kadan.api.routes import auth, work
from kadan.api.services import LocalServices
from kadan.runner.agent_runs import RunConversation, is_group_chat_run
from kadan.runner.tools import GROUP_CHAT_TOOLS, TOOLS_BY_NAME
from kadan.work import filesystem
from kadan.work.command_broker import WorkCommandBroker
from kadan.work.desktop_server import DesktopWorkPresence
from kadan.work.reconciler import WorkCentralReconciler
from kadan.work.runner import WorkRunner


@pytest.fixture
def machine():
    now = datetime.now(UTC)
    return WorkMachine(
        id=uuid4(),
        role="remote",
        os="windows",
        hostname="desktop",
        display_name="Design PC",
        online=True,
        status="online",
        last_seen_at=now,
        created_at=now,
        updated_at=now,
        version=1,
        harnesses=[
            WorkHarnessPublic(
                id="codex",
                display_name="Codex",
                description="",
                installed=True,
                auth_source="local",
                auth=WorkHarnessAuthPublic(status="ready"),
                models=[WorkHarnessModelInfo(id="model-a", label="Model A")],
            ),
            WorkHarnessPublic(
                id="claude",
                display_name="Claude",
                description="",
                installed=True,
                auth_source="none",
                auth=WorkHarnessAuthPublic(status="sign_in_required"),
            ),
        ],
    )


@pytest.fixture
def services():
    return LocalServices(AsyncMock(spec=httpx.AsyncClient), Settings())


def fake_request(services, context, *, headers=None):
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": headers or [],
            "state": {"owner_auth": context},
            "app": SimpleNamespace(state=SimpleNamespace(services=services)),
        }
    )


@pytest.mark.anyio
async def test_browse_reports_roots_and_detects_git_worktrees(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem.platform, "system", lambda: "Linux")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".git").write_text("gitdir: elsewhere")
    (tmp_path / "regular").mkdir()
    monkeypatch.setattr(filesystem.Path, "home", lambda: tmp_path)
    result = await filesystem.browse_directory(" ")
    assert result["current_path"] == str(tmp_path.resolve())
    assert result["parent_path"] == str(tmp_path.parent.resolve())
    assert result["roots"] == [
        {"name": "Home", "path": str(tmp_path.resolve())},
        {"name": "/", "path": "/"},
    ]
    assert {entry["name"]: entry["is_git_repo"] for entry in result["entries"]} == {
        "checkout": True,
        "regular": False,
    }
    assert (await filesystem.inspect_directory(str(checkout)))["is_git_repo"]


@pytest.mark.anyio
async def test_presence_registers_heartbeats_and_goes_offline(services, machine):
    services.settings.machine_id = str(machine.id)
    services.settings.machine_role = "remote"
    services.settings.machine_hostname = machine.hostname
    services.settings.machine_os = machine.os
    services.settings.kadan_server_url = "https://server.test/kadan"
    services.settings.device_token = "kdn_own_demo"
    heartbeat = asyncio.Event()

    async def boundary(service, method, path, **kwargs):
        assert service == "Kadan" and method == "POST"
        if path.endswith("/heartbeat"):
            assert kwargs["json"]["harnesses"][0]["auth_source"] == "local"
            heartbeat.set()
        return machine.model_dump(mode="json")

    services.json_request = AsyncMock(side_effect=boundary)
    services.work.probe_harnesses = AsyncMock(return_value=machine.harnesses)
    presence = DesktopWorkPresence(services, start_runner=False)
    presence.HEARTBEAT_SECONDS = 0.01
    presence.run_commands = AsyncMock()
    presence.start()
    try:
        await asyncio.wait_for(heartbeat.wait(), 1)
        assert services.auth_headers()["Authorization"] == "Bearer kdn_own_demo"
        registered = services.json_request.await_args_list[0]
        assert registered.args == ("Kadan", "POST", "/api/work/machines")
        assert registered.kwargs["json"] == {
            "id": str(machine.id),
            "role": "remote",
            "hostname": machine.hostname,
            "os": "windows",
            "app_version": "",
            "harnesses": [
                item.model_dump(mode="json", exclude_none=True)
                for item in machine.harnesses
            ],
        }
        services.work.probe_harnesses.assert_awaited_once_with(snapshot=True)
    finally:
        await presence.close()
    assert services.json_request.await_args.args == (
        "Kadan",
        "POST",
        f"/api/work/machines/{machine.id}/offline",
    )


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["register", "heartbeat", "poll"])
async def test_presence_pauses_on_device_revocation(services, machine, failure):
    services.settings.machine_id = str(machine.id)
    services.settings.kadan_server_url = "https://server.test/kadan"
    refused = ServiceError("Sign in to Kadan to continue.", 401, "auth_required")
    services.work.probe_harnesses = AsyncMock(return_value=[])
    services.work.register_machine = AsyncMock(
        side_effect=refused if failure == "register" else None
    )
    services.work.heartbeat_machine = AsyncMock(
        side_effect=refused if failure == "heartbeat" else None
    )
    services.work.offline_machine = AsyncMock()
    services.json_request = AsyncMock(side_effect=refused)
    presence = DesktopWorkPresence(services, start_runner=False)
    presence.first_snapshot.set()
    presence.HEARTBEAT_SECONDS = 0
    if failure == "poll":
        presence.registered.set()
        await asyncio.wait_for(presence.run_commands(), 1)
    else:
        await asyncio.wait_for(presence.run_presence(), 1)
    assert presence.auth_revoked
    assert not presence.registered.is_set()
    await presence.close()
    services.work.offline_machine.assert_not_awaited()


@pytest.mark.anyio
async def test_remote_machine_snapshot_uses_live_server_inkling_catalog(
    services, machine
):
    services.json_request = AsyncMock(
        return_value={
            "selected_model_id": "inkling-2-mini-iq4-nl",
            "models": [
                {
                    "id": "inkling-2-mini-iq4-nl",
                    "kind": "llm",
                    "status": "complete",
                    "inference_available": True,
                    "context_limit": 65536,
                }
            ],
        }
    )
    harnesses = await services.work.machine_harnesses(machine)
    kadan_harness = next(item for item in harnesses if item.id == "kadan")
    assert kadan_harness.auth_source == "server"
    assert kadan_harness.auth.status == "ready"
    services.json_request.assert_awaited_once_with("Hikari", "GET", "/v1/models")
    assert (
        next(item for item in harnesses if item.id == "codex").models[0].id == "model-a"
    )


@pytest.mark.anyio
async def test_remote_browse_and_project_validation_use_outbound_commands(
    services, machine, tmp_path
):
    services.work.get_machine = AsyncMock(return_value=machine)
    (tmp_path / ".git").mkdir()
    project = WorkProject(
        id=uuid4(),
        machine_id=machine.id,
        root_path=str(tmp_path.resolve()),
        title="Work",
        version=1,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
    )
    services.json_request = AsyncMock(return_value=project.model_dump())
    browse = asyncio.create_task(
        services.work.browse_filesystem(str(tmp_path), machine.id)
    )
    command = await services.work_commands.poll(machine.id, timeout=1)
    assert command is not None and command.kind == "list_directory"
    services.work_commands.complete(
        machine.id, command.id, await DesktopWorkPresence.execute_command(command)
    )
    result = await browse
    assert result.machine_id == machine.id
    assert result.current_path == str(tmp_path.resolve())

    create = asyncio.create_task(
        services.work.create_project(
            WorkProjectCreate(
                machine_id=machine.id, root_path=str(tmp_path), title="Work"
            )
        )
    )
    command = await services.work_commands.poll(machine.id, timeout=1)
    assert command is not None and command.kind == "inspect_directory"
    reply = await DesktopWorkPresence.execute_command(command)
    assert reply.result["is_git_repo"]
    services.work_commands.complete(machine.id, command.id, reply)
    assert (await create).machine_id == machine.id
    assert services.json_request.await_args.kwargs["json"]["machine_id"] == str(
        machine.id
    )


@pytest.mark.anyio
async def test_command_timeout_and_cross_machine_result_rejection(machine):
    broker = WorkCommandBroker()
    request = asyncio.create_task(
        broker.dispatch(machine.id, "list_directory", None, timeout=0.02)
    )
    command = await broker.poll(machine.id, timeout=1)
    assert command is not None
    with pytest.raises(ServiceError) as wrong_machine:
        broker.complete(
            uuid4(), command.id, WorkMachineCommandResult(ok=True, result={})
        )
    assert wrong_machine.value.status == 404
    with pytest.raises(ServiceError) as timeout:
        await request
    assert timeout.value.status == 504
    assert await broker.poll(machine.id, timeout=0) is None


@pytest.mark.anyio
async def test_offline_computer_blocks_work_and_browsing_but_preserves_organization(
    services, machine
):
    machine = machine.model_copy(update={"online": False, "status": "offline"})
    services.work.get_machine = AsyncMock(return_value=machine)
    thread = WorkThread(
        id=uuid4(),
        project_id=uuid4(),
        machine_id=machine.id,
        title="Fix",
        harness="codex",
        version=1,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
    )
    services.json_request = AsyncMock(return_value=thread.model_dump())
    with pytest.raises(
        ServiceError, match="Open Kadan on Design PC to browse folders there"
    ) as browse:
        await services.work.browse_filesystem(machine_id=machine.id)
    assert (browse.value.status, browse.value.code) == (409, "computer_offline")
    with pytest.raises(
        ServiceError, match="Open Kadan on Design PC to run work there"
    ) as send:
        await services.work.send_message(thread.id, WorkRunCreate(prompt="Continue"))
    assert send.value.code == "computer_offline"
    assert (await services.work.get_thread(thread.id)).id == thread.id
    await services.work.update_thread(
        thread.id, WorkThreadPatch(title="Rename", expected_version=1)
    )
    with pytest.raises(ServiceError, match="is offline"):
        await services.work.update_thread(
            thread.id, WorkThreadPatch(harness="grok", expected_version=1)
        )
    await services.work.organize_thread(
        thread.id, WorkThreadOrganizeRequest(action="settle")
    )
    await services.work.delete_thread(thread.id)
    assert services.json_request.await_args.args == (
        "Tsuchi",
        "DELETE",
        f"/api/work/threads/{thread.id}",
    )


@pytest.mark.anyio
async def test_thread_launch_validates_computer_harness_and_model(services, machine):
    project = WorkProject(
        id=uuid4(),
        machine_id=machine.id,
        root_path="folder",
        title="Project",
        version=1,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
    )
    services.work.get_project = AsyncMock(return_value=project)
    services.work.get_machine = AsyncMock(return_value=machine)
    services.work.machine_harnesses = AsyncMock(return_value=machine.harnesses)
    with pytest.raises(ServiceError) as mismatch:
        await services.work.create_thread(
            WorkThreadCreate(project_id=project.id, machine_id=uuid4())
        )
    assert (mismatch.value.status, mismatch.value.code) == (
        422,
        "project_machine_mismatch",
    )
    for harness, model, message in [
        ("grok", None, "not installed"),
        ("claude", None, "not signed in"),
        ("codex", "model-b", "does not offer model-b"),
    ]:
        with pytest.raises(ServiceError, match=message) as unavailable:
            await services.work.create_thread(
                WorkThreadCreate(project_id=project.id, harness=harness, model=model)
            )
        assert (unavailable.value.status, unavailable.value.code) == (
            422,
            "harness_unavailable_on_machine",
        )
        assert "Ready on Design PC: Codex" in str(unavailable.value)


@pytest.mark.anyio
async def test_runner_claims_nothing_while_winding_down(services, machine):
    runner = WorkRunner(services, machine_id=machine.id)
    runner.accepting_runs = False
    services.json_request = AsyncMock(return_value=[])
    runner._execute_run = AsyncMock()
    await runner.reconcile_once()
    assert runner.active_runs == 0
    assert [call.args[1:] for call in services.json_request.await_args_list] == [
        ("GET", "/api/work/runs")
    ]

    runner.accepting_runs = True
    services.json_request = AsyncMock(side_effect=[[], None])
    await runner.reconcile_once()
    assert services.json_request.await_args.args == (
        "Tsuchi",
        "POST",
        "/api/work/runs/claim",
    )


@pytest.mark.anyio
async def test_finish_run_retries_transient_server_outage(
    services, machine, monkeypatch
):
    from kadan.work import runner as runner_mod

    monkeypatch.setattr(runner_mod, "FINISH_RETRY_DELAYS", (0.0, 0.0))
    runner = WorkRunner(services, machine_id=machine.id)
    run = WorkRun(
        id=uuid4(),
        thread_id=uuid4(),
        machine_id=machine.id,
        ordinal=1,
        prompt="Finish work",
        status="running",
        owner_id=runner.owner_id,
        version=2,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=90),
    )
    completed = run.model_copy(
        update={
            "status": "completed",
            "owner_id": None,
            "lease_expires_at": None,
            "final_message": "Done",
            "version": 3,
        }
    )
    active = runner_mod._ActiveExecution(run, run.thread_id)
    services.json_request = AsyncMock(
        side_effect=[
            ServiceError("Host API restarting", 503),
            run.model_dump(),
            run.model_dump(),
            completed.model_dump(),
        ]
    )

    await runner._finish_run(active, None, "completed", "Done", None)
    assert active.run.status == "completed"
    assert services.json_request.await_count == 4

    # Cancelled runs do not stall retrying on a dead server.
    cancelled_active = runner_mod._ActiveExecution(run, run.thread_id)
    cancelled_active.cancelled = True
    services.json_request = AsyncMock(side_effect=ServiceError("Host API stopped", 503))
    await runner._finish_run(cancelled_active, None, "cancelled", "", None)
    assert services.json_request.await_count == 1


@pytest.mark.anyio
async def test_runner_claims_only_its_machine_with_atomic_claim(services, machine):
    runner = WorkRunner(services, machine_id=machine.id)
    foreign_run = WorkRun(
        id=uuid4(),
        thread_id=uuid4(),
        machine_id=uuid4(),
        ordinal=1,
        prompt="Do work",
        status="preparing",
        owner_id=runner.owner_id,
        version=2,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=90),
    )
    services.json_request = AsyncMock(
        side_effect=[[foreign_run.model_dump()], foreign_run.model_dump()]
    )
    runner._execute_run = AsyncMock()
    with pytest.raises(ServiceError, match="owned by another runner"):
        await runner.reconcile_once()
    runner._execute_run.assert_not_awaited()
    request = services.json_request.await_args
    assert request.args == ("Tsuchi", "POST", "/api/work/runs/claim")
    assert request.kwargs["json"]["machine_id"] == str(machine.id)
    assert request.kwargs["json"]["owner_id"] == str(runner.owner_id)

    local_run = foreign_run.model_copy(update={"machine_id": machine.id})
    services.json_request.reset_mock(side_effect=True)
    services.json_request.side_effect = [
        [],
        local_run.model_dump(),
        None,
        local_run.model_dump(),
    ]
    await runner.reconcile_once()
    await asyncio.sleep(0)
    runner._execute_run.assert_awaited_once()
    await runner._update_run(
        runner._active[local_run.thread_id], status="running", keep_lease=True
    )
    assert services.json_request.await_args.kwargs["json"]["machine_id"] == str(
        machine.id
    )
    await runner.close()


@pytest.mark.anyio
@pytest.mark.parametrize("group_chat", [False, True])
async def test_central_reconciler_fails_expired_offline_turn_and_wakes_origin(
    services, machine, group_chat
):
    machine = machine.model_copy(update={"online": False})
    participant_id = uuid4() if group_chat else None
    room_id = uuid4()
    thread = WorkThread(
        id=uuid4(),
        project_id=uuid4(),
        machine_id=machine.id,
        title="Fix",
        harness="codex",
        version=1,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
        origin_agent_key="kadan",
        origin_conversation_id=uuid4(),
        origin_run_id=uuid4(),
        origin_participant_id=participant_id,
    )
    run = WorkRun(
        id=uuid4(),
        thread_id=thread.id,
        machine_id=machine.id,
        ordinal=1,
        prompt="Fix",
        status="running",
        version=2,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
        lease_expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )
    services.work.wake_snoozed = AsyncMock()
    services.work.get_thread = AsyncMock(return_value=thread)
    services.work.list_machines = AsyncMock(return_value=[machine])
    wakeups = []

    async def boundary(service, method, path, **kwargs):
        assert service == "Tsuchi"
        if path == "/api/work/runs":
            assert kwargs["params"] == {"active_only": "true"}
            return [run.model_dump()]
        if path.endswith(str(run.id)):
            update = kwargs["json"]
            assert method == "PUT" and update["status"] == "failed"
            assert update["machine_id"] == str(machine.id)
            return run.model_copy(
                update=update | {"version": 3, "machine_id": machine.id}
            ).model_dump()
        if path.endswith(str(thread.origin_run_id)):
            assert method == "GET" and group_chat
            return {"trigger_event": {"content": json.dumps({"room_id": str(room_id)})}}
        assert path.endswith("/event-runs")
        wakeups.append(kwargs["json"])

    services.json_request = AsyncMock(side_effect=boundary)
    await WorkCentralReconciler(services).reconcile_once()
    services.work.wake_snoozed.assert_awaited_once()
    assert len(wakeups) == 1
    event = wakeups[0]["event"]
    assert event["kind"] == "work"
    content = json.loads(event["content"])
    assert content["error"] == "Design PC went offline before this turn finished."
    assert ("participant_id" in content) == group_chat
    if group_chat:
        assert content["participant_id"] == str(participant_id)
        assert content["room_id"] == str(room_id)


@pytest.mark.anyio
async def test_device_token_minting_and_revocation(services, machine):
    local = OwnerAuthContext(authenticated=True, is_local=True, configured=True)
    remote = OwnerAuthContext(authenticated=False, is_local=False, configured=True)
    session_id = uuid4()
    services.owner_auth.create_session = AsyncMock(return_value={"id": session_id})
    services.owner_auth.verify_password = AsyncMock(return_value={"valid": True})
    response = Response()
    created = await auth.mint_work_device_token(
        fake_request(services, remote),
        auth.WorkDeviceTokenRequest(machine_id=machine.id, password="owner password"),
        response,
    )
    assert created.session_id == session_id and created.machine_id == machine.id
    assert created.token.startswith("kdn_own_")
    assert response.headers["cache-control"] == "no-store"
    stored = services.owner_auth.create_session.await_args.kwargs
    assert stored["kind"] == "work_device"
    assert stored["machine_id"] == machine.id
    assert stored["expires_at"] is None
    assert stored["token_hash"] == hashlib.sha256(created.token.encode()).hexdigest()
    services.json_request = AsyncMock(return_value={"revoked": 1})
    assert await work.revoke_machine(fake_request(services, local), machine.id) == {
        "revoked": 1
    }
    services.json_request.assert_awaited_once_with(
        "Tsuchi", "DELETE", f"/api/owner-auth/machines/{machine.id}/sessions"
    )


@pytest.mark.anyio
async def test_device_token_cannot_poll_for_another_machine(services, machine):
    authenticated = OwnerAuthContext(
        authenticated=True, is_local=False, configured=True, auth_method="bearer"
    )
    request = fake_request(
        services, authenticated, headers=[(b"authorization", b"Bearer kdn_own_demo")]
    )
    services.owner_auth.resolve_session = AsyncMock(
        return_value={"kind": "work_device", "machine_id": str(machine.id)}
    )
    with pytest.raises(ServiceError) as rejected:
        await work.poll_commands(request, uuid4())
    assert (rejected.value.status, rejected.value.code) == (
        403,
        "machine_access_denied",
    )


@pytest.mark.anyio
async def test_work_tools_expose_computers_in_chat_and_group_chat(services, machine):
    names = {
        "work_machine_list",
        "work_project_list",
        "work_project_browse",
        "work_project_create",
        "work_thread_delete",
    }
    assert names <= TOOLS_BY_NAME.keys()
    assert names <= {tool.name for tool in GROUP_CHAT_TOOLS}
    project = WorkProject(
        id=uuid4(),
        machine_id=machine.id,
        root_path=r"C:\repo",
        title="Project",
        version=1,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
        machine_online=True,
        machine_name=machine.display_name,
    )
    services.work.list_projects = AsyncMock(return_value=[project])
    services.work.list_machines = AsyncMock(return_value=[machine])
    services.work.machine_harnesses = AsyncMock(return_value=machine.harnesses)
    event = {
        "kind": "work",
        "content": json.dumps(
            {"room_id": str(uuid4()), "participant_id": str(uuid4())}
        ),
    }
    run = AgentRun(
        id=uuid4(),
        agent_key="kadan",
        conversation_id=uuid4(),
        trigger_event=event,
        version=1,
        created_at=machine.created_at,
        updated_at=machine.updated_at,
    )
    conversation = RunConversation(SimpleNamespace(services=services), run)
    assert is_group_chat_run(run)
    assert (
        str(await conversation.work_origin_participant_id())
        == json.loads(event["content"])["participant_id"]
    )
    config = {"configurable": {"conversation": conversation}}
    result = await TOOLS_BY_NAME["work_machine_list"].ainvoke({}, config=config)
    assert result["machines"][0]["projects"][0]["id"] == str(project.id)
    assert result["machines"][0]["harnesses"][0]["models"][0]["id"] == "model-a"
    result = await TOOLS_BY_NAME["work_project_list"].ainvoke(
        {"machine_id": str(machine.id)}, config=config
    )
    assert result["projects"][0]["machine_name"] == "Design PC"
    assert result["projects"][0]["machine_online"]


@pytest.mark.anyio
async def test_upstream_update_replaces_revoked_device_credentials(
    monkeypatch, machine
):
    from kadan.work import desktop_server

    old = Settings(
        machine_id=str(machine.id),
        machine_role="remote",
        kadan_server_url="https://server.test/kadan",
        tsuchi_url="https://server.test/tsuchi",
        hikari_url="https://server.test/hikari",
        device_token="kdn_own_revoked",
    )
    monkeypatch.setattr(desktop_server.DesktopWorkPresence, "start", lambda self: None)
    app = desktop_server.create_desktop_work_app(
        old, start_runner=False, http_client=AsyncMock(spec=httpx.AsyncClient)
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as api,
    ):
        previous = app.state.work_presence
        previous.auth_revoked = True
        assert (await api.get("/api/work/health")).json()["auth_revoked"]
        await api.put("/api/work/upstream", json={"active_host": "https://server.test"})
        assert app.state.work_presence is previous
        reply = await api.put(
            "/api/work/upstream",
            json={
                "active_host": "https://server.test",
                "device_token": "kdn_own_replacement",
            },
        )
        assert reply.status_code == 200
        assert (await api.get("/api/work/health")).json()["auth_revoked"] is False
        assert (
            app.state.services.auth_headers()["Authorization"]
            == "Bearer kdn_own_replacement"
        )
        assert app.state.work_presence.machine_id == machine.id

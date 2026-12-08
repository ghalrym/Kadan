"""Unit tests for Work tools and event subscriptions over the external MCP surface."""

import asyncio
import base64
import hashlib
import hmac
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from kadan.api.config import ServiceError
from kadan.api.group_chat_mcp import GroupChatMcpHandler, GroupChatRateLimiter
from kadan.api.pydantic_models.group_chat import (
    GroupChatEventSubscription,
    GroupChatParticipant,
    GroupChatRoom,
    GroupChatWebhookDelivery,
)
from kadan.api.pydantic_models.work import (
    FilesystemBrowseResponse,
    WorkActivityItem,
    WorkHarnessModelInfo,
    WorkHarnessPublic,
    WorkMachine,
    WorkPendingRequest,
    WorkProject,
    WorkRun,
    WorkSettings,
    WorkThread,
    WorkThreadDetail,
)
from kadan.runner.group_chat_events import GroupChatWebhookEvents
from kadan.work.client import WorkClient

NOW = datetime(2026, 11, 30, tzinfo=UTC)


class WorkMcp:
    def __init__(self):
        self.participant = GroupChatParticipant(
            id=uuid4(),
            room_id=uuid4(),
            display_name="Dot",
            handle="dot",
            kind="external_agent",
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.work = AsyncMock(spec=WorkClient)
        self.chat = SimpleNamespace(
            list_participants=AsyncMock(return_value=[self.participant])
        )
        self.services = SimpleNamespace(work=self.work, group_chat=self.chat)
        self.handler = GroupChatMcpHandler(self.services, wait_poll_interval=0.01)
        self.machine = WorkMachine(
            id=uuid4(),
            hostname="desktop",
            display_name="Desktop",
            os="windows",
            role="host",
            status="online",
            online=True,
            last_seen_at=NOW,
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        machine_fields = {
            "machine_id": self.machine.id,
            "machine_name": "Desktop",
            "machine_online": True,
        }
        self.project = WorkProject(
            id=uuid4(),
            title="Kadan",
            root_path="C:/Kadan",
            **machine_fields,
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.thread = WorkThread(
            id=uuid4(),
            title="Implement [feature]",
            **machine_fields,
            harness="codex",
            model="model",
            project_id=self.project.id,
            origin_participant_id=self.participant.id,
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.run = WorkRun(
            id=uuid4(),
            thread_id=self.thread.id,
            machine_id=self.machine.id,
            ordinal=1,
            prompt="Implement feature",
            status="queued",
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.request = WorkPendingRequest(
            id="q1",
            kind="question",
            prompt="Which default?",
            created_at=NOW,
        )
        self.activity = WorkActivityItem(
            id="a1",
            thread_id=self.thread.id,
            run_id=self.run.id,
            position=8,
            kind="assistant_message",
            text="Finished.",
            created_at=NOW,
        )

    async def request_rpc(self, method, params=None):
        status, body = await self.handler.handle_jsonrpc(
            self.participant,
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        )
        assert status == 200
        return body

    def call(self, name, **arguments):
        body = asyncio.run(
            self.request_rpc("tools/call", {"name": name, "arguments": arguments})
        )
        result = body["result"]
        assert not result["isError"], result
        return result["structuredContent"]


@pytest.fixture
def mcp():
    return WorkMcp()


def test_lists_full_work_tools_and_guides_external_agents(mcp):
    listing = asyncio.run(mcp.request_rpc("tools/list"))
    tools = {tool["name"]: tool for tool in listing["result"]["tools"]}
    assert {name for name in tools if name.startswith("work_")} == {
        "work_list_machines",
        "work_list_projects",
        "work_browse_folders",
        "work_add_project",
        "work_list_threads",
        "work_read_thread",
        "work_launch_thread",
        "work_send_message",
        "work_interrupt_thread",
        "work_respond_pending_request",
        "work_organize_thread",
        "work_delete_thread",
        "work_wait_for_thread",
    }
    wait_schema = tools["work_wait_for_thread"]["inputSchema"]["properties"][
        "timeout_seconds"
    ]
    assert wait_schema["minimum"] == 1
    assert wait_schema["maximum"] == 30
    assert wait_schema["default"] == 25
    assert tools["work_launch_thread"]["inputSchema"]["required"] == [
        "project_id",
        "prompt",
    ]
    instructions = asyncio.run(mcp.request_rpc("initialize"))["result"]["instructions"]
    for phrase in (
        "work_list_machines first",
        "target computer is online",
        "installed and ready",
        "Ask which computer",
        "work_browse_folders",
        "work_add_project",
        "work_read_thread",
        "work_wait_for_thread",
        "work.thread_updated",
        "[Title](#work/<id>)",
    ):
        assert phrase in instructions


def test_lists_computers_with_their_own_projects_and_ready_harnesses(mcp):
    offline = mcp.machine.model_copy(
        update={
            "id": uuid4(),
            "display_name": "Laptop",
            "role": "remote",
            "status": "offline",
            "online": False,
        }
    )
    harness = WorkHarnessPublic(
        id="codex",
        display_name="Codex",
        description="",
        installed=True,
        auth={"status": "ready", "user_code": "sign-in-code"},
        auth_source="local",
        default_model="model",
        models=[
            WorkHarnessModelInfo(
                id="model",
                label="Model",
                options={"effort": ["low", "high"]},
                default_options={"effort": "high"},
            )
        ],
    )
    mcp.work.list_machines.return_value = [mcp.machine, offline]
    mcp.work.list_projects.return_value = [mcp.project]
    mcp.work.machine_harnesses.side_effect = [[harness], []]
    desktop, laptop = mcp.call("work_list_machines")["machines"]
    assert {
        key: desktop[key]
        for key in ("id", "display_name", "status", "online", "os", "role")
    } == {
        "id": str(mcp.machine.id),
        "display_name": "Desktop",
        "status": "online",
        "online": True,
        "os": "windows",
        "role": "host",
    }
    assert desktop["projects"] == [
        {"id": str(mcp.project.id), "title": "Kadan", "root_path": "C:/Kadan"}
    ]
    (ready,) = desktop["harnesses"]
    assert ready["auth_status"] == "ready"
    assert ready["auth_source"] == "local"
    assert ready["default_model"] == "model"
    assert ready["models"][0]["default_options"] == {"effort": "high"}
    assert "sign-in-code" not in json.dumps(ready)
    assert laptop["status"] == "offline"
    assert laptop["projects"] == laptop["harnesses"] == []


def test_lists_projects_by_computer(mcp):
    mcp.work.list_projects.return_value = [mcp.project]
    result = mcp.call("work_list_projects", machine_id=str(mcp.machine.id))
    mcp.work.list_projects.assert_awaited_once_with(mcp.machine.id)
    assert result["projects"] == [mcp.project.model_dump(mode="json")]


def test_browses_folders_and_drives_on_selected_computer(mcp):
    mcp.work.browse_filesystem.return_value = FilesystemBrowseResponse(
        current_path="C:/",
        machine_id=mcp.machine.id,
        roots=[{"name": "C:", "path": "C:/"}],
    )
    result = mcp.call("work_browse_folders", machine_id=str(mcp.machine.id), path="C:/")
    mcp.work.browse_filesystem.assert_awaited_once_with("C:/", mcp.machine.id)
    assert result["roots"] == [{"name": "C:", "path": "C:/"}]


def test_registers_project_on_selected_computer(mcp):
    mcp.work.create_project.return_value = mcp.project
    result = mcp.call(
        "work_add_project",
        machine_id=str(mcp.machine.id),
        root_path="C:/Kadan",
        title="Kadan",
    )
    (request,) = mcp.work.create_project.await_args.args
    assert (request.machine_id, request.root_path, request.title) == (
        mcp.machine.id,
        "C:/Kadan",
        "Kadan",
    )
    assert result["id"] == str(mcp.project.id)


def test_lists_threads_with_filters_attribution_and_links(mcp):
    mcp.work.list_threads.return_value = [
        mcp.thread.model_copy(
            update={
                "pending_requests": [
                    mcp.request,
                    mcp.request.model_copy(update={"status": "answered"}),
                ]
            }
        )
    ]
    result = mcp.call(
        "work_list_threads",
        machine_id=str(mcp.machine.id),
        project_id=str(mcp.project.id),
        bucket="default",
        query="feature",
        limit=12,
    )
    mcp.work.list_threads.assert_awaited_once_with(
        machine_id=mcp.machine.id,
        project_id=mcp.project.id,
        bucket="default",
        q="feature",
        limit=12,
    )
    (thread,) = result["threads"]
    assert thread["origin_participant_id"] == str(mcp.participant.id)
    assert thread["machine_name"] == "Desktop"
    assert thread["machine_online"] is True
    assert thread["pending_count"] == 1
    assert thread["link"] == f"[Implement (feature)](#work/{mcp.thread.id})"


def test_reads_thread_project_pending_turns_and_activity(mcp):
    mcp.work.get_thread_detail.return_value = WorkThreadDetail(
        thread=mcp.thread.model_copy(
            update={"pending_requests": [mcp.request], "run_status": "waiting"}
        ),
        project=mcp.project,
        runs=[mcp.run],
        activity=[mcp.activity],
    )
    result = mcp.call(
        "work_read_thread", thread_id=str(mcp.thread.id), activity_limit=200
    )
    mcp.work.get_thread_detail.assert_awaited_once_with(
        mcp.thread.id, activity_limit=200
    )
    assert result["thread"]["project_id"] == str(mcp.project.id)
    assert result["thread"]["origin_participant_id"] == str(mcp.participant.id)
    assert result["thread"]["url"] == f"#work/{mcp.thread.id}"
    assert result["project"]["id"] == str(mcp.project.id)
    assert result["pending_requests"][0]["id"] == "q1"
    assert result["recent_runs"][0]["status"] == "queued"
    assert result["activity"][0]["position"] == 8


def test_launch_attribution_and_idempotency_scope(mcp):
    # The existing Work client handles deduplication in durable storage. This
    # verifies how MCP passes its identity, defaults, and request ID to that client.
    mcp.work.create_thread.return_value = (mcp.thread, mcp.run)
    kwargs = {
        "project_id": str(mcp.project.id),
        "prompt": "Build it",
        "machine_id": str(mcp.machine.id),
        "model_options": {"effort": "high"},
        "client_request_id": "launch-1",
    }
    first = mcp.call("work_launch_thread", **kwargs)
    second = mcp.call("work_launch_thread", **kwargs)
    assert first == second
    assert first["link"] == f"[Implement (feature)](#work/{mcp.thread.id})"
    (request,) = mcp.work.create_thread.await_args.args
    assert request.origin_participant_id == mcp.participant.id
    assert request.machine_id == mcp.machine.id
    assert request.harness == "kadan"
    assert request.model_options == {"effort": "high"}
    assert request.title is None
    assert (
        request.client_request_id
        == mcp.work.create_thread.await_args_list[0].args[0].client_request_id
    )
    mcp.participant = mcp.participant.model_copy(update={"id": uuid4()})
    mcp.call("work_launch_thread", **kwargs)
    (other,) = mcp.work.create_thread.await_args.args
    assert other.origin_participant_id == mcp.participant.id
    assert other.client_request_id != request.client_request_id


@pytest.mark.parametrize("permission_mode", [None, "ask"])
def test_mcp_launch_uses_the_configured_work_permission_default(
    mcp, monkeypatch, permission_mode
):
    mcp.services.json_request = AsyncMock(
        return_value=mcp.thread.model_dump(mode="json")
    )
    work = WorkClient(mcp.services)
    monkeypatch.setattr(work, "get_project", AsyncMock(return_value=mcp.project))
    monkeypatch.setattr(work, "require_online", AsyncMock(return_value=mcp.machine))
    monkeypatch.setattr(work, "_validate_harness", AsyncMock(return_value="model"))
    settings = (
        WorkSettings(default_permission_mode=permission_mode)
        if permission_mode
        else WorkSettings()
    )
    monkeypatch.setattr(work, "get_settings", AsyncMock(return_value=settings))
    monkeypatch.setattr(work, "send_message", AsyncMock(return_value=mcp.run))
    monkeypatch.setattr(work, "get_thread", AsyncMock(return_value=mcp.thread))
    mcp.services.work = work

    mcp.call("work_launch_thread", project_id=str(mcp.project.id), prompt="Build it")
    payload = mcp.services.json_request.await_args.kwargs["json"]
    assert payload["model_options"]["permission_mode"] == (
        permission_mode or "full_auto"
    )


@pytest.mark.parametrize("mode", ["send", "steer", "queue"])
def test_sends_idempotent_follow_up(mcp, mode):
    mcp.work.send_message.return_value = mcp.run.model_copy(update={"mode": mode})
    payload = {
        "thread_id": str(mcp.thread.id),
        "prompt": "Continue",
        "client_request_id": "send-1",
    }
    if mode != "send":
        payload["mode"] = mode
    first = mcp.call("work_send_message", **payload)
    assert mcp.call("work_send_message", **payload) == first
    thread_id, request = mcp.work.send_message.await_args.args
    assert thread_id == mcp.thread.id
    assert (request.mode, request.prompt) == (mode, "Continue")
    assert (
        request.client_request_id
        == mcp.work.send_message.await_args_list[0].args[1].client_request_id
    )
    assert first["mode"] == mode
    assert first["run_id"] == str(mcp.run.id)


def test_interrupts_work(mcp):
    mcp.work.interrupt_thread.return_value = mcp.thread.model_copy(
        update={"run_status": "cancelled"}
    )
    result = mcp.call("work_interrupt_thread", thread_id=str(mcp.thread.id))
    mcp.work.interrupt_thread.assert_awaited_once_with(mcp.thread.id)
    assert result["run_status"] == "cancelled"


@pytest.mark.parametrize(
    "response", [{"answer": "Yes"}, {"decision": "approve"}, {"decision": "deny"}]
)
def test_answers_work_request(mcp, response):
    mcp.work.respond_pending_request.return_value = mcp.thread.model_copy(
        update={"run_status": "running"}
    )
    result = mcp.call(
        "work_respond_pending_request",
        thread_id=str(mcp.thread.id),
        request_id="q1",
        response=response,
    )
    thread_id, request_id, request = mcp.work.respond_pending_request.await_args.args
    assert (thread_id, request_id, request.response) == (mcp.thread.id, "q1", response)
    assert result["run_status"] == "running"


@pytest.mark.parametrize(
    ("action", "bucket", "duration"),
    [
        ("default", "default", {}),
        ("settle", "settled", {}),
        ("unsettle", "default", {}),
        ("snooze", "snoozed", {"snooze_minutes": 15}),
        ("snooze", "snoozed", {"snoozed_until": NOW.isoformat()}),
    ],
)
def test_organizes_thread(mcp, action, bucket, duration):
    mcp.work.organize_thread.return_value = mcp.thread.model_copy(
        update={"bucket": bucket}
    )
    result = mcp.call(
        "work_organize_thread", thread_id=str(mcp.thread.id), action=action, **duration
    )
    thread_id, request = mcp.work.organize_thread.await_args.args
    assert thread_id == mcp.thread.id
    assert request.action == action
    assert request.snooze_minutes == duration.get("snooze_minutes")
    assert request.snoozed_until == (NOW if "snoozed_until" in duration else None)
    assert result["bucket"] == bucket


def test_deletes_saved_thread(mcp):
    result = mcp.call("work_delete_thread", thread_id=str(mcp.thread.id))
    mcp.work.delete_thread.assert_awaited_once_with(mcp.thread.id)
    assert result == {"thread_id": str(mcp.thread.id), "deleted": True}


@pytest.mark.parametrize(
    "status", ["completed", "failed", "cancelled", "interrupted", "idle"]
)
def test_wait_returns_immediately_when_settled(mcp, status):
    mcp.work.get_thread.return_value = mcp.thread.model_copy(
        update={"run_status": status}
    )
    mcp.work.list_activity.return_value = [mcp.activity]
    result = mcp.call(
        "work_wait_for_thread",
        thread_id=str(mcp.thread.id),
        after_position=7,
        known_run_status="running",
    )
    assert result["settled"] is True
    assert result["timed_out"] is False
    assert result["run_status_changed"] is True
    assert result["recent_activity"][0]["position"] == 8
    mcp.work.get_thread.assert_awaited_once_with(mcp.thread.id)
    mcp.work.list_activity.assert_awaited_once_with(
        mcp.thread.id, after_position=7, tail=True, limit=40
    )


def test_wait_wakes_when_question_arrives(mcp):
    mcp.work.get_thread.side_effect = [
        mcp.thread.model_copy(update={"run_status": "running"}),
        mcp.thread.model_copy(
            update={"run_status": "waiting", "pending_requests": [mcp.request]}
        ),
    ]
    mcp.work.list_activity.return_value = []
    result = mcp.call("work_wait_for_thread", thread_id=str(mcp.thread.id))
    assert result["settled"] is False and result["timed_out"] is False
    assert result["pending_requests"][0]["prompt"] == "Which default?"
    assert mcp.work.get_thread.await_count == 2


def test_wait_enforces_deadline_during_storage_reads(mcp):
    from kadan.api.group_chat_work import WaitForThread, WorkMcpTools

    async def run():
        first = True
        second_read_started = asyncio.Event()
        second_read_cancelled = False

        async def read_thread(*_):
            nonlocal first, second_read_cancelled
            if first:
                first = False
                return mcp.thread.model_copy(update={"run_status": "running"})
            second_read_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                second_read_cancelled = True
                raise

        mcp.work.get_thread.side_effect = read_thread
        tools = WorkMcpTools(
            mcp.services, mcp.participant, GroupChatRateLimiter(), poll_interval=0.01
        )
        result = await asyncio.wait_for(
            tools.work_wait_for_thread(
                WaitForThread.model_construct(
                    thread_id=mcp.thread.id,
                    timeout_seconds=0.05,
                    after_position=-1,
                    known_run_status=None,
                )
            ),
            timeout=0.5,
        )
        assert second_read_started.is_set()
        assert second_read_cancelled is True
        assert not result["settled"]
        assert result["timed_out"]
        assert result["thread"]["run_status"] == "running"

    asyncio.run(run())


@pytest.mark.parametrize("timeout", [0, 31, True])
def test_wait_rejects_out_of_range_timeout(mcp, timeout):
    result, error = asyncio.run(
        mcp.handler.call_tool(
            mcp.participant,
            "work_wait_for_thread",
            {"thread_id": str(mcp.thread.id), "timeout_seconds": timeout},
        )
    )
    assert error and result["code"] == "invalid_arguments"
    mcp.work.get_thread.assert_not_awaited()


def test_wait_caps_concurrency_and_releases_cancelled_slots(mcp):
    async def run():
        arrived = asyncio.Event()

        async def unread(*_):
            if mcp.work.get_thread.await_count == 2:
                arrived.set()
            await asyncio.Future()

        mcp.work.get_thread.side_effect = unread
        mcp.handler.rate_limiter = GroupChatRateLimiter(max_concurrent_waits=2)

        async def wait():
            return await mcp.handler.call_tool(
                mcp.participant,
                "work_wait_for_thread",
                {"thread_id": str(mcp.thread.id)},
            )

        waits = [asyncio.create_task(wait()) for _ in range(2)]
        try:
            await asyncio.wait_for(arrived.wait(), timeout=1)
            third, error = await wait()
            assert error and third["code"] == "too_many_waits"
        finally:
            for task in waits:
                task.cancel()
            await asyncio.gather(*waits, return_exceptions=True)
        mcp.work.get_thread.side_effect = None
        mcp.work.get_thread.return_value = mcp.thread
        mcp.work.list_activity.return_value = []
        renewed, error = await wait()
        assert not error and renewed["settled"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "state", [{"enabled": False}, {"revoked_at": NOW}, {"kind": "kadan_agent"}]
)
def test_work_rejects_inactive_or_internal_participants(mcp, state):
    mcp.participant = mcp.participant.model_copy(update=state)
    listing = asyncio.run(mcp.request_rpc("tools/list"))
    for name in [
        tool["name"]
        for tool in listing["result"]["tools"]
        if tool["name"].startswith("work_")
    ] or ["work_list_projects"]:
        _, error = asyncio.run(mcp.handler.call_tool(mcp.participant, name, {}))
        assert error
    assert not mcp.work.mock_calls


def test_wait_stops_if_participant_is_paused(mcp):
    mcp.work.get_thread.return_value = mcp.thread.model_copy(
        update={"run_status": "running"}
    )
    mcp.chat.list_participants.side_effect = [
        [mcp.participant],
        [mcp.participant.model_copy(update={"enabled": False})],
    ]
    result, error = asyncio.run(
        mcp.handler.call_tool(
            mcp.participant, "work_wait_for_thread", {"thread_id": str(mcp.thread.id)}
        )
    )
    assert error and result["code"] == "participant_inactive"
    mcp.work.list_activity.assert_not_awaited()


@pytest.mark.parametrize(
    ("tool", "method", "kwargs"),
    [
        ("work_browse_folders", "browse_filesystem", {"path": "C:/"}),
        ("work_add_project", "create_project", {"root_path": "C:/"}),
        ("work_send_message", "send_message", {"prompt": "Continue"}),
    ],
)
def test_offline_error_reaches_external_agent(mcp, tool, method, kwargs):
    getattr(mcp.work, method).side_effect = ServiceError(
        "Desktop is offline. Open Kadan on Desktop to run work there.",
        409,
        "computer_offline",
    )
    target = (
        {"thread_id": str(mcp.thread.id)}
        if method == "send_message"
        else {"machine_id": str(mcp.machine.id)}
    )
    result, error = asyncio.run(
        mcp.handler.call_tool(mcp.participant, tool, {**target, **kwargs})
    )
    assert error and result["code"] == "computer_offline"
    assert "Desktop is offline" in result["error"]


@pytest.mark.parametrize("origin_only", [True, False])
def test_advertises_and_subscribes_to_work_events(mcp, origin_only):
    events = asyncio.run(mcp.request_rpc("events/list"))["result"]["events"]
    work = next(event for event in events if event["name"] == "work.thread_updated")
    assert work["inputSchema"]["properties"]["origin_only"]["default"] is True
    assert work["payloadSchema"]["properties"]["trigger"]["enum"] == [
        "pending_request",
        "completed",
        "failed",
        "cancelled",
    ]
    mcp.handler._verify_webhook_challenge = AsyncMock()
    mcp.chat.list_subscriptions = AsyncMock(return_value=[])

    async def store(room_id, **params):
        assert room_id == mcp.participant.room_id
        return GroupChatEventSubscription(
            id=params.pop("subscription_id"),
            room_id=room_id,
            **params,
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )

    mcp.chat.create_subscription = AsyncMock(side_effect=store)
    secret = "whsec_" + base64.b64encode(b"a test signing key for work").decode()
    result = asyncio.run(
        mcp.request_rpc(
            "events/subscribe",
            {
                "event": "work.thread_updated",
                "callbackUrl": "https://callback.example.test/events",
                "secret": secret,
                "arguments": {
                    "thread_id": str(mcp.thread.id),
                    "origin_only": origin_only,
                },
            },
        )
    )
    assert result["result"]["event"] == "work.thread_updated"
    assert mcp.chat.create_subscription.await_args.kwargs["filters"] == {
        "thread_id": str(mcp.thread.id),
        "origin_only": origin_only,
    }
    mcp.handler._verify_webhook_challenge.assert_awaited_once()


@pytest.mark.parametrize(
    "filters",
    [{"thread_id": "invalid"}, {"origin_only": "false"}, {"room_id": "unexpected"}],
)
def test_work_event_subscription_rejects_invalid_filters(mcp, filters):
    secret = "whsec_" + base64.b64encode(b"a test signing key for work").decode()
    result = asyncio.run(
        mcp.request_rpc(
            "events/subscribe",
            {
                "event": "work.thread_updated",
                "callbackUrl": "https://callback.example.test/events",
                "secret": secret,
                "arguments": filters,
            },
        )
    )
    assert result["error"]["data"]["code"] == "invalid_filter"


def test_dispatcher_signs_work_event_even_when_chat_turn_limit_is_reached(mcp):
    key = b"a test signing key for work"
    sub = GroupChatEventSubscription(
        id=uuid4(),
        room_id=mcp.participant.room_id,
        participant_id=mcp.participant.id,
        event_name="work.thread_updated",
        callback_url="https://callback.example.test/events",
        signing_secret="whsec_" + base64.b64encode(key).decode(),
        expires_at=NOW + timedelta(hours=1),
        created_at=NOW,
        updated_at=NOW,
        version=1,
    )
    event = GroupChatWebhookDelivery(
        id=uuid4(),
        subscription_id=sub.id,
        room_id=sub.room_id,
        participant_id=sub.participant_id,
        seq=4,
        next_attempt_at=NOW,
        payload={
            "event_type": "work.thread_updated",
            "thread_id": str(mcp.thread.id),
            "origin_participant_id": str(mcp.participant.id),
            "trigger": "completed",
        },
        created_at=NOW,
        updated_at=NOW,
        version=1,
    )
    room = GroupChatRoom(
        id=sub.room_id,
        title="Group Chat",
        consecutive_agent_turns=6,
        max_consecutive_agent_turns=6,
        version=1,
        created_at=NOW,
        updated_at=NOW,
    )
    mcp.chat.get_subscription = AsyncMock(return_value=sub)
    mcp.chat.get_room = AsyncMock(return_value=room)
    mcp.chat.room_roster = AsyncMock(return_value=[mcp.participant])
    mcp.chat.update_webhook_delivery = AsyncMock()
    mcp.services.client = SimpleNamespace(
        post=AsyncMock(return_value=httpx.Response(204))
    )
    dispatcher = GroupChatWebhookEvents(mcp.services)
    asyncio.run(
        dispatcher._dispatch_one(
            event, now=NOW, rooms_cache={}, participants_cache={}, subs_cache={}
        )
    )
    sent = mcp.services.client.post.await_args.kwargs
    assert json.loads(sent["content"]) == {
        "eventId": str(event.id),
        "name": "work.thread_updated",
        "timestamp": NOW.isoformat(),
        "cursor": "4",
        "data": event.payload,
    }
    timestamp = int(NOW.timestamp())
    signature = hmac.new(
        key, f"{event.id}.{timestamp}.".encode() + sent["content"], hashlib.sha256
    )
    assert (
        sent["headers"]["webhook-signature"]
        == "v1," + base64.b64encode(signature.digest()).decode()
    )
    mcp.chat.update_webhook_delivery.assert_awaited_once_with(
        event.id, status="delivered", attempts=1, expected_version=1, last_error=None
    )

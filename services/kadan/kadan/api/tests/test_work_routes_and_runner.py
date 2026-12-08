"""Unit tests for Kadan Work API routes, WorkRunner lifecycle & wakeups, and replay-safe agent tools."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest

# Make Tsuchi importable so we can back Kadan's HTTP client with an in-process Tsuchi ASGI app.
TSUCHI_DIR = Path(__file__).resolve().parents[4] / "tsuchi"
if str(TSUCHI_DIR) not in sys.path:
    sys.path.insert(0, str(TSUCHI_DIR))

from tsuchi.config import Settings as TsuchiSettings
from tsuchi.main import create_app as create_tsuchi_app

from kadan.api.config import Settings as KadanSettings
from kadan.api.pydantic_models.work import (
    WorkProjectCreate,
    WorkThreadCreate,
)
from kadan.api.server import create_app as create_kadan_app
from kadan.api.services import LocalServices
from kadan.api.tests.work_fixtures import register_work_host
from kadan.runner.tools import work as work_tools
from kadan.work.client import WorkClient
from kadan.work.contract import (
    HarnessAdapter,
    HarnessAuthStatus,
    HarnessAvailability,
    HarnessError,
    HarnessModelInfo,
    HarnessSession,
    NormalizedEvent,
    SessionConfig,
)
from kadan.work.registry import HarnessRegistry
from kadan.work.runner import WorkRunner


class ScriptedHarnessSession(HarnessSession):
    def __init__(self, *, ask_approval: bool = False):
        self._ask_approval = ask_approval
        self._answered = asyncio.Event()
        self.received_response: dict | None = None
        self.steered_prompts: list[str] = []
        self._sid = "scripted-sess-1"

    @property
    def session_id(self) -> str | None:
        return self._sid

    async def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id=self._sid)
        yield NormalizedEvent(kind="text_delta", text="Working on it. ")
        if self._ask_approval:
            yield NormalizedEvent(
                kind="pending_approval",
                request_id="req-approve-1",
                title="Run command",
                text="Allow running unit tests?",
                tool_name="bash",
                arguments={"command": "pytest"},
            )
            await self._answered.wait()
        yield NormalizedEvent(kind="text_delta", text=f"Finished: {prompt}")
        yield NormalizedEvent(
            kind="turn_completed",
            text=f"Working on it. Finished: {prompt}",
            terminal_status="completed",
        )

    async def steer(self, prompt: str) -> bool:
        self.steered_prompts.append(prompt)
        return True

    async def interrupt(self) -> None:
        self._answered.set()

    async def respond_pending(self, request_id: str, response: dict) -> None:
        self.received_response = response
        self._answered.set()

    async def close(self) -> None:
        pass


class ScriptedHarnessAdapter(HarnessAdapter):
    harness_id = "codex"
    display_name = "Codex"
    description = "Scripted test harness"

    def __init__(self, *, ask_approval: bool = False):
        self.ask_approval = ask_approval
        self.sessions: list[ScriptedHarnessSession] = []

    async def check_availability(self, services: LocalServices) -> HarnessAvailability:
        return HarnessAvailability(
            harness_id=self.harness_id,
            display_name=self.display_name,
            description=self.description,
            installed=True,
            binary_path="/usr/bin/codex",
            auth=HarnessAuthStatus(
                status="ready", login_method="device_code", message="Ready"
            ),
            models=[HarnessModelInfo(id="gpt-5.3-codex", label="GPT-5.3 Codex")],
            default_model="gpt-5.3-codex",
            supports_steer=True,
        )

    async def start_sign_in(self, services, payload=None) -> HarnessAuthStatus:
        return HarnessAuthStatus(status="ready", login_method="device_code")

    async def sign_out(self, services) -> HarnessAuthStatus:
        return HarnessAuthStatus(status="sign_in_required", login_method="device_code")

    async def open_session(
        self, config: SessionConfig, services: LocalServices
    ) -> HarnessSession:
        sess = ScriptedHarnessSession(ask_approval=self.ask_approval)
        self.sessions.append(sess)
        return sess


@pytest.mark.anyio
async def test_work_runner_pending_approval_and_event_driven_chat_wakeups(
    tmp_path, monkeypatch
):
    import kadan.work.runner as runner_mod

    monkeypatch.setattr(runner_mod, "PENDING_POLL_SECONDS", 0.01)
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    transport = httpx.ASGITransport(app=tsuchi_app)
    project_dir = tmp_path / "repo"
    project_dir.mkdir()

    adapter = ScriptedHarnessAdapter(ask_approval=True)
    registry = HarnessRegistry([adapter])

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=transport, base_url="http://tsuchi") as client,
    ):
        services = LocalServices(client, KadanSettings(tsuchi_url="http://tsuchi"))
        services.work = WorkClient(services, registry=registry)

        # Create an agent, conversation, and origin run so wakeups target a real conversation.
        await services.json_request(
            "Tsuchi", "POST", "/api/agents", json={"key": "kadan", "name": "Kadan"}
        )
        convo = await services.json_request(
            "Tsuchi",
            "POST",
            "/api/agents/kadan/resources",
            json={"kind": "conversation", "title": "Chat"},
        )
        origin_run = await services.json_request(
            "Tsuchi",
            "POST",
            f"/api/agents/kadan/resources/{convo['id']}/runs",
            json={
                "expected_version": 1,
                "message": {
                    "id": str(uuid4()),
                    "role": "user",
                    "content": "Fix the bug in repo",
                    "created_at": datetime.now(UTC).isoformat(),
                },
            },
        )

        # Register project folder via WorkClient.
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )

        # Invoke native agent tool `work_thread_launch` twice with the same action_id (replay safety).
        action_id = uuid4()
        conv_ctx = SimpleNamespace(
            runs=SimpleNamespace(services=services),
            run=SimpleNamespace(
                agent_key="kadan",
                conversation_id=UUID(convo["id"]),
                id=UUID(origin_run["id"]),
            ),
            action_id=action_id,
        )

        launch_args = work_tools.WorkThreadLaunchArguments(
            project_id=project.id,
            title="Fix bug",
            prompt="Investigate and fix",
            harness="codex",
        )
        first = await work_tools.work_thread_launch.ainvoke(
            launch_args.model_dump(),
            config={"configurable": {"conversation": conv_ctx}},
        )
        replay = await work_tools.work_thread_launch.ainvoke(
            launch_args.model_dump(),
            config={"configurable": {"conversation": conv_ctx}},
        )
        assert first["thread_id"] == replay["thread_id"]
        assert first["run_id"] == replay["run_id"]
        assert f"#work/{first['thread_id']}" in first["link"]

        # Run WorkRunner reconciliation; it should claim the run, pause on approval,
        # and emit a `kind="work"` event-run into the originating conversation.
        runner = WorkRunner(services)
        approval_waiting = asyncio.Event()
        orig_json_request = services.json_request

        async def track_approval_ready(service, method, path, **kwargs):
            result = await orig_json_request(service, method, path, **kwargs)
            payload = kwargs.get("json")
            if (
                method == "PUT"
                and path == f"/api/work/runs/{first['run_id']}"
                and isinstance(payload, dict)
                and payload.get("status") == "waiting"
            ):
                approval_waiting.set()
            return result

        services.json_request = track_approval_ready  # type: ignore[method-assign]
        try:
            await runner.reconcile_once()
            # Wait until the pending approval and its chat wakeup are both persisted.
            await asyncio.wait_for(approval_waiting.wait(), timeout=3.0)
        finally:
            services.json_request = orig_json_request  # type: ignore[method-assign]

        detail = await services.work.get_thread_detail(UUID(first["thread_id"]))
        agent_runs = await services.json_request(
            "Tsuchi",
            "GET",
            f"/api/agents/kadan/resources/{convo['id']}/runs",
        )
        work_events = [
            json.loads(r["trigger_event"]["content"])
            for r in agent_runs
            if r.get("trigger_event") and r["trigger_event"]["kind"] == "work"
        ]

        assert detail.thread.run_status == "waiting"
        assert detail.thread.bucket == "default"
        assert len(detail.thread.pending_requests) == 1
        assert any(ev["event_type"] == "pending_approval" for ev in work_events)

        # Respond via native agent tool `work_pending_request`.
        resp = await work_tools.work_pending_request.ainvoke(
            {
                "thread_id": first["thread_id"],
                "action": "respond",
                "request_id": "req-approve-1",
                "response": {"decision": "approve"},
            },
            config={"configurable": {"conversation": conv_ctx}},
        )
        assert "error" not in resp

        # Wait for the run to complete and deliver the terminal chat wakeup.
        await asyncio.wait_for(
            runner._active[UUID(first["thread_id"])].task, timeout=3.0
        )
        detail = await services.work.get_thread_detail(UUID(first["thread_id"]))
        agent_runs = await services.json_request(
            "Tsuchi",
            "GET",
            f"/api/agents/kadan/resources/{convo['id']}/runs",
        )
        work_events = [
            json.loads(r["trigger_event"]["content"])
            for r in agent_runs
            if r.get("trigger_event") and r["trigger_event"]["kind"] == "work"
        ]
        settled = [ev for ev in work_events if ev["event_type"] == "thread_settled"]

        assert detail.thread.run_status == "completed"
        assert detail.thread.harness_session_id == "scripted-sess-1"
        assert adapter.sessions[0].received_response == {"decision": "approve"}
        assert len(settled) == 1
        assert settled[0]["status"] == "completed"
        assert f"#work/{first['thread_id']}" in settled[0]["thread_link"]

        # Snooze into the past, then confirm WorkRunner reconciles it back to `default`.
        past = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
        org = await work_tools.work_thread_organize.ainvoke(
            {
                "thread_id": first["thread_id"],
                "action": "snooze",
                "snoozed_until": past,
            },
            config={"configurable": {"conversation": conv_ctx}},
        )
        assert org["bucket"] == "snoozed"
        await runner.reconcile_once()
        woken = await services.work.get_thread(UUID(first["thread_id"]))
        assert woken.bucket == "default"
        assert woken.snoozed_until is None

        await runner.close()


@pytest.mark.anyio
async def test_kadan_work_http_routes_end_to_end_with_mock_tsuchi(tmp_path):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    kadan_app = create_kadan_app(KadanSettings(tsuchi_url="http://tsuchi"))
    project_dir = tmp_path / "demo-project"
    project_dir.mkdir()

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app), base_url="http://tsuchi"
        ) as tsuchi_client,
    ):
        services = LocalServices(
            tsuchi_client, KadanSettings(tsuchi_url="http://tsuchi")
        )
        services.work = WorkClient(
            services,
            registry=HarnessRegistry([ScriptedHarnessAdapter()]),
        )
        await register_work_host(services)
        kadan_app.state.services = services

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=kadan_app), base_url="http://kadan"
        ) as api:
            harnesses = (await api.get("/api/work/harnesses")).json()
            assert [h["id"] for h in harnesses] == ["codex"]
            assert harnesses[0]["auth"]["status"] == "ready"

            initial_settings = (await api.get("/api/work/settings")).json()
            assert initial_settings["default_permission_mode"] == "full_auto"

            browsed = (
                await api.get(
                    "/api/work/filesystem/browse", params={"path": str(tmp_path)}
                )
            ).json()
            assert any(e["name"] == "demo-project" for e in browsed["entries"])

            proj = await api.post(
                "/api/work/projects",
                json={"title": "Demo", "root_path": str(project_dir)},
            )
            assert proj.status_code == 201
            proj_id = proj.json()["id"]

            thr = await api.post(
                "/api/work/threads",
                json={
                    "project_id": proj_id,
                    "title": "Add docs",
                    "harness": "codex",
                    "prompt": "Write docs",
                },
            )
            assert thr.status_code == 201
            thr_id = thr.json()["id"]
            assert thr.json()["bucket"] == "working"
            assert thr.json()["model_options"]["permission_mode"] == "full_auto"

            # Switching default access to supervised applies to newly created threads,
            # while explicit per-thread overrides still take precedence.
            updated_settings = await api.put(
                "/api/work/settings", json={"default_permission_mode": "ask"}
            )
            assert updated_settings.status_code == 200
            assert updated_settings.json()["default_permission_mode"] == "ask"

            supervised_thr = await api.post(
                "/api/work/threads",
                json={
                    "project_id": proj_id,
                    "title": "Supervised thread",
                    "harness": "codex",
                },
            )
            assert supervised_thr.status_code == 201
            assert supervised_thr.json()["model_options"]["permission_mode"] == "ask"

            override_thr = await api.post(
                "/api/work/threads",
                json={
                    "project_id": proj_id,
                    "title": "Explicit full access",
                    "harness": "codex",
                    "model_options": {"permission_mode": "full_auto"},
                },
            )
            assert override_thr.status_code == 201
            assert (
                override_thr.json()["model_options"]["permission_mode"] == "full_auto"
            )

            detail = (await api.get(f"/api/work/threads/{thr_id}")).json()
            assert detail["project"]["id"] == proj_id
            assert len(detail["runs"]) == 1

            interrupted = (
                await api.post(f"/api/work/threads/{thr_id}/interrupt")
            ).json()
            assert interrupted["bucket"] == "default"

            settled = (
                await api.post(
                    f"/api/work/threads/{thr_id}/organize",
                    json={"action": "settle"},
                )
            ).json()
            assert settled["bucket"] == "settled"

            deleted = await api.delete(f"/api/work/threads/{thr_id}")
            assert deleted.status_code == 204


class ReasoningHarnessSession(HarnessSession):
    def __init__(self, release_finish: asyncio.Event):
        self._release_finish = release_finish

    @property
    def session_id(self) -> str | None:
        return "reasoning-sess-1"

    async def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id="reasoning-sess-1")
        yield NormalizedEvent(kind="reasoning_delta", text="Inspecting ")
        yield NormalizedEvent(kind="reasoning_delta", text="claude_adapter.py.")
        await self._release_finish.wait()
        yield NormalizedEvent(kind="text_delta", text="Done.")
        yield NormalizedEvent(
            kind="turn_completed", text="Done.", terminal_status="completed"
        )

    async def interrupt(self) -> None:
        self._release_finish.set()

    async def respond_pending(self, request_id: str, response: dict) -> None:
        pass

    async def close(self) -> None:
        pass


class ReasoningHarnessAdapter(ScriptedHarnessAdapter):
    harness_id = "claude"
    display_name = "Claude Code"

    def __init__(self, release_finish: asyncio.Event):
        super().__init__()
        self._release_finish = release_finish

    async def open_session(
        self, config: SessionConfig, services: LocalServices
    ) -> HarnessSession:
        return ReasoningHarnessSession(self._release_finish)


@pytest.mark.anyio
async def test_work_runner_streams_reasoning_in_place_and_finalizes_on_answer(
    tmp_path, monkeypatch
):
    import kadan.work.runner as runner_mod

    monkeypatch.setattr(runner_mod, "REASONING_FLUSH_INTERVAL_SECONDS", 0.02)
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    transport = httpx.ASGITransport(app=tsuchi_app)
    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    release_finish = asyncio.Event()

    adapter = ReasoningHarnessAdapter(release_finish)
    registry = HarnessRegistry([adapter])

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=transport, base_url="http://tsuchi") as client,
    ):
        services = LocalServices(client, KadanSettings(tsuchi_url="http://tsuchi"))
        services.work = WorkClient(services, registry=registry)
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                title="Check reasoning",
                harness="claude",
                prompt="Inspect adapter",
            )
        )

        runner = WorkRunner(services)
        reasoning_ready = asyncio.Event()
        orig_json_request = services.json_request

        async def track_live_reasoning(service, method, path, **kwargs):
            result = await orig_json_request(service, method, path, **kwargs)
            payload = kwargs.get("json")
            if (
                method == "POST"
                and path == f"/api/work/threads/{thread.id}/activity"
                and isinstance(payload, list)
                and any(
                    item.get("kind") == "reasoning"
                    and "claude_adapter.py." in str(item.get("text") or "")
                    for item in payload
                )
            ):
                reasoning_ready.set()
            return result

        services.json_request = track_live_reasoning  # type: ignore[method-assign]
        try:
            await runner.reconcile_once()
            # Even before 240 chars accumulate, reasoning should flush live into a single streaming row.
            await asyncio.wait_for(reasoning_ready.wait(), timeout=3.0)
        finally:
            services.json_request = orig_json_request  # type: ignore[method-assign]

        detail = await services.work.get_thread_detail(thread.id)
        live_reasoning = [item for item in detail.activity if item.kind == "reasoning"]

        assert len(live_reasoning) == 1
        assert live_reasoning[0].text == "Inspecting claude_adapter.py."
        assert live_reasoning[0].data.get("streaming") is True

        release_finish.set()
        await asyncio.wait_for(runner._active[thread.id].task, timeout=3.0)
        detail = await services.work.get_thread_detail(thread.id)

        assert detail.thread.run_status == "completed"
        final_reasoning = [item for item in detail.activity if item.kind == "reasoning"]
        assert len(final_reasoning) == 1
        assert final_reasoning[0].text == "Inspecting claude_adapter.py."
        assert final_reasoning[0].data == {}

        await runner.close()


class LongMarkdownHarnessSession(HarnessSession):
    def __init__(self, release_finish: asyncio.Event, text: str, chunk_size: int):
        self._release_finish = release_finish
        self._text = text
        self._chunk_size = chunk_size

    @property
    def session_id(self) -> str | None:
        return "markdown-sess-1"

    async def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id="markdown-sess-1")
        half = max(self._chunk_size, len(self._text) // 2)
        for i in range(0, half, self._chunk_size):
            yield NormalizedEvent(
                kind="text_delta",
                text=self._text[i : min(i + self._chunk_size, half)],
            )
        await self._release_finish.wait()
        for i in range(half, len(self._text), self._chunk_size):
            yield NormalizedEvent(
                kind="text_delta", text=self._text[i : i + self._chunk_size]
            )
        yield NormalizedEvent(
            kind="turn_completed", text=self._text, terminal_status="completed"
        )

    async def interrupt(self) -> None:
        self._release_finish.set()

    async def respond_pending(self, request_id: str, response: dict) -> None:
        pass

    async def close(self) -> None:
        pass


class LongMarkdownHarnessAdapter(ScriptedHarnessAdapter):
    harness_id = "claude"
    display_name = "Claude Code"

    def __init__(self, release_finish: asyncio.Event, text: str, chunk_size: int):
        super().__init__()
        self._release_finish = release_finish
        self._text = text
        self._chunk_size = chunk_size

    async def open_session(
        self, config, services: LocalServices
    ) -> LongMarkdownHarnessSession:
        return LongMarkdownHarnessSession(
            self._release_finish, self._text, self._chunk_size
        )


@pytest.mark.anyio
async def test_work_runner_streams_long_markdown_assistant_text_in_place_and_finalizes(
    tmp_path,
):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    transport = httpx.ASGITransport(app=tsuchi_app)

    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    release_finish = asyncio.Event()

    full_text = (
        "# Release notes\n\n"
        "## Summary\n"
        "This is a long Markdown document streamed in small chunks. It contains a fenced\n"
        "code block, a multi-row table and a checklist so it spans several 240+ character\n"
        "flush windows. It stays intact no matter how the chunks split.\n\n"
        "```python\n"
        "print('hello')\n"
        "```\n\n"
        "| Column | Value | Status | Notes |\n"
        "| --- | --- | --- | --- |\n"
        "| a | b | done | row one |\n"
        "| c | d | pending | row two |\n"
        "| e | f | done | row three |\n"
        "| g | h | pending | row four |\n"
        "| i | j | done | row five |\n"
        "| k | l | pending | row six |\n"
        "| m | n | done | row seven |\n"
        "| o | p | pending | row eight |\n"
        "| q | r | done | row nine |\n"
        "| s | t | pending | row ten |\n"
        "| u | v | done | row eleven |\n"
        "| w | x | pending | row twelve |\n\n"
        "- [x] ship it\n"
        "- [ ] verify in production\n"
        "- [ ] write the follow-up notes\n"
    )
    assert len(full_text) >= 600
    adapter = LongMarkdownHarnessAdapter(release_finish, full_text, chunk_size=40)
    registry = HarnessRegistry([adapter])

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=transport, base_url="http://tsuchi") as client,
    ):
        services = LocalServices(client, KadanSettings(tsuchi_url="http://tsuchi"))
        services.work = WorkClient(services, registry=registry)
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                title="Markdown stream",
                harness="claude",
                prompt="Summarize the changes",
            )
        )

        runner = WorkRunner(services)
        assistant_ready = asyncio.Event()
        orig_json_request = services.json_request

        async def track_live_assistant(service, method, path, **kwargs):
            result = await orig_json_request(service, method, path, **kwargs)
            payload = kwargs.get("json")
            if (
                method == "POST"
                and path == f"/api/work/threads/{thread.id}/activity"
                and isinstance(payload, list)
                and any(
                    item.get("kind") == "assistant_message"
                    and isinstance(item.get("data"), dict)
                    and item["data"].get("streaming") is True
                    and len(str(item.get("text") or "")) >= 240
                    for item in payload
                )
            ):
                assistant_ready.set()
            return result

        services.json_request = track_live_assistant  # type: ignore[method-assign]
        try:
            await runner.reconcile_once()
            await asyncio.wait_for(assistant_ready.wait(), timeout=3.0)
        finally:
            services.json_request = orig_json_request  # type: ignore[method-assign]

        detail = await services.work.get_thread_detail(thread.id)
        live_assistant = [
            item for item in detail.activity if item.kind == "assistant_message"
        ]

        assert len(live_assistant) == 1
        assert live_assistant[0].data.get("streaming") is True
        live_text = live_assistant[0].text
        assert 0 < len(live_text) < len(full_text)
        assert full_text.startswith(live_text)

        release_finish.set()
        await asyncio.wait_for(runner._active[thread.id].task, timeout=3.0)
        detail = await services.work.get_thread_detail(thread.id)

        assert detail.thread.run_status == "completed"
        final_assistant = [
            item for item in detail.activity if item.kind == "assistant_message"
        ]
        assert len(final_assistant) == 1
        assert final_assistant[0].text == full_text
        assert final_assistant[0].data == {}

        await runner.close()


class SplitStreamHarnessSession(HarnessSession):
    def __init__(self):
        self._sid = "split-sess-1"

    @property
    def session_id(self) -> str | None:
        return self._sid

    async def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id=self._sid)
        yield NormalizedEvent(kind="text_delta", text="Checking files...")
        yield NormalizedEvent(
            kind="tool_call",
            call_id="call-1",
            tool_name="bash",
            text="Running tests",
            arguments={"command": "pytest"},
        )
        yield NormalizedEvent(
            kind="tool_result",
            call_id="call-1",
            tool_name="bash",
            text="tests passed",
            is_error=False,
        )
        yield NormalizedEvent(kind="text_delta", text="All done.")
        yield NormalizedEvent(
            kind="turn_completed",
            text="Checking files...All done.",
            terminal_status="completed",
        )

    async def interrupt(self) -> None:
        pass

    async def respond_pending(self, request_id: str, response: dict) -> None:
        pass

    async def close(self) -> None:
        pass


class SplitStreamHarnessAdapter(ScriptedHarnessAdapter):
    harness_id = "claude"
    display_name = "Claude Code"

    async def open_session(
        self, config, services: LocalServices
    ) -> SplitStreamHarnessSession:
        return SplitStreamHarnessSession()


@pytest.mark.anyio
async def test_work_runner_splits_assistant_messages_across_tool_calls(tmp_path):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    transport = httpx.ASGITransport(app=tsuchi_app)

    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    adapter = SplitStreamHarnessAdapter()
    registry = HarnessRegistry([adapter])

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=transport, base_url="http://tsuchi") as client,
    ):
        services = LocalServices(client, KadanSettings(tsuchi_url="http://tsuchi"))
        services.work = WorkClient(services, registry=registry)
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                title="Split assistant",
                harness="claude",
                prompt="Summarize the changes",
            )
        )

        runner = WorkRunner(services)
        await runner.reconcile_once()
        await asyncio.wait_for(runner._active[thread.id].task, timeout=3.0)
        detail = await services.work.get_thread_detail(thread.id)

        assert detail.thread.run_status == "completed"

        assistant = [
            item for item in detail.activity if item.kind == "assistant_message"
        ]
        assert len(assistant) == 2
        assert assistant[0].text == "Checking files..."
        assert assistant[1].text == "All done."
        assert assistant[0].data == {}
        assert assistant[1].data == {}

        tool_events = [
            item
            for item in detail.activity
            if item.kind in {"tool_call", "tool_result"}
        ]
        assert [item.kind for item in tool_events] == ["tool_call", "tool_result"]
        assert assistant[0].position < tool_events[0].position
        assert tool_events[1].position < assistant[1].position
        assert tool_events[0].data.get("call_id") == "call-1"
        assert tool_events[1].data.get("call_id") == "call-1"

        await runner.close()


class ReconcileHarnessSession(HarnessSession):
    def __init__(self):
        self._sid = "reconcile-sess-1"

    @property
    def session_id(self) -> str | None:
        return self._sid

    async def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        full_text = "Answer: " + "This is the reconciled final answer. " * 14
        yield NormalizedEvent(kind="session_started", session_id=self._sid)
        for i in range(0, len(full_text), 64):
            yield NormalizedEvent(kind="text_delta", text=full_text[i : i + 64])
        yield NormalizedEvent(kind="assistant_message", text=full_text)
        yield NormalizedEvent(
            kind="turn_completed",
            text=full_text,
            terminal_status="completed",
        )

    async def interrupt(self) -> None:
        pass

    async def respond_pending(self, request_id: str, response: dict) -> None:
        pass

    async def close(self) -> None:
        pass


class ReconcileHarnessAdapter(ScriptedHarnessAdapter):
    harness_id = "claude"
    display_name = "Claude Code"

    async def open_session(
        self, config, services: LocalServices
    ) -> ReconcileHarnessSession:
        return ReconcileHarnessSession()


@pytest.mark.anyio
async def test_work_runner_reconciles_streamed_text_delta_with_final_assistant_message(
    tmp_path,
):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    transport = httpx.ASGITransport(app=tsuchi_app)

    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    adapter = ReconcileHarnessAdapter()
    registry = HarnessRegistry([adapter])

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=transport, base_url="http://tsuchi") as client,
    ):
        services = LocalServices(client, KadanSettings(tsuchi_url="http://tsuchi"))
        services.work = WorkClient(services, registry=registry)
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                title="Reconcile assistant",
                harness="claude",
                prompt="Summarize the changes",
            )
        )

        runner = WorkRunner(services)
        await runner.reconcile_once()
        await asyncio.wait_for(runner._active[thread.id].task, timeout=3.0)
        detail = await services.work.get_thread_detail(thread.id)

        assert detail.thread.run_status == "completed"

        assistant = [
            item for item in detail.activity if item.kind == "assistant_message"
        ]
        assert len(assistant) == 1
        assert assistant[0].text == (
            "Answer: " + "This is the reconciled final answer. " * 14
        )
        assert assistant[0].data == {}

        await runner.close()


class InterleavedAssistantReasoningHarnessSession(HarnessSession):
    def __init__(self):
        self._sid = "interleaved-sess-1"

    @property
    def session_id(self) -> str | None:
        return self._sid

    async def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id=self._sid)
        yield NormalizedEvent(kind="text_delta", text="First answer chunk ")
        yield NormalizedEvent(kind="reasoning_delta", text="Checking files.")
        yield NormalizedEvent(kind="text_delta", text="Second answer chunk.")
        yield NormalizedEvent(
            kind="turn_completed",
            text="First answer chunk Second answer chunk.",
            terminal_status="completed",
        )

    async def interrupt(self) -> None:
        pass

    async def respond_pending(self, request_id: str, response: dict) -> None:
        pass

    async def close(self) -> None:
        pass


class InterleavedAssistantReasoningHarnessAdapter(ScriptedHarnessAdapter):
    harness_id = "claude"
    display_name = "Claude Code"

    async def open_session(
        self, config, services: LocalServices
    ) -> InterleavedAssistantReasoningHarnessSession:
        return InterleavedAssistantReasoningHarnessSession()


@pytest.mark.anyio
async def test_work_runner_finalizes_assistant_message_before_interleaved_reasoning(
    tmp_path,
):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    transport = httpx.ASGITransport(app=tsuchi_app)

    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    adapter = InterleavedAssistantReasoningHarnessAdapter()
    registry = HarnessRegistry([adapter])

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=transport, base_url="http://tsuchi") as client,
    ):
        services = LocalServices(client, KadanSettings(tsuchi_url="http://tsuchi"))
        services.work = WorkClient(services, registry=registry)
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                title="Interleaved reasoning",
                harness="claude",
                prompt="Summarize the changes",
            )
        )

        runner = WorkRunner(services)
        await runner.reconcile_once()
        await asyncio.wait_for(runner._active[thread.id].task, timeout=3.0)
        detail = await services.work.get_thread_detail(thread.id)

        assert detail.thread.run_status == "completed"

        assistant = [
            item for item in detail.activity if item.kind == "assistant_message"
        ]
        reasoning = [item for item in detail.activity if item.kind == "reasoning"]
        assert len(assistant) == 2
        assert len(reasoning) == 1
        assert assistant[0].text == "First answer chunk "
        assert assistant[0].data == {}
        assert reasoning[0].text == "Checking files."
        assert reasoning[0].data == {}
        assert assistant[1].text == "Second answer chunk."
        assert assistant[1].data == {}
        assert assistant[0].position < reasoning[0].position < assistant[1].position

        await runner.close()


class FailingAssistantHarnessSession(HarnessSession):
    def __init__(self):
        self._sid = "failing-assistant-sess-1"

    @property
    def session_id(self) -> str | None:
        return self._sid

    async def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id=self._sid)
        yield NormalizedEvent(
            kind="text_delta", text="Partial answer before the failure."
        )
        raise HarnessError("harness exploded")

    async def interrupt(self) -> None:
        pass

    async def respond_pending(self, request_id: str, response: dict) -> None:
        pass

    async def close(self) -> None:
        pass


class FailingAssistantHarnessAdapter(ScriptedHarnessAdapter):
    harness_id = "claude"
    display_name = "Claude Code"

    async def open_session(
        self, config, services: LocalServices
    ) -> FailingAssistantHarnessSession:
        return FailingAssistantHarnessSession()


@pytest.mark.anyio
async def test_work_runner_flushes_partial_assistant_text_before_error_row(tmp_path):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    transport = httpx.ASGITransport(app=tsuchi_app)

    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    adapter = FailingAssistantHarnessAdapter()
    registry = HarnessRegistry([adapter])

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=transport, base_url="http://tsuchi") as client,
    ):
        services = LocalServices(client, KadanSettings(tsuchi_url="http://tsuchi"))
        services.work = WorkClient(services, registry=registry)
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                title="Failing run",
                harness="claude",
                prompt="Do the thing",
            )
        )

        runner = WorkRunner(services)
        await runner.reconcile_once()
        await asyncio.wait_for(runner._active[thread.id].task, timeout=3.0)
        detail = await services.work.get_thread_detail(thread.id)

        assert detail.thread.run_status == "failed"

        assistant = [
            item for item in detail.activity if item.kind == "assistant_message"
        ]
        errors = [item for item in detail.activity if item.kind == "error"]
        assert len(assistant) == 1
        assert assistant[0].text == "Partial answer before the failure."
        assert assistant[0].data == {}
        assert len(errors) == 1
        assert errors[0].text == "harness exploded"
        assert assistant[0].position < errors[0].position

        await runner.close()


@pytest.mark.anyio
async def test_work_thread_detail_returns_latest_activity_tail_and_pages_earlier():
    now = datetime.now(UTC).isoformat()
    project_id = uuid4()
    thread_id = uuid4()
    all_rows = [
        {
            "id": f"ev-{i}",
            "thread_id": str(thread_id),
            "position": i,
            "run_id": None,
            "kind": "status",
            "text": f"Event {i}",
            "data": {},
            "created_at": now,
        }
        for i in range(360)
    ]
    recorded_activity_params: list[dict[str, object]] = []

    class ModernTsuchiServices:
        async def json_request(self, service, method, path, *, params=None, **kw):
            assert service == "Tsuchi"
            assert method == "GET"
            if path == f"/api/work/threads/{thread_id}":
                return {
                    "id": str(thread_id),
                    "project_id": str(project_id),
                    "title": "Long Claude thread",
                    "harness": "codex",
                    "version": 1,
                    "created_at": now,
                    "updated_at": now,
                }
            if path == f"/api/work/projects/{project_id}":
                return {
                    "id": str(project_id),
                    "title": "Repo",
                    "root_path": "/tmp/repo",
                    "version": 1,
                    "created_at": now,
                    "updated_at": now,
                }
            if path == f"/api/work/threads/{thread_id}/runs":
                return []
            if path == "/api/work/threads":
                return []
            if path == f"/api/work/threads/{thread_id}/activity":
                query = dict(params or {})
                recorded_activity_params.append(query)
                limit = int(query.get("limit", 200))
                if query.get("before_position") is not None:
                    before = int(query["before_position"])
                    return [r for r in all_rows if r["position"] < before][-limit:]
                if query.get("tail") in (True, "true"):
                    return all_rows[-limit:]
                after = int(query.get("after_position", -1))
                return [r for r in all_rows if r["position"] > after][:limit]
            raise AssertionError(f"Unexpected path {path}")

    work = WorkClient(
        ModernTsuchiServices(),  # type: ignore[arg-type]
        registry=HarnessRegistry([ScriptedHarnessAdapter()]),
    )

    # Thread detail requests the latest 300 rows (60..359), never frozen at 0..299.
    detail = await work.get_thread_detail(thread_id)
    assert len(detail.activity) == 300
    assert detail.activity[0].position == 60
    assert detail.activity[-1].position == 359

    # Earlier pages forward before_position and load items strictly before position 60.
    earlier = await work.list_activity(thread_id, before_position=60, limit=100)
    assert [item.position for item in earlier] == list(range(60))
    assert recorded_activity_params == [
        {"after_position": -1, "limit": 300, "tail": "true"},
        {"after_position": -1, "limit": 100, "before_position": 60},
    ]

    # Backwards-compat fallback: simulate an older Tsuchi that ignores `tail` and
    # `before_position` and always returns forward pages from position 0.
    class LegacyTsuchiServices:
        async def json_request(self, service, method, path, *, params=None, **kw):
            assert service == "Tsuchi"
            after = int((params or {}).get("after_position", -1))
            limit = int((params or {}).get("limit", 200))
            return [r for r in all_rows if r["position"] > after][:limit]

    legacy_work = WorkClient(
        LegacyTsuchiServices(),  # type: ignore[arg-type]
        registry=HarnessRegistry([ScriptedHarnessAdapter()]),
    )
    legacy_tail = await legacy_work.list_activity(thread_id, tail=True, limit=100)
    assert [item.position for item in legacy_tail] == list(range(260, 360))

    legacy_before = await legacy_work.list_activity(
        thread_id, before_position=260, limit=100
    )
    assert [item.position for item in legacy_before] == list(range(160, 260))

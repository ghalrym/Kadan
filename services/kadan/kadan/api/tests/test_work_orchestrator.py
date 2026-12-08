"""Unit tests for unified cross-harness WorkOrchestrator and async parent auto-wakeups."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import httpx
import pytest

TSUCHI_DIR = Path(__file__).resolve().parents[4] / "tsuchi"
if str(TSUCHI_DIR) not in sys.path:
    sys.path.insert(0, str(TSUCHI_DIR))

from tsuchi.config import Settings as TsuchiSettings
from tsuchi.main import create_app as create_tsuchi_app

from kadan.api.config import ServiceError
from kadan.api.config import Settings as KadanSettings
from kadan.api.pydantic_models.work import (
    WorkProjectCreate,
    WorkSettingsUpdate,
    WorkThreadCreate,
)
from kadan.api.services import LocalServices
from kadan.api.tests.work_fixtures import register_work_host
from kadan.work.client import WorkClient
from kadan.work.contract import (
    HarnessAdapter,
    HarnessAuthStatus,
    HarnessAvailability,
    HarnessModelInfo,
    HarnessSession,
    NormalizedEvent,
    SessionConfig,
)
from kadan.work.orchestrator import OrchestratorCaller, WorkOrchestrator
from kadan.work.registry import HarnessRegistry
from kadan.work.runner import WorkRunner


class FakeSession(HarnessSession):
    def __init__(self, handler, *, session_id: str = "sess-1"):
        self._handler = handler
        self._sid = session_id
        self.answered = asyncio.Event()
        self.pending_response: dict | None = None

    @property
    def session_id(self) -> str | None:
        return self._sid

    async def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        async for ev in self._handler(self, prompt):
            yield ev

    async def interrupt(self) -> None:
        self.answered.set()

    async def respond_pending(self, request_id: str, response: dict) -> None:
        self.pending_response = response
        self.answered.set()

    async def close(self) -> None:
        pass


class FakeAdapter(HarnessAdapter):
    def __init__(
        self,
        harness_id: str,
        display_name: str,
        models: list[str],
        handler=None,
    ):
        self.harness_id = harness_id
        self.display_name = display_name
        self.description = f"Fake {display_name}"
        self._models = models
        self._handler = handler or self._default_handler
        self.opened: list[SessionConfig] = []

    @staticmethod
    async def _default_handler(
        session: FakeSession, prompt: str
    ) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id=session.session_id)
        reply = f"Done: {prompt[:60]}"
        yield NormalizedEvent(kind="text_delta", text=reply)
        yield NormalizedEvent(
            kind="turn_completed", text=reply, terminal_status="completed"
        )

    async def check_availability(self, services: LocalServices) -> HarnessAvailability:
        return HarnessAvailability(
            harness_id=self.harness_id,
            display_name=self.display_name,
            description=self.description,
            installed=True,
            binary_path=f"/usr/bin/{self.harness_id}",
            auth=HarnessAuthStatus(
                status="ready", login_method="local", message="Ready"
            ),
            models=[HarnessModelInfo(id=m, label=m) for m in self._models],
            default_model=self._models[0],
            supports_steer=True,
        )

    async def start_sign_in(self, services, payload=None) -> HarnessAuthStatus:
        return HarnessAuthStatus(status="ready", login_method="local", message="Ready")

    async def sign_out(self, services) -> HarnessAuthStatus:
        return HarnessAuthStatus(status="ready", login_method="local", message="Ready")

    async def open_session(
        self, config: SessionConfig, services: LocalServices
    ) -> HarnessSession:
        self.opened.append(config)
        return FakeSession(
            self._handler, session_id=f"{self.harness_id}-{config.thread_id}"
        )


@asynccontextmanager
async def _make_env(tmp_path: Path, adapters: list[HarnessAdapter]):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    transport = httpx.ASGITransport(app=tsuchi_app)
    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=transport, base_url="http://tsuchi") as client,
    ):
        services = LocalServices(client, KadanSettings(tsuchi_url="http://tsuchi"))
        services.work = WorkClient(services, registry=HarnessRegistry(adapters))
        machine_id = await register_work_host(services)
        project_dir = tmp_path / "repo"
        project_dir.mkdir(exist_ok=True)
        project = await services.work.create_project(
            WorkProjectCreate(
                title="Repo", root_path=str(project_dir), machine_id=machine_id
            )
        )
        yield services, machine_id, project


def test_orchestrator_cross_harness_delegation_permissions_and_depth(tmp_path):
    async def scenario():
        claude = FakeAdapter("claude", "Claude Code", ["claude-sonnet-4-6"])
        kadan = FakeAdapter(
            "kadan", "Kadan", ["qwen4-35b-q4-engram-q8", "inkling-2-mini-iq4-nl"]
        )
        async with _make_env(tmp_path, [claude, kadan]) as (
            services,
            machine_id,
            project,
        ):
            parent, parent_run = await services.work.create_thread(
                WorkThreadCreate(
                    project_id=project.id,
                    title="Main task",
                    harness="claude",
                    model="claude-sonnet-4-6",
                    model_options={"permission_mode": "ask"},
                    prompt="Run mixed helpers",
                )
            )
            orchestrator = WorkOrchestrator(services)
            caller = OrchestratorCaller(
                thread_id=parent.id,
                run_id=parent_run.id if parent_run else None,
                project_id=project.id,
                machine_id=machine_id,
                harness="claude",
                model="claude-sonnet-4-6",
                model_options={"permission_mode": "ask"},
                permission_mode="ask",
                depth=0,
            )

            caps = await orchestrator.list_capabilities(caller)
            assert caps["max_subagent_depth"] == 2
            assert caps["can_delegate"] is True
            assert {h["id"] for h in caps["harnesses"]} == {"claude", "kadan"}

            # Cross-harness spawn: Claude parent delegates to Kadan Qwen 4, attempting to escalate permission.
            qwen_child = await orchestrator.delegate_task(
                caller,
                title="Qwen greeter",
                task="Say hello",
                role="research",
                harness="kadan",
                model="qwen4-35b-q4-engram-q8",
                model_options={"permission_mode": "full_auto"},
            )
            assert qwen_child["harness"] == "kadan"
            assert qwen_child["model"] == "qwen4-35b-q4-engram-q8"
            assert qwen_child["depth"] == 1
            child_thread = await services.work.get_thread(UUID(qwen_child["thread_id"]))
            assert child_thread.parent_thread_id == parent.id
            # Permission must be clamped to parent's "ask" mode.
            assert child_thread.model_options["permission_mode"] == "ask"

            # Default inheritance: omitting harness/model inherits Claude + model + ask.
            inherited = await orchestrator.delegate_task(
                caller,
                title="Claude reviewer",
                task="Review code",
                role="review",
            )
            assert inherited["harness"] == "claude"
            assert inherited["model"] == "claude-sonnet-4-6"

            # Depth enforcement: depth 2 cannot delegate when max_subagent_depth=2.
            deep_caller = OrchestratorCaller(
                thread_id=child_thread.id,
                run_id=None,
                project_id=project.id,
                machine_id=machine_id,
                harness="kadan",
                model="qwen4-35b-q4-engram-q8",
                permission_mode="ask",
                depth=2,
            )
            with pytest.raises(ServiceError) as exc_info:
                await orchestrator.delegate_task(
                    deep_caller, title="Too deep", task="Should fail"
                )
            assert exc_info.value.code == "max_subagent_depth_exceeded"

            # Raising max_subagent_depth in settings immediately unlocks deeper nesting.
            await services.work.update_settings(
                WorkSettingsUpdate(max_subagent_depth=3)
            )
            nested = await orchestrator.delegate_task(
                deep_caller, title="Depth 3 worker", task="Allowed now"
            )
            assert nested["depth"] == 3

            # Thread detail returns children on parent and ancestors on nested child.
            parent_detail = await services.work.get_thread_detail(parent.id)
            assert {c.id for c in parent_detail.children} == {
                UUID(qwen_child["thread_id"]),
                UUID(inherited["thread_id"]),
            }
            nested_detail = await services.work.get_thread_detail(
                UUID(nested["thread_id"])
            )
            assert [a.id for a in nested_detail.ancestors] == [
                parent.id,
                child_thread.id,
            ]

            # Cancel cascades to nested descendants.
            cancelled = await orchestrator.cancel_task(
                caller, task_id=qwen_child["task_id"]
            )
            assert cancelled["status"] == "cancelled"
            nested_after = await services.work.get_thread(UUID(nested["thread_id"]))
            assert nested_after.run_status == "cancelled"

    asyncio.run(scenario())


def test_runner_coalesces_sibling_completions_and_routes_questions_to_parent(
    tmp_path, monkeypatch
):
    import kadan.work.runner as runner_mod

    monkeypatch.setattr(runner_mod, "PENDING_POLL_SECONDS", 0.01)

    async def scenario():
        parent_prompts: list[str] = []
        child_release = asyncio.Event()
        child_answers: list[dict] = []

        async def parent_handler(
            session: FakeSession, prompt: str
        ) -> AsyncIterator[NormalizedEvent]:
            parent_prompts.append(prompt)
            yield NormalizedEvent(kind="session_started", session_id=session.session_id)
            yield NormalizedEvent(
                kind="turn_completed",
                text=f"Parent saw: {prompt[:40]}",
                terminal_status="completed",
            )

        async def child_handler(
            session: FakeSession, prompt: str
        ) -> AsyncIterator[NormalizedEvent]:
            yield NormalizedEvent(kind="session_started", session_id=session.session_id)
            if "ask first" in prompt:
                yield NormalizedEvent(
                    kind="pending_question",
                    request_id="q-1",
                    title="Scope check",
                    text="Which file should I inspect?",
                )
                await session.answered.wait()
                assert session.pending_response is not None
                child_answers.append(session.pending_response)
                reply = f"Used answer: {session.pending_response.get('answer')}"
            else:
                await child_release.wait()
                reply = f"Hello from {prompt}"
            yield NormalizedEvent(kind="text_delta", text=reply)
            yield NormalizedEvent(
                kind="turn_completed", text=reply, terminal_status="completed"
            )

        claude = FakeAdapter(
            "claude", "Claude Code", ["claude-sonnet-4-6"], handler=parent_handler
        )
        kadan = FakeAdapter(
            "kadan", "Kadan", ["qwen4-35b-q4-engram-q8"], handler=child_handler
        )
        async with _make_env(tmp_path, [claude, kadan]) as (
            services,
            machine_id,
            project,
        ):
            runner = WorkRunner(services, machine_id=machine_id)
            try:
                parent, parent_run = await services.work.create_thread(
                    WorkThreadCreate(
                        project_id=project.id,
                        title="Parent coordinator",
                        harness="claude",
                        prompt="Start",
                    )
                )
                # Complete parent's first turn.
                await runner.reconcile_once()
                parent_active = runner._active[parent.id]
                assert parent_active.task is not None
                await asyncio.wait_for(parent_active.task, timeout=3.0)
                assert (
                    await services.work.get_thread(parent.id)
                ).run_status == "completed"

                orchestrator = WorkOrchestrator(services)
                caller = OrchestratorCaller(
                    thread_id=parent.id,
                    run_id=parent_run.id if parent_run else None,
                    project_id=project.id,
                    machine_id=machine_id,
                    harness="claude",
                    model="claude-sonnet-4-6",
                    permission_mode="full_auto",
                    depth=0,
                )
                c1 = await orchestrator.delegate_task(
                    caller, title="Questioner", task="Please ask first", harness="kadan"
                )
                c2 = await orchestrator.delegate_task(
                    caller, title="Worker 2", task="Worker two", harness="kadan"
                )

                # One reconcile tick claims BOTH children in parallel.
                c1_waiting = asyncio.Event()
                orig_json_request = services.json_request

                async def track_c1_waiting(service, method, path, **kwargs):
                    result = await orig_json_request(service, method, path, **kwargs)
                    payload = kwargs.get("json")
                    if (
                        method == "PUT"
                        and path == f"/api/work/runs/{c1['run_id']}"
                        and isinstance(payload, dict)
                        and payload.get("status") == "waiting"
                    ):
                        c1_waiting.set()
                    return result

                services.json_request = track_c1_waiting  # type: ignore[method-assign]
                try:
                    await runner.reconcile_once()
                    # Wait for c1 to pause on its question and wake the parent immediately.
                    await asyncio.wait_for(c1_waiting.wait(), timeout=3.0)
                finally:
                    services.json_request = orig_json_request  # type: ignore[method-assign]
                c1_thread = await services.work.get_thread(UUID(c1["thread_id"]))
                assert c1_thread.run_status == "waiting"

                # Reconcile so parent runs the question wakeup turn.
                await runner.reconcile_once()
                parent_q_active = runner._active[parent.id]
                assert parent_q_active.task is not None
                await asyncio.wait_for(parent_q_active.task, timeout=3.0)
                assert any("Which file should I inspect?" in p for p in parent_prompts)

                # Parent answers the paused child via message_task.
                ans = await orchestrator.message_task(
                    caller, task_id=c1["task_id"], message="Inspect README.md"
                )
                assert ans["action"] == "answered_question"

                # Await c1's full task (including wakeup check) while c2 is still running.
                c1_tid = UUID(c1["thread_id"])
                c1_active = runner._active[c1_tid]
                assert c1_active.task is not None
                await asyncio.wait_for(c1_active.task, timeout=3.0)
                assert (
                    await services.work.get_thread(c1_tid)
                ).run_status == "completed"
                assert child_answers == [{"answer": "Inspect README.md"}]
                parent_runs_mid = await services.json_request(
                    "Tsuchi", "GET", f"/api/work/threads/{parent.id}/runs"
                )
                mid_completion_wakeups = [
                    r
                    for r in parent_runs_mid
                    if str(r.get("prompt") or "").startswith(
                        ("Subagent update:", "Subagent updates (")
                    )
                ]
                assert mid_completion_wakeups == []

                # Now release c2 -> both siblings settled -> ONE coalesced wakeup queued on parent!
                c2_tid = UUID(c2["thread_id"])
                c2_active = runner._active[c2_tid]
                assert c2_active.task is not None
                child_release.set()
                await asyncio.wait_for(c2_active.task, timeout=3.0)
                assert (
                    await services.work.get_thread(c2_tid)
                ).run_status == "completed"

                parent_runs_after = await services.json_request(
                    "Tsuchi", "GET", f"/api/work/threads/{parent.id}/runs"
                )
                completion_wakeups = [
                    r
                    for r in parent_runs_after
                    if str(r.get("prompt") or "").startswith(
                        ("Subagent update:", "Subagent updates (")
                    )
                ]
                assert len(completion_wakeups) == 1
                assert (
                    "Subagent updates (2 completed):" in completion_wakeups[0]["prompt"]
                )

                await runner.reconcile_once()
                parent_done_active = runner._active[parent.id]
                assert parent_done_active.task is not None
                await asyncio.wait_for(parent_done_active.task, timeout=3.0)

                wakeup_turns = [
                    p
                    for p in parent_prompts
                    if p.startswith(("Subagent update:", "Subagent updates ("))
                ]
                assert len(wakeup_turns) == 1
                assert "Subagent updates (2 completed):" in wakeup_turns[0]
                assert "Used answer: Inspect README.md" in wakeup_turns[0]
                assert "Hello from Worker two" in wakeup_turns[0]

                # Parent's activity tags the wakeup user_message with source="subagent_wakeup".
                parent_activity = await services.work.list_activity(parent.id)
                sources = [
                    item.data.get("source")
                    for item in parent_activity
                    if item.kind == "user_message" and item.data.get("source")
                ]
                assert "subagent_question" in sources
                assert "subagent_wakeup" in sources
            finally:
                await runner.close()

    asyncio.run(scenario())


def test_mcp_bridge_and_stdio_shim_roundtrip_and_auth(tmp_path, monkeypatch):
    import io
    import json
    import sys
    import urllib.error
    import urllib.request
    from types import SimpleNamespace

    from kadan.work import mcp_stdio
    from kadan.work.mcp_bridge import WorkMcpBridge, build_stdio_mcp_spec

    class _MemoryWriter:
        def __init__(self) -> None:
            self.buffer = bytearray()

        def write(self, data: bytes) -> None:
            self.buffer.extend(data)

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    async def send_http(
        bridge: WorkMcpBridge,
        payload: dict,
        *,
        token: str,
        path: str = "/mcp",
    ) -> tuple[int, bytes]:
        raw = json.dumps(payload).encode("utf-8")
        reader = asyncio.StreamReader()
        reader.feed_data(
            (
                f"POST {path} HTTP/1.1\r\n"
                f"Authorization: Bearer {token}\r\n"
                f"Content-Length: {len(raw)}\r\n"
                "\r\n"
            ).encode("latin1")
            + raw
        )
        reader.feed_eof()
        writer = _MemoryWriter()
        await bridge._handle_connection(reader, writer)  # type: ignore[arg-type]
        head, _, body = bytes(writer.buffer).partition(b"\r\n\r\n")
        status_code = int(head.split(b" ", 2)[1])
        return status_code, body

    async def scenario():
        claude = FakeAdapter("claude", "Claude Code", ["claude-sonnet-4-6"])
        kadan = FakeAdapter(
            "kadan", "Kadan", ["qwen4-35b-q4-engram-q8", "inkling-2-mini-iq4-nl"]
        )
        async with _make_env(tmp_path, [claude, kadan]) as (
            services,
            machine_id,
            project,
        ):
            parent, parent_run = await services.work.create_thread(
                WorkThreadCreate(
                    project_id=project.id,
                    title="MCP parent",
                    harness="claude",
                    prompt="Go",
                )
            )

            class _FakeSocket:
                def getsockname(self) -> tuple[str, int]:
                    return ("127.0.0.1", 45123)

            class _FakeServer:
                def __init__(self) -> None:
                    self.sockets = [_FakeSocket()]
                    self.closed = False

                def close(self) -> None:
                    self.closed = True

                async def wait_closed(self) -> None:
                    return None

            fake_server = _FakeServer()

            async def fake_start_server(cb, *, host: str, port: int):
                assert host == "127.0.0.1" and port == 0
                assert cb == bridge._handle_connection
                return fake_server

            monkeypatch.setattr(asyncio, "start_server", fake_start_server)

            bridge = WorkMcpBridge(services)
            caller = OrchestratorCaller(
                thread_id=parent.id,
                run_id=parent_run.id if parent_run else None,
                project_id=project.id,
                machine_id=machine_id,
                harness="claude",
                model="claude-sonnet-4-6",
                permission_mode="full_auto",
                depth=0,
            )
            url, token = await bridge.register_caller(caller)
            assert url == "http://127.0.0.1:45123/mcp"
            assert token
            spec = build_stdio_mcp_spec(url, token)
            assert spec["args"] == ["-m", "kadan.work.mcp_stdio"]
            assert spec["env"]["KADAN_WORK_MCP_URL"] == url
            assert spec["env"]["KADAN_WORK_MCP_TOKEN"] == token

            # Invalid token is rejected with HTTP 401.
            denied_status, _ = await send_http(
                bridge,
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                token="wrong-token",
            )
            assert denied_status == 401

            # Exercise JSON-RPC methods through the bridge HTTP connection handler.
            status, init_body = await send_http(
                bridge,
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                token=token,
            )
            assert status == 200
            init = json.loads(init_body.decode("utf-8"))
            assert init["result"]["serverInfo"]["name"] == "kadan_work"

            status, listed_body = await send_http(
                bridge,
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                token=token,
            )
            assert status == 200
            listed = json.loads(listed_body.decode("utf-8"))
            assert [t["name"] for t in listed["result"]["tools"]] == [
                "list_capabilities",
                "delegate_task",
                "task_status",
                "message_task",
                "cancel_task",
            ]

            delegate_req = {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "delegate_task",
                    "arguments": {
                        "title": "Inkling greeter",
                        "task": "Say hi",
                        "role": "research",
                        "harness": "kadan",
                        "model": "inkling-2-mini-iq4-nl",
                    },
                },
            }
            status, delegated_body = await send_http(bridge, delegate_req, token=token)
            assert status == 200
            delegated = json.loads(delegated_body.decode("utf-8"))
            assert delegated["result"]["isError"] is False
            created_payload = json.loads(delegated["result"]["content"][0]["text"])
            assert created_payload["harness"] == "kadan"
            assert created_payload["model"] == "inkling-2-mini-iq4-nl"

            # Revoking token denies subsequent requests.
            bridge.unregister_token(token)
            revoked_status, _ = await send_http(
                bridge,
                {"jsonrpc": "2.0", "id": 4, "method": "tools/list"},
                token=token,
            )
            assert revoked_status == 401
            await bridge.close()
            assert fake_server.closed is True
            return url, token, init_body, listed_body, delegated_body

    bridge_url, bridge_token, init_body, listed_body, delegated_body = asyncio.run(
        scenario()
    )

    # Exercise the stdlib stdio shim in-process for both newline and Content-Length framing.
    responses = [init_body, listed_body, delegated_body]
    seen_requests: list[tuple[str, str, str, str, bytes]] = []

    class _FakeResponse:
        def __init__(self, status: int, body: bytes) -> None:
            self.status = status
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            return None

    class _FakeOpener:
        def open(self, req: urllib.request.Request, timeout: int = 600):
            seen_requests.append(
                (
                    req.full_url,
                    req.get_method(),
                    req.get_header("Content-type") or "",
                    req.get_header("Authorization") or "",
                    req.data if isinstance(req.data, bytes) else b"",
                )
            )
            if not responses:
                raise urllib.error.HTTPError(
                    req.full_url,
                    401,
                    "Unauthorized",
                    {},
                    io.BytesIO(b'{"error":"Unauthorized"}'),
                )
            return _FakeResponse(200, responses.pop(0))

    init_payload = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    ).encode("utf-8")
    lsp_payload = json.dumps(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    ).encode("utf-8")
    delegate_payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "delegate_task",
                "arguments": {
                    "title": "Inkling greeter",
                    "task": "Say hi",
                    "role": "research",
                    "harness": "kadan",
                    "model": "inkling-2-mini-iq4-nl",
                },
            },
        }
    ).encode("utf-8")
    stdin_bytes = (
        init_payload
        + b"\n"
        + f"Content-Length: {len(lsp_payload)}\r\n\r\n".encode("ascii")
        + lsp_payload
        + delegate_payload
        + b"\n"
    )
    stdout_buf = io.BytesIO()
    monkeypatch.setenv("KADAN_WORK_MCP_URL", bridge_url)
    monkeypatch.setenv("KADAN_WORK_MCP_TOKEN", bridge_token)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(stdin_bytes)))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(buffer=stdout_buf))
    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *_args, **_kwargs: _FakeOpener()
    )

    assert mcp_stdio.main() == 0
    assert seen_requests == [
        (
            bridge_url,
            "POST",
            "application/json",
            f"Bearer {bridge_token}",
            init_payload,
        ),
        (
            bridge_url,
            "POST",
            "application/json",
            f"Bearer {bridge_token}",
            lsp_payload,
        ),
        (
            bridge_url,
            "POST",
            "application/json",
            f"Bearer {bridge_token}",
            delegate_payload,
        ),
    ]
    out = io.BytesIO(stdout_buf.getvalue())
    first_raw, first_lsp = mcp_stdio._read_message(out)
    second_raw, second_lsp = mcp_stdio._read_message(out)
    third_raw, third_lsp = mcp_stdio._read_message(out)
    assert first_raw == init_body and first_lsp is False
    assert second_raw == listed_body and second_lsp is True
    assert third_raw == delegated_body and third_lsp is False


def test_external_adapters_inject_kadan_mcp_and_preference_prompt(tmp_path):
    async def scenario():
        import json
        from uuid import uuid4

        from kadan.work.claude_adapter import ClaudeHarnessSession
        from kadan.work.codex_adapter import CodexHarnessSession

        cfg_pref_on = SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            mcp_url="http://127.0.0.1:45123/mcp",
            mcp_token="tok-secret",
            prefer_kadan_subagents=True,
        )
        claude_session = ClaudeHarnessSession(cfg_pref_on, binary="claude")
        try:
            cmd, _env = claude_session._build_command()
            assert "--mcp-config" in cmd
            cfg_path = Path(cmd[cmd.index("--mcp-config") + 1])
            mcp_json = json.loads(cfg_path.read_text(encoding="utf-8"))
            assert mcp_json["mcpServers"]["kadan_work"]["args"] == [
                "-m",
                "kadan.work.mcp_stdio",
            ]
            assert (
                mcp_json["mcpServers"]["kadan_work"]["env"]["KADAN_WORK_MCP_TOKEN"]
                == "tok-secret"
            )
            assert "--append-system-prompt" in cmd
        finally:
            await claude_session.close()
            assert not cfg_path.exists()

        cfg_pref_off = SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            mcp_url="http://127.0.0.1:45123/mcp",
            mcp_token="tok-secret",
            prefer_kadan_subagents=False,
        )
        claude_no_pref = ClaudeHarnessSession(cfg_pref_off, binary="claude")
        try:
            cmd_off, _ = claude_no_pref._build_command()
            assert "--mcp-config" in cmd_off
            assert "--append-system-prompt" not in cmd_off
        finally:
            await claude_no_pref.close()

        # Verify Codex passes MCP server via -c overrides and keeps token in env, not argv.
        captured_codex: dict = {}

        async def fake_factory(cmd, cwd, env):
            captured_codex["cmd"] = list(cmd)
            captured_codex["env"] = dict(env)
            raise RuntimeError("stop-after-capture")

        codex_session = CodexHarnessSession(
            cfg_pref_on, binary="codex", process_factory=fake_factory
        )
        with pytest.raises(RuntimeError, match="stop-after-capture"):
            await codex_session._ensure_started()
        assert any(
            "mcp_servers.kadan_work.command=" in arg for arg in captured_codex["cmd"]
        )
        assert all("tok-secret" not in arg for arg in captured_codex["cmd"])
        assert captured_codex["env"]["KADAN_WORK_MCP_TOKEN"] == "tok-secret"

    asyncio.run(scenario())

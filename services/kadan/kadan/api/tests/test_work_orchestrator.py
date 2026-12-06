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
    tmp_path,
):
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
                for _ in range(40):
                    if (
                        await services.work.get_thread(parent.id)
                    ).run_status == "completed":
                        break
                    await asyncio.sleep(0.05)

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
                await runner.reconcile_once()

                # Wait for c1 to pause on its question and wake the parent immediately.
                for _ in range(60):
                    c1_thread = await services.work.get_thread(UUID(c1["thread_id"]))
                    if c1_thread.run_status == "waiting":
                        break
                    await asyncio.sleep(0.05)
                assert c1_thread.run_status == "waiting"

                # Reconcile so parent runs the question wakeup turn.
                await runner.reconcile_once()
                for _ in range(60):
                    if any("Which file should I inspect?" in p for p in parent_prompts):
                        break
                    await asyncio.sleep(0.05)
                assert any("Which file should I inspect?" in p for p in parent_prompts)

                # Parent answers the paused child via message_task.
                ans = await orchestrator.message_task(
                    caller, task_id=c1["task_id"], message="Inspect README.md"
                )
                assert ans["action"] == "answered_question"

                # Wait for c1 to complete while c2 is STILL running — parent must NOT wake yet.
                for _ in range(60):
                    if (
                        await services.work.get_thread(UUID(c1["thread_id"]))
                    ).run_status == "completed":
                        break
                    await asyncio.sleep(0.05)
                assert child_answers == [{"answer": "Inspect README.md"}]
                assert not any("Subagent updates" in p for p in parent_prompts)

                # Now release c2 -> both siblings settled -> ONE coalesced wakeup queued on parent!
                child_release.set()
                for _ in range(60):
                    if (
                        await services.work.get_thread(UUID(c2["thread_id"]))
                    ).run_status == "completed":
                        break
                    await asyncio.sleep(0.05)

                await runner.reconcile_once()
                for _ in range(60):
                    if any(
                        "Subagent updates (2 completed):" in p for p in parent_prompts
                    ):
                        break
                    await asyncio.sleep(0.05)

                wakeup_turns = [
                    p for p in parent_prompts if "Subagent updates (2 completed):" in p
                ]
                assert len(wakeup_turns) == 1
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


def test_mcp_bridge_and_stdio_shim_roundtrip_and_auth(tmp_path):
    async def scenario():
        import json
        import os

        from kadan.work.mcp_bridge import WorkMcpBridge, build_stdio_mcp_spec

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
            bridge = WorkMcpBridge(services)
            try:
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
                spec = build_stdio_mcp_spec(url, token)

                # Invalid token is rejected with HTTP 401.
                async with httpx.AsyncClient() as http:
                    denied = await http.post(
                        url,
                        headers={"Authorization": "Bearer wrong-token"},
                        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    )
                    assert denied.status_code == 401

                # Spawn the actual stdlib stdio MCP shim and speak JSON-RPC over stdin/stdout.
                proc_env = {**os.environ, **spec["env"]}
                proc = await asyncio.create_subprocess_exec(
                    spec["command"],
                    *spec["args"],
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=proc_env,
                )
                assert proc.stdin and proc.stdout

                async def rpc_call(payload: dict) -> dict:
                    assert proc.stdin and proc.stdout
                    proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
                    await proc.stdin.drain()
                    line = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
                    return json.loads(line.decode("utf-8"))

                init = await rpc_call(
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
                )
                assert init["result"]["serverInfo"]["name"] == "kadan_work"

                listed = await rpc_call(
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
                )
                names = [t["name"] for t in listed["result"]["tools"]]
                assert names == [
                    "list_capabilities",
                    "delegate_task",
                    "task_status",
                    "message_task",
                    "cancel_task",
                ]

                delegated = await rpc_call(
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
                )
                assert delegated["result"]["isError"] is False
                created_payload = json.loads(delegated["result"]["content"][0]["text"])
                assert created_payload["harness"] == "kadan"
                assert created_payload["model"] == "inkling-2-mini-iq4-nl"

                proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=10.0)

                # Revoking token denies subsequent requests.
                bridge.unregister_token(token)
                async with httpx.AsyncClient() as http:
                    revoked = await http.post(
                        url,
                        headers={"Authorization": f"Bearer {token}"},
                        json={"jsonrpc": "2.0", "id": 4, "method": "tools/list"},
                    )
                    assert revoked.status_code == 401
            finally:
                await bridge.close()

    asyncio.run(scenario())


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

        class _DummyTransport:
            async def write_json(self, obj):
                pass

            async def readline(self):
                return b""

            async def close(self):
                pass

            async def error_summary(self):
                return ""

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

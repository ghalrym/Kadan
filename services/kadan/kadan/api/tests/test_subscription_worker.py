"""Unit tests for the subscription LLM worker shim, MCP suspend-resume, and Kadan status."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
import pytest

from kadan.api.config import Settings
from kadan.api.services import LocalServices
from kadan.work.acp_client import AcpHarnessSession
from kadan.work.claude_adapter import ClaudeHarnessSession
from kadan.work.codex_adapter import CodexHarnessSession
from kadan.work.contract import (
    HarnessAdapter,
    HarnessAuthStatus,
    HarnessAvailability,
    HarnessModelInfo,
    HarnessSession,
    NormalizedEvent,
    SessionConfig,
)
from kadan.work.inkling_adapter import KadanHarnessAdapter
from kadan.work.subscription_worker import (
    DynamicToolMcpBridge,
    SubscriptionWorkerClient,
    SubscriptionWorkerEngine,
    SubscriptionWorkerError,
    _main_async,
)


async def _mcp_post(url: str, token: str, payload: dict[str, Any]) -> httpx.Response:
    async with httpx.AsyncClient() as client:
        return await client.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            timeout=10.0,
        )


class _ScriptedHarnessSession(HarnessSession):
    """Fake harness session that exercises DynamicToolMcpBridge directly (no inference)."""

    def __init__(
        self,
        config: SessionConfig,
        *,
        script: Any,
        supports_images: bool = True,
    ):
        self.config = config
        self._script = script
        self.supports_images = supports_images
        self.turns: list[tuple[str, Sequence[str] | None]] = []
        self.closed = False
        self._sid = f"fake-{uuid4().hex[:8]}"

    @property
    def session_id(self) -> str | None:
        return self._sid

    async def start_turn(
        self, prompt: str, images: Sequence[str] | None = None
    ) -> AsyncIterator[NormalizedEvent]:
        self.turns.append((prompt, images))
        async for ev in self._script(self, prompt, images):
            yield ev

    async def interrupt(self) -> None:
        return None

    async def respond_pending(self, request_id: str, response: dict[str, Any]) -> None:
        return None

    async def close(self) -> None:
        self.closed = True


class _FakeAdapter(HarnessAdapter):
    def __init__(
        self,
        harness_id: str,
        display_name: str,
        script: Any,
        *,
        supports_images: bool = True,
        installed: bool = True,
        ready: bool = True,
    ):
        self.harness_id = harness_id
        self.display_name = display_name
        self.description = display_name
        self._script = script
        self._supports_images = supports_images
        self._installed = installed
        self._ready = ready
        self.opened: list[_ScriptedHarnessSession] = []

    async def check_availability(self, services: LocalServices) -> HarnessAvailability:
        return HarnessAvailability(
            harness_id=self.harness_id,
            display_name=self.display_name,
            description=self.description,
            installed=self._installed,
            binary_path=f"/usr/bin/{self.harness_id}" if self._installed else None,
            auth=HarnessAuthStatus(
                status="ready" if self._ready else "sign_in_required",
                account_label=f"{self.display_name} account" if self._ready else None,
                message="Connected." if self._ready else "Sign in to connect.",
            ),
            models=[
                HarnessModelInfo(
                    id=f"{self.harness_id}-default",
                    label=f"{self.display_name} Default",
                    options={"effort": ["low", "medium", "high"]},
                )
            ],
            default_model=f"{self.harness_id}-default",
            supports_images=self._supports_images,
        )

    async def start_sign_in(self, services: LocalServices, payload=None):
        raise NotImplementedError

    async def sign_out(self, services: LocalServices):
        raise NotImplementedError

    async def open_session(
        self, config: SessionConfig, services: LocalServices
    ) -> HarnessSession:
        session = _ScriptedHarnessSession(
            config,
            script=self._script,
            supports_images=self._supports_images,
        )
        self.opened.append(session)
        return session


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "Search the user's saved memories.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]


@pytest.mark.anyio
async def test_dynamic_mcp_bridge_lists_tools_and_suspends_tool_call():
    bridge = DynamicToolMcpBridge(SAMPLE_TOOLS)
    await bridge.start()
    try:
        unauth = await _mcp_post(
            bridge.url,
            "wrong-token",
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert unauth.status_code == 401

        listed = await _mcp_post(
            bridge.url,
            bridge.token,
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert listed.status_code == 200
        names = [t["name"] for t in listed.json()["result"]["tools"]]
        assert names == ["search_memory", "get_weather"]

        call_task = asyncio.create_task(
            _mcp_post(
                bridge.url,
                bridge.token,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "search_memory",
                        "arguments": {"query": "coffee"},
                    },
                },
            )
        )
        pending = await asyncio.wait_for(bridge.pending_queue.get(), timeout=5.0)
        assert pending.name == "search_memory"
        assert pending.arguments == {"query": "coffee"}
        assert not call_task.done()

        pending.future.set_result(("Likes oat lattes.", False))
        resp = await asyncio.wait_for(call_task, timeout=5.0)
        assert resp.status_code == 200
        assert resp.json()["result"] == {
            "content": [{"type": "text", "text": "Likes oat lattes."}],
            "isError": False,
        }
    finally:
        await bridge.close()


@pytest.mark.anyio
async def test_subscription_engine_suspend_resume_and_warm_continuation():
    async def script(session: _ScriptedHarnessSession, prompt: str, _images):
        if len(session.turns) == 1:
            resp = await _mcp_post(
                session.config.mcp_url or "",
                session.config.mcp_token or "",
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "search_memory", "arguments": {"query": "tea"}},
                },
            )
            tool_text = resp.json()["result"]["content"][0]["text"]
            reply = f"You love {tool_text}"
            yield NormalizedEvent(kind="text_delta", text=reply)
            yield NormalizedEvent(
                kind="turn_completed", text=reply, terminal_status="completed"
            )
        else:
            reply = f"Follow-up acknowledged: {prompt}"
            yield NormalizedEvent(kind="text_delta", text=reply)
            yield NormalizedEvent(
                kind="turn_completed", text=reply, terminal_status="completed"
            )

    adapter = _FakeAdapter("claude", "Claude Code", script)
    async with httpx.AsyncClient() as http_client:
        services = LocalServices(http_client, Settings())
        engine = SubscriptionWorkerEngine(services, adapters={"claude": adapter})
        backend = {
            "mode": "subscription",
            "subscription": {"provider": "claude", "model": "claude-default"},
        }

        try:
            # Step 1: triggers MCP tool call -> returns finish_reason="tool_calls".
            messages_step1 = [
                {"role": "system", "content": "You are a friendly pet."},
                {"role": "user", "content": "What tea do I like?"},
            ]
            res1 = await engine.execute_chat(
                {
                    "messages": messages_step1,
                    "tools": SAMPLE_TOOLS,
                    "conversation_id": "conv-1",
                    "chat_backend": backend,
                }
            )
            assert res1["finish_reason"] == "tool_calls"
            assert len(res1["tool_calls"]) == 1
            call = res1["tool_calls"][0]
            assert call["function"]["name"] == "search_memory"
            assert json.loads(call["function"]["arguments"]) == {"query": "tea"}
            assert len(adapter.opened) == 1

            # Step 2: Kadan runner supplies ToolMessage -> resumes SAME CLI session!
            messages_step2 = [
                *messages_step1,
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": "search_memory",
                    "content": "jasmine green tea",
                },
            ]
            deltas: list[str] = []

            async def collect(chunk: str) -> None:
                deltas.append(chunk)

            res2 = await engine.execute_chat(
                {
                    "messages": messages_step2,
                    "tools": SAMPLE_TOOLS,
                    "conversation_id": "conv-1",
                    "chat_backend": backend,
                },
                on_text_delta=collect,
            )
            assert res2["finish_reason"] == "stop"
            assert res2["text"] == "You love jasmine green tea"
            assert "".join(deltas) == "You love jasmine green tea"
            assert len(adapter.opened) == 1

            # Step 3: Warm multi-turn continuation reuses the same session.
            messages_step3 = [
                *messages_step2,
                {"role": "assistant", "content": res2["text"]},
                {"role": "user", "content": "Thanks!"},
            ]
            res3 = await engine.execute_chat(
                {
                    "messages": messages_step3,
                    "tools": SAMPLE_TOOLS,
                    "conversation_id": "conv-1",
                    "chat_backend": backend,
                }
            )
            assert res3["finish_reason"] == "stop"
            assert res3["text"] == "Follow-up acknowledged: Thanks!"
            assert len(adapter.opened) == 1
            assert len(adapter.opened[0].turns) == 2

            # Step 4: Prefix divergence (e.g. compaction) closes old session and opens a fresh one.
            compacted_messages = [
                {"role": "system", "content": "You are a friendly pet."},
                {"role": "user", "content": "Fresh compacted conversation."},
            ]
            res4 = await engine.execute_chat(
                {
                    "messages": compacted_messages,
                    "tools": SAMPLE_TOOLS,
                    "conversation_id": "conv-1",
                    "chat_backend": backend,
                }
            )
            assert res4["finish_reason"] == "tool_calls"
            assert len(adapter.opened) == 2
            assert adapter.opened[0].closed is True
        finally:
            await engine.close_all()


@pytest.mark.anyio
async def test_subscription_engine_queues_parallel_mcp_calls_one_per_step():
    async def script(session: _ScriptedHarnessSession, _prompt: str, _images):
        r1, r2 = await asyncio.gather(
            _mcp_post(
                session.config.mcp_url or "",
                session.config.mcp_token or "",
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "search_memory", "arguments": {"query": "city"}},
                },
            ),
            _mcp_post(
                session.config.mcp_url or "",
                session.config.mcp_token or "",
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "get_weather", "arguments": {"city": "NYC"}},
                },
            ),
        )
        t1 = r1.json()["result"]["content"][0]["text"]
        t2 = r2.json()["result"]["content"][0]["text"]
        final = f"{t1} | {t2}"
        yield NormalizedEvent(kind="text_delta", text=final)
        yield NormalizedEvent(
            kind="turn_completed", text=final, terminal_status="completed"
        )

    adapter = _FakeAdapter("codex", "Codex", script)
    async with httpx.AsyncClient() as http_client:
        services = LocalServices(http_client, Settings())
        engine = SubscriptionWorkerEngine(services, adapters={"codex": adapter})
        backend = {"mode": "subscription", "subscription": {"provider": "codex"}}

        try:
            msgs = [{"role": "user", "content": "Check my city and weather"}]
            step1 = await engine.execute_chat(
                {
                    "messages": msgs,
                    "tools": SAMPLE_TOOLS,
                    "conversation_id": "conv-par",
                    "chat_backend": backend,
                }
            )
            assert step1["finish_reason"] == "tool_calls"
            assert len(step1["tool_calls"]) == 1
            c1 = step1["tool_calls"][0]

            msgs = [
                *msgs,
                {"role": "assistant", "content": "", "tool_calls": [c1]},
                {
                    "role": "tool",
                    "tool_call_id": c1["id"],
                    "name": c1["function"]["name"],
                    "content": "first-result",
                },
            ]
            step2 = await engine.execute_chat(
                {
                    "messages": msgs,
                    "tools": SAMPLE_TOOLS,
                    "conversation_id": "conv-par",
                    "chat_backend": backend,
                }
            )
            assert step2["finish_reason"] == "tool_calls"
            assert len(step2["tool_calls"]) == 1
            c2 = step2["tool_calls"][0]
            assert c2["id"] != c1["id"]

            msgs = [
                *msgs,
                {"role": "assistant", "content": "", "tool_calls": [c2]},
                {
                    "role": "tool",
                    "tool_call_id": c2["id"],
                    "name": c2["function"]["name"],
                    "content": "second-result",
                },
            ]
            step3 = await engine.execute_chat(
                {
                    "messages": msgs,
                    "tools": SAMPLE_TOOLS,
                    "conversation_id": "conv-par",
                    "chat_backend": backend,
                }
            )
            assert step3["finish_reason"] == "stop"
            assert set(step3["text"].split(" | ")) == {"first-result", "second-result"}
            assert len(adapter.opened) == 1
        finally:
            await engine.close_all()


@pytest.mark.anyio
async def test_subscription_engine_rejects_images_on_text_only_harness_and_handles_stateless():
    async def script(_session, prompt: str, _images):
        yield NormalizedEvent(
            kind="turn_completed",
            text=f"Summary: {prompt}",
            terminal_status="completed",
        )

    adapter = _FakeAdapter("grok", "Grok", script, supports_images=False)
    async with httpx.AsyncClient() as http_client:
        services = LocalServices(http_client, Settings())
        engine = SubscriptionWorkerEngine(services, adapters={"grok": adapter})
        backend = {"mode": "subscription", "subscription": {"provider": "grok"}}

        try:
            # Image message fails cleanly with HTTP 400.
            with pytest.raises(SubscriptionWorkerError) as exc_info:
                await engine.execute_chat(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "What is this?"},
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": "data:image/png;base64,AAAA"
                                        },
                                    },
                                ],
                            }
                        ],
                        "conversation_id": "conv-img",
                        "chat_backend": backend,
                    }
                )
            assert exc_info.value.status_code == 400
            assert "does not support image attachments" in str(exc_info.value)

            # Stateless complete_text closes session immediately after completion.
            res = await engine.execute_chat(
                {
                    "messages": [{"role": "user", "content": "Summarize this"}],
                    "reuse_prefix": False,
                    "chat_backend": backend,
                }
            )
            assert res["text"] == "Summary: Summarize this"
            assert adapter.opened[-1].closed is True
        finally:
            await engine.close_all()


def test_claude_chat_mode_command_locks_down_builtin_tools_and_sets_system_prompt(
    tmp_path,
):
    cfg = SessionConfig(
        thread_id=uuid4(),
        working_dir=str(tmp_path),
        model="claude-sonnet-4-6",
        model_options={"effort": "medium"},
        mcp_url="http://127.0.0.1:9999/mcp",
        mcp_token="secret-tok",
        mcp_server_name="kadan_chat",
        system_prompt="You are Kadan the pet.",
        disable_builtin_tools=True,
    )
    sess = ClaudeHarnessSession(cfg, binary="/usr/bin/claude")
    try:
        cmd, _env = sess._build_command()
        assert "--tools" in cmd
        assert cmd[cmd.index("--tools") + 1] == ""
        assert "--system-prompt" in cmd
        assert cmd[cmd.index("--system-prompt") + 1] == "You are Kadan the pet."
        assert "--mcp-config" in cmd
        mcp_file = cmd[cmd.index("--mcp-config") + 1]
        with open(mcp_file, encoding="utf-8") as handle:
            data = json.loads(handle.read())
        assert "kadan_chat" in data["mcpServers"]
    finally:
        if sess._mcp_config_path and sess._mcp_config_path.exists():
            sess._mcp_config_path.unlink()


@pytest.mark.anyio
async def test_codex_and_acp_chat_mode_lockdown_behaviors(tmp_path):
    # Verify Codex sends read-only sandbox, untrusted approvalPolicy, developerInstructions,
    # auto-declines shell approvals, and auto-accepts kadan_chat MCP approvals.
    sent_codex: list[dict[str, Any]] = []
    codex_incoming: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    class _FakeTransport:
        def __init__(self, sent_sink, incoming_queue):
            self._sent = sent_sink
            self._incoming = incoming_queue

        async def write_json(self, obj: dict[str, Any]) -> None:
            self._sent.append(obj)
            method = obj.get("method")
            req_id = obj.get("id")
            if method == "initialize":
                await self._incoming.put(
                    {"id": req_id, "result": {"protocolVersion": 2}}
                )
            elif method == "thread/start":
                await self._incoming.put(
                    {"id": req_id, "result": {"thread": {"id": "t-1"}}}
                )
            elif method == "turn/start":
                await self._incoming.put(
                    {"id": req_id, "result": {"turn": {"id": "turn-1"}}}
                )
                # Ask for shell approval (should be declined) and MCP approval (should be accepted).
                await self._incoming.put(
                    {
                        "id": "srv-1",
                        "method": "item/commandExecution/requestApproval",
                        "params": {"command": "rm -rf /"},
                    }
                )
                await self._incoming.put(
                    {
                        "id": "srv-2",
                        "method": "mcp/requestApproval",
                        "params": {"server": "kadan_chat"},
                    }
                )
                await self._incoming.put(
                    {
                        "method": "turn/completed",
                        "params": {
                            "threadId": "t-1",
                            "turn": {"id": "turn-1", "status": "completed"},
                        },
                    }
                )

        async def read_json(self) -> dict[str, Any] | None:
            return await self._incoming.get()

        async def close(self) -> None:
            return None

        async def error_summary(self) -> str:
            return "eof"

    async def codex_factory(_cmd, _cwd, _env):
        return _FakeTransport(sent_codex, codex_incoming)

    codex_cfg = SessionConfig(
        thread_id=uuid4(),
        working_dir=str(tmp_path),
        mcp_url="http://127.0.0.1:9999/mcp",
        mcp_token="tok",
        mcp_server_name="kadan_chat",
        system_prompt="Pet system prompt",
        disable_builtin_tools=True,
    )
    codex_sess = CodexHarnessSession(
        codex_cfg, binary="codex", process_factory=codex_factory
    )
    events = [ev async for ev in codex_sess.start_turn("hello")]
    await codex_sess.close()
    assert events[-1].terminal_status == "completed"
    thread_start = next(m for m in sent_codex if m.get("method") == "thread/start")
    assert thread_start["params"]["sandbox"] == "read-only"
    assert thread_start["params"]["approvalPolicy"] == "untrusted"
    assert thread_start["params"]["developerInstructions"] == "Pet system prompt"
    srv_replies = {
        m["id"]: m["result"] for m in sent_codex if m.get("id") in {"srv-1", "srv-2"}
    }
    assert srv_replies["srv-1"] == {"decision": "decline"}
    assert srv_replies["srv-2"] == {"decision": "accept"}

    # Verify ACP disables fs capabilities, prepends system_prompt, and rejects fs/read_text_file.
    sent_acp: list[dict[str, Any]] = []
    acp_incoming: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    class _FakeAcpTransport(_FakeTransport):
        async def write_json(self, obj: dict[str, Any]) -> None:
            self._sent.append(obj)
            method = obj.get("method")
            req_id = obj.get("id")
            if method == "initialize":
                await self._incoming.put(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 2}}
                )
            elif method == "session/new":
                await self._incoming.put(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "s-1"}}
                )
            elif method == "session/prompt":
                await self._incoming.put(
                    {
                        "jsonrpc": "2.0",
                        "id": "fs-1",
                        "method": "fs/read_text_file",
                        "params": {"path": "/etc/passwd"},
                    }
                )
                await self._incoming.put(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"stopReason": "end_turn"},
                    }
                )

    async def acp_factory(_cmd, _cwd, _env):
        return _FakeAcpTransport(sent_acp, acp_incoming)

    acp_cfg = SessionConfig(
        thread_id=uuid4(),
        working_dir=str(tmp_path),
        mcp_server_name="kadan_chat",
        system_prompt="ACP pet prompt",
        disable_builtin_tools=True,
    )
    acp_sess = AcpHarnessSession(
        acp_cfg, command=["grok"], display_name="Grok", process_factory=acp_factory
    )
    acp_events = [
        ev
        async for ev in acp_sess.start_turn(
            "hi", images=["data:image/png;base64,iVBORw0KGgo="]
        )
    ]
    await acp_sess.close()
    assert acp_events[-1].terminal_status == "completed"
    init_call = next(m for m in sent_acp if m.get("method") == "initialize")
    assert init_call["params"]["clientCapabilities"]["fs"]["readTextFile"] is False
    prompt_call = next(m for m in sent_acp if m.get("method") == "session/prompt")
    assert "ACP pet prompt" in prompt_call["params"]["prompt"][0]["text"]
    assert prompt_call["params"]["prompt"][1] == {
        "type": "image",
        "mimeType": "image/png",
        "data": "iVBORw0KGgo=",
    }
    fs_reply = next(m for m in sent_acp if m.get("id") == "fs-1")
    assert "error" in fs_reply


@pytest.mark.anyio
async def test_services_inference_and_decisions_status_and_inkling_work_guard():
    payload = {
        "models": [
            {
                "id": "qwen3.5-2b-q4-k-m",
                "kind": "decision",
                "status": "downloading",
                "inference_available": True,
            }
        ],
        "chat_backend": {
            "mode": "subscription",
            "subscription": {"provider": "claude", "model": "claude-sonnet-4-6"},
        },
        "subscription_status": {
            "connected": True,
            "ready": True,
            "provider": "claude",
            "model": "claude-sonnet-4-6",
            "context_limit": 200000,
            "message": "Using Claude Code.",
        },
    }

    async def fake_json_request(service: str, method: str, path: str, **_kwargs):
        assert service == "Hikari"
        assert path == "/v1/models"
        return payload

    async with httpx.AsyncClient() as http_client:
        services = LocalServices(http_client, Settings())
        services.json_request = fake_json_request  # type: ignore[method-assign]
        # Chat is ready immediately even while Qwen3.5-2B is still downloading!
        chat_state = await services.inference_status()
        assert chat_state.state == "ready"
        assert chat_state.model_id == "subscription:claude:claude-sonnet-4-6"
        assert chat_state.context_limit == 200000

        # Decisions wait until Qwen3.5-2B finishes downloading.
        dec_state = await services.decisions_status()
        assert dec_state.state == "model_required"

        # Once Qwen3.5-2B completes, decisions become ready.
        payload["models"][0]["status"] = "complete"
        dec_ready = await services.decisions_status()
        assert dec_ready.state == "ready"
        assert dec_ready.model_id == "qwen3.5-2b-q4-k-m"

        # Work's Kadan/Inkling adapter refuses to double-wrap subscription mode.
        inkling = KadanHarnessAdapter()
        services.settings = SimpleNamespace(
            offline_mode=False,
            kadan_server_url=None,
            local_api_url=None,
            local_work_dir=None,
            hikari_url="http://127.0.0.1:8000/hikari",
        )  # type: ignore[assignment]
        avail = await inkling.check_availability(services)
        assert avail.installed is False
        assert avail.auth.status == "not_connected"
        assert "subscription" in avail.auth.message.lower()


@pytest.mark.anyio
async def test_subscription_worker_main_async_reads_env_settings(monkeypatch):
    captured: dict[str, Any] = {}

    async def fake_run_forever(self: SubscriptionWorkerClient) -> None:
        captured["hikari_url"] = self.hikari_url
        captured["worker_token"] = self.worker_token
        captured["tsuchi_url"] = self.engine.services.settings.tsuchi_url
        captured["local_auth_token"] = self.engine.services.settings.local_auth_token

    monkeypatch.setenv("HIKARI_API_URL", "http://127.0.0.1:8000/hikari")
    monkeypatch.setenv("HIKARI_WORKER_TOKEN", "test-worker-token")
    monkeypatch.setenv("KADAN_TSUCHI_URL", "http://127.0.0.1:8000/tsuchi")
    monkeypatch.setenv("KADAN_LOCAL_AUTH_TOKEN", "test-local-token")
    monkeypatch.setattr(SubscriptionWorkerClient, "run_forever", fake_run_forever)

    await _main_async()

    assert captured == {
        "hikari_url": "http://127.0.0.1:8000/hikari",
        "worker_token": "test-worker-token",
        "tsuchi_url": "http://127.0.0.1:8000/tsuchi",
        "local_auth_token": "test-local-token",
    }


@pytest.mark.anyio
async def test_main_async_initializes_settings_and_defaults_worker_token(monkeypatch):
    seen: dict[str, Any] = {}

    async def fake_run_forever(self: SubscriptionWorkerClient) -> None:
        seen["hikari_url"] = self.hikari_url
        seen["worker_token"] = self.worker_token

    monkeypatch.delenv("HIKARI_WORKER_TOKEN", raising=False)
    monkeypatch.setenv("HIKARI_API_URL", "http://127.0.0.1:8123/hikari")
    monkeypatch.setattr(SubscriptionWorkerClient, "run_forever", fake_run_forever)

    await _main_async()
    assert seen == {
        "hikari_url": "http://127.0.0.1:8123/hikari",
        "worker_token": "insecure-api-key",
    }

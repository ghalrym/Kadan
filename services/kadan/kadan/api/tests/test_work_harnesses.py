"""Unit tests for Codex app-server, Claude Code stream-json, and ACP v2/v1 adapters with mocked stdio."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import pytest

from kadan.work.acp_client import (
    ACP_V1_VERSION,
    ACP_V2_VERSION,
    AcpHarnessSession,
    parse_acp_models,
)
from kadan.work.antigravity_adapter import (
    AntigravityHarnessAdapter,
    _parse_agy_models_output,
)
from kadan.work.claude_adapter import (
    ClaudeHarnessAdapter,
    ClaudeHarnessSession,
    _parse_claude_models,
)
from kadan.work.codex_adapter import (
    CodexHarnessAdapter,
    CodexHarnessSession,
    _parse_codex_models,
)
from kadan.work.contract import (
    HarnessError,
    HarnessModelInfo,
    ModelCatalogCache,
    SessionConfig,
    split_image_data_url,
)
from kadan.work.grok_adapter import GrokHarnessAdapter, _parse_grok_models_output


class FakeStdioTransport:
    """In-memory bidirectional JSON line transport mimicking `StdioProcess`."""

    def __init__(
        self,
        on_write: Callable[[dict[str, Any], FakeStdioTransport], None],
    ):
        self.on_write = on_write
        self.written: list[dict[str, Any]] = []
        self.inbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.closed = False

    def push(self, frame: dict[str, Any] | None) -> None:
        self.inbox.put_nowait(frame)

    async def write_json(self, frame: dict[str, Any]) -> None:
        self.written.append(frame)
        self.on_write(frame, self)

    async def read_json(self) -> dict[str, Any] | None:
        return await self.inbox.get()

    async def error_summary(self) -> str:
        return "mock process closed"

    async def close(self) -> None:
        self.closed = True
        self.inbox.put_nowait(None)


@pytest.mark.anyio
async def test_codex_app_server_turn_approval_steer_and_file_change(tmp_path):
    captured_cmd: list[str] = []

    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            transport.push({"id": req_id, "result": {"serverInfo": {"name": "codex"}}})
        elif method == "thread/start":
            transport.push({"id": req_id, "result": {"thread": {"id": "thr-codex-1"}}})
        elif method == "turn/start":
            transport.push({"id": req_id, "result": {"turn": {"id": "turn-1"}}})
            transport.push(
                {
                    "method": "item/started",
                    "params": {
                        "threadId": "thr-codex-1",
                        "item": {
                            "id": "cmd-1",
                            "type": "commandExecution",
                            "command": "pytest",
                        },
                    },
                }
            )
            # Server asks for approval.
            transport.push(
                {
                    "id": 900,
                    "method": "item/commandExecution/requestApproval",
                    "params": {"command": "pytest", "reason": "Run unit tests"},
                }
            )
        elif method == "turn/steer":
            transport.push({"id": req_id, "result": {"accepted": True}})
        elif "result" in frame and frame.get("id") == 900:
            # Approval answered: emit tool output, file change, delta, completion.
            assert frame["result"]["decision"] == "accept"
            transport.push(
                {
                    "method": "item/completed",
                    "params": {
                        "threadId": "thr-codex-1",
                        "item": {
                            "id": "cmd-1",
                            "type": "commandExecution",
                            "command": "pytest",
                            "aggregatedOutput": "4 passed",
                            "exitCode": 0,
                        },
                    },
                }
            )
            transport.push(
                {
                    "method": "item/completed",
                    "params": {
                        "threadId": "thr-codex-1",
                        "item": {
                            "id": "fc-1",
                            "type": "fileChange",
                            "changes": [{"path": "app.py", "kind": "modified"}],
                        },
                    },
                }
            )
            transport.push(
                {
                    "method": "item/agentMessage/delta",
                    "params": {"threadId": "thr-codex-1", "delta": "All tests pass."},
                }
            )
            transport.push(
                {
                    "method": "turn/completed",
                    "params": {
                        "threadId": "thr-codex-1",
                        "turn": {"id": "turn-1", "status": "completed"},
                    },
                }
            )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        captured_cmd.extend(cmd)
        assert cwd == str(tmp_path)
        return transport

    session = CodexHarnessSession(
        SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            model="gpt-5.3-codex",
            permission_mode="ask",
        ),
        binary="codex",
        process_factory=factory,
    )

    events = []
    steered = False
    async for ev in session.start_turn("Run tests"):
        events.append(ev)
        if ev.kind == "pending_approval":
            steered = await session.steer("Keep output short")
            await session.respond_pending(ev.request_id, {"decision": "approve"})

    await session.close()
    assert captured_cmd[:3] == ["codex", "app-server", "--listen"]
    assert session.session_id == "thr-codex-1"
    assert steered is True
    kinds = [e.kind for e in events]
    assert "session_started" in kinds
    assert "tool_call" in kinds
    assert "pending_approval" in kinds
    assert "tool_result" in kinds
    assert "file_change" in kinds
    assert "text_delta" in kinds
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"
    assert events[-1].text == "All tests pass."


@pytest.mark.anyio
async def test_claude_stream_json_question_tool_use_and_resume(tmp_path):
    captured_cmd: list[str] = []

    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if frame.get("type") == "user":
            transport.push(
                {"type": "system", "subtype": "init", "session_id": "claude-sess-42"}
            )
            transport.push(
                {
                    "type": "control_request",
                    "request_id": "ctrl-q1",
                    "request": {
                        "subtype": "can_use_tool",
                        "tool_name": "AskUserQuestion",
                        "input": {
                            "questions": [
                                {
                                    "header": "Target branch",
                                    "question": "Which branch should I target?",
                                    "options": [{"label": "main"}, {"label": "dev"}],
                                }
                            ]
                        },
                    },
                }
            )
        elif frame.get("type") == "control_response":
            resp = frame["response"]
            assert resp["request_id"] == "ctrl-q1"
            assert resp["response"]["behavior"] == "allow"
            transport.push(
                {
                    "type": "assistant",
                    "session_id": "claude-sess-42",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "tu-1",
                                "name": "Edit",
                                "input": {"file_path": "main.py"},
                            }
                        ]
                    },
                }
            )
            transport.push(
                {
                    "type": "user",
                    "session_id": "claude-sess-42",
                    "message": {
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "tu-1",
                                "content": "Updated main.py",
                            }
                        ]
                    },
                }
            )
            transport.push(
                {
                    "type": "stream_event",
                    "event": {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Edited main.py."},
                    },
                }
            )
            transport.push(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": "Edited main.py.",
                    "session_id": "claude-sess-42",
                }
            )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        captured_cmd.extend(cmd)
        return transport

    session = ClaudeHarnessSession(
        SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            model="claude-sonnet-4-6",
            harness_session_id="prev-session",
        ),
        binary="claude",
        credential="sk-ant-oat01-test",
        process_factory=factory,
    )

    events = []
    async for ev in session.start_turn("Update main.py"):
        events.append(ev)
        if ev.kind == "pending_question":
            await session.respond_pending(ev.request_id, {"answer": "main"})

    await session.close()
    assert "--resume" in captured_cmd
    assert "prev-session" in captured_cmd
    assert session.session_id == "claude-sess-42"
    assert any(
        e.kind == "pending_question" and "Which branch" in e.text for e in events
    )
    assert any(e.kind == "file_change" and e.file_path == "main.py" for e in events)
    assert any(e.kind == "tool_result" and "Updated main.py" in e.text for e in events)
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"


@pytest.mark.anyio
async def test_acp_v2_session_permission_roundtrip_and_updates(tmp_path):
    init_versions: list[Any] = []

    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            init_versions.append(frame["params"]["protocolVersion"])
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 2,
                        "agentInfo": {"name": "antigravity"},
                    },
                }
            )
        elif method == "session/new":
            transport.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "acp-v2-1"}}
            )
        elif method == "session/set_model":
            transport.push({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "session/prompt":
            transport._prompt_req_id = req_id
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "acp-v2-1",
                        "update": {
                            "sessionUpdate": "tool_call",
                            "toolCallId": "tc-1",
                            "title": "Run build",
                        },
                    },
                }
            )
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "id": "perm-44",
                    "method": "session/request_permission",
                    "params": {
                        "toolCall": {"title": "Run build"},
                        "options": [
                            {
                                "optionId": "allow_once",
                                "name": "Allow once",
                                "kind": "allow_once",
                            },
                            {
                                "optionId": "reject_once",
                                "name": "Reject",
                                "kind": "reject_once",
                            },
                        ],
                    },
                }
            )
        elif "result" in frame and frame.get("id") == "perm-44":
            assert frame["result"]["outcome"]["optionId"] == "allow_once"
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "acp-v2-1",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "Build succeeded."},
                        },
                    },
                }
            )
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "id": transport._prompt_req_id,
                    "result": {"stopReason": "end_turn"},
                }
            )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        return transport

    class DummyServices:
        async def json_request(self, *args, **kwargs):
            return None

    adapter = AntigravityHarnessAdapter(process_factory=factory)
    session = await adapter.open_session(
        SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            model="gemini-2.5-pro",
            permission_mode="ask",
        ),
        DummyServices(),  # type: ignore[arg-type]
    )
    assert isinstance(session, AcpHarnessSession)

    events = []
    async for ev in session.start_turn("Build project"):
        events.append(ev)
        if ev.kind == "pending_approval":
            await session.respond_pending(ev.request_id, {"decision": "approve"})

    await session.close()
    assert init_versions == [ACP_V2_VERSION]
    assert session.protocol_version == ACP_V2_VERSION
    assert session.session_id == "acp-v2-1"
    assert any(e.kind == "pending_approval" for e in events)
    assert events[-1].kind == "turn_completed"
    assert events[-1].text == "Build succeeded."


@pytest.mark.anyio
async def test_acp_falls_back_to_v1_and_loads_session_for_grok(tmp_path):
    init_versions: list[Any] = []
    seen_methods: list[str] = []

    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method:
            seen_methods.append(method)
        if method == "initialize":
            ver = frame["params"]["protocolVersion"]
            init_versions.append(ver)
            if ver == ACP_V2_VERSION:
                transport.push(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32602,
                            "message": "Unsupported protocol version 2",
                        },
                    }
                )
            else:
                transport.push(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"protocolVersion": 1},
                    }
                )
        elif method == "session/load":
            transport.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "grok-v1-7"}}
            )
        elif method == "session/set_model":
            transport.push({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "session/prompt":
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "Grok v1 reply"},
                        }
                    },
                }
            )
            transport.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}}
            )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        return transport

    class DummyServices:
        async def json_request(self, *args, **kwargs):
            return {"credential": "xai-key-123", "account_label": "xAI"}

    adapter = GrokHarnessAdapter(process_factory=factory)
    session = await adapter.open_session(
        SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            model="grok-code-fast-1",
            harness_session_id="grok-v1-7",
        ),
        DummyServices(),  # type: ignore[arg-type]
    )
    assert isinstance(session, AcpHarnessSession)

    events = [ev async for ev in session.start_turn("Explain bug")]
    await session.close()

    assert init_versions == [ACP_V2_VERSION, ACP_V1_VERSION]
    assert session.protocol_version == ACP_V1_VERSION
    assert "session/load" in seen_methods
    assert events[-1].kind == "turn_completed"
    assert events[-1].text == "Grok v1 reply"


@pytest.mark.anyio
async def test_claude_session_forwards_effort_flag(tmp_path):
    captured_cmd: list[str] = []

    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if frame.get("type") == "user":
            transport.push(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": "Done",
                    "session_id": "claude-eff-1",
                }
            )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        captured_cmd.extend(cmd)
        return transport

    session = ClaudeHarnessSession(
        SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            model="claude-opus-5-5",
            model_options={"effort": "xhigh"},
        ),
        binary="claude",
        process_factory=factory,
    )
    events = [ev async for ev in session.start_turn("Hello")]
    await session.close()
    assert "--model" in captured_cmd
    assert captured_cmd[captured_cmd.index("--model") + 1] == "claude-opus-5-5"
    assert "--effort" in captured_cmd
    assert captured_cmd[captured_cmd.index("--effort") + 1] == "xhigh"
    assert "--thinking-display" in captured_cmd
    assert captured_cmd[captured_cmd.index("--thinking-display") + 1] == "summarized"
    assert events[-1].terminal_status == "completed"


@pytest.mark.anyio
async def test_claude_streams_thinking_without_duplicating_and_falls_back_to_assistant_block(
    tmp_path,
):
    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if frame.get("type") == "user":
            # Step 1: thinking streamed via thinking_delta, then repeated in finalized assistant message.
            transport.push({"type": "stream_event", "event": {"type": "message_start"}})
            transport.push(
                {
                    "type": "stream_event",
                    "event": {
                        "type": "content_block_delta",
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": "Checking files.",
                        },
                    },
                }
            )
            transport.push(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "thinking", "thinking": "Checking files."},
                            {
                                "type": "tool_use",
                                "id": "tu-1",
                                "name": "Read",
                                "input": {"file_path": "app.py"},
                            },
                        ]
                    },
                }
            )
            # Step 2: assistant frame carries a thinking block with no preceding thinking_delta.
            transport.push(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "thinking", "thinking": "Ready to answer."},
                            {"type": "text", "text": "All set."},
                        ]
                    },
                }
            )
            transport.push(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": "All set.",
                    "session_id": "claude-think-1",
                }
            )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        return transport

    session = ClaudeHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        binary="claude",
        process_factory=factory,
    )
    events = [ev async for ev in session.start_turn("Inspect")]
    await session.close()
    reasoning = [ev.text for ev in events if ev.kind == "reasoning_delta"]
    assert reasoning == ["Checking files.", "Ready to answer."]
    assert events[-1].terminal_status == "completed"


@pytest.mark.anyio
async def test_codex_adapter_discovers_paginated_models_and_caches(monkeypatch):
    spawn_count = 0

    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            transport.push({"id": req_id, "result": {"userAgent": "codex"}})
        elif method == "model/list":
            cursor = (frame.get("params") or {}).get("cursor")
            if not cursor:
                transport.push(
                    {
                        "id": req_id,
                        "result": {
                            "data": [
                                {
                                    "id": "gpt-6.2-sol",
                                    "displayName": "GPT-6.2-Sol",
                                    "description": "Default model",
                                    "hidden": False,
                                    "isDefault": True,
                                    "supportedReasoningEfforts": [
                                        {"reasoningEffort": "low"},
                                        {"reasoningEffort": "high"},
                                        {"reasoningEffort": "ultra"},
                                    ],
                                },
                                {
                                    "id": "hidden-internal",
                                    "displayName": "Hidden",
                                    "hidden": True,
                                },
                            ],
                            "nextCursor": "page-2",
                        },
                    }
                )
            else:
                transport.push(
                    {
                        "id": req_id,
                        "result": {
                            "data": [
                                {
                                    "id": "gpt-6.2-astra",
                                    "displayName": "GPT-6.2-Astra",
                                    "description": "Most capable",
                                    "hidden": False,
                                    "isDefault": False,
                                    "supportedReasoningEfforts": [
                                        {"reasoningEffort": "medium"},
                                        {"reasoningEffort": "max"},
                                    ],
                                }
                            ],
                            "nextCursor": None,
                        },
                    }
                )

    async def factory(cmd, cwd, env):
        nonlocal spawn_count
        spawn_count += 1
        return FakeStdioTransport(handle_write)

    class DummyServices:
        async def json_request(self, service, method, path, **kwargs):
            if method == "GET":
                return {
                    "credential": '{"access_token":"tok"}',
                    "account_label": "Codex",
                }
            return {}

    monkeypatch.setattr(
        "kadan.work.codex_adapter._find_codex_binary", lambda: "/usr/bin/codex"
    )
    adapter = CodexHarnessAdapter(process_factory=factory)
    first = await adapter.check_availability(DummyServices())  # type: ignore[arg-type]
    second = await adapter.check_availability(DummyServices())  # type: ignore[arg-type]

    assert spawn_count == 1
    assert first.default_model == "gpt-6.2-sol"
    assert [m.id for m in first.models] == ["gpt-6.2-sol", "gpt-6.2-astra"]
    assert first.models[0].options == {"effort": ["low", "high", "ultra"]}
    assert second.models == first.models

    # Signing out invalidates the model cache.
    await adapter.sign_out(DummyServices())  # type: ignore[arg-type]
    await adapter.check_availability(DummyServices())  # type: ignore[arg-type]
    assert spawn_count == 2


@pytest.mark.anyio
async def test_claude_adapter_discovers_models_via_initialize_and_dedupes_default(
    monkeypatch,
):
    spawn_count = 0

    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if (
            frame.get("type") == "control_request"
            and (frame.get("request") or {}).get("subtype") == "initialize"
        ):
            transport.push(
                {
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": frame["request_id"],
                        "response": {
                            "models": [
                                {
                                    "value": "default",
                                    "resolvedModel": "claude-opus-5-5",
                                    "displayName": "Default (recommended)",
                                    "description": "Opus 5.5",
                                    "supportedEffortLevels": ["low", "high", "max"],
                                },
                                {
                                    "value": "opus",
                                    "resolvedModel": "claude-opus-5-5",
                                    "displayName": "Opus 5.5",
                                    "description": "Complex work",
                                    "supportedEffortLevels": ["low", "high", "max"],
                                },
                                {
                                    "value": "sonnet",
                                    "resolvedModel": "claude-sonnet-5-5",
                                    "displayName": "Sonnet 5.5",
                                    "description": "Efficient",
                                    "supportedEffortLevels": ["low", "medium"],
                                },
                                {
                                    "value": "claude-haiku-4-5-20251001",
                                    "resolvedModel": "claude-haiku-4-5-20251001",
                                    "displayName": "Haiku 4.5",
                                    "description": "Fast",
                                },
                            ]
                        },
                    },
                }
            )

    async def factory(cmd, cwd, env):
        nonlocal spawn_count
        spawn_count += 1
        return FakeStdioTransport(handle_write)

    class DummyServices:
        async def json_request(self, service, method, path, **kwargs):
            if method == "GET":
                return {"credential": "sk-ant-oat01-test", "account_label": "Claude"}
            return {}

    monkeypatch.setattr(
        "kadan.work.claude_adapter._find_claude_binary", lambda: "/usr/bin/claude"
    )
    adapter = ClaudeHarnessAdapter(process_factory=factory)
    avail = await adapter.check_availability(DummyServices())  # type: ignore[arg-type]

    assert spawn_count == 1
    assert avail.default_model == "claude-opus-5-5"
    assert [m.id for m in avail.models] == [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-4-5-20251001",
    ]
    assert [m.label for m in avail.models] == ["Opus 5.5", "Sonnet 5.5", "Haiku 4.5"]
    assert avail.models[0].options == {"effort": ["low", "high", "max"]}
    assert avail.models[2].options == {}


@pytest.mark.anyio
async def test_antigravity_adapter_discovers_acp_models_and_config_options(monkeypatch):
    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            transport.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 2}}
            )
        elif method == "session/new":
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "sessionId": "probe-1",
                        "configOptions": [
                            {
                                "id": "model",
                                "category": "model",
                                "currentValue": "gemini-4-neon",
                                "options": [
                                    {
                                        "group": "Gemini",
                                        "options": [
                                            {
                                                "value": "gemini-4-neon",
                                                "name": "Gemini 4 Neon",
                                                "description": "Flagship model",
                                            },
                                            {
                                                "value": "gemini-4-flash",
                                                "name": "Gemini 4 Flash",
                                                "description": "Fast model",
                                            },
                                        ],
                                    }
                                ],
                            },
                            {
                                "id": "thought_level",
                                "category": "thought_level",
                                "currentValue": "medium",
                                "options": [
                                    {"value": "low", "name": "Low"},
                                    {"value": "medium", "name": "Medium"},
                                    {"value": "high", "name": "High"},
                                ],
                            },
                        ],
                    },
                }
            )
        elif method == "session/close":
            transport.push({"jsonrpc": "2.0", "id": req_id, "result": {}})

    async def factory(cmd, cwd, env):
        return FakeStdioTransport(handle_write)

    class DummyServices:
        async def json_request(self, service, method, path, **kwargs):
            return {"credential": "google-key", "account_label": "Google"}

    monkeypatch.setattr(
        "kadan.work.antigravity_adapter.find_antigravity_command",
        lambda: ["/usr/bin/agy", "acp"],
    )
    adapter = AntigravityHarnessAdapter(process_factory=factory)
    avail = await adapter.check_availability(DummyServices())  # type: ignore[arg-type]

    assert avail.default_model == "gemini-4-neon"
    assert [m.id for m in avail.models] == ["gemini-4-neon", "gemini-4-flash"]
    assert avail.models[0].label == "Gemini 4 Neon"
    assert avail.models[0].options == {"effort": ["low", "medium", "high"]}


def test_model_parsers_for_acp_grok_and_agy():
    acp_models, acp_default = parse_acp_models(
        {},
        {
            "models": {
                "currentModelId": "grok-4.6",
                "availableModels": [
                    {"modelId": "grok-4.6", "name": "Grok 4.6"},
                    {"modelId": "grok-4.5", "name": "Grok 4.5"},
                ],
            }
        },
    )
    assert acp_default == "grok-4.6"
    assert [m.id for m in acp_models] == ["grok-4.6", "grok-4.5"]

    grok_models, grok_default = _parse_grok_models_output(
        "You are not authenticated.\n\nDefault model: grok-4.6\n\n"
        "Available models:\n  * grok-4.6 (default)\n  - grok-4.5\n"
    )
    assert grok_default == "grok-4.6"
    assert [(m.id, m.label) for m in grok_models] == [
        ("grok-4.6", "Grok 4.6"),
        ("grok-4.5", "Grok 4.5"),
    ]

    agy_models, agy_default = _parse_agy_models_output(
        "Available models:\n  * gemini-4-neon (default)\n  - gemini-4-flash\n"
    )
    assert agy_default == "gemini-4-neon"
    assert [m.id for m in agy_models] == ["gemini-4-neon", "gemini-4-flash"]

    codex_models, codex_default = _parse_codex_models([])
    assert codex_models == [] and codex_default is None
    claude_models, claude_default = _parse_claude_models([])
    assert claude_models == [] and claude_default is None


@pytest.mark.anyio
async def test_model_catalog_cache_coalesces_and_reloads_on_key_change():
    cache = ModelCatalogCache(ttl_seconds=60.0, error_ttl_seconds=10.0)
    calls = 0
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def loader():
        nonlocal calls
        calls += 1
        if calls == 1:
            first_started.set()
            await release_first.wait()
        return [HarnessModelInfo(id=f"m-{calls}", label=f"Model {calls}")], f"m-{calls}"

    async with asyncio.timeout(5.0):
        async with asyncio.TaskGroup() as tg:
            t1 = tg.create_task(cache.get_or_load("k1", loader))

            async def join_and_release():
                await first_started.wait()
                t2 = tg.create_task(cache.get_or_load("k1", loader))
                await asyncio.sleep(0)
                release_first.set()
                return await t2

            t2_result = tg.create_task(join_and_release())
    r1, r2 = t1.result(), t2_result.result()
    assert calls == 1
    assert r1 == r2

    r3 = await cache.get_or_load("k2", loader)
    assert calls == 2
    assert r3[1] == "m-2"

    cache.invalidate()
    r4 = await cache.get_or_load("k2", loader)
    assert calls == 3
    assert r4[1] == "m-3"


@pytest.mark.anyio
async def test_harnesses_default_to_full_access_without_approval_prompts(tmp_path):
    default_cfg = SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path))
    assert default_cfg.permission_mode == "full_auto"

    # 1) Codex defaults to approvalPolicy="never" and sandbox="danger-full-access".
    codex_thread_start: dict[str, Any] = {}

    def handle_codex(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            transport.push({"id": req_id, "result": {"userAgent": "codex-test"}})
        elif method == "thread/start":
            codex_thread_start.update(frame.get("params") or {})
            transport.push({"id": req_id, "result": {"thread": {"id": "thr-full"}}})
        elif method == "turn/start":
            transport.push({"id": req_id, "result": {"turn": {"id": "turn-full"}}})
            transport.push(
                {
                    "method": "turn/completed",
                    "params": {"turn": {"id": "turn-full", "status": "completed"}},
                }
            )

    codex_transport = FakeStdioTransport(handle_codex)

    async def codex_factory(cmd, cwd, env):
        return codex_transport

    codex_session = CodexHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        binary="codex",
        process_factory=codex_factory,
    )
    async for _ in codex_session.start_turn("Run checks"):
        pass
    await codex_session.close()
    assert codex_thread_start["approvalPolicy"] == "never"
    assert codex_thread_start["sandbox"] == "danger-full-access"

    # 2) Claude Code defaults to --permission-mode bypassPermissions and auto-allows tool requests.
    claude_cmd: list[str] = []
    claude_control_responses: list[dict[str, Any]] = []

    def handle_claude(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if frame.get("type") == "user":
            transport.push(
                {"type": "system", "subtype": "init", "session_id": "claude-full"}
            )
            transport.push(
                {
                    "type": "control_request",
                    "request_id": "ctrl-bash-1",
                    "request": {
                        "subtype": "can_use_tool",
                        "tool_name": "Bash",
                        "input": {"command": "npm test"},
                    },
                }
            )
        elif frame.get("type") == "control_response":
            claude_control_responses.append(frame["response"])
            transport.push(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": "Passed.",
                    "session_id": "claude-full",
                }
            )

    claude_transport = FakeStdioTransport(handle_claude)

    async def claude_factory(cmd, cwd, env):
        claude_cmd.extend(cmd)
        return claude_transport

    claude_session = ClaudeHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        binary="claude",
        process_factory=claude_factory,
    )
    claude_events = [ev async for ev in claude_session.start_turn("Run npm test")]
    await claude_session.close()
    perm_idx = claude_cmd.index("--permission-mode")
    assert claude_cmd[perm_idx + 1] == "bypassPermissions"
    assert not any(ev.kind == "pending_approval" for ev in claude_events)
    assert len(claude_control_responses) == 1
    assert claude_control_responses[0]["response"]["behavior"] == "allow"

    # 3) ACP (Antigravity / Grok) auto-approves session/request_permission by default.
    acp_outcomes: list[dict[str, Any]] = []

    def handle_acp(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            transport.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 2}}
            )
        elif method == "session/new":
            transport.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "acp-full"}}
            )
        elif method == "session/prompt":
            transport._prompt_req_id = req_id
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "id": "perm-auto",
                    "method": "session/request_permission",
                    "params": {
                        "toolCall": {"title": "Run build"},
                        "options": [
                            {
                                "optionId": "allow_once",
                                "name": "Allow",
                                "kind": "allow_once",
                            }
                        ],
                    },
                }
            )
        elif "result" in frame and frame.get("id") == "perm-auto":
            acp_outcomes.append(frame["result"])
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "id": transport._prompt_req_id,
                    "result": {"stopReason": "end_turn"},
                }
            )

    acp_transport = FakeStdioTransport(handle_acp)

    async def acp_factory(cmd, cwd, env):
        return acp_transport

    class DummyServices:
        async def json_request(self, *args, **kwargs):
            return None

    acp_adapter = AntigravityHarnessAdapter(process_factory=acp_factory)
    acp_session = await acp_adapter.open_session(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        DummyServices(),  # type: ignore[arg-type]
    )
    acp_events = [ev async for ev in acp_session.start_turn("Build project")]
    await acp_session.close()
    assert not any(ev.kind == "pending_approval" for ev in acp_events)
    assert acp_outcomes == [
        {"outcome": {"outcome": "selected", "optionId": "allow_once"}}
    ]


@pytest.mark.anyio
async def test_claude_keeps_session_alive_for_background_task_callback_and_live_steer(
    tmp_path,
):
    sent_prompts: list[str] = []

    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if frame.get("type") != "user":
            return
        content = str((frame.get("message") or {}).get("content") or "")
        sent_prompts.append(content)
        if content == "Render the short":
            transport.push(
                {"type": "system", "subtype": "init", "session_id": "claude-bg-1"}
            )
            transport.push(
                {
                    "type": "system",
                    "subtype": "background_tasks_changed",
                    "tasks": [
                        {
                            "task_id": "blwooulw6",
                            "run_id": "run-1",
                            "task_type": "local_bash",
                            "description": "Render the full Short",
                        }
                    ],
                }
            )
            transport.push(
                {
                    "type": "system",
                    "subtype": "task_started",
                    "task_id": "blwooulw6",
                    "run_id": "run-1",
                    "description": "Render the full Short",
                    "is_backgrounded": True,
                }
            )
            transport.push(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {
                                "type": "text",
                                "text": "The render is running; I'll report when it's finished.",
                            }
                        ]
                    },
                }
            )
            # Intermediate result while blwooulw6 is still running in the background.
            transport.push(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": "The render is running; I'll report when it's finished.",
                    "session_id": "claude-bg-1",
                }
            )
        elif content == "How long?":
            # User steers while background render is still running; session stays open.
            transport.push(
                {
                    "type": "assistant",
                    "message": {
                        "content": [{"type": "text", "text": "About 5 minutes left."}]
                    },
                }
            )
            transport.push(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": "About 5 minutes left.",
                    "session_id": "claude-bg-1",
                }
            )
            # Background task finishes and triggers Claude's follow-up callback turn.
            transport.push(
                {
                    "type": "system",
                    "subtype": "task_updated",
                    "task_id": "blwooulw6",
                    "run_id": "run-1",
                    "patch": {"status": "completed"},
                }
            )
            transport.push(
                {
                    "type": "system",
                    "subtype": "task_notification",
                    "task_id": "blwooulw6",
                    "run_id": "run-1",
                    "status": "completed",
                    "summary": "Background render completed.",
                }
            )
            transport.push(
                {
                    "type": "system",
                    "subtype": "background_tasks_changed",
                    "tasks": [],
                }
            )
            transport.push(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "text", "text": "Render finished and verified."}
                        ]
                    },
                }
            )
            transport.push(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": "Render finished and verified.",
                    "session_id": "claude-bg-1",
                }
            )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        return transport

    session = ClaudeHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        binary="claude",
        process_factory=factory,
    )

    events = []
    steered = False
    async for ev in session.start_turn("Render the short"):
        events.append(ev)
        if (
            ev.kind == "status"
            and "Waiting for background task" in ev.text
            and not steered
        ):
            steered = await session.steer("How long?")

    await session.close()
    assert steered is True
    assert sent_prompts == ["Render the short", "How long?"]
    assert any(
        ev.kind == "status" and "Render the full Short" in ev.text for ev in events
    )
    assert any(
        ev.kind == "assistant_message" and ev.text == "About 5 minutes left."
        for ev in events
    )
    assert any(
        ev.kind == "status" and ev.text == "Background render completed."
        for ev in events
    )
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"
    assert events[-1].text == "Render finished and verified."


@pytest.mark.anyio
async def test_claude_ignores_startup_orphan_empty_result_and_ambient_tasks(tmp_path):
    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if frame.get("type") != "user":
            return
        # Simulate resumed session flushing an orphaned task summary before our user prompt.
        transport.push(
            {
                "type": "system",
                "subtype": "task_notification",
                "task_id": "__orphan_summary__:shell",
                "status": "stopped",
                "reason": "worker_restart",
                "summary": "1 background task stopped when previous session ended.",
            }
        )
        transport.push(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "num_turns": 0,
                "result": "",
                "session_id": "claude-orphan-1",
            }
        )
        # Ambient/awaited/foreground tasks must not block turn completion.
        transport.push(
            {
                "type": "system",
                "subtype": "background_tasks_changed",
                "tasks": [
                    {
                        "task_id": "amb-1",
                        "task_type": "watcher",
                        "description": "Ambient watcher",
                        "ambient": True,
                    },
                    {
                        "task_id": "off-1",
                        "task_type": "remote",
                        "description": "Remote job",
                        "off_host": True,
                    },
                ],
            }
        )
        transport.push(
            {
                "type": "system",
                "subtype": "task_started",
                "task_id": "fg-1",
                "description": "Foreground command",
                "is_backgrounded": False,
            }
        )
        transport.push(
            {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "About 3 minutes."}]},
            }
        )
        transport.push(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "num_turns": 1,
                "result": "About 3 minutes.",
                "session_id": "claude-orphan-1",
            }
        )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        return transport

    session = ClaudeHarnessSession(
        SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            harness_session_id="claude-orphan-1",
        ),
        binary="claude",
        process_factory=factory,
    )
    events = [ev async for ev in session.start_turn("How long do you think?")]
    await session.close()
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"
    assert events[-1].text == "About 3 minutes."


@pytest.mark.anyio
async def test_claude_fallback_tool_result_background_tracking_without_system_events(
    tmp_path,
):
    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if frame.get("type") != "user":
            return
        transport.push(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-bg",
                            "name": "Bash",
                            "input": {
                                "command": "./render.sh",
                                "description": "Render video",
                                "run_in_background": True,
                            },
                        }
                    ]
                },
            }
        )
        transport.push(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-bg",
                            "content": "Command running in background with ID: bg123. Output written to /tmp/bg123",
                        }
                    ]
                },
            }
        )
        transport.push(
            {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "Render started."}]},
            }
        )
        transport.push(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": "Render started.",
                "session_id": "claude-fb-1",
            }
        )
        transport.push(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": "<task-notification><task-id>bg123</task-id><status>completed</status></task-notification>",
                },
            }
        )
        transport.push(
            {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "Render complete."}]},
            }
        )
        transport.push(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": "Render complete.",
                "session_id": "claude-fb-1",
            }
        )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        return transport

    session = ClaudeHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        binary="claude",
        process_factory=factory,
    )
    events = [ev async for ev in session.start_turn("Start render")]
    await session.close()
    assert any(ev.kind == "status" and "Render video" in ev.text for ev in events)
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"
    assert events[-1].text == "Render complete."


PNG_DATA_URL = "data:image/png;base64,iVBORw0KGgo="
JPEG_DATA_URL = "data:image/jpeg;base64,/9j/4AAQ"


def test_split_image_data_url_reads_pictures_and_rejects_anything_else():
    assert split_image_data_url(PNG_DATA_URL) == ("image/png", "iVBORw0KGgo=")
    assert split_image_data_url(JPEG_DATA_URL) == ("image/jpeg", "/9j/4AAQ")
    for bad in (
        "",
        "iVBORw0KGgo=",
        "data:image/png;base64,",
        "data:image/png,iVBORw0KGgo=",
        "data:text/plain;base64,aGk=",
        "https://example.com/picture.png",
    ):
        with pytest.raises(HarnessError, match="picture could not be read"):
            split_image_data_url(bad)


@pytest.mark.anyio
async def test_claude_turn_sends_attached_pictures_as_image_blocks(tmp_path):
    def handle_write(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        if frame.get("type") == "user":
            transport.push(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": "Done",
                    "session_id": "claude-img-1",
                }
            )

    transport = FakeStdioTransport(handle_write)

    async def factory(cmd, cwd, env):
        return transport

    session = ClaudeHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        binary="claude",
        process_factory=factory,
    )
    assert session.supports_images is True
    events = [
        ev
        async for ev in session.start_turn(
            "What is wrong here?", images=[PNG_DATA_URL, JPEG_DATA_URL]
        )
    ]
    assert events[-1].terminal_status == "completed"
    sent = [frame for frame in transport.written if frame.get("type") == "user"]
    assert sent[0]["message"]["content"] == [
        {"type": "text", "text": "What is wrong here?"},
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "iVBORw0KGgo=",
            },
        },
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": "/9j/4AAQ",
            },
        },
    ]

    # A message without pictures stays plain text.
    async for _ in session.start_turn("Thanks"):
        pass
    sent = [frame for frame in transport.written if frame.get("type") == "user"]
    assert sent[1]["message"]["content"] == "Thanks"

    # A picture that cannot be read fails before anything is sent.
    with pytest.raises(HarnessError, match="picture could not be read"):
        async for _ in session.start_turn("Look", images=["not a picture"]):
            pass
    assert len([f for f in transport.written if f.get("type") == "user"]) == 2
    await session.close()


@pytest.mark.anyio
async def test_codex_turn_sends_attached_pictures_as_image_inputs(tmp_path):
    turn_inputs: list[list[dict[str, Any]]] = []

    def handle_codex(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            transport.push({"id": req_id, "result": {"userAgent": "codex-test"}})
        elif method == "thread/start":
            transport.push({"id": req_id, "result": {"thread": {"id": "thr-img"}}})
        elif method == "turn/start":
            turn_inputs.append(frame["params"]["input"])
            transport.push({"id": req_id, "result": {"turn": {"id": "turn-img"}}})
            transport.push(
                {
                    "method": "turn/completed",
                    "params": {"turn": {"id": "turn-img", "status": "completed"}},
                }
            )

    transport = FakeStdioTransport(handle_codex)

    async def factory(cmd, cwd, env):
        return transport

    session = CodexHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        binary="codex",
        process_factory=factory,
    )
    assert session.supports_images is True
    async for _ in session.start_turn("What is wrong here?", images=[PNG_DATA_URL]):
        pass
    async for _ in session.start_turn("Thanks"):
        pass
    with pytest.raises(HarnessError, match="picture could not be read"):
        async for _ in session.start_turn("Look", images=["not a picture"]):
            pass
    await session.close()
    assert turn_inputs == [
        [
            {"type": "text", "text": "What is wrong here?"},
            {"type": "image", "url": PNG_DATA_URL},
        ],
        [{"type": "text", "text": "Thanks"}],
    ]


@pytest.mark.anyio
async def test_acp_turn_sends_attached_pictures_for_antigravity_and_grok(tmp_path):
    sent_prompts: list[list[dict[str, Any]]] = []

    def handle_acp(frame: dict[str, Any], transport: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            transport.push(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 2,
                        "agentCapabilities": {"promptCapabilities": {"image": True}},
                    },
                }
            )
        elif method == "session/new":
            transport.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "acp-img"}}
            )
        elif method == "session/prompt":
            sent_prompts.append(frame["params"]["prompt"])
            transport.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}}
            )

    transport = FakeStdioTransport(handle_acp)

    async def factory(cmd, cwd, env):
        return transport

    session = AcpHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        command=["antigravity-acp"],
        display_name="Antigravity",
        process_factory=factory,
    )
    assert session.supports_images is True
    async for _ in session.start_turn(
        "What is wrong here?", images=[PNG_DATA_URL, JPEG_DATA_URL]
    ):
        pass
    async for _ in session.start_turn("Thanks"):
        pass
    with pytest.raises(HarnessError, match="picture could not be read"):
        async for _ in session.start_turn("Look", images=["not a picture"]):
            pass
    await session.close()

    assert sent_prompts == [
        [
            {"type": "text", "text": "What is wrong here?"},
            {"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo="},
            {"type": "image", "mimeType": "image/jpeg", "data": "/9j/4AAQ"},
        ],
        [{"type": "text", "text": "Thanks"}],
    ]

    # When an ACP agent explicitly advertises promptCapabilities.image = False, fail cleanly.
    no_img_prompts: list[Any] = []

    def handle_no_img_acp(frame: dict[str, Any], t: FakeStdioTransport) -> None:
        method = frame.get("method")
        req_id = frame.get("id")
        if method == "initialize":
            t.push(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 2,
                        "agentCapabilities": {"promptCapabilities": {"image": False}},
                    },
                }
            )
        elif method == "session/new":
            t.push({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "acp-no"}})
        elif method == "session/prompt":
            no_img_prompts.append(frame["params"]["prompt"])
            t.push(
                {"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}}
            )

    no_img_transport = FakeStdioTransport(handle_no_img_acp)

    async def no_img_factory(cmd, cwd, env):
        return no_img_transport

    no_img_session = AcpHarnessSession(
        SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
        command=["grok", "--acp"],
        display_name="Grok",
        process_factory=no_img_factory,
    )
    with pytest.raises(HarnessError, match="does not support image attachments"):
        async for _ in no_img_session.start_turn("Look", images=[PNG_DATA_URL]):
            pass
    await no_img_session.close()
    assert no_img_prompts == []

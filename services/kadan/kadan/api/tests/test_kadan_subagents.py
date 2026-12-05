"""Unit tests for the generalized Kadan Harness (Qwen 4 + Inkling) and parallel DAG subagents.

All Hikari HTTP calls are mocked in-process; no inference runs are performed.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import httpx
import pytest

from kadan.api.config import Settings as KadanSettings
from kadan.api.services import LocalServices
from kadan.work.contract import SessionConfig
from kadan.work.inkling_adapter import (
    COORDINATOR_PREFIX_DIGEST,
    KADAN_HARNESS_ID,
    QWEN4_EFFORT_LEVELS,
    QWEN4_MIN_P,
    QWEN4_TEMPERATURE,
    QWEN4_TOP_K,
    QWEN4_TOP_P,
    SUBAGENT_LEAD_PREFIX_DIGEST,
    SUBAGENT_LEAF_PREFIX_DIGEST,
    KadanHarnessAdapter,
    KadanHarnessSession,
)
from kadan.work.inkling_tools import (
    EditFileArgs,
    InklingToolset,
    ReadFileArgs,
    SubagentTaskSpec,
    WriteFileArgs,
)
from kadan.work.kadan_subagents import (
    validate_subagent_dag,
)
from kadan.work.registry import default_registry


def _sse_response(
    *,
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
) -> httpx.Response:
    frames: list[str] = []

    def _push(payload: dict[str, Any]) -> None:
        frames.append("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n")

    _push(
        {
            "id": "chatcmpl-sub",
            "object": "chat.completion.chunk",
            "model": "qwen4-35b-q4-engram-q4",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
    )
    if content:
        _push(
            {
                "id": "chatcmpl-sub",
                "object": "chat.completion.chunk",
                "model": "qwen4-35b-q4-engram-q4",
                "choices": [
                    {"index": 0, "delta": {"content": content}, "finish_reason": None}
                ],
            }
        )
    if tool_calls:
        wire = [
            {
                "index": idx,
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": (
                        json.dumps(tc["arguments"], ensure_ascii=False)
                        if isinstance(tc["arguments"], dict)
                        else str(tc["arguments"])
                    ),
                },
            }
            for idx, tc in enumerate(tool_calls)
        ]
        _push(
            {
                "id": "chatcmpl-sub",
                "object": "chat.completion.chunk",
                "model": "qwen4-35b-q4-engram-q4",
                "choices": [
                    {"index": 0, "delta": {"tool_calls": wire}, "finish_reason": None}
                ],
            }
        )
    _push(
        {
            "id": "chatcmpl-sub",
            "object": "chat.completion.chunk",
            "model": "qwen4-35b-q4-engram-q4",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
    )
    frames.append("data: [DONE]\n\n")
    return httpx.Response(
        200,
        content="".join(frames).encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )


def test_validate_subagent_dag_waves_cycles_and_owned_paths(tmp_path):
    # Legal DAG: schema (wave 0) -> api + ui in parallel (wave 1, disjoint) -> tests (wave 2, overlaps both legally!)
    tasks = [
        SubagentTaskSpec(
            id="schema", role="coder", task="Add schema", owned_paths=["src/types.py"]
        ),
        SubagentTaskSpec(
            id="api",
            role="coder",
            task="Update API",
            depends_on=["schema"],
            owned_paths=["src/api"],
        ),
        SubagentTaskSpec(
            id="ui",
            role="coder",
            task="Update UI",
            depends_on=["schema"],
            owned_paths=["src/ui"],
        ),
        SubagentTaskSpec(
            id="tests",
            role="coder",
            task="Verify all",
            depends_on=["api", "ui"],
            owned_paths=["src/api", "src/ui"],
        ),
    ]
    validated, err = validate_subagent_dag(tasks, working_dir=tmp_path)
    assert err is None
    assert validated is not None
    waves = {item.id: item.wave for item in validated}
    assert waves == {"schema": 0, "api": 1, "ui": 1, "tests": 2}

    # Concurrent overlapping owned_paths must be rejected with clear hint.
    overlap_tasks = [
        SubagentTaskSpec(id="a", role="coder", task="Edit A", owned_paths=["src"]),
        SubagentTaskSpec(
            id="b", role="coder", task="Edit B", owned_paths=["src/api.py"]
        ),
    ]
    _, overlap_err = validate_subagent_dag(overlap_tasks, working_dir=tmp_path)
    assert overlap_err is not None
    assert overlap_err["error_type"] == "overlapping_owned_paths"

    # Cycle detection.
    cycle_tasks = [
        SubagentTaskSpec(id="a", role="researcher", task="A", depends_on=["b"]),
        SubagentTaskSpec(id="b", role="researcher", task="B", depends_on=["a"]),
    ]
    _, cycle_err = validate_subagent_dag(cycle_tasks, working_dir=tmp_path)
    assert cycle_err is not None
    assert cycle_err["error_type"] == "dependency_cycle"

    # Nested child cannot exceed parent owned_paths.
    nested_tasks = [
        SubagentTaskSpec(
            id="child", role="coder", task="Edit outside", owned_paths=["other/file.py"]
        ),
    ]
    _, scope_err = validate_subagent_dag(
        nested_tasks, working_dir=tmp_path, parent_owned_paths=("src/api",)
    )
    assert scope_err is not None
    assert scope_err["error_type"] == "owned_path_exceeds_parent_scope"


@pytest.mark.anyio
async def test_toolset_enforces_owned_paths_and_read_only_mode(tmp_path):
    (tmp_path / "allowed.py").write_text("X = 1\n")
    (tmp_path / "secret.py").write_text("Y = 2\n")

    scoped = InklingToolset(tmp_path, owned_paths=("allowed.py",))
    # Reading outside owned_paths is allowed.
    read_res = await scoped.execute("read_file", ReadFileArgs(path="secret.py"))
    assert read_res.ok is True
    assert "Y = 2" in read_res.output

    # Writing inside owned_paths succeeds.
    ok_edit = await scoped.execute(
        "edit_file", EditFileArgs(path="allowed.py", old_text="X = 1", new_text="X = 9")
    )
    assert ok_edit.ok is True
    assert (tmp_path / "allowed.py").read_text() == "X = 9\n"

    # Writing outside owned_paths is blocked cleanly.
    blocked_edit = await scoped.execute(
        "edit_file", EditFileArgs(path="secret.py", old_text="Y = 2", new_text="Y = 9")
    )
    assert blocked_edit.is_error is True
    assert "owned_paths" in blocked_edit.output
    assert (tmp_path / "secret.py").read_text() == "Y = 2\n"

    # Read-only subagent (owned_paths=()) blocks write_file too.
    ro = InklingToolset(tmp_path, owned_paths=())
    blocked_write = await ro.execute(
        "write_file", WriteFileArgs(path="new.py", content="hi\n")
    )
    assert blocked_write.is_error is True
    assert "read-only" in blocked_write.output


@pytest.mark.anyio
async def test_kadan_harness_selects_qwen4_and_omits_inkling_only_fields(tmp_path):
    seen_payloads: list[dict[str, Any]] = []

    def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "qwen4-35b-q4-engram-q4",
                    "recommended_parallel_slots": 2,
                    "max_concurrent_llm_slots": 3,
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        },
                        {
                            "id": "qwen4-35b-q4-engram-q4",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 131072,
                        },
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            payload = json.loads(request.content.decode())
            seen_payloads.append(payload)
            return _sse_response(content="Qwen 4 done.", finish_reason="stop")
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(hikari_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        reg = default_registry()
        assert reg.get("kadan").harness_id == KADAN_HARNESS_ID
        assert reg.get("inkling").harness_id == KADAN_HARNESS_ID

        adapter = KadanHarnessAdapter()
        avail = await adapter.check_availability(services)
        assert avail.harness_id == "kadan"
        assert avail.display_name == "Kadan"
        assert avail.default_model == "qwen4-35b-q4-engram-q4"
        assert avail.models[0].label == "Qwen 4 35B"
        assert avail.models[0].options == {
            "reasoning_effort": list(QWEN4_EFFORT_LEVELS)
        }

        session = await adapter.open_session(
            SessionConfig(
                thread_id=uuid4(),
                working_dir=str(tmp_path),
                model="qwen4-35b-q4-engram-q4",
                model_options={"reasoning_effort": "medium"},
            ),
            services,
        )
        events = [ev async for ev in session.start_turn("Say hi")]
        await session.close()

    assert events[-1].kind == "turn_completed"
    assert events[-1].text == "Qwen 4 done."
    assert len(seen_payloads) == 1
    req = seen_payloads[0]
    assert "weight_variant" not in req
    assert "task_class" not in req
    assert req["reasoning_effort"] == "high"  # medium clamps cleanly to high for Qwen 4
    assert req["temperature"] == QWEN4_TEMPERATURE
    assert req["top_p"] == QWEN4_TOP_P
    assert req["top_k"] == QWEN4_TOP_K
    assert req["min_p"] == QWEN4_MIN_P
    # Auto-tuned from Hikari's recommended_parallel_slots=2!
    assert "up to 2 parallel" in req["messages"][1]["content"]


@pytest.mark.anyio
async def test_parallel_dag_waves_ask_parent_answer_and_nested_depth_without_deadlock(
    tmp_path,
):
    """End-to-end unit test covering:
    - Depth 0 Coordinator spawns Wave 0 (`lead_a`) + Wave 1 (`coder_b` depending on `lead_a`).
    - Depth 1 `lead_a` spawns Depth 2 `res_1` (researcher) with max_parallel=1 (proves zero deadlock!).
    - Depth 1 `lead_a` calls `ask_parent`, Coordinator answers via `answer_subagents` on the SAME warm child session.
    - Depth 0 Coordinator sends a warm follow-up via `message_subagent` to `coder_b`.
    """
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("A = 1\n")
    (tmp_path / "pkg" / "b.py").write_text("B = 1\n")

    seen_convs: list[str] = []
    conv_step: dict[str, int] = {}
    in_flight = {"cur": 0, "peak": 0}

    async def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "qwen4-35b-q4-engram-q4",
                    "recommended_parallel_slots": 1,  # Strict 1-slot pool tests deadlock freedom!
                    "models": [
                        {
                            "id": "qwen4-35b-q4-engram-q4",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        }
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode())
            conv_id = str(body["conversation_id"])
            seen_convs.append(conv_id)
            in_flight["cur"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["cur"])
            await asyncio.sleep(0.01)
            in_flight["cur"] -= 1

            conv_step[conv_id] = conv_step.get(conv_id, 0) + 1
            step = conv_step[conv_id]

            # Depth 2 researcher (`...:sub:lead_a:sub:res_1`)
            if conv_id.endswith(":sub:res_1"):
                assert body["priority"] == "background"
                assert body["reasoning_effort"] == "low"  # researcher auto effort
                return _sse_response(
                    content="Found A = 1 in pkg/a.py.", finish_reason="stop"
                )

            # Depth 1 lead (`...:sub:lead_a`)
            if conv_id.endswith(":sub:lead_a"):
                assert body["priority"] == "background"
                if step == 1:
                    return _sse_response(
                        tool_calls=[
                            {
                                "id": "c_nested",
                                "name": "run_subagents",
                                "arguments": {
                                    "tasks": [
                                        {
                                            "id": "res_1",
                                            "role": "researcher",
                                            "task": "Read pkg/a.py",
                                        }
                                    ]
                                },
                            }
                        ],
                        finish_reason="tool_calls",
                    )
                if step == 2:
                    return _sse_response(
                        tool_calls=[
                            {
                                "id": "c_askp",
                                "name": "ask_parent",
                                "arguments": {
                                    "title": "Confirm value",
                                    "question": "Should A become 10 or 20?",
                                    "options": ["10", "20"],
                                },
                            }
                        ],
                        finish_reason="tool_calls",
                    )
                if step == 3:
                    # Verify parent's answer arrived on the exact same warm session!
                    assert any(
                        "Parent answered: Use 20" in str(m.get("content", ""))
                        for m in body["messages"]
                    )
                    return _sse_response(
                        tool_calls=[
                            {
                                "id": "c_edita",
                                "name": "edit_file",
                                "arguments": {
                                    "path": "pkg/a.py",
                                    "old_text": "A = 1",
                                    "new_text": "A = 20",
                                },
                            }
                        ],
                        finish_reason="tool_calls",
                    )
                return _sse_response(
                    content="Updated pkg/a.py to A = 20.", finish_reason="stop"
                )

            # Wave 1 coder (`...:sub:coder_b`) — runs AFTER lead_a finishes!
            if conv_id.endswith(":sub:coder_b"):
                if step == 1:
                    # Dependency summary from lead_a must be present in Wave 1 prompt!
                    assert "Updated pkg/a.py to A = 20." in str(
                        body["messages"][1]["content"]
                    )
                    return _sse_response(
                        tool_calls=[
                            {
                                "id": "c_editb",
                                "name": "edit_file",
                                "arguments": {
                                    "path": "pkg/b.py",
                                    "old_text": "B = 1",
                                    "new_text": "B = 20",
                                },
                            }
                        ],
                        finish_reason="tool_calls",
                    )
                if step == 2:
                    return _sse_response(
                        content="Updated pkg/b.py to B = 20.", finish_reason="stop"
                    )
                # Follow-up from message_subagent on the SAME warm session!
                return _sse_response(
                    content="Confirmed B matches A.", finish_reason="stop"
                )

            # Depth 0 coordinator
            if step == 1:
                return _sse_response(
                    tool_calls=[
                        {
                            "id": "c_spawn",
                            "name": "run_subagents",
                            "arguments": {
                                "tasks": [
                                    {
                                        "id": "lead_a",
                                        "role": "lead",
                                        "task": "Update pkg/a.py",
                                        "owned_paths": ["pkg/a.py"],
                                    },
                                    {
                                        "id": "coder_b",
                                        "role": "coder",
                                        "task": "Sync pkg/b.py with pkg/a.py",
                                        "depends_on": ["lead_a"],
                                        "owned_paths": ["pkg/b.py"],
                                    },
                                ]
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                )
            if step == 2:
                # Coordinator receives lead_a's ask_parent question and answers it!
                return _sse_response(
                    tool_calls=[
                        {
                            "id": "c_ans",
                            "name": "answer_subagents",
                            "arguments": {
                                "answers": [{"id": "lead_a", "answer": "Use 20"}]
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                )
            if step == 3:
                # Follow up with coder_b reusing its warm session.
                return _sse_response(
                    tool_calls=[
                        {
                            "id": "c_msg",
                            "name": "message_subagent",
                            "arguments": {
                                "id": "coder_b",
                                "message": "Double-check B matches A.",
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                )
            return _sse_response(
                content="All waves finished cleanly.", finish_reason="stop"
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(hikari_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        session = KadanHarnessSession(
            SessionConfig(
                thread_id=uuid4(),
                working_dir=str(tmp_path),
                priority="interactive",
            ),
            services,
            context_limit=65536,
        )
        events = [
            ev async for ev in session.start_turn("Update pkg/a.py then pkg/b.py")
        ]
        await session.close()

    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"
    assert events[-1].text == "All waves finished cleanly."
    assert (tmp_path / "pkg" / "a.py").read_text() == "A = 20\n"
    assert (tmp_path / "pkg" / "b.py").read_text() == "B = 20\n"
    # Pool enforced max_parallel=1 strictly without deadlocking across 3 levels!
    assert in_flight["peak"] == 1
    assert any(c.endswith(":sub:lead_a:sub:res_1") for c in seen_convs)
    # Prefix digests are distinct and immutable across profiles.
    assert (
        len(
            {
                COORDINATOR_PREFIX_DIGEST,
                SUBAGENT_LEAD_PREFIX_DIGEST,
                SUBAGENT_LEAF_PREFIX_DIGEST,
            }
        )
        == 3
    )


@pytest.mark.anyio
async def test_parallel_subagents_respect_pool_cap_and_cancel_cascades(tmp_path):
    """Verifies parallel execution hits max_parallel=2 and cancel_subagent cascades to dependents."""
    in_flight = {"cur": 0, "peak": 0}
    release_b = asyncio.Event()

    async def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "qwen4-35b-q4-engram-q4",
                    "recommended_parallel_slots": 2,
                    "models": [
                        {
                            "id": "qwen4-35b-q4-engram-q4",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        }
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode())
            conv_id = str(body["conversation_id"])
            if ":sub:" in conv_id:
                in_flight["cur"] += 1
                in_flight["peak"] = max(in_flight["peak"], in_flight["cur"])
                try:
                    await asyncio.sleep(0.05)
                finally:
                    in_flight["cur"] -= 1
                if conv_id.endswith(":sub:s1"):
                    return _sse_response(
                        tool_calls=[
                            {
                                "id": "q1",
                                "name": "ask_parent",
                                "arguments": {"question": "Cancel s2?"},
                            }
                        ],
                        finish_reason="tool_calls",
                    )
                if conv_id.endswith(":sub:s2"):
                    await asyncio.wait_for(release_b.wait(), timeout=2.0)
                    return _sse_response(content="s2 done", finish_reason="stop")
                return _sse_response(content="done", finish_reason="stop")

            # Coordinator
            step = sum(1 for m in body["messages"] if m.get("role") == "assistant") + 1
            if step == 1:
                return _sse_response(
                    tool_calls=[
                        {
                            "id": "spawn3",
                            "name": "run_subagents",
                            "arguments": {
                                "tasks": [
                                    {
                                        "id": "s1",
                                        "role": "researcher",
                                        "task": "Inspect 1",
                                    },
                                    {
                                        "id": "s2",
                                        "role": "researcher",
                                        "task": "Inspect 2",
                                    },
                                    {
                                        "id": "s3",
                                        "role": "researcher",
                                        "task": "Inspect 3",
                                    },
                                    {
                                        "id": "s4",
                                        "role": "researcher",
                                        "task": "After s2",
                                        "depends_on": ["s2"],
                                    },
                                ]
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                )
            if step == 2:
                return _sse_response(
                    tool_calls=[
                        {
                            "id": "can2",
                            "name": "cancel_subagent",
                            "arguments": {"id": "s2", "reason": "No longer needed"},
                        }
                    ],
                    finish_reason="tool_calls",
                )
            if step == 3:
                return _sse_response(
                    tool_calls=[
                        {
                            "id": "ans1",
                            "name": "answer_subagents",
                            "arguments": {
                                "answers": [{"id": "s1", "answer": "Yes, cancelled s2"}]
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                )
            return _sse_response(content="Wrapped up.", finish_reason="stop")
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(hikari_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        session = KadanHarnessSession(
            SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
            services,
            context_limit=65536,
        )
        events = [ev async for ev in session.start_turn("Run 3 parallel researchers")]
        await session.close()

    assert in_flight["peak"] == 2
    cancel_results = [
        json.loads(ev.text)
        for ev in events
        if ev.kind == "tool_result" and ev.tool_name == "cancel_subagent"
    ]
    assert cancel_results
    assert set(cancel_results[0]["cancelled_ids"]) == {"s2", "s4"}

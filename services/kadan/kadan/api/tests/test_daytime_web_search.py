"""Model-free unit tests for daytime web_search / web_fetch in chat and routines.

Verifies:
1. Tool exposure in primary chat (`ALL_TOOLS` / `CONVERSATION_TOOLS`) and `RoutineRuns`,
   while staying excluded from Group Chat runs.
2. Model-agnostic execution of `web_search` and `web_fetch` for both Inkling 2 Mini and
   Qwen 4 35B with zero weight-variant routing or privacy Decision gating.
3. Emitting the pet's `"reading"` activity expression when invoking `web_search` or
   `web_fetch` in both primary chat runs and routine runs.
4. Full `RoutineRuns` compatibility with `web_search` and `web_fetch`.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx

from kadan.api.config import Settings
from kadan.api.pydantic_models.agent_runs import (
    AgentRun,
    RunEvent,
)
from kadan.api.pydantic_models.resources import Message, Resource, ResourceKind
from kadan.api.pydantic_models.routines import RoutineRun
from kadan.api.services import LocalServices
from kadan.runner.agent_runs import AgentRuns
from kadan.runner.routine_runs import EXCLUDED_ROUTINE_TOOL_NAMES, RoutineRuns
from kadan.runner.tools import (
    ALL_TOOLS,
    CONVERSATION_TOOLS,
    GROUP_CHAT_TOOLS_BY_NAME,
    WEB_TOOLS_BY_NAME,
)
from kadan.runner.tools.web import (
    DUCKDUCKGO_HTML_URL,
    AsyncRateLimiter,
    WebSearchService,
)


def _model_catalog(model_id: str = "inkling-2-mini-iq4-nl") -> dict[str, Any]:
    return {
        "selected_model_id": model_id,
        "models": [
            {
                "id": model_id,
                "kind": "llm",
                "status": "complete",
                "inference_available": True,
                "context_limit": 65536,
            }
        ],
    }


def _sse_tool_call(name: str, arguments: dict[str, Any], *, call_id: str) -> bytes:
    chunk = {
        "choices": [
            {
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


def _sse_plain_reply(text: str) -> bytes:
    chunk = {
        "choices": [
            {
                "delta": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ]
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


SAMPLE_DDG_HTML = """
<html><body>
  <div class="result web-result">
    <a class="result__a" href="/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3.13%2Fwhatsnew%2F3.13.html">
      What's New In Python 3.13
    </a>
    <a class="result__snippet">Highlights of Python 3.13 including improved interactive interpreter.</a>
  </div>
</body></html>
"""

SAMPLE_PAGE_HTML = """
<html>
  <head><title>What's New In Python 3.13</title></head>
  <body>
    <h1>Python 3.13 Highlights</h1>
    <p>Python 3.13 introduces an improved interactive interpreter and free-threaded experimental support.</p>
  </body>
</html>
"""


class _ChatHarness:
    """In-memory mock Tsuchi + Hikari + web harness for AgentRuns."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        catalog: dict[str, Any],
        scripted_completions: list[bytes],
    ):
        self.agent_key = "kadan"
        self.owner_id = uuid4()
        self.now = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
        self.instruction_file = tmp_path / "AGENT.md"
        self.instruction_file.write_text("Test agent instructions.", encoding="utf-8")

        self.catalog = catalog
        self.scripted_completions = list(scripted_completions)

        self.user_message = Message(
            id=uuid4(),
            role="user",
            content="What's new in Python 3.13?",
            created_at=self.now,
        )
        self.conversation = Resource(
            id=uuid4(),
            agent_key=self.agent_key,
            kind=ResourceKind.CONVERSATION,
            title="Chat",
            messages=[self.user_message],
            version=1,
            created_at=self.now,
            updated_at=self.now,
        )
        self.runs_by_id: dict[UUID, dict[str, Any]] = {}
        self.delivered_messages: list[Message] = []
        self.pet_expressions: list[dict[str, Any]] = []
        self.hikari_chat_requests: list[dict[str, Any]] = []
        self.hikari_decision_requests: list[dict[str, Any]] = []
        self.web_requests: list[str] = []

        self.http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle_local)
        )
        self.web_client = httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle_web)
        )
        settings = Settings(
            tsuchi_url="http://tsuchi.test",
            hikari_url="http://hikari.test",
            agent_instruction_file=str(self.instruction_file),
        )
        self.services = LocalServices(self.http_client, settings)
        self.agent_runs = AgentRuns(self.services, owner=self.owner_id)
        self.agent_runs.web_search_service = WebSearchService(
            http_client=self.web_client,
            rate_limiter=AsyncRateLimiter(0.0),
        )

    def create_chat_run(self, user_text: str | None = None) -> AgentRun:
        if user_text is not None:
            msg = Message(
                id=uuid4(),
                role="user",
                content=user_text,
                created_at=self.now
                + timedelta(seconds=len(self.conversation.messages)),
            )
            self.conversation = self.conversation.model_copy(
                update={
                    "messages": [*self.conversation.messages, msg],
                    "version": self.conversation.version + 1,
                }
            )
        else:
            msg = self.user_message
        run = AgentRun(
            id=uuid4(),
            agent_key=self.agent_key,
            conversation_id=self.conversation.id,
            status="queued",
            trigger_message_id=msg.id,
            version=1,
            created_at=self.now,
            updated_at=self.now,
        )
        self.runs_by_id[run.id] = run.model_dump(mode="json")
        return run

    def _handle_web(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.web_requests.append(url)
        if url == DUCKDUCKGO_HTML_URL:
            return httpx.Response(200, text=SAMPLE_DDG_HTML)
        if url == "https://docs.python.org/3.13/whatsnew/3.13.html":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=SAMPLE_PAGE_HTML,
            )
        return httpx.Response(404, text="Not found")

    def _handle_local(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path
        method = request.method

        if host == "hikari.test":
            if method == "GET" and path == "/v1/models":
                return httpx.Response(200, json=self.catalog)
            if method == "POST" and path == "/v1/decisions":
                body = json.loads(request.content.decode("utf-8"))
                self.hikari_decision_requests.append(body)
                return httpx.Response(
                    200,
                    json={
                        "answers": [
                            {"key": "emotion", "type": "Choice", "value": "neutral"},
                            {"key": "intensity", "type": "Score", "value": 0},
                        ]
                    },
                )
            if method == "POST" and path == "/v1/chat/completions":
                body = json.loads(request.content.decode("utf-8"))
                self.hikari_chat_requests.append(body)
                assert self.scripted_completions, "Unexpected extra chat completion"
                payload = self.scripted_completions.pop(0)
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=payload,
                )
            return httpx.Response(
                404, json={"detail": f"Unhandled Hikari {method} {path}"}
            )

        if method == "GET" and path == f"/api/agents/{self.agent_key}":
            return httpx.Response(200, json={"key": self.agent_key, "name": "Kadan"})
        if method == "GET" and path == f"/api/agents/{self.agent_key}/persona":
            return httpx.Response(
                200,
                content=b"null",
                headers={"content-type": "application/json"},
            )
        if method == "GET" and path == "/api/mcp-servers":
            return httpx.Response(200, json=[])
        if method == "GET" and path == f"/api/agents/{self.agent_key}/resources":
            kinds = set(request.url.params.get_list("kinds")) | set(
                request.url.params.get_list("kind")
            )
            if "conversation" in kinds:
                return httpx.Response(
                    200, json=[self.conversation.model_dump(mode="json")]
                )
            return httpx.Response(200, json=[])
        if (
            method == "GET"
            and path == f"/api/agents/{self.agent_key}/resources/{self.conversation.id}"
        ):
            return httpx.Response(200, json=self.conversation.model_dump(mode="json"))
        if (
            method == "PATCH"
            and path
            == f"/api/agents/{self.agent_key}/resources/{self.conversation.id}/memory-state"
        ):
            body = json.loads(request.content.decode("utf-8"))
            self.conversation = self.conversation.model_copy(
                update={
                    "core_memories_snapshot": body.get(
                        "core_memories_snapshot",
                        self.conversation.core_memories_snapshot,
                    ),
                    "version": self.conversation.version + 1,
                }
            )
            return httpx.Response(200, json=self.conversation.model_dump(mode="json"))
        if (
            method == "GET"
            and path
            == f"/api/agents/{self.agent_key}/resources/{self.conversation.id}/runs"
        ):
            return httpx.Response(200, json=list(self.runs_by_id.values()))
        if method == "PUT" and path == f"/api/agents/{self.agent_key}/pet-expression":
            body = json.loads(request.content.decode("utf-8"))
            self.pet_expressions.append(body)
            return httpx.Response(200, json=body)

        run_prefix = f"/api/agents/{self.agent_key}/runs/"
        if path.startswith(run_prefix):
            rest = path[len(run_prefix) :]
            parts = rest.split("/")
            run_id = UUID(parts[0])
            stored = self.runs_by_id[run_id]
            if len(parts) == 1 and method == "GET":
                return httpx.Response(200, json=stored)
            if len(parts) == 1 and method == "PUT":
                body = json.loads(request.content.decode("utf-8"))
                stored = {
                    **stored,
                    **{
                        k: v
                        for k, v in body.items()
                        if k
                        not in {"expected_version", "worker_id", "transcript_format"}
                    },
                    "version": stored["version"] + 1,
                    "updated_at": datetime.now(UTC).isoformat(),
                }
                self.runs_by_id[run_id] = stored
                return httpx.Response(200, json=stored)
            if len(parts) == 2 and parts[1] == "messages" and method == "POST":
                body = json.loads(request.content.decode("utf-8"))
                msg = Message.model_validate(body["message"])
                self.delivered_messages.append(msg)
                self.conversation = self.conversation.model_copy(
                    update={
                        "messages": [*self.conversation.messages, msg],
                        "version": self.conversation.version + 1,
                    }
                )
                delivered = list(stored.get("delivered_message_ids", []))
                if str(msg.id) not in delivered:
                    delivered.append(str(msg.id))
                stored["delivered_message_ids"] = delivered
                return httpx.Response(200, json=stored)
            if len(parts) == 2 and parts[1] == "draft" and method == "PUT":
                return httpx.Response(200, json={"ok": True})

        return httpx.Response(404, json={"detail": f"Unhandled Tsuchi {method} {path}"})

    async def aclose(self) -> None:
        if self.agent_runs.expressions.tasks:
            await asyncio.gather(
                *list(self.agent_runs.expressions.tasks), return_exceptions=True
            )
        await self.agent_runs.expressions.close()
        await self.http_client.aclose()
        await self.web_client.aclose()


class _RoutineHarness:
    """In-memory mock Tsuchi + Hikari + web harness for RoutineRuns."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        catalog: dict[str, Any],
        scripted_completions: list[bytes],
    ):
        self.agent_key = "kadan"
        self.owner_id = uuid4()
        self.now = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
        self.instruction_file = tmp_path / "AGENT.md"
        self.instruction_file.write_text("Test routine instructions.", encoding="utf-8")

        self.catalog = catalog
        self.scripted_completions = list(scripted_completions)
        self.conversation = Resource(
            id=uuid4(),
            agent_key=self.agent_key,
            kind=ResourceKind.CONVERSATION,
            title="Chat",
            messages=[],
            version=1,
            created_at=self.now,
            updated_at=self.now,
        )
        self.routine_run = RoutineRun(
            id=uuid4(),
            agent_key=self.agent_key,
            source="routine",
            routine_title_snapshot="Daily Python Check",
            trigger_reason="scheduled",
            instructions_snapshot="Check Python 3.13 release highlights and summarize.",
            status="running",
            worker_id=self.owner_id,
            lease_expires_at=datetime.now(UTC) + timedelta(minutes=5),
            version=1,
            created_at=self.now,
            updated_at=self.now,
        )
        self.stored_run = self.routine_run.model_dump(mode="json")
        self.pet_expressions: list[dict[str, Any]] = []
        self.hikari_chat_requests: list[dict[str, Any]] = []
        self.web_requests: list[str] = []

        self.http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle_local)
        )
        self.web_client = httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle_web)
        )
        settings = Settings(
            tsuchi_url="http://tsuchi.test",
            hikari_url="http://hikari.test",
            agent_instruction_file=str(self.instruction_file),
        )
        self.services = LocalServices(self.http_client, settings)
        self.routine_runs = RoutineRuns(self.services, owner=self.owner_id)
        self.routine_runs.web_search_service = WebSearchService(
            http_client=self.web_client,
            rate_limiter=AsyncRateLimiter(0.0),
        )

    def _handle_web(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.web_requests.append(url)
        if url == DUCKDUCKGO_HTML_URL:
            return httpx.Response(200, text=SAMPLE_DDG_HTML)
        if url == "https://docs.python.org/3.13/whatsnew/3.13.html":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=SAMPLE_PAGE_HTML,
            )
        return httpx.Response(404, text="Not found")

    def _handle_local(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path
        method = request.method

        if host == "hikari.test":
            if method == "GET" and path == "/v1/models":
                return httpx.Response(200, json=self.catalog)
            if method == "POST" and path == "/v1/chat/completions":
                body = json.loads(request.content.decode("utf-8"))
                self.hikari_chat_requests.append(body)
                assert self.scripted_completions, "Unexpected extra routine completion"
                payload = self.scripted_completions.pop(0)
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=payload,
                )
            return httpx.Response(
                404, json={"detail": f"Unhandled Hikari {method} {path}"}
            )

        if method == "GET" and path == f"/api/agents/{self.agent_key}":
            return httpx.Response(200, json={"key": self.agent_key, "name": "Kadan"})
        if method == "GET" and path == f"/api/agents/{self.agent_key}/persona":
            return httpx.Response(
                200,
                content=b"null",
                headers={"content-type": "application/json"},
            )
        if method == "GET" and path == "/api/mcp-servers":
            return httpx.Response(200, json=[])
        if method == "GET" and path == f"/api/agents/{self.agent_key}/resources":
            kinds = set(request.url.params.get_list("kinds")) | set(
                request.url.params.get_list("kind")
            )
            if "conversation" in kinds:
                return httpx.Response(
                    200, json=[self.conversation.model_dump(mode="json")]
                )
            return httpx.Response(200, json=[])
        if (
            method == "POST"
            and path
            == f"/api/agents/{self.agent_key}/resources/{self.conversation.id}/messages"
        ):
            body = json.loads(request.content.decode("utf-8"))
            msg = Message.model_validate(body["message"])
            self.conversation = self.conversation.model_copy(
                update={
                    "messages": [*self.conversation.messages, msg],
                    "version": self.conversation.version + 1,
                }
            )
            return httpx.Response(200, json=self.conversation.model_dump(mode="json"))
        if method == "PUT" and path == f"/api/agents/{self.agent_key}/pet-expression":
            body = json.loads(request.content.decode("utf-8"))
            self.pet_expressions.append(body)
            return httpx.Response(200, json=body)

        run_path = f"/api/agents/{self.agent_key}/routine-runs/{self.routine_run.id}"
        if path == run_path and method == "GET":
            return httpx.Response(200, json=self.stored_run)
        if path == run_path and method == "PUT":
            body = json.loads(request.content.decode("utf-8"))
            transcript = list(self.stored_run.get("transcript", []))
            if "transcript" in body and body["transcript"] is not None:
                transcript = list(body["transcript"])
            if body.get("append_transcript"):
                transcript.extend(body["append_transcript"])
            self.stored_run = {
                **self.stored_run,
                "status": body["status"],
                "worker_id": body["worker_id"],
                "lease_expires_at": body["lease_expires_at"],
                "transcript": transcript,
                "error": body.get("error", self.stored_run.get("error")),
                "version": self.stored_run["version"] + 1,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            return httpx.Response(200, json=self.stored_run)
        if path == run_path + "/primary-chat-deliveries" and method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            ids = list(self.stored_run.get("primary_chat_message_ids", []))
            if body["message_id"] not in ids:
                ids.append(body["message_id"])
            self.stored_run = {
                **self.stored_run,
                "primary_chat_message_ids": ids,
                "version": self.stored_run["version"] + 1,
            }
            return httpx.Response(200, json=self.stored_run)

        return httpx.Response(404, json={"detail": f"Unhandled Tsuchi {method} {path}"})

    async def aclose(self) -> None:
        if self.routine_runs.expressions.tasks:
            await asyncio.gather(
                *list(self.routine_runs.expressions.tasks), return_exceptions=True
            )
        await self.routine_runs.close()
        await self.http_client.aclose()
        await self.web_client.aclose()


def test_web_tools_are_bound_in_primary_chat_and_routines_but_excluded_in_group_chat(
    tmp_path: Path,
):
    async def scenario():
        harness = _ChatHarness(
            tmp_path,
            catalog=_model_catalog(),
            scripted_completions=[],
        )
        routine_runs = RoutineRuns(harness.services, owner=harness.owner_id)
        try:
            chat_run = harness.create_chat_run()
            chat_tool_names = {t.name for t in harness.agent_runs.bound_tools(chat_run)}
            assert {"web_search", "web_fetch"} <= chat_tool_names
            assert set(WEB_TOOLS_BY_NAME) <= {t.name for t in CONVERSATION_TOOLS}
            assert set(WEB_TOOLS_BY_NAME) <= {t.name for t in ALL_TOOLS}

            routine_tool_names = {t.name for t in routine_runs.bound_tools()}
            assert {"web_search", "web_fetch"} <= routine_tool_names
            assert set(WEB_TOOLS_BY_NAME).isdisjoint(EXCLUDED_ROUTINE_TOOL_NAMES)

            group_run = chat_run.model_copy(
                update={
                    "trigger_message_id": None,
                    "trigger_event": RunEvent(
                        kind="group_chat",
                        content=json.dumps(
                            {
                                "room_id": str(uuid4()),
                                "participant_id": str(uuid4()),
                            }
                        ),
                    ),
                }
            )
            group_tool_names = {
                t.name for t in harness.agent_runs.bound_tools(group_run)
            }
            assert "web_search" not in group_tool_names
            assert "web_fetch" not in group_tool_names
            assert set(WEB_TOOLS_BY_NAME).isdisjoint(GROUP_CHAT_TOOLS_BY_NAME)
        finally:
            await routine_runs.close()
            await harness.aclose()

    asyncio.run(scenario())


def test_daytime_chat_web_search_and_fetch_work_with_qwen4_and_emit_reading(
    tmp_path: Path,
):
    async def scenario():
        harness = _ChatHarness(
            tmp_path,
            catalog=_model_catalog("qwen4-35b-q4-engram-q4"),
            scripted_completions=[
                _sse_tool_call(
                    "web_search",
                    {"query": "Python 3.13 release highlights", "max_results": 3},
                    call_id="call_search_1",
                ),
                _sse_tool_call(
                    "web_fetch",
                    {"url": "https://docs.python.org/3.13/whatsnew/3.13.html"},
                    call_id="call_fetch_1",
                ),
                _sse_tool_call(
                    "send_message",
                    {
                        "content": "Python 3.13 adds an improved interactive interpreter.",
                        "end_run": True,
                    },
                    call_id="call_reply_1",
                ),
            ],
        )
        try:
            run1 = harness.create_chat_run()
            await harness.agent_runs.process(run1)
            if harness.agent_runs.expressions.tasks:
                await asyncio.gather(
                    *list(harness.agent_runs.expressions.tasks),
                    return_exceptions=True,
                )

            assert harness.runs_by_id[run1.id]["status"] == "completed"
            assert [m.content for m in harness.delivered_messages] == [
                "Python 3.13 adds an improved interactive interpreter."
            ]
            assert all(
                req.get("model") == "qwen4-35b-q4-engram-q4"
                and "weight_variant" not in req
                for req in harness.hikari_chat_requests
            )
            # No privacy decision gate calls.
            assert not any(
                any(
                    q["key"] == "is_public_topic_only" for q in req.get("questions", [])
                )
                for req in harness.hikari_decision_requests
            )
            assert harness.web_requests == [
                DUCKDUCKGO_HTML_URL,
                "https://docs.python.org/3.13/whatsnew/3.13.html",
            ]
            reading_events = [
                ev
                for ev in harness.pet_expressions
                if ev.get("source") == "activity" and ev.get("state") == "reading"
            ]
            assert len(reading_events) == 2
        finally:
            await harness.aclose()

    asyncio.run(scenario())


def test_routine_runs_support_web_search_and_web_fetch_and_emit_reading(tmp_path: Path):
    async def scenario():
        harness = _RoutineHarness(
            tmp_path,
            catalog=_model_catalog("inkling-2-mini-iq4-nl"),
            scripted_completions=[
                _sse_tool_call(
                    "web_search",
                    {"query": "Python 3.13 release highlights", "max_results": 2},
                    call_id="routine_search_1",
                ),
                _sse_tool_call(
                    "web_fetch",
                    {"url": "https://docs.python.org/3.13/whatsnew/3.13.html"},
                    call_id="routine_fetch_1",
                ),
                _sse_tool_call(
                    "send_to_primary_chat",
                    {
                        "content": "Python 3.13 adds an improved interactive interpreter."
                    },
                    call_id="routine_send_1",
                ),
                _sse_tool_call("finish", {}, call_id="routine_finish_1"),
            ],
        )
        try:
            await harness.routine_runs.advance(harness.routine_run)
            if harness.routine_runs.expressions.tasks:
                await asyncio.gather(
                    *list(harness.routine_runs.expressions.tasks),
                    return_exceptions=True,
                )

            assert harness.stored_run["status"] == "completed"
            assert harness.web_requests == [
                DUCKDUCKGO_HTML_URL,
                "https://docs.python.org/3.13/whatsnew/3.13.html",
            ]
            assert all(
                "weight_variant" not in req for req in harness.hikari_chat_requests
            )
            reading_events = [
                ev
                for ev in harness.pet_expressions
                if ev.get("source") == "activity" and ev.get("state") == "reading"
            ]
            assert len(reading_events) == 2
        finally:
            await harness.aclose()

    asyncio.run(scenario())

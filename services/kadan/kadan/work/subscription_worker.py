"""Hikari WebSocket worker shim that powers Kadan Chat via external CLI subscriptions.

Connects to Hikari (`/v1/workers`, protocol v5) as `kind="subscription_llm"` with
0 VRAM requirements. Reuses Kadan's existing Work coding harness adapters
(Claude Code, Codex, Antigravity, Grok) and their Settings > Coding tools auth,
while translating OpenAI `tools` into a dynamic loopback MCP server with
suspend-and-resume tool execution so `kadan-runner` keeps full control over
memory, persona, routines, approvals, and pet expressions.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import shutil
import socket
import tempfile
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx

from ..api.config import Settings
from ..api.services import LocalServices
from .antigravity_adapter import AntigravityHarnessAdapter
from .claude_adapter import ClaudeHarnessAdapter
from .codex_adapter import CodexHarnessAdapter
from .contract import (
    HarnessAdapter,
    HarnessAvailability,
    HarnessSession,
    NormalizedEvent,
    SessionConfig,
)
from .grok_adapter import GrokHarnessAdapter

logger = logging.getLogger(__name__)

SUBSCRIPTION_PROVIDERS: tuple[str, ...] = ("claude", "codex", "antigravity", "grok")
DEFAULT_CONTEXT_LIMIT = 128_000
IDLE_SESSION_TTL_SECONDS = 600.0
HARNESS_PROBE_INTERVAL_SECONDS = 20.0
MAX_HTTP_BODY_BYTES = 8 * 1024 * 1024
CHAT_MCP_SERVER_NAME = "kadan_chat"


class SubscriptionWorkerError(Exception):
    """Structured error returned to Hikari with an HTTP status code."""

    def __init__(self, message: str, *, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class PendingToolCall:
    """An in-flight MCP `tools/call` paused waiting for Kadan's `ToolMessage`."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    future: asyncio.Future[tuple[str, bool]]


def openai_tools_to_mcp(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI function tool definitions to MCP `tools/list` descriptors."""
    mcp_tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in tools:
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function") if entry.get("type") == "function" else entry
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        schema = fn.get("parameters")
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}
        mcp_tools.append(
            {
                "name": name,
                "description": str(fn.get("description") or "").strip(),
                "inputSchema": schema,
            }
        )
    return mcp_tools


def tools_signature(tools: Sequence[dict[str, Any]] | None) -> str:
    """Stable hash of the bound OpenAI tool list."""
    if not tools:
        return "none"
    encoded = json.dumps(tools, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class DynamicToolMcpBridge:
    """Loopback HTTP JSON-RPC MCP server that suspends `tools/call` on an asyncio.Future."""

    def __init__(self, tools: Sequence[dict[str, Any]]):
        self._mcp_tools = openai_tools_to_mcp(tools)
        self._tool_names = {t["name"] for t in self._mcp_tools}
        self._token = secrets.token_urlsafe(24)
        self._server: asyncio.AbstractServer | None = None
        self._port: int | None = None
        self._closed = False
        self._inflight: dict[str, PendingToolCall] = {}
        self.pending_queue: asyncio.Queue[PendingToolCall] = asyncio.Queue()

    @property
    def url(self) -> str:
        if self._port is None:
            raise RuntimeError("DynamicToolMcpBridge is not started.")
        return f"http://127.0.0.1:{self._port}/mcp"

    @property
    def token(self) -> str:
        return self._token

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await asyncio.start_server(
            self._handle_connection, host="127.0.0.1", port=0
        )
        sockets = self._server.sockets or []
        if not sockets:
            raise RuntimeError("Failed to bind loopback MCP server.")
        self._port = int(sockets[0].getsockname()[1])

    async def close(self) -> None:
        self._closed = True
        for pending in list(self._inflight.values()):
            if not pending.future.done():
                pending.future.set_result(("Session closed.", True))
        self._inflight.clear()
        if self._server is not None:
            self._server.close()
            with suppress(Exception):
                await self._server.wait_closed()
            self._server = None
            self._port = None

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not request_line:
                return
            parts = request_line.decode("latin-1").strip().split(" ", 2)
            if len(parts) < 2:
                await self._send_http(writer, 400, {"error": "Bad request"})
                return
            method, path = parts[0].upper(), parts[1]
            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=30.0)
                if not line or line in {b"\r\n", b"\n"}:
                    break
                key, _, val = line.decode("latin-1").partition(":")
                headers[key.strip().lower()] = val.strip()

            content_length = int(headers.get("content-length") or "0")
            if content_length < 0 or content_length > MAX_HTTP_BODY_BYTES:
                await self._send_http(writer, 413, {"error": "Payload too large"})
                return
            raw_body = (
                await asyncio.wait_for(reader.readexactly(content_length), timeout=30.0)
                if content_length > 0
                else b""
            )

            auth = headers.get("authorization", "")
            prefix, _, supplied = auth.partition(" ")
            if prefix.lower() != "bearer" or not hmac.compare_digest(
                supplied.strip(), self._token
            ):
                await self._send_http(writer, 401, {"error": "Unauthorized"})
                return
            if method != "POST" or path.split("?", 1)[0] != "/mcp":
                await self._send_http(writer, 404, {"error": "Not found"})
                return

            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                await self._send_http(
                    writer,
                    400,
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    },
                )
                return

            response = await self.handle_rpc(payload)
            if response is None:
                await self._send_http(writer, 202, None)
            else:
                await self._send_http(writer, 200, response)
        except (TimeoutError, asyncio.IncompleteReadError, ConnectionError, ValueError):
            pass
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    async def _send_http(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, Any] | None,
    ) -> None:
        reason = {
            200: "OK",
            202: "Accepted",
            400: "Bad Request",
            401: "Unauthorized",
            404: "Not Found",
            413: "Payload Too Large",
        }.get(status, "OK")
        body = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else b""
        )
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(head + body)
        await writer.drain()

    async def handle_rpc(self, payload: Any) -> dict[str, Any] | None:
        if not isinstance(payload, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        rpc_id = payload.get("id")
        method = str(payload.get("method") or "")
        params = (
            payload.get("params") if isinstance(payload.get("params"), dict) else {}
        )

        # JSON-RPC notifications (no id) return 202 Accepted.
        if rpc_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": CHAT_MCP_SERVER_NAME, "version": "1.0.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {}}
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {"tools": self._mcp_tools},
            }
        if method == "tools/call":
            raw_name = str(params.get("name") or "").strip()
            args = params.get("arguments")
            if not isinstance(args, dict):
                args = {}
            if raw_name not in self._tool_names:
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": f"Unknown tool: {raw_name}",
                            }
                        ],
                        "isError": True,
                    },
                }
            if self._closed:
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "content": [{"type": "text", "text": "Session closed."}],
                        "isError": True,
                    },
                }
            loop = asyncio.get_running_loop()
            pending = PendingToolCall(
                call_id=f"call_{uuid4().hex[:16]}",
                name=raw_name,
                arguments=args,
                future=loop.create_future(),
            )
            self._inflight[pending.call_id] = pending
            await self.pending_queue.put(pending)
            try:
                text, is_error = await pending.future
            finally:
                self._inflight.pop(pending.call_id, None)
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_error,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def _extract_message_text_and_images(
    message: dict[str, Any],
) -> tuple[str, list[str]]:
    """Extract plain text and image data URLs from an OpenAI or Hikari ChatMessage."""
    images: list[str] = []
    if isinstance(message.get("images"), list):
        for img in message["images"]:
            if isinstance(img, str) and img:
                images.append(img)
    text_parts: list[str] = []
    content = message.get("content")
    if isinstance(content, str):
        if content:
            text_parts.append(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and isinstance(part.get("text"), str):
                if part["text"]:
                    text_parts.append(part["text"])
            elif ptype == "image_url":
                url_obj = part.get("image_url")
                url = (
                    url_obj.get("url")
                    if isinstance(url_obj, dict)
                    else url_obj
                    if isinstance(url_obj, str)
                    else None
                )
                if isinstance(url, str) and url:
                    images.append(url)
    raw_text = message.get("text")
    if isinstance(raw_text, str) and raw_text:
        text_parts.append(raw_text)
    return "\n".join(text_parts), images


def _canonical_tool_arguments(raw_args: Any) -> str:
    """Serialize tool call arguments deterministically across dict and JSON-string forms."""
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, sort_keys=True, ensure_ascii=False)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return ""
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return raw_args
        return json.dumps(parsed, sort_keys=True, ensure_ascii=False)
    return ""


def _normalize_message_for_prefix(message: dict[str, Any]) -> dict[str, Any]:
    """Canonical representation of an OpenAI message for prefix matching."""
    text, images = _extract_message_text_and_images(message)
    norm: dict[str, Any] = {
        "role": str(message.get("role") or ""),
        "text": text,
        "images": len(images),
    }
    if message.get("tool_call_id"):
        norm["tool_call_id"] = str(message["tool_call_id"])
    if message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"]:
            if isinstance(call, dict):
                fn = (
                    call.get("function")
                    if isinstance(call.get("function"), dict)
                    else {}
                )
                calls.append(
                    {
                        "id": str(call.get("id") or ""),
                        "name": str(fn.get("name") or ""),
                        "arguments": _canonical_tool_arguments(fn.get("arguments")),
                    }
                )
        norm["tool_calls"] = calls
    return norm


def _split_system_and_chat_messages(
    messages: Sequence[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Separate leading system prompt(s) from the chat transcript."""
    system_parts: list[str] = []
    chat_messages: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "")
        if role == "system" and not chat_messages:
            text, _ = _extract_message_text_and_images(msg)
            if text.strip():
                system_parts.append(text.strip())
        else:
            chat_messages.append(msg)
    return "\n\n".join(system_parts), chat_messages


def _is_observation_tool_message(msg: dict[str, Any]) -> bool:
    """Return True for Kadan runner's synthetic `observation_*` tool call/result entries."""
    role = msg.get("role")
    if role == "tool":
        return str(msg.get("tool_call_id") or "").startswith("observation_")
    if role == "assistant":
        calls = msg.get("tool_calls") or []
        return bool(calls) and all(
            isinstance(call, dict)
            and str(call.get("id") or "").startswith("observation_")
            for call in calls
        )
    return False


def _render_initial_prompt(
    chat_messages: Sequence[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Build the initial prompt + images from a chat transcript."""
    if not chat_messages:
        return "Continue.", []
    if len(chat_messages) == 1 and chat_messages[0].get("role") == "user":
        text, images = _extract_message_text_and_images(chat_messages[0])
        return text or "Continue.", images

    # Kadan's runner appends synthetic `observation_*` tool pairs (e.g.
    # `message_attachments`) immediately after a user message with attachments.
    # Keep the trailing user message and its observations together as the current
    # turn so attached images are never dropped into plain-text history.
    trailing_user_idx: int | None = None
    scan = len(chat_messages) - 1
    while scan >= 0 and _is_observation_tool_message(chat_messages[scan]):
        scan -= 1
    if scan >= 0 and chat_messages[scan].get("role") == "user":
        trailing_user_idx = scan

    history_end = (
        trailing_user_idx if trailing_user_idx is not None else len(chat_messages)
    )
    lines: list[str] = []
    if history_end > 0:
        lines.append("[Conversation history]")
    for idx in range(history_end):
        msg = chat_messages[idx]
        role = str(msg.get("role") or "user")
        text, _imgs = _extract_message_text_and_images(msg)
        if role == "user":
            lines.append(f"User: {text}")
        elif role == "assistant":
            if text:
                lines.append(f"Assistant: {text}")
            if not _is_observation_tool_message(msg):
                for call in msg.get("tool_calls") or []:
                    if isinstance(call, dict):
                        fn = call.get("function") or {}
                        lines.append(
                            f"Assistant called tool {fn.get('name')}({_canonical_tool_arguments(fn.get('arguments'))})"
                        )
        elif role == "tool":
            name = msg.get("name") or msg.get("tool_call_id") or "tool"
            if _is_observation_tool_message(msg):
                lines.append(f"[Observation {name}]: {text}")
            else:
                lines.append(f"Tool result ({name}): {text}")
        elif role == "system" and text:
            lines.append(f"System note: {text}")

    if trailing_user_idx is not None:
        user_text, latest_images = _extract_message_text_and_images(
            chat_messages[trailing_user_idx]
        )
        turn_notes: list[str] = []
        for msg in chat_messages[trailing_user_idx + 1 :]:
            if msg.get("role") == "tool":
                obs_text, obs_imgs = _extract_message_text_and_images(msg)
                if obs_imgs:
                    latest_images.extend(obs_imgs)
                if obs_text.strip():
                    name = msg.get("name") or "observation"
                    turn_notes.append(f"[Observation {name}]: {obs_text.strip()}")
        prompt_parts: list[str] = []
        if lines:
            prompt_parts.append("\n".join(lines))
        prompt_parts.append(user_text or "Continue.")
        prompt_parts.extend(turn_notes)
        return "\n\n".join(prompt_parts), latest_images

    _last_text, last_imgs = _extract_message_text_and_images(chat_messages[-1])
    lines.append("")
    lines.append("Continue based on the conversation above.")
    return "\n".join(lines), last_imgs


def _build_chat_system_prompt(base_system: str, has_tools: bool) -> str:
    parts: list[str] = []
    if base_system.strip():
        parts.append(base_system.strip())
    if has_tools:
        parts.append(
            "You are the Kadan agent described above, speaking directly to the user in "
            "first person. Stay in that persona and never refer to yourself in the third "
            "person or as a separate coding assistant. Only use the Kadan tools provided "
            "to you; do not attempt to run shell commands, edit files, or inspect the "
            "host filesystem directly."
        )
    else:
        parts.append(
            "You are answering a direct text completion request inside Kadan. "
            "Respond with plain text only and do not invoke tools."
        )
    return "\n\n".join(parts)


def _format_system_prompt_delta(previous: str, current: str) -> str:
    """Summarize newly added or modified system prompt lines for a warm session."""
    if not current.strip() or previous == current:
        return ""
    prev_lines = set(previous.splitlines())
    changed = [
        line for line in current.splitlines() if line.strip() and line not in prev_lines
    ]
    if not changed:
        return ""
    summary = "\n".join(changed[:40])
    if len(summary) > 3000:
        summary = summary[:3000] + "\n..."
    return f"[Updated agent context]\n{summary}"


@dataclass
class StepOutcome:
    """Result of one Hikari `POST /v1/chat/completions` step."""

    text: str
    finish_reason: str  # "stop" | "tool_calls"
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    reasoning_content: str | None = None


class SubscriptionChatSession:
    """Manages one live CLI harness process with suspend-and-resume MCP tool calls."""

    def __init__(
        self,
        *,
        provider: str,
        display_name: str,
        model: str | None,
        effort: str | None,
        tools_sig: str,
        tools: Sequence[dict[str, Any]],
        harness_session: HarnessSession,
        bridge: DynamicToolMcpBridge | None,
        working_dir: Path,
    ):
        self.provider = provider
        self.display_name = display_name
        self.model = model
        self.effort = effort
        self.tools_sig = tools_sig
        self.tools = list(tools)
        self.harness_session = harness_session
        self.bridge = bridge
        self.working_dir = working_dir
        self.last_used = time.monotonic()

        self._event_queue: asyncio.Queue[NormalizedEvent | Exception | None] = (
            asyncio.Queue()
        )
        self._turn_task: asyncio.Task[None] | None = None
        self._inflight_call: PendingToolCall | None = None
        self._queued_calls: deque[PendingToolCall] = deque()
        self._synced_prefix: list[dict[str, Any]] = []
        self._synced_chat_prefix: list[dict[str, Any]] = []
        self._turn_base_chat_prefix: list[dict[str, Any]] = []
        self._last_system_prompt: str = ""
        self._closed = False

    def matches_config(
        self,
        provider: str,
        model: str | None,
        effort: str | None,
        tools_sig: str,
    ) -> bool:
        return (
            not self._closed
            and self.provider == provider
            and self.model == model
            and self.effort == effort
            and self.tools_sig == tools_sig
        )

    def can_resume_tool_call(self, norm_messages: list[dict[str, Any]]) -> str | None:
        """If messages append the expected ToolMessage for our suspended MCP call, return its output text."""
        if self._inflight_call is None:
            return None
        prefix_len = len(self._synced_prefix)
        if len(norm_messages) < prefix_len + 2:
            return None
        if norm_messages[:prefix_len] != self._synced_prefix:
            return None
        tail = norm_messages[prefix_len:]
        # Expect assistant tool_call message followed by tool message with matching tool_call_id.
        tool_msg = tail[-1]
        if (
            tool_msg.get("role") == "tool"
            and tool_msg.get("tool_call_id") == self._inflight_call.call_id
        ):
            return str(tool_msg.get("text") or "")
        return None

    def can_continue_warm_turn(
        self,
        raw_messages: Sequence[dict[str, Any]],
        system_prompt: str,
    ) -> tuple[str, list[str]] | None:
        """Check if a completed warm session can accept the next user message cleanly."""
        if self._inflight_call is not None or self._turn_task is not None:
            return None
        _, chat_raw = _split_system_and_chat_messages(raw_messages)
        chat_norm = [_normalize_message_for_prefix(m) for m in chat_raw]
        new_raw: list[dict[str, Any]] | None = None
        for candidate_prefix in (self._synced_chat_prefix, self._turn_base_chat_prefix):
            prefix_len = len(candidate_prefix)
            if (
                prefix_len > 0
                and len(chat_norm) > prefix_len
                and chat_norm[:prefix_len] == candidate_prefix
            ):
                tail = list(chat_raw[prefix_len:])
                if not any(
                    m.get("role") == "tool" and not _is_observation_tool_message(m)
                    for m in tail
                ):
                    new_raw = tail
                    break
        if new_raw is None:
            return None
        user_messages = [m for m in new_raw if m.get("role") == "user"]
        if len(user_messages) != 1:
            return None
        text, images = _extract_message_text_and_images(user_messages[0])
        prompt_parts: list[str] = []
        delta = _format_system_prompt_delta(self._last_system_prompt, system_prompt)
        if delta:
            prompt_parts.append(delta)
        for msg in new_raw:
            if msg.get("role") == "system":
                note, _ = _extract_message_text_and_images(msg)
                if note.strip():
                    prompt_parts.append(f"System note: {note.strip()}")
            elif msg.get("role") == "tool" and _is_observation_tool_message(msg):
                obs_text, obs_imgs = _extract_message_text_and_images(msg)
                if obs_imgs:
                    images.extend(obs_imgs)
                if obs_text.strip():
                    name = msg.get("name") or "observation"
                    prompt_parts.append(f"[Observation {name}]: {obs_text.strip()}")
        prompt_parts.append(text or "Continue.")
        return "\n\n".join(prompt_parts), images

    async def _run_turn_pump(self, prompt: str, images: Sequence[str] | None) -> None:
        try:
            if images and self.harness_session.supports_images:
                stream = self.harness_session.start_turn(prompt, images=images)  # type: ignore[call-arg]
            else:
                stream = self.harness_session.start_turn(prompt)
            async for event in stream:
                await self._event_queue.put(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._event_queue.put(exc)
        finally:
            await self._event_queue.put(None)

    def _start_turn_task(self, prompt: str, images: Sequence[str] | None) -> None:
        if images and not self.harness_session.supports_images:
            raise SubscriptionWorkerError(
                f"{self.display_name} does not support image attachments in Chat right now. "
                "Remove the image or switch to Claude, Codex, or Local AI.",
                status_code=400,
            )
        self._event_queue = asyncio.Queue()
        self._turn_task = asyncio.create_task(self._run_turn_pump(prompt, images))

    async def _drain_until_yield(
        self,
        *,
        on_text_delta: Callable[[str], Awaitable[None]] | None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None,
    ) -> StepOutcome:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        final_assistant_text = ""

        # If a previous parallel MCP burst queued another call, emit it immediately.
        if self._queued_calls:
            next_call = self._queued_calls.popleft()
            self._inflight_call = next_call
            return StepOutcome(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "id": next_call.call_id,
                        "type": "function",
                        "function": {
                            "name": next_call.name,
                            "arguments": json.dumps(
                                next_call.arguments, ensure_ascii=False
                            ),
                        },
                    }
                ],
            )

        while True:
            event_task = asyncio.create_task(self._event_queue.get())
            wait_set: set[asyncio.Task[Any]] = {event_task}
            mcp_task: asyncio.Task[PendingToolCall] | None = None
            if self.bridge is not None:
                mcp_task = asyncio.create_task(self.bridge.pending_queue.get())
                wait_set.add(mcp_task)

            try:
                done, pending = await asyncio.wait(
                    wait_set, return_when=asyncio.FIRST_COMPLETED
                )
            except asyncio.CancelledError:
                for task in wait_set:
                    task.cancel()
                raise

            for task in pending:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

            # Prioritize pending MCP tool calls if both arrived simultaneously.
            if mcp_task is not None and mcp_task in done:
                pending_call = mcp_task.result()
                # Also drain any additional simultaneous MCP calls into queued_calls.
                while self.bridge is not None and not self.bridge.pending_queue.empty():
                    self._queued_calls.append(self.bridge.pending_queue.get_nowait())
                # If event_task also completed, put its event back so nothing is lost.
                if event_task in done:
                    # Process any text delta before yielding tool call.
                    item = event_task.result()
                    if isinstance(item, NormalizedEvent):
                        if item.kind == "text_delta" and item.text:
                            text_parts.append(item.text)
                            if on_text_delta is not None:
                                await on_text_delta(item.text)
                        elif item.kind == "reasoning_delta" and item.text:
                            reasoning_parts.append(item.text)
                            if on_reasoning_delta is not None:
                                await on_reasoning_delta(item.text)
                self._inflight_call = pending_call
                return StepOutcome(
                    text="".join(text_parts),
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": pending_call.call_id,
                            "type": "function",
                            "function": {
                                "name": pending_call.name,
                                "arguments": json.dumps(
                                    pending_call.arguments, ensure_ascii=False
                                ),
                            },
                        }
                    ],
                    reasoning_content="".join(reasoning_parts) or None,
                )

            item = event_task.result()
            if item is None:
                # Turn pump ended.
                self._turn_task = None
                final_text = "".join(text_parts) or final_assistant_text
                return StepOutcome(
                    text=final_text,
                    finish_reason="stop",
                    reasoning_content="".join(reasoning_parts) or None,
                )
            if isinstance(item, Exception):
                self._turn_task = None
                if isinstance(item, SubscriptionWorkerError):
                    raise item
                raise SubscriptionWorkerError(str(item), status_code=502) from item

            ev = item
            if ev.kind == "text_delta" and ev.text:
                text_parts.append(ev.text)
                if on_text_delta is not None:
                    await on_text_delta(ev.text)
            elif ev.kind == "reasoning_delta" and ev.text:
                reasoning_parts.append(ev.text)
                if on_reasoning_delta is not None:
                    await on_reasoning_delta(ev.text)
            elif ev.kind == "assistant_message" and ev.text:
                final_assistant_text = ev.text
            elif ev.kind == "error":
                # Keep reading until turn_completed unless fatal; record message.
                logger.warning(
                    "%s emitted error event: %s", self.display_name, ev.error or ev.text
                )
            elif ev.kind == "turn_completed":
                self._turn_task = None
                if ev.terminal_status == "failed":
                    raise SubscriptionWorkerError(
                        ev.error
                        or f"{self.display_name} failed to complete this turn.",
                        status_code=502,
                    )
                if ev.terminal_status in {"interrupted", "cancelled"}:
                    raise SubscriptionWorkerError(
                        "Inference cancelled.", status_code=499
                    )
                final_text = "".join(text_parts) or ev.text or final_assistant_text
                if not text_parts and final_text and on_text_delta is not None:
                    await on_text_delta(final_text)
                return StepOutcome(
                    text=final_text,
                    finish_reason="stop",
                    reasoning_content="".join(reasoning_parts) or None,
                )

    async def start_fresh(
        self,
        raw_messages: Sequence[dict[str, Any]],
        norm_messages: list[dict[str, Any]],
        system_prompt: str,
        *,
        on_text_delta: Callable[[str], Awaitable[None]] | None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None,
    ) -> StepOutcome:
        _, chat_messages = _split_system_and_chat_messages(raw_messages)
        prompt, images = _render_initial_prompt(chat_messages)
        chat_norm = [_normalize_message_for_prefix(m) for m in chat_messages]
        self._last_system_prompt = system_prompt
        self._synced_prefix = list(norm_messages)
        self._synced_chat_prefix = list(chat_norm)
        self._turn_base_chat_prefix = list(chat_norm)
        self._start_turn_task(prompt, images)
        self.last_used = time.monotonic()
        return await self._drain_until_yield(
            on_text_delta=on_text_delta,
            on_reasoning_delta=on_reasoning_delta,
        )

    async def resume_tool_call(
        self,
        tool_output: str,
        raw_messages: Sequence[dict[str, Any]],
        norm_messages: list[dict[str, Any]],
        *,
        on_text_delta: Callable[[str], Awaitable[None]] | None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None,
    ) -> StepOutcome:
        assert self._inflight_call is not None
        pending = self._inflight_call
        self._inflight_call = None
        _, chat_messages = _split_system_and_chat_messages(raw_messages)
        self._synced_prefix = list(norm_messages)
        self._synced_chat_prefix = [
            _normalize_message_for_prefix(m) for m in chat_messages
        ]
        self.last_used = time.monotonic()
        if not pending.future.done():
            pending.future.set_result((tool_output, False))
        return await self._drain_until_yield(
            on_text_delta=on_text_delta,
            on_reasoning_delta=on_reasoning_delta,
        )

    async def continue_warm(
        self,
        prompt: str,
        images: Sequence[str],
        raw_messages: Sequence[dict[str, Any]],
        norm_messages: list[dict[str, Any]],
        system_prompt: str,
        *,
        on_text_delta: Callable[[str], Awaitable[None]] | None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None,
    ) -> StepOutcome:
        _, chat_messages = _split_system_and_chat_messages(raw_messages)
        chat_norm = [_normalize_message_for_prefix(m) for m in chat_messages]
        self._last_system_prompt = system_prompt
        self._synced_prefix = list(norm_messages)
        self._synced_chat_prefix = list(chat_norm)
        self._turn_base_chat_prefix = list(chat_norm)
        self._start_turn_task(prompt, images)
        self.last_used = time.monotonic()
        return await self._drain_until_yield(
            on_text_delta=on_text_delta,
            on_reasoning_delta=on_reasoning_delta,
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._inflight_call is not None and not self._inflight_call.future.done():
            self._inflight_call.future.set_result(("Session cancelled.", True))
        self._inflight_call = None
        while self._queued_calls:
            queued = self._queued_calls.popleft()
            if not queued.future.done():
                queued.future.set_result(("Session cancelled.", True))
        if self._turn_task is not None and not self._turn_task.done():
            with suppress(Exception):
                await self.harness_session.interrupt()
            self._turn_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._turn_task
        self._turn_task = None
        if self.bridge is not None:
            with suppress(Exception):
                await self.bridge.close()
        with suppress(Exception):
            await self.harness_session.close()
        shutil.rmtree(self.working_dir, ignore_errors=True)


class SubscriptionWorkerEngine:
    """Routes Hikari chat jobs to Kadan's subscription harness adapters."""

    def __init__(
        self,
        services: LocalServices,
        adapters: dict[str, HarnessAdapter] | None = None,
    ):
        self.services = services
        self.adapters: dict[str, HarnessAdapter] = adapters or {
            "claude": ClaudeHarnessAdapter(),
            "codex": CodexHarnessAdapter(),
            "antigravity": AntigravityHarnessAdapter(),
            "grok": GrokHarnessAdapter(),
        }
        self._sessions: dict[str, SubscriptionChatSession] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._availability: dict[str, HarnessAvailability] = {}
        self._default_backend: dict[str, Any] = {
            "mode": "local",
            "subscription": {"provider": None, "model": None, "effort": None},
        }

    def set_chat_backend(self, config: dict[str, Any]) -> None:
        if isinstance(config, dict):
            self._default_backend = config

    def _lock_for(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    async def probe_harnesses(self) -> dict[str, Any]:
        """Probe all 4 subscription harnesses and return a Hikari SubscriptionWorkerStatus dict."""
        results = await asyncio.gather(
            *(
                self._probe_one(provider, adapter)
                for provider, adapter in self.adapters.items()
            )
        )
        harnesses_payload: list[dict[str, Any]] = []
        for avail in results:
            if avail is None:
                continue
            self._availability[avail.harness_id] = avail
            harnesses_payload.append(
                {
                    "harness_id": avail.harness_id,
                    "display_name": avail.display_name,
                    "installed": avail.installed,
                    "ready": avail.installed and avail.auth.status == "ready",
                    "auth_status": avail.auth.status,
                    "account_label": avail.auth.account_label,
                    "message": avail.auth.message,
                    "models": [
                        {
                            "id": m.id,
                            "label": m.label,
                            "description": m.description,
                            "options": dict(m.options),
                        }
                        for m in avail.models
                        if m.available
                    ],
                    "default_model": avail.default_model,
                    "supports_images": avail.supports_images,
                }
            )
        return {
            "connected": True,
            "ready": False,  # Computed by Hikari against active chat_backend.
            "context_limit": DEFAULT_CONTEXT_LIMIT,
            "harnesses": harnesses_payload,
        }

    async def _probe_one(
        self, provider: str, adapter: HarnessAdapter
    ) -> HarnessAvailability | None:
        try:
            return await adapter.check_availability(self.services)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Harness probe failed for %s: %s", provider, exc)
            return None

    async def _close_session(self, conversation_key: str) -> None:
        existing = self._sessions.pop(conversation_key, None)
        if existing is not None:
            await existing.close()

    async def reap_idle_sessions(self) -> None:
        now = time.monotonic()
        expired = [
            key
            for key, sess in self._sessions.items()
            if (now - sess.last_used) > IDLE_SESSION_TTL_SECONDS
        ]
        for key in expired:
            await self._close_session(key)

    async def close_all(self) -> None:
        keys = list(self._sessions.keys())
        for key in keys:
            await self._close_session(key)

    def _resolve_subscription(
        self, task_input: dict[str, Any]
    ) -> tuple[str, str | None, str | None]:
        backend = task_input.get("chat_backend")
        if not isinstance(backend, dict):
            backend = self._default_backend
        sub = backend.get("subscription") if isinstance(backend, dict) else None
        if not isinstance(sub, dict):
            sub = {}
        provider = str(sub.get("provider") or "").strip().lower()
        if not provider or provider not in self.adapters:
            raise SubscriptionWorkerError(
                "Choose a subscription provider in Settings › AI models before chatting.",
                status_code=503,
            )
        model = str(sub.get("model") or "").strip() or None
        effort = str(sub.get("effort") or "").strip() or None
        # Allow per-request reasoning_effort when no fixed subscription effort is pinned.
        if not effort and isinstance(task_input.get("reasoning_effort"), str):
            effort = task_input["reasoning_effort"].strip() or None
        return provider, model, effort

    async def _create_session(
        self,
        *,
        provider: str,
        model: str | None,
        effort: str | None,
        tools: Sequence[dict[str, Any]],
        system_prompt: str,
    ) -> SubscriptionChatSession:
        adapter = self.adapters[provider]
        avail = self._availability.get(provider)
        if avail is None:
            avail = await adapter.check_availability(self.services)
            self._availability[provider] = avail
        if not avail.installed:
            raise SubscriptionWorkerError(
                f"{avail.display_name} is not installed on this computer. "
                "Install its CLI or switch back to Local AI in Settings › AI models.",
                status_code=503,
            )
        if avail.auth.status != "ready":
            raise SubscriptionWorkerError(
                f"Sign in to {avail.display_name} in Settings › Coding tools before chatting.",
                status_code=503,
            )

        resolved_model = model or avail.default_model
        bridge: DynamicToolMcpBridge | None = None
        if tools:
            bridge = DynamicToolMcpBridge(tools)
            await bridge.start()

        working_dir = Path(tempfile.mkdtemp(prefix=f"kadan-sub-{provider}-"))
        model_options: dict[str, Any] = {}
        if effort:
            model_options["effort"] = effort

        config = SessionConfig(
            thread_id=uuid4(),
            working_dir=str(working_dir),
            model=resolved_model,
            model_options=model_options,
            permission_mode="full_auto",
            mcp_url=bridge.url if bridge is not None else None,
            mcp_token=bridge.token if bridge is not None else None,
            mcp_server_name=CHAT_MCP_SERVER_NAME,
            system_prompt=_build_chat_system_prompt(system_prompt, bool(tools)),
            disable_builtin_tools=True,
        )
        try:
            harness_session = await adapter.open_session(config, self.services)
        except Exception as exc:
            if bridge is not None:
                await bridge.close()
            shutil.rmtree(working_dir, ignore_errors=True)
            raise SubscriptionWorkerError(str(exc), status_code=502) from exc

        return SubscriptionChatSession(
            provider=provider,
            display_name=avail.display_name,
            model=resolved_model,
            effort=effort,
            tools_sig=tools_signature(tools),
            tools=tools,
            harness_session=harness_session,
            bridge=bridge,
            working_dir=working_dir,
        )

    async def execute_chat(
        self,
        task_input: dict[str, Any],
        *,
        on_model_ready: Callable[[str], Awaitable[None]] | None = None,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        provider, model, effort = self._resolve_subscription(task_input)
        avail = self._availability.get(provider)
        resolved_model = model or (avail.default_model if avail else None)
        model_tag = (
            f"subscription:{provider}:{resolved_model}"
            if resolved_model
            else f"subscription:{provider}"
        )
        if on_model_ready is not None:
            await on_model_ready(model_tag)

        raw_messages = task_input.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise SubscriptionWorkerError(
                "Chat request has no messages.", status_code=400
            )
        tools = task_input.get("tools")
        tool_list = tools if isinstance(tools, list) else []
        reuse_prefix = bool(task_input.get("reuse_prefix", True))
        conversation_id = task_input.get("conversation_id")
        is_stateless = (
            not conversation_id
            or not reuse_prefix
            or not tool_list
            and not conversation_id
        )

        system_prompt, _ = _split_system_and_chat_messages(raw_messages)
        t_sig = tools_signature(tool_list)
        norm_messages = [_normalize_message_for_prefix(m) for m in raw_messages]

        if is_stateless:
            session = await self._create_session(
                provider=provider,
                model=resolved_model,
                effort=effort,
                tools=tool_list,
                system_prompt=system_prompt,
            )
            try:
                outcome = await session.start_fresh(
                    raw_messages,
                    norm_messages,
                    system_prompt,
                    on_text_delta=on_text_delta,
                    on_reasoning_delta=on_reasoning_delta,
                )
            finally:
                await session.close()
        else:
            conv_key = str(conversation_id)
            async with self._lock_for(conv_key):
                existing = self._sessions.get(conv_key)
                if existing is not None and not existing.matches_config(
                    provider, resolved_model, effort, t_sig
                ):
                    await self._close_session(conv_key)
                    existing = None

                try:
                    if existing is not None:
                        resumed_output = existing.can_resume_tool_call(norm_messages)
                        if resumed_output is not None:
                            outcome = await existing.resume_tool_call(
                                resumed_output,
                                raw_messages,
                                norm_messages,
                                on_text_delta=on_text_delta,
                                on_reasoning_delta=on_reasoning_delta,
                            )
                        else:
                            warm_next = existing.can_continue_warm_turn(
                                raw_messages, system_prompt
                            )
                            if warm_next is not None:
                                next_prompt, next_images = warm_next
                                outcome = await existing.continue_warm(
                                    next_prompt,
                                    next_images,
                                    raw_messages,
                                    norm_messages,
                                    system_prompt,
                                    on_text_delta=on_text_delta,
                                    on_reasoning_delta=on_reasoning_delta,
                                )
                            else:
                                await self._close_session(conv_key)
                                existing = None

                    if existing is None:
                        session = await self._create_session(
                            provider=provider,
                            model=resolved_model,
                            effort=effort,
                            tools=tool_list,
                            system_prompt=system_prompt,
                        )
                        self._sessions[conv_key] = session
                        outcome = await session.start_fresh(
                            raw_messages,
                            norm_messages,
                            system_prompt,
                            on_text_delta=on_text_delta,
                            on_reasoning_delta=on_reasoning_delta,
                        )
                except BaseException:
                    # Drop broken or cancelled sessions so the next step starts clean.
                    await self._close_session(conv_key)
                    raise

        result: dict[str, Any] = {
            "text": outcome.text,
            "finish_reason": outcome.finish_reason,
            "model": model_tag,
        }
        if outcome.reasoning_content:
            result["reasoning_content"] = outcome.reasoning_content
        if outcome.tool_calls:
            result["tool_calls"] = outcome.tool_calls
        return result


def _hikari_ws_url(http_url: str) -> str:
    parsed = urlsplit(http_url.rstrip("/"))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/") + "/v1/workers"
    return urlunsplit((scheme, parsed.netloc, path, "", ""))


def _machine_info() -> dict[str, Any]:
    host = socket.gethostname() or "localhost"
    return {
        "id": f"subscription-{host}",
        "name": host,
        "ram_free": 0,
        "physical_ram_free": 0,
        "devices": [],
    }


class SubscriptionWorkerClient:
    """Protocol v5 Hikari WebSocket client hosting `SubscriptionWorkerEngine`."""

    def __init__(
        self,
        *,
        hikari_url: str,
        worker_token: str,
        engine: SubscriptionWorkerEngine,
        instance_id: str | None = None,
    ):
        self.hikari_url = hikari_url
        self.worker_token = worker_token
        self.engine = engine
        self.instance_id = instance_id or f"subscription-{uuid4().hex[:8]}"
        self._active_jobs: dict[str, asyncio.Task[None]] = {}
        self._send_lock = asyncio.Lock()
        self._loaded = False

    async def _send(self, ws: Any, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            await ws.send(json.dumps(payload, ensure_ascii=False))

    async def _handle_job(self, ws: Any, message: dict[str, Any]) -> None:
        job_id = str(message.get("id") or "")
        task_input = (
            message.get("input") if isinstance(message.get("input"), dict) else {}
        )
        await self._send(
            ws,
            {"id": job_id, "state": "queued", "worker": "subscription_llm"},
        )

        model_announced = False

        async def on_model_ready(model_tag: str) -> None:
            nonlocal model_announced
            if model_announced:
                return
            model_announced = True
            await self._send(
                ws,
                {
                    "id": job_id,
                    "state": "running",
                    "worker": "subscription_llm",
                    "model": model_tag,
                    "context": {
                        "limit": DEFAULT_CONTEXT_LIMIT,
                        "architecture_limit": DEFAULT_CONTEXT_LIMIT,
                    },
                },
            )

        async def on_text_delta(chunk: str) -> None:
            await self._send(
                ws,
                {
                    "id": job_id,
                    "state": "content",
                    "worker": "subscription_llm",
                    "content": chunk,
                },
            )

        async def on_reasoning_delta(chunk: str) -> None:
            await self._send(
                ws,
                {
                    "id": job_id,
                    "state": "reasoning",
                    "worker": "subscription_llm",
                    "content": chunk,
                },
            )

        try:
            result = await self.engine.execute_chat(
                task_input,
                on_model_ready=on_model_ready,
                on_text_delta=on_text_delta,
                on_reasoning_delta=on_reasoning_delta,
            )
            await self._send(
                ws,
                {
                    "id": job_id,
                    "state": "succeeded",
                    "worker": "subscription_llm",
                    "model": result.get("model"),
                    "result": result,
                },
            )
        except asyncio.CancelledError:
            with suppress(Exception):
                await self._send(
                    ws,
                    {
                        "id": job_id,
                        "state": "cancelled",
                        "worker": "subscription_llm",
                        "error": "Inference cancelled.",
                        "status_code": 499,
                    },
                )
        except SubscriptionWorkerError as exc:
            state = "cancelled" if exc.status_code == 499 else "failed"
            with suppress(Exception):
                await self._send(
                    ws,
                    {
                        "id": job_id,
                        "state": state,
                        "worker": "subscription_llm",
                        "error": str(exc),
                        "status_code": exc.status_code,
                    },
                )
        except Exception as exc:
            logger.exception("Subscription worker job %s failed", job_id)
            with suppress(Exception):
                await self._send(
                    ws,
                    {
                        "id": job_id,
                        "state": "failed",
                        "worker": "subscription_llm",
                        "error": str(exc) or "Subscription inference failed.",
                        "status_code": 502,
                    },
                )
        finally:
            self._active_jobs.pop(job_id, None)

    async def _probe_loop(self, ws: Any, last_payload: dict[str, Any]) -> None:
        prev = json.dumps(last_payload, sort_keys=True)
        first = True
        while True:
            if first:
                first = False
            else:
                await asyncio.sleep(HARNESS_PROBE_INTERVAL_SECONDS)
                await self.engine.reap_idle_sessions()
            snapshot = await self.engine.probe_harnesses()
            encoded = json.dumps(snapshot, sort_keys=True)
            if encoded != prev:
                prev = encoded
                await self._send(
                    ws,
                    {"state": "subscription", "subscription": snapshot},
                )

    async def _handle_message(self, ws: Any, msg: dict[str, Any]) -> None:
        command = msg.get("command")
        if command == "requirement":
            await self._send(
                ws,
                {
                    "id": msg.get("id"),
                    "state": "requirement",
                    "worker": "subscription_llm",
                    "model": "",
                    "minimum": [0, 0],
                    "preferred": [0, 0],
                    "device_floor": 0,
                },
            )
        elif command == "load":
            self._loaded = True
            await self._send(
                ws,
                {
                    "id": msg.get("id"),
                    "state": "control",
                    "worker": "subscription_llm",
                    "ok": True,
                    "error": None,
                },
            )
        elif command == "offload":
            self._loaded = False
            await self._send(
                ws,
                {
                    "id": msg.get("id"),
                    "state": "control",
                    "worker": "subscription_llm",
                    "ok": True,
                    "error": None,
                },
            )
            await self._send(
                ws,
                {
                    "state": "worker",
                    "worker": "subscription_llm",
                    "loaded": False,
                    "budget": [0],
                    "event": "offloaded",
                },
            )
        elif command == "status":
            await self._send(
                ws,
                {
                    "id": msg.get("id"),
                    "state": "status",
                    "machine": _machine_info(),
                    "workers": [
                        {
                            "worker": "subscription_llm",
                            "loaded": self._loaded,
                            "releasing": False,
                            "budget": [0],
                            "used": [0],
                        }
                    ],
                },
            )
        elif command == "is_busy":
            await self._send(
                ws,
                {
                    "id": msg.get("id"),
                    "state": "control",
                    "worker": "subscription_llm",
                    "ok": True,
                    "busy": bool(self._active_jobs),
                },
            )
        elif command == "configure_subscription":
            cfg = msg.get("chat_backend")
            if isinstance(cfg, dict):
                self.engine.set_chat_backend(cfg)
            fresh = await self.engine.probe_harnesses()
            await self._send(ws, {"state": "subscription", "subscription": fresh})
        elif command == "cancel":
            job_id = str(msg.get("id") or "")
            task = self._active_jobs.get(job_id)
            if task is not None and not task.done():
                task.cancel()
        elif command == "submit":
            job_id = str(msg.get("id") or "")
            if not job_id:
                return
            operation = str(msg.get("operation") or "completion")
            if operation in {"configure", "load", "unload"}:
                await self._send(
                    ws,
                    {"id": job_id, "state": "queued", "worker": "subscription_llm"},
                )
                await self._send(
                    ws,
                    {
                        "id": job_id,
                        "state": "succeeded",
                        "worker": "subscription_llm",
                        "result": {},
                    },
                )
            else:
                self._active_jobs[job_id] = asyncio.create_task(
                    self._handle_job(ws, msg)
                )

    async def run_once(self) -> None:
        import websockets

        ws_url = _hikari_ws_url(self.hikari_url)
        headers: dict[str, str] = {}
        if self.worker_token:
            headers["Authorization"] = f"Bearer {self.worker_token}"

        async with websockets.connect(
            ws_url,
            additional_headers=headers,
            max_size=64 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        ) as ws:
            initial_snapshot: dict[str, Any] = {
                "connected": True,
                "ready": False,
                "context_limit": DEFAULT_CONTEXT_LIMIT,
                "harnesses": [],
            }
            await self._send(
                ws,
                {
                    "state": "hello",
                    "protocol": 5,
                    "worker": "subscription_llm",
                    "instance": self.instance_id,
                    "machine": _machine_info(),
                    "subscription": initial_snapshot,
                },
            )
            await self._send(ws, {"state": "ready"})
            logger.info("Subscription worker connected to %s", ws_url)
            probe_task = asyncio.create_task(self._probe_loop(ws, initial_snapshot))
            try:
                async for raw in ws:
                    if not isinstance(raw, str):
                        continue
                    try:
                        msg = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    await self._handle_message(ws, msg)
            finally:
                probe_task.cancel()
                with suppress(asyncio.CancelledError):
                    await probe_task
                for task in list(self._active_jobs.values()):
                    task.cancel()
                if self._active_jobs:
                    await asyncio.gather(
                        *self._active_jobs.values(), return_exceptions=True
                    )
                self._active_jobs.clear()

    async def run_forever(self) -> None:
        backoff = 1.0
        while True:
            try:
                await self.run_once()
                backoff = 1.0
            except asyncio.CancelledError:
                await self.engine.close_all()
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Subscription worker connection lost (%s); retrying in %.1fs",
                    exc,
                    backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.5, 10.0)


async def _main_async() -> None:
    logging.basicConfig(
        level=os.environ.get("KADAN_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    settings = Settings()
    hikari_url = os.environ.get("HIKARI_API_URL", "").strip() or settings.hikari_url
    worker_token = (
        os.environ.get("HIKARI_WORKER_TOKEN", "").strip() or "insecure-api-key"
    )
    async with httpx.AsyncClient(trust_env=False) as http_client:
        services = LocalServices(http_client, settings)
        engine = SubscriptionWorkerEngine(services)
        client = SubscriptionWorkerClient(
            hikari_url=hikari_url,
            worker_token=worker_token,
            engine=engine,
        )
        try:
            await client.run_forever()
        finally:
            await engine.close_all()


def main() -> None:
    try:
        asyncio.run(_main_async())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

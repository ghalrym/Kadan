"""Loopback HTTP MCP bridge exposing Kadan WorkOrchestrator to external coding harnesses.

Owned by `WorkRunner` and bound lazily to `127.0.0.1:0` (ephemeral port). Each
active run receives a cryptographically random per-turn bearer token bound to
its `OrchestratorCaller` identity `(thread_id, run_id, depth, permission_mode)`
so child harnesses cannot spoof their parent or escalate permissions.

Works identically on Linux and Windows using pure stdlib `asyncio` sockets.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..api.config import ServiceError
from .orchestrator import (
    ORCHESTRATOR_TOOLS_SPEC,
    OrchestratorCaller,
    WorkOrchestrator,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2025-03-26"
MAX_MCP_REQUEST_BYTES = 512 * 1024

PREFER_KADAN_SUBAGENTS_PROMPT = (
    "When delegating work to subagents or parallel helpers, prefer the Kadan Work "
    "MCP tools (`list_capabilities`, `delegate_task`, `task_status`, `message_task`, "
    "`cancel_task`) instead of built-in subagent tools so every subagent is visible, "
    "clickable, and can run on any available harness or local model (such as Qwen or Inkling). "
    "After calling `delegate_task`, end your turn without polling; Kadan will wake you "
    "automatically when subagents finish or ask a question."
)

# Path to `services/kadan` so `python -m kadan.work.mcp_stdio` always imports cleanly.
_KADAN_PACKAGE_ROOT = str(Path(__file__).resolve().parents[2])


def build_stdio_mcp_spec(url: str, token: str) -> dict[str, Any]:
    """Return a portable stdio MCP server config pointing to this loopback bridge."""
    return {
        "command": sys.executable,
        "args": ["-m", "kadan.work.mcp_stdio"],
        "env": {
            "KADAN_WORK_MCP_URL": url,
            "KADAN_WORK_MCP_TOKEN": token,
            "PYTHONPATH": _KADAN_PACKAGE_ROOT,
        },
    }


def _jsonrpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _jsonrpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": code, "message": message},
    }


class WorkMcpBridge:
    """In-process loopback JSON-RPC MCP server for `WorkOrchestrator`."""

    def __init__(self, services: LocalServices):
        self.services = services
        self.orchestrator = WorkOrchestrator(services)
        self._server: asyncio.AbstractServer | None = None
        self._port: int | None = None
        self._tokens: dict[str, OrchestratorCaller] = {}
        self._start_lock = asyncio.Lock()

    @property
    def url(self) -> str | None:
        return f"http://127.0.0.1:{self._port}/mcp" if self._port is not None else None

    async def ensure_started(self) -> str:
        async with self._start_lock:
            if self._server is not None and self._port is not None:
                return f"http://127.0.0.1:{self._port}/mcp"
            self._server = await asyncio.start_server(
                self._handle_connection, host="127.0.0.1", port=0
            )
            sockets = self._server.sockets or []
            if not sockets:
                raise RuntimeError("Failed to bind loopback Work MCP bridge socket.")
            self._port = int(sockets[0].getsockname()[1])
            return f"http://127.0.0.1:{self._port}/mcp"

    async def register_caller(self, caller: OrchestratorCaller) -> tuple[str, str]:
        url = await self.ensure_started()
        token = secrets.token_urlsafe(32)
        self._tokens[token] = caller
        return url, token

    def unregister_token(self, token: str | None) -> None:
        if token:
            self._tokens.pop(token, None)

    async def close(self) -> None:
        self._tokens.clear()
        if self._server is not None:
            self._server.close()
            with suppress(Exception):
                await self._server.wait_closed()
            self._server = None
            self._port = None

    async def handle_jsonrpc(
        self, caller: OrchestratorCaller, payload: Any
    ) -> dict[str, Any] | None:
        if not isinstance(payload, dict):
            return _jsonrpc_error(None, -32600, "Invalid JSON-RPC request.")
        method = payload.get("method")
        msg_id = payload.get("id")
        params = (
            payload.get("params") if isinstance(payload.get("params"), dict) else {}
        )

        if method == "initialize":
            return _jsonrpc_result(
                msg_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "kadan_work", "version": "1.0.0"},
                },
            )
        if method in {"notifications/initialized", "notifications/cancelled"}:
            return None
        if method == "ping":
            return _jsonrpc_result(msg_id, {})
        if method == "tools/list":
            return _jsonrpc_result(msg_id, {"tools": ORCHESTRATOR_TOOLS_SPEC})
        if method == "tools/call":
            tool_name = str(params.get("name") or "").strip()
            arguments = params.get("arguments")
            if not tool_name:
                return _jsonrpc_error(msg_id, -32602, "Missing tool name.")
            try:
                result = await self.orchestrator.dispatch_tool(
                    caller, tool_name, arguments if isinstance(arguments, dict) else {}
                )
                return _jsonrpc_result(
                    msg_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result, ensure_ascii=False),
                            }
                        ],
                        "isError": False,
                    },
                )
            except ServiceError as exc:
                return _jsonrpc_result(
                    msg_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"error": str(exc), "code": exc.code},
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "isError": True,
                    },
                )
            except Exception as exc:
                logger.exception("Work MCP tool '%s' failed unexpectedly", tool_name)
                return _jsonrpc_result(
                    msg_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"error": str(exc) or "Internal tool error."},
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "isError": True,
                    },
                )
        if msg_id is None:
            return None
        return _jsonrpc_error(msg_id, -32601, f"Unsupported MCP method '{method}'.")

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=15.0)
            if not request_line:
                return
            parts = request_line.decode("latin1", errors="replace").strip().split(" ")
            if len(parts) < 2:
                await self._write_http(writer, 400, {"error": "Bad request"})
                return
            method, path = parts[0].upper(), parts[1]

            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=15.0)
                if not line or line in {b"\r\n", b"\n"}:
                    break
                key, _, val = line.decode("latin1", errors="replace").partition(":")
                headers[key.strip().lower()] = val.strip()

            if path != "/mcp" or method != "POST":
                await self._write_http(writer, 404, {"error": "Not found"})
                return

            auth = headers.get("authorization", "")
            scheme, _, token = auth.partition(" ")
            caller = (
                self._tokens.get(token.strip())
                if scheme.lower() == "bearer" and token.strip()
                else None
            )
            if caller is None:
                await self._write_http(writer, 401, {"error": "Unauthorized"})
                return

            try:
                content_length = int(headers.get("content-length", "0"))
            except ValueError:
                await self._write_http(writer, 400, {"error": "Invalid Content-Length"})
                return
            if content_length < 0 or content_length > MAX_MCP_REQUEST_BYTES:
                await self._write_http(writer, 413, {"error": "Request too large"})
                return
            body = await asyncio.wait_for(
                reader.readexactly(content_length), timeout=15.0
            )
            try:
                payload = json.loads(body.decode("utf-8"))
            except ValueError:
                await self._write_http(
                    writer, 400, _jsonrpc_error(None, -32700, "Parse error")
                )
                return

            response = await self.handle_jsonrpc(caller, payload)
            if response is None:
                await self._write_http(writer, 202, None)
            else:
                await self._write_http(writer, 200, response)
        except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            return
        except Exception:
            logger.exception("Unhandled error in WorkMcpBridge HTTP connection")
            with suppress(Exception):
                await self._write_http(
                    writer, 500, _jsonrpc_error(None, -32603, "Internal server error")
                )
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    @staticmethod
    async def _write_http(
        writer: asyncio.StreamWriter, status: int, body: dict[str, Any] | None
    ) -> None:
        reasons = {
            200: "OK",
            202: "Accepted",
            400: "Bad Request",
            401: "Unauthorized",
            404: "Not Found",
            413: "Payload Too Large",
            500: "Internal Server Error",
        }
        raw = (
            json.dumps(body, ensure_ascii=False).encode("utf-8")
            if body is not None
            else b""
        )
        head = (
            f"HTTP/1.1 {status} {reasons.get(status, 'OK')}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin1")
        writer.write(head + raw)
        await writer.drain()

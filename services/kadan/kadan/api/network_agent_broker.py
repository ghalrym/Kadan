"""In-memory rendezvous broker for outbound Network Agent Links (relay + wake-ups)."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from uuid import UUID, uuid4

from .config import ServiceError
from .pydantic_models.network_agents import (
    NetworkAgentRelayRequest,
    NetworkAgentRelayResponse,
    RelayHttpMethod,
)

# Strict allowlist of machine-local API prefixes reachable through the authenticated relay.
ALLOWED_RELAY_PREFIXES = (
    "/kadan/api/agents",
    "/kadan/api/mcp",
    "/kadan/api/status",
    "/kadan/api/runners",
    "/kadan/api/transcriptions",
    "/hikari/v1/models",
    "/hikari/v1/settings",
    "/hikari/model-lifecycle",
    "/hikari/v1/requests",
    "/hikari/v1/adapters",
    "/hikari/health",
)

MAX_RELAY_BODY_BYTES = 16 * 1024 * 1024


def validate_relay_path(subpath: str) -> str:
    """Normalize and allowlist a relayed path so callers can never reach desktop control routes."""
    normalized = "/" + subpath.lstrip("/")
    if (
        ".." in normalized.split("/")
        or "\\" in normalized
        or "\n" in normalized
        or "\r" in normalized
    ):
        raise ServiceError("That path cannot be relayed.", 400, "invalid_relay_path")
    if not any(
        normalized == prefix or normalized.startswith(prefix + "/")
        for prefix in ALLOWED_RELAY_PREFIXES
    ):
        raise ServiceError("That path cannot be relayed.", 403, "relay_path_forbidden")
    return normalized


@dataclass
class PendingRelay:
    machine_id: UUID
    request: NetworkAgentRelayRequest
    result: asyncio.Future[NetworkAgentRelayResponse]
    dispatched: bool = False


class NetworkAgentBroker:
    def __init__(self):
        self._pending: dict[UUID, PendingRelay] = {}
        self._events: dict[UUID, asyncio.Event] = {}
        self._listeners: dict[UUID, float] = {}

    def _event_for(self, machine_id: UUID) -> asyncio.Event:
        event = self._events.get(machine_id)
        if event is None:
            event = asyncio.Event()
            self._events[machine_id] = event
        return event

    def has_listener(self, machine_id: UUID) -> bool:
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            return False
        return self._listeners.get(machine_id, 0.0) > now

    def notify(self, machine_id: UUID) -> None:
        """Wake any active long-poll for this computer immediately."""
        self._event_for(machine_id).set()

    def disconnect(self, machine_id: UUID, error: str) -> None:
        self._listeners.pop(machine_id, None)
        event = self._events.pop(machine_id, None)
        if event is not None:
            event.set()
        for pending in list(self._pending.values()):
            if pending.machine_id == machine_id and not pending.result.done():
                pending.result.set_result(
                    NetworkAgentRelayResponse(
                        ok=False,
                        status=409,
                        error=error,
                        error_code="computer_offline",
                    )
                )

    async def dispatch_relay(
        self,
        machine_id: UUID,
        method: RelayHttpMethod,
        path: str,
        *,
        query: str = "",
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        timeout: float = 30.0,
    ) -> NetworkAgentRelayResponse:
        safe_path = validate_relay_path(path)
        if len(body) > MAX_RELAY_BODY_BYTES:
            raise ServiceError(
                "Request body is too large to relay.", 413, "relay_body_too_large"
            )
        body_b64 = base64.b64encode(body).decode("ascii") if body else None
        req = NetworkAgentRelayRequest(
            id=uuid4(),
            method=method,
            path=safe_path,
            query=query,
            headers=dict(headers or {}),
            body_base64=body_b64,
        )
        future: asyncio.Future[NetworkAgentRelayResponse] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[req.id] = PendingRelay(machine_id, req, future)
        self._event_for(machine_id).set()
        try:
            reply = await asyncio.wait_for(future, timeout)
        except TimeoutError as exc:
            raise ServiceError(
                "This computer did not respond in time. Check that Kadan is open there and try again.",
                504,
                "computer_timeout",
            ) from exc
        finally:
            self._pending.pop(req.id, None)
        if not reply.ok:
            raise ServiceError(
                reply.error or "This computer could not handle the request.",
                reply.status or 502,
                reply.error_code or "computer_error",
            )
        return reply

    def drain_pending_relays(
        self, machine_id: UUID, *, limit: int = 8
    ) -> list[NetworkAgentRelayRequest]:
        batch: list[NetworkAgentRelayRequest] = []
        for pending in self._pending.values():
            if (
                pending.machine_id == machine_id
                and not pending.dispatched
                and not pending.result.done()
            ):
                pending.dispatched = True
                batch.append(pending.request)
                if len(batch) >= limit:
                    break
        return batch

    def register_listener(
        self, machine_id: UUID, *, ttl: float = 35.0
    ) -> asyncio.Event:
        """Mark the computer as listening and return its wake event (cleared before checking work)."""
        self._listeners[machine_id] = asyncio.get_running_loop().time() + ttl
        event = self._event_for(machine_id)
        event.clear()
        return event

    async def wait_for_event(
        self,
        machine_id: UUID,
        *,
        event: asyncio.Event | None = None,
        timeout: float = 20.0,
    ) -> bool:
        """Wait up to `timeout` seconds for a signal on the computer's wake event."""
        self._listeners[machine_id] = asyncio.get_running_loop().time() + timeout + 15.0
        target = event if event is not None else self._event_for(machine_id)
        if target.is_set():
            target.clear()
            return True
        try:
            async with asyncio.timeout(timeout):
                await target.wait()
            target.clear()
            return True
        except TimeoutError:
            return False

    def complete_relay(
        self, machine_id: UUID, request_id: UUID, reply: NetworkAgentRelayResponse
    ) -> None:
        pending = self._pending.get(request_id)
        if (
            pending is None
            or pending.machine_id != machine_id
            or not pending.dispatched
        ):
            raise ServiceError(
                "That remote request has already ended.", 404, "relay_not_found"
            )
        if not pending.result.done():
            pending.result.set_result(reply)

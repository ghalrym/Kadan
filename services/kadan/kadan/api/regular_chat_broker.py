"""In-memory neutral turn queue, runner rendezvous, and SSE stream broker for Regular Chat."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from .config import ServiceError
from .pydantic_models.regular_chat import (
    RegularChatEventKind,
    RegularChatMessageView,
    RegularChatThread,
    RegularChatTurn,
)
from .pydantic_models.resources import SourceLink

logger = logging.getLogger(__name__)
TERMINAL_TURN_STATUSES = frozenset({"completed", "failed", "cancelled"})
MAX_RETAINED_TERMINAL_TURNS = 256
DEFAULT_SSE_KEEPALIVE_SECONDS = 15.0

RegularChatTurnHandler = Callable[
    [RegularChatTurn, "RegularChatTurnBroker"], Awaitable[None]
]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def format_sse_event(
    event_id: int, kind: RegularChatEventKind, data: dict[str, Any]
) -> str:
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return f"id: {event_id}\nevent: {kind}\ndata: {payload}\n\n"


@dataclass(frozen=True, slots=True)
class RegularChatStreamEvent:
    seq: int
    kind: RegularChatEventKind
    data: dict[str, Any]


@dataclass
class _TurnRecord:
    turn: RegularChatTurn
    events: list[RegularChatStreamEvent] = field(default_factory=list)
    waiters: set[asyncio.Event] = field(default_factory=set)
    task: asyncio.Task[None] | None = None

    def append_event(
        self, kind: RegularChatEventKind, data: dict[str, Any]
    ) -> RegularChatStreamEvent:
        event = RegularChatStreamEvent(
            seq=len(self.events) + 1,
            kind=kind,
            data=data,
        )
        self.events.append(event)
        for waiter in list(self.waiters):
            waiter.set()
        return event


class RegularChatTurnBroker:
    """Coordinates neutral Regular Chat turns between API callers and the Kadan runner."""

    def __init__(self, *, keepalive_seconds: float = DEFAULT_SSE_KEEPALIVE_SECONDS):
        self._turns: dict[UUID, _TurnRecord] = {}
        self._thread_active: dict[tuple[str, UUID], UUID] = {}
        self._thread_latest: dict[tuple[str, UUID], UUID] = {}
        self._claim_event = asyncio.Event()
        self._turn_handler: RegularChatTurnHandler | None = None
        self.keepalive_seconds = keepalive_seconds

    def set_turn_handler(self, handler: RegularChatTurnHandler | None) -> None:
        """Register an optional in-process neutral turn handler hook."""
        self._turn_handler = handler

    @staticmethod
    def _events_url(agent_key: str, thread_id: UUID, turn_id: UUID) -> str:
        return f"/api/agents/{agent_key}/chats/{thread_id}/events?turn_id={turn_id}"

    def _require_record(
        self, agent_key: str, thread_id: UUID, turn_id: UUID
    ) -> _TurnRecord:
        record = self._turns.get(turn_id)
        if (
            record is None
            or record.turn.agent_key != agent_key
            or record.turn.thread_id != thread_id
        ):
            raise ServiceError(
                "This chat reply turn was not found.", 404, "turn_not_found"
            )
        return record

    def _evict_old_terminal_turns(self) -> None:
        terminal = [
            record
            for record in self._turns.values()
            if record.turn.status in TERMINAL_TURN_STATUSES and not record.waiters
        ]
        if len(terminal) <= MAX_RETAINED_TERMINAL_TURNS:
            return
        terminal.sort(key=lambda item: (item.turn.updated_at, str(item.turn.id)))
        excess = len(terminal) - MAX_RETAINED_TERMINAL_TURNS
        for record in terminal[:excess]:
            tid = record.turn.id
            scope = (record.turn.agent_key, record.turn.thread_id)
            if self._thread_latest.get(scope) == tid:
                self._thread_latest.pop(scope, None)
            self._turns.pop(tid, None)

    def active_turn_for_thread(
        self, agent_key: str, thread_id: UUID
    ) -> RegularChatTurn | None:
        turn_id = self._thread_active.get((agent_key, thread_id))
        if turn_id is None:
            return None
        record = self._turns.get(turn_id)
        if record is None or record.turn.status in TERMINAL_TURN_STATUSES:
            self._thread_active.pop((agent_key, thread_id), None)
            return None
        return record.turn

    def latest_turn_for_thread(
        self, agent_key: str, thread_id: UUID
    ) -> RegularChatTurn | None:
        active = self.active_turn_for_thread(agent_key, thread_id)
        if active is not None:
            return active
        turn_id = self._thread_latest.get((agent_key, thread_id))
        if turn_id is None:
            return None
        record = self._turns.get(turn_id)
        return record.turn if record is not None else None

    def get_turn(
        self, agent_key: str, thread_id: UUID, turn_id: UUID
    ) -> RegularChatTurn:
        return self._require_record(agent_key, thread_id, turn_id).turn

    def enqueue(
        self,
        *,
        agent_key: str,
        thread: RegularChatThread,
        user_message: RegularChatMessageView,
        auto_title: bool,
    ) -> tuple[RegularChatTurn, bool]:
        """Enqueue a neutral Regular Chat reply turn idempotently by user_message.id."""
        turn_id = user_message.id
        scope = (agent_key, thread.id)

        existing = self._turns.get(turn_id)
        if (
            existing is not None
            and existing.turn.agent_key == agent_key
            and existing.turn.thread_id == thread.id
        ):
            return existing.turn, False

        active = self.active_turn_for_thread(agent_key, thread.id)
        if active is not None:
            raise ServiceError(
                "A reply is already being generated in this chat. Wait for it to finish or cancel it first.",
                409,
                "turn_in_progress",
            )

        now = _utc_now()
        turn = RegularChatTurn(
            id=turn_id,
            agent_key=agent_key,
            thread_id=thread.id,
            user_message_id=user_message.id,
            conversation_scope="regular_chat",
            persona_mode="neutral",
            auto_title=auto_title,
            status="queued",
            events_url=self._events_url(agent_key, thread.id, turn_id),
            created_at=now,
            updated_at=now,
        )
        record = _TurnRecord(turn=turn)
        record.append_event(
            "message_saved",
            {
                "turn_id": str(turn.id),
                "thread": thread.model_dump(mode="json"),
                "message": user_message.model_dump(mode="json"),
            },
        )
        self._turns[turn.id] = record
        self._thread_active[scope] = turn.id
        self._thread_latest[scope] = turn.id
        self._claim_event.set()
        self._evict_old_terminal_turns()

        if self._turn_handler is not None:
            handler = self._turn_handler
            record.task = asyncio.create_task(
                self._run_in_process_handler(record, handler),
                name=f"regular-chat-turn-{turn.id}",
            )

        return turn, True

    async def _run_in_process_handler(
        self, record: _TurnRecord, handler: RegularChatTurnHandler
    ) -> None:
        turn = record.turn
        try:
            await handler(turn, self)
        except asyncio.CancelledError:
            if record.turn.status not in TERMINAL_TURN_STATUSES:
                self.cancel(turn.agent_key, turn.thread_id, turn.id)
            raise
        except ServiceError as error:
            if record.turn.status not in TERMINAL_TURN_STATUSES:
                self.fail(
                    turn.agent_key,
                    turn.thread_id,
                    turn.id,
                    error=str(error),
                    code=error.code,
                )
        except Exception:
            logger.exception("Regular Chat turn handler failed for turn %s", turn.id)
            if record.turn.status not in TERMINAL_TURN_STATUSES:
                self.fail(
                    turn.agent_key,
                    turn.thread_id,
                    turn.id,
                    error="Regular Chat could not finish generating a reply. Try sending your message again.",
                    code="turn_failed",
                )

    async def claim(
        self,
        *,
        worker_id: UUID,
        agent_keys: Iterable[str] = (),
        wait_seconds: float = 0.0,
    ) -> RegularChatTurn | None:
        """Claim the oldest queued neutral turn matching `agent_keys` (or any agent if empty)."""
        allowed = set(agent_keys)

        def _try_claim() -> RegularChatTurn | None:
            candidates = [
                record
                for record in self._turns.values()
                if record.turn.status == "queued"
                and (not allowed or record.turn.agent_key in allowed)
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda item: (item.turn.created_at, str(item.turn.id)))
            record = candidates[0]
            now = _utc_now()
            record.turn = record.turn.model_copy(
                update={
                    "status": "running",
                    "worker_id": worker_id,
                    "updated_at": now,
                }
            )
            record.append_event(
                "turn_started",
                {
                    "turn_id": str(record.turn.id),
                    "thread_id": str(record.turn.thread_id),
                    "agent_key": record.turn.agent_key,
                    "conversation_scope": record.turn.conversation_scope,
                    "persona_mode": record.turn.persona_mode,
                    "auto_title": record.turn.auto_title,
                },
            )
            return record.turn

        claimed = _try_claim()
        if claimed is not None or wait_seconds <= 0:
            return claimed

        try:
            async with asyncio.timeout(wait_seconds):
                while True:
                    self._claim_event.clear()
                    claimed = _try_claim()
                    if claimed is not None:
                        return claimed
                    await self._claim_event.wait()
        except TimeoutError:
            return None

    def _require_active(
        self, agent_key: str, thread_id: UUID, turn_id: UUID
    ) -> _TurnRecord:
        record = self._require_record(agent_key, thread_id, turn_id)
        if record.turn.status in TERMINAL_TURN_STATUSES:
            raise ServiceError(
                "This chat reply turn has already ended.", 409, "turn_not_active"
            )
        return record

    def publish_delta(
        self, agent_key: str, thread_id: UUID, turn_id: UUID, delta: str
    ) -> RegularChatTurn:
        record = self._require_active(agent_key, thread_id, turn_id)
        now = _utc_now()
        updates: dict[str, Any] = {
            "assistant_content": record.turn.assistant_content + delta,
            "updated_at": now,
        }
        if record.turn.status == "queued":
            updates["status"] = "running"
            record.turn = record.turn.model_copy(
                update={"status": "running", "updated_at": now}
            )
            record.append_event(
                "turn_started",
                {
                    "turn_id": str(record.turn.id),
                    "thread_id": str(record.turn.thread_id),
                    "agent_key": record.turn.agent_key,
                    "conversation_scope": record.turn.conversation_scope,
                    "persona_mode": record.turn.persona_mode,
                    "auto_title": record.turn.auto_title,
                },
            )
        record.turn = record.turn.model_copy(update=updates)
        record.append_event(
            "delta",
            {
                "turn_id": str(record.turn.id),
                "delta": delta,
            },
        )
        return record.turn

    def publish_sources(
        self,
        agent_key: str,
        thread_id: UUID,
        turn_id: UUID,
        sources: list[SourceLink],
    ) -> RegularChatTurn:
        record = self._require_active(agent_key, thread_id, turn_id)
        record.turn = record.turn.model_copy(
            update={"sources": list(sources), "updated_at": _utc_now()}
        )
        record.append_event(
            "sources",
            {
                "turn_id": str(record.turn.id),
                "sources": [item.model_dump(mode="json") for item in sources],
            },
        )
        return record.turn

    def publish_title_updated(
        self,
        agent_key: str,
        thread_id: UUID,
        turn_id: UUID,
        title: str,
        *,
        thread: RegularChatThread | None = None,
    ) -> RegularChatTurn:
        record = self._require_active(agent_key, thread_id, turn_id)
        record.turn = record.turn.model_copy(
            update={"title_suggestion": title, "updated_at": _utc_now()}
        )
        payload: dict[str, Any] = {
            "turn_id": str(record.turn.id),
            "thread_id": str(thread_id),
            "title": title,
        }
        if thread is not None:
            payload["thread"] = thread.model_dump(mode="json")
        record.append_event("title_updated", payload)
        return record.turn

    def complete(
        self,
        agent_key: str,
        thread_id: UUID,
        turn_id: UUID,
        *,
        thread: RegularChatThread,
        message: RegularChatMessageView,
    ) -> RegularChatTurn:
        record = self._require_active(agent_key, thread_id, turn_id)
        now = _utc_now()
        record.turn = record.turn.model_copy(
            update={
                "status": "completed",
                "assistant_content": message.content,
                "assistant_message_id": message.id,
                "sources": list(message.sources),
                "updated_at": now,
            }
        )
        scope = (agent_key, thread_id)
        if self._thread_active.get(scope) == turn_id:
            self._thread_active.pop(scope, None)
        record.append_event(
            "turn_completed",
            {
                "turn": record.turn.model_dump(mode="json"),
                "thread": thread.model_dump(mode="json"),
                "message": message.model_dump(mode="json"),
            },
        )
        self._evict_old_terminal_turns()
        return record.turn

    def fail(
        self,
        agent_key: str,
        thread_id: UUID,
        turn_id: UUID,
        *,
        error: str,
        code: str = "turn_failed",
    ) -> RegularChatTurn:
        record = self._require_active(agent_key, thread_id, turn_id)
        now = _utc_now()
        record.turn = record.turn.model_copy(
            update={
                "status": "failed",
                "error": error,
                "error_code": code,
                "updated_at": now,
            }
        )
        scope = (agent_key, thread_id)
        if self._thread_active.get(scope) == turn_id:
            self._thread_active.pop(scope, None)
        record.append_event(
            "turn_failed",
            {
                "turn_id": str(record.turn.id),
                "error": error,
                "code": code,
                "turn": record.turn.model_dump(mode="json"),
            },
        )
        self._evict_old_terminal_turns()
        return record.turn

    def cancel(self, agent_key: str, thread_id: UUID, turn_id: UUID) -> RegularChatTurn:
        record = self._require_record(agent_key, thread_id, turn_id)
        if record.turn.status in TERMINAL_TURN_STATUSES:
            return record.turn
        now = _utc_now()
        record.turn = record.turn.model_copy(
            update={"status": "cancelled", "updated_at": now}
        )
        scope = (agent_key, thread_id)
        if self._thread_active.get(scope) == turn_id:
            self._thread_active.pop(scope, None)
        if record.task is not None and not record.task.done():
            record.task.cancel()
        record.append_event(
            "turn_cancelled",
            {
                "turn_id": str(record.turn.id),
                "turn": record.turn.model_dump(mode="json"),
            },
        )
        self._evict_old_terminal_turns()
        return record.turn

    def cancel_thread(self, agent_key: str, thread_id: UUID) -> RegularChatTurn | None:
        active = self.active_turn_for_thread(agent_key, thread_id)
        if active is None:
            return None
        return self.cancel(agent_key, thread_id, active.id)

    async def subscribe(
        self,
        agent_key: str,
        thread_id: UUID,
        turn_id: UUID,
        *,
        after_event_id: int = 0,
    ) -> AsyncIterator[str]:
        """Yield formatted SSE events for a turn, replaying any events after `after_event_id`."""
        record = self._require_record(agent_key, thread_id, turn_id)
        waiter = asyncio.Event()
        record.waiters.add(waiter)
        cursor = max(0, after_event_id)
        try:
            while True:
                while cursor < len(record.events):
                    event = record.events[cursor]
                    cursor += 1
                    yield format_sse_event(event.seq, event.kind, event.data)
                if record.turn.status in TERMINAL_TURN_STATUSES:
                    return
                waiter.clear()
                if cursor < len(record.events):
                    continue
                try:
                    await asyncio.wait_for(
                        waiter.wait(), timeout=self.keepalive_seconds
                    )
                except TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            record.waiters.discard(waiter)
            self._evict_old_terminal_turns()

    async def close(self) -> None:
        tasks: list[asyncio.Task[None]] = []
        for record in list(self._turns.values()):
            if record.turn.status not in TERMINAL_TURN_STATUSES:
                record.turn = record.turn.model_copy(
                    update={"status": "cancelled", "updated_at": _utc_now()}
                )
                record.append_event(
                    "turn_cancelled",
                    {
                        "turn_id": str(record.turn.id),
                        "turn": record.turn.model_dump(mode="json"),
                    },
                )
            if record.task is not None and not record.task.done():
                record.task.cancel()
                tasks.append(record.task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._thread_active.clear()
        self._claim_event.set()

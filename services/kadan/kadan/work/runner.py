"""Execute Work runs on the computer assigned to their project.

Responsibilities:
1. Wake expired snoozed threads back to `default` (clearing `snoozed_until`).
2. Claim durable `WorkRun`s from Tsuchi, execute them directly in `project.root_path`
   via the configured `HarnessAdapter`, stream normalized activity into Tsuchi, renew
   leases with a background heartbeat during long silent turns, and handle live steering,
   cancellation, and pending user questions & approvals.
2. Emit idempotent Tsuchi `event-run` wakeups (`kind="work"`) directly into originating
   Kadan chat conversations when an agent-launched Work thread pauses for input or enters
   a terminal state (event-driven, with zero chat polling).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4, uuid5

from ..api.config import ServiceError
from ..api.pydantic_models.routines import (
    ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
    serialize_routine_event_content,
)
from ..api.pydantic_models.work import (
    WorkProject,
    WorkRun,
    WorkRunCreate,
    WorkThread,
)
from .client import LEGACY_HOST_MACHINE_ID, work_thread_markdown_link, work_thread_url
from .contract import (
    HarnessError,
    HarnessSession,
    SessionConfig,
)
from .mcp_bridge import WorkMcpBridge
from .orchestrator import OrchestratorCaller

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

RECONCILE_SECONDS = 1.0
LEASE_SECONDS = 90
LEASE_HEARTBEAT_SECONDS = 30.0
FINISH_RETRY_DELAYS = (1.0, 2.0, 3.0, 4.0, 5.0)
PENDING_POLL_SECONDS = 0.5
DELTA_FLUSH_CHARS = 240
REASONING_FLUSH_CHARS = 120
REASONING_FLUSH_INTERVAL_SECONDS = 0.35
ASSISTANT_FLUSH_INTERVAL_SECONDS = 0.35
MAX_WAKEUP_SUMMARY_CHARS = 8000
MAX_CLAIMS_PER_TICK = 16
SUBAGENT_WAKEUP_PREFIX = "subagent-wakeup:"
SUBAGENT_QUESTION_PREFIX = "subagent-question:"
ACTIVE_SUBAGENT_STATUSES = frozenset({"preparing", "queued", "running", "waiting"})


class _ActiveExecution:
    def __init__(self, run: WorkRun, thread_id: UUID):
        self.run = run
        self.thread_id = thread_id
        self.session: HarnessSession | None = None
        self.task: asyncio.Task[None] | None = None
        self.run_lock = asyncio.Lock()
        self.cancelled = False


class _StreamingActivityBuffer:
    """Stateful streaming-activity helper shared by reasoning and assistant text.

    Buffers normalized deltas, flushes partial rows (streaming=True) at a size
    or interval threshold, and finalizes rows (streaming removed) once the
    activity kind ends. The append/flush lock is shared with the other buffer
    kind so they interleave atomically.
    """

    def __init__(
        self,
        *,
        kind: Literal["reasoning", "assistant_message"],
        run_id: UUID,
        flush_chars: int,
        flush_interval_seconds: float,
        next_id: Callable[[], str],
        append_activity: Callable[
            [list[dict[str, Any]]], Awaitable[list[dict[str, Any]]]
        ],
        lock: asyncio.Lock,
    ) -> None:
        self.kind = kind
        self.run_id = run_id
        self.flush_chars = flush_chars
        self.flush_interval_seconds = flush_interval_seconds
        self.next_id = next_id
        self.append_activity = append_activity
        self.lock = lock
        self.item_id: str | None = None
        self.text = ""
        self.flushed_len = 0
        self.dirty = False
        self.last_flush = 0.0
        self._timer: asyncio.Task[None] | None = None

    @property
    def has_pending(self) -> bool:
        return bool(self.text or self.item_id is not None)

    def cancel_timer(self) -> None:
        if self._timer is not None and not self._timer.done():
            self._timer.cancel()
        self._timer = None

    async def aclose(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            await asyncio.gather(self._timer, return_exceptions=True)
            self._timer = None

    def _schedule_timer(self) -> None:
        if self._timer is None or self._timer.done():
            self._timer = asyncio.create_task(self._delayed_flush())

    async def _delayed_flush(self) -> None:
        try:
            await asyncio.sleep(self.flush_interval_seconds)
            await self.flush(finalize=False)
        except asyncio.CancelledError:
            return

    async def append(self, chunk: str) -> None:
        async with self.lock:
            is_first = self.item_id is None and not self.text
            self.text += chunk
            self.dirty = True
            pending_chars = len(self.text) - self.flushed_len
            elapsed = time.monotonic() - self.last_flush
            should_flush = (
                is_first
                or pending_chars >= self.flush_chars
                or elapsed >= self.flush_interval_seconds
            )
        if should_flush:
            self.cancel_timer()
            await self.flush(finalize=False)
        else:
            self._schedule_timer()

    async def flush(
        self, *, finalize: bool = False, override_text: str | None = None
    ) -> None:
        async with self.lock:
            if override_text is not None:
                self.text = override_text
                self.dirty = True
            if not self.text:
                if finalize:
                    self.item_id = None
                    self.flushed_len = 0
                    self.dirty = False
                return
            if not self.dirty and not (finalize and self.item_id is not None):
                return
            is_first = self.item_id is None
            if is_first:
                self.item_id = self.next_id()
            target_text = self.text
            data: dict[str, Any] = {} if finalize else {"streaming": True}
            saved = await self.append_activity(
                [
                    {
                        "id": self.item_id,
                        "run_id": str(self.run_id),
                        "kind": self.kind,
                        "text": target_text,
                        "data": data,
                    }
                ],
            )
            if (
                not is_first
                and saved
                and isinstance(saved[0], dict)
                and saved[0].get("text") != target_text
            ):
                # Legacy backend treated the upsert as an append: the saved row
                # carries only the previous chunk, so keep the suffix visible on a
                # fresh row instead of hiding the tail of the activity text.
                suffix = target_text[self.flushed_len :]
                if suffix:
                    self.item_id = self.next_id()
                    await self.append_activity(
                        [
                            {
                                "id": self.item_id,
                                "run_id": str(self.run_id),
                                "kind": self.kind,
                                "text": suffix,
                                "data": data,
                            }
                        ],
                    )
                    self.text = suffix
            self.flushed_len = len(self.text)
            self.dirty = False
            self.last_flush = time.monotonic()
            if finalize:
                self.item_id = None
                self.text = ""
                self.flushed_len = 0


async def emit_work_wakeup(
    services: LocalServices,
    thread: WorkThread,
    *,
    event_id: UUID,
    payload: dict[str, Any],
) -> bool:
    if (
        not thread.origin_agent_key
        or thread.origin_conversation_id is None
        or thread.origin_run_id is None
    ):
        return False
    enriched = {
        **payload,
        "thread_id": str(thread.id),
        "thread_title": thread.title,
        "thread_url": work_thread_url(thread.id),
        "thread_link": work_thread_markdown_link(thread.id, thread.title),
        "harness": thread.harness,
    }
    if thread.origin_conversation_id == ROUTINE_RUN_ORIGIN_CONVERSATION_ID:
        try:
            await services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{thread.origin_agent_key}/routine-runs/"
                f"{thread.origin_run_id}/events",
                json={
                    "id": str(event_id),
                    "idempotency_key": f"work:{thread.id}:{event_id}",
                    "kind": "work",
                    "content": serialize_routine_event_content(enriched),
                    "data": enriched,
                },
            )
            routine_runs = getattr(services, "routine_runs", None)
            if routine_runs is not None and hasattr(routine_runs, "wakeup"):
                routine_runs.wakeup.set()
            return True
        except ServiceError as error:
            if error.status in {404, 409}:
                logger.info(
                    "Work routine wakeup for thread %s dropped: %s",
                    thread.id,
                    error,
                )
                return False
            raise
    if thread.origin_participant_id is not None:
        try:
            origin = await services.json_request(
                "Tsuchi",
                "GET",
                f"/api/agents/{thread.origin_agent_key}/runs/{thread.origin_run_id}",
            )
            origin_data = json.loads(origin["trigger_event"]["content"])
            enriched["room_id"] = str(UUID(origin_data["room_id"]))
            enriched["participant_id"] = str(thread.origin_participant_id)
        except (KeyError, TypeError, ValueError) as error:
            logger.warning(
                "Work thread %s has no Group Chat origin: %s", thread.id, error
            )
            return False
    try:
        await services.json_request(
            "Tsuchi",
            "POST",
            f"/api/agents/{thread.origin_agent_key}/resources/"
            f"{thread.origin_conversation_id}/event-runs",
            json={
                "id": str(event_id),
                "origin_run_id": str(thread.origin_run_id),
                "event": {
                    "kind": "work",
                    "content": json.dumps(enriched, ensure_ascii=False),
                },
            },
        )
        return True
    except ServiceError as error:
        if error.status in {404, 409}:
            logger.info("Work chat wakeup for thread %s dropped: %s", thread.id, error)
            return False
        raise


class WorkRunner:
    """Executes durable native Work runs for one computer."""

    def __init__(
        self,
        services: LocalServices,
        *,
        owner_id: UUID | None = None,
        machine_id: UUID | None = None,
        resolve_host: bool = False,
    ):
        self.services = services
        self.owner_id = owner_id or uuid4()
        configured_id = services.settings.machine_id
        self.machine_id = machine_id or (UUID(configured_id) if configured_id else None)
        self.resolve_host = resolve_host
        self._loop_task: asyncio.Task[None] | None = None
        self._active: dict[UUID, _ActiveExecution] = {}  # keyed by thread_id
        self._wakeup_locks: dict[UUID, asyncio.Lock] = {}
        self._mcp_bridge = WorkMcpBridge(services)
        # False while the sidecar is winding down: running turns finish, new ones wait.
        self.accepting_runs = True

    @property
    def active_runs(self) -> int:
        return len(self._active)

    def start(self) -> None:
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self.run(), name="kadan-work-runner")

    async def close(self) -> None:
        if self._loop_task is not None:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
            self._loop_task = None
        for active in list(self._active.values()):
            active.cancelled = True
            if active.session is not None:
                with suppress(Exception):
                    await active.session.interrupt()
            if active.task is not None and not active.task.done():
                active.task.cancel()
        if self._active:
            await asyncio.gather(
                *(a.task for a in self._active.values() if a.task is not None),
                return_exceptions=True,
            )
            self._active.clear()
        await self._mcp_bridge.close()

    async def run(self) -> None:
        while True:
            try:
                await self.reconcile_once()
            except asyncio.CancelledError:
                raise
            except ServiceError as error:
                logger.warning("WorkRunner reconcile failed: %s", error)
            except Exception:
                logger.exception("Unexpected error in WorkRunner reconcile")
            await asyncio.sleep(RECONCILE_SECONDS)

    async def reconcile_once(self) -> None:
        if self.resolve_host and not self._active:
            self.machine_id = await self.services.work.resolve_local_machine_id()
            if self.machine_id is None:
                return
        params = {"active_only": "true"}
        machine_scope = {"machine_id": str(self.machine_id)} if self.machine_id else {}
        if self.machine_id is None:
            # Older standalone callers drive their own snooze reconciliation.
            with suppress(ServiceError):
                await self.services.work.wake_snoozed()
        raw_runs = await self.services.json_request(
            "Tsuchi", "GET", "/api/work/runs", params={**params, **machine_scope}
        )
        runs = [WorkRun.model_validate(item) for item in raw_runs]
        scoped_ids = (
            {self.machine_id} if self.machine_id else {None, LEGACY_HOST_MACHINE_ID}
        )
        runs = [run for run in runs if run.machine_id in scoped_ids]
        runs_by_id = {r.id: r for r in runs}

        # Clean up completed tasks and cancel runs cancelled externally.
        for thread_id, active in list(self._active.items()):
            current = runs_by_id.get(active.run.id)
            if (
                current is None
                or current.owner_id != self.owner_id
                or current.status
                in {
                    "completed",
                    "failed",
                    "interrupted",
                    "cancelled",
                }
            ):
                active.cancelled = True
                if active.session is not None:
                    with suppress(Exception):
                        await active.session.interrupt()
                if active.task is not None and not active.task.done():
                    active.task.cancel()
            if active.task is not None and active.task.done():
                with suppress(Exception, asyncio.CancelledError):
                    active.task.result()
                self._active.pop(thread_id, None)

        # Deliver live steering runs to active sessions if supported.
        # Runs carrying image attachments are never consumed by text-only steer;
        # they stay queued and run as the next full turn with images intact.
        for run in sorted(runs, key=lambda item: (item.ordinal, item.created_at)):
            active = self._active.get(run.thread_id)
            if (
                active is not None
                and not active.cancelled
                and run.id != active.run.id
                and run.status == "queued"
                and run.mode == "steer"
                and not run.images
                and active.session is not None
            ):
                steered = False
                with suppress(Exception):
                    steered = await active.session.steer(run.prompt)
                if steered:
                    await self._append_activity(
                        run.thread_id,
                        [
                            {
                                "id": f"run-{run.id}-user",
                                "run_id": str(run.id),
                                "kind": "user_message",
                                "text": run.prompt,
                                "data": {"mode": "steer"},
                            }
                        ],
                    )
                    with suppress(ServiceError):
                        await self.services.json_request(
                            "Tsuchi",
                            "PUT",
                            f"/api/work/runs/{run.id}",
                            json={
                                **machine_scope,
                                "status": "completed",
                                "owner_id": None,
                                "lease_expires_at": None,
                                "final_message": "Delivered live steering update.",
                                "expected_version": run.version,
                            },
                        )

        if not self.accepting_runs:
            return

        if self.machine_id is not None:
            await self._claim_machine_runs()
            return

        now = datetime.now(UTC)
        for run in sorted(runs, key=lambda item: (item.ordinal, item.created_at)):
            if run.thread_id in self._active:
                continue
            claimable = run.status == "queued" or (
                run.status in {"preparing", "running", "waiting"}
                and (run.lease_expires_at is None or run.lease_expires_at <= now)
            )
            if not claimable:
                continue
            try:
                claimed = WorkRun.model_validate(
                    await self.services.json_request(
                        "Tsuchi",
                        "PUT",
                        f"/api/work/runs/{run.id}",
                        json={
                            "status": "preparing",
                            "owner_id": str(self.owner_id),
                            "lease_expires_at": (
                                now + timedelta(seconds=LEASE_SECONDS)
                            ).isoformat(),
                            "expected_version": run.version,
                        },
                    )
                )
            except ServiceError:
                continue
            self._start_execution(claimed)

    async def _claim_machine_runs(self) -> None:
        for _ in range(MAX_CLAIMS_PER_TICK):
            now = datetime.now(UTC)
            raw = await self.services.json_request(
                "Tsuchi",
                "POST",
                "/api/work/runs/claim",
                json={
                    "machine_id": str(self.machine_id),
                    "owner_id": str(self.owner_id),
                    "lease_expires_at": (
                        now + timedelta(seconds=LEASE_SECONDS)
                    ).isoformat(),
                },
            )
            if raw is None:
                return
            run = WorkRun.model_validate(raw)
            if run.machine_id != self.machine_id or run.owner_id != self.owner_id:
                raise ServiceError(
                    "Tsuchi returned a Work run owned by another runner.", 502
                )
            if run.thread_id in self._active:
                # A stalled local execution must finish cleanup before it can restart.
                return
            self._start_execution(run)

    def _start_execution(self, run: WorkRun) -> None:
        active = _ActiveExecution(run, run.thread_id)
        active.task = asyncio.create_task(
            self._execute_run(active), name=f"work-run-{run.id}"
        )
        self._active[run.thread_id] = active

    async def _update_run(
        self,
        active: _ActiveExecution,
        *,
        status: str,
        keep_lease: bool,
        error: str | None = None,
        final_message: str | None = None,
        wakeup_delivered: bool | None = None,
    ) -> WorkRun:
        async with active.run_lock:
            now = datetime.now(UTC)
            payload: dict[str, Any] = {
                "status": status,
                "owner_id": str(self.owner_id) if keep_lease else None,
                "lease_expires_at": (
                    (now + timedelta(seconds=LEASE_SECONDS)).isoformat()
                    if keep_lease
                    else None
                ),
                "error": error,
                "final_message": final_message,
                "expected_version": active.run.version,
            }
            if self.machine_id is not None:
                payload["machine_id"] = str(self.machine_id)
            if wakeup_delivered is not None:
                payload["wakeup_delivered"] = wakeup_delivered
            updated = WorkRun.model_validate(
                await self.services.json_request(
                    "Tsuchi",
                    "PUT",
                    f"/api/work/runs/{active.run.id}",
                    json=payload,
                )
            )
            active.run = updated
            return updated

    async def _lease_heartbeat(self, active: _ActiveExecution) -> None:
        """Renew active run lease periodically even while a harness is silent."""
        try:
            while not active.cancelled:
                await asyncio.sleep(LEASE_HEARTBEAT_SECONDS)
                if active.cancelled:
                    return
                current_status = active.run.status
                if current_status not in {"preparing", "running", "waiting"}:
                    return
                with suppress(ServiceError):
                    await self._update_run(
                        active, status=current_status, keep_lease=True
                    )
        except asyncio.CancelledError:
            return

    async def _append_activity(
        self, thread_id: UUID, items: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not items:
            return []
        with suppress(ServiceError):
            raw = await self.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/work/threads/{thread_id}/activity",
                json=items,
            )
            if isinstance(raw, list):
                return raw
        return []

    async def _emit_chat_wakeup(
        self, thread: WorkThread, *, event_id: UUID, payload: dict[str, Any]
    ) -> bool:
        try:
            return await emit_work_wakeup(
                self.services, thread, event_id=event_id, payload=payload
            )
        except ServiceError as error:
            logger.warning(
                "Could not deliver Work wakeup for thread %s: %s", thread.id, error
            )
            return False

    async def _wait_for_pending_response(
        self, active: _ActiveExecution, request_id: str
    ) -> dict[str, Any] | None:
        while not active.cancelled:
            try:
                latest_run = WorkRun.model_validate(
                    await self.services.json_request(
                        "Tsuchi", "GET", f"/api/work/runs/{active.run.id}"
                    )
                )
                if latest_run.status in {"cancelled", "interrupted", "failed"}:
                    return None
                thread = await self.services.work.get_thread(active.thread_id)
                for req in thread.pending_requests:
                    if req.id == request_id:
                        if req.status == "answered" and req.response is not None:
                            return dict(req.response)
                        if req.status == "cancelled":
                            return None
            except ServiceError:
                pass
            await asyncio.sleep(PENDING_POLL_SECONDS)
        return None

    async def _execute_run(self, active: _ActiveExecution) -> None:
        run = active.run
        session: HarnessSession | None = None
        thread: WorkThread | None = None
        final_status = "failed"
        final_text = ""
        error_msg: str | None = None
        heartbeat = asyncio.create_task(self._lease_heartbeat(active))
        reasoning_buf: _StreamingActivityBuffer | None = None
        assistant_buf: _StreamingActivityBuffer | None = None
        mcp_token: str | None = None

        async def flush_buffers(
            *, finalize_reasoning: bool = True, finalize_assistant: bool = True
        ) -> None:
            if reasoning_buf is not None:
                reasoning_buf.cancel_timer()
                await reasoning_buf.flush(finalize=finalize_reasoning)
            if assistant_buf is not None:
                assistant_buf.cancel_timer()
                await assistant_buf.flush(finalize=finalize_assistant)

        try:
            thread = await self.services.work.get_thread(run.thread_id)
            project: WorkProject = await self.services.work.get_project(
                thread.project_id
            )

            if self.machine_id is not None and project.machine_id != self.machine_id:
                raise HarnessError("The project folder belongs to another computer.")
            working_dir = project.root_path
            if not Path(working_dir).is_dir():
                raise HarnessError(
                    "The project folder could not be found on this computer."
                )

            # Record user prompt in activity log.
            user_data: dict[str, Any] = {"mode": run.mode}
            if run.images:
                user_data["image_count"] = len(run.images)
            if run.client_request_id:
                if run.client_request_id.startswith(SUBAGENT_WAKEUP_PREFIX):
                    user_data["source"] = "subagent_wakeup"
                elif run.client_request_id.startswith(SUBAGENT_QUESTION_PREFIX):
                    user_data["source"] = "subagent_question"
            await self._append_activity(
                thread.id,
                [
                    {
                        "id": f"run-{run.id}-user",
                        "run_id": str(run.id),
                        "kind": "user_message",
                        "text": run.prompt,
                        "data": user_data,
                    }
                ],
            )

            run = await self._update_run(active, status="running", keep_lease=True)

            adapter = self.services.work.registry.get(thread.harness)
            priority = (
                "background" if thread.origin_agent_key is not None else "interactive"
            )
            work_settings = None
            with suppress(ServiceError):
                work_settings = await self.services.work.get_settings()
            raw_perm = thread.model_options.get("permission_mode")
            if raw_perm in ("ask", "auto_edit", "full_auto"):
                permission_mode: Literal["ask", "auto_edit", "full_auto"] = raw_perm
            else:
                permission_mode = (
                    work_settings.default_permission_mode
                    if work_settings is not None
                    else "full_auto"
                )
            max_depth = work_settings.max_subagent_depth if work_settings else 2
            prefer_kadan = (
                work_settings.prefer_kadan_subagents if work_settings else False
            )
            caller = OrchestratorCaller(
                thread_id=thread.id,
                run_id=run.id,
                project_id=thread.project_id,
                machine_id=thread.machine_id,
                harness=thread.harness,
                model=thread.model,
                model_options=dict(thread.model_options),
                permission_mode=permission_mode,
                depth=thread.subagent_depth,
            )
            mcp_url: str | None = None
            if thread.harness not in {"kadan", "inkling"}:
                with suppress(Exception):
                    mcp_url, mcp_token = await self._mcp_bridge.register_caller(caller)
            config = SessionConfig(
                thread_id=thread.id,
                working_dir=working_dir,
                model=thread.model,
                model_options=dict(thread.model_options),
                harness_session_id=thread.harness_session_id,
                permission_mode=permission_mode,
                agent_key=thread.origin_agent_key,
                priority=priority,
                orchestrator_caller=caller,
                mcp_url=mcp_url,
                mcp_token=mcp_token,
                prefer_kadan_subagents=prefer_kadan,
                subagent_depth=thread.subagent_depth,
                max_subagent_depth=max_depth,
            )
            session = await adapter.open_session(config, self.services)
            active.session = session

            seq = 0

            def next_id() -> str:
                nonlocal seq
                seq += 1
                return f"run-{run.id}-ev-{seq}"

            async def append_activity(
                items: list[dict[str, Any]],
            ) -> list[dict[str, Any]]:
                return await self._append_activity(thread.id, items)

            flush_lock = asyncio.Lock()
            reasoning_buf = _StreamingActivityBuffer(
                kind="reasoning",
                run_id=run.id,
                flush_chars=REASONING_FLUSH_CHARS,
                flush_interval_seconds=REASONING_FLUSH_INTERVAL_SECONDS,
                next_id=next_id,
                append_activity=append_activity,
                lock=flush_lock,
            )
            assistant_buf = _StreamingActivityBuffer(
                kind="assistant_message",
                run_id=run.id,
                flush_chars=DELTA_FLUSH_CHARS,
                flush_interval_seconds=ASSISTANT_FLUSH_INTERVAL_SECONDS,
                next_id=next_id,
                append_activity=append_activity,
                lock=flush_lock,
            )

            if run.images and getattr(session, "supports_images", False):
                turn_stream = session.start_turn(run.prompt, images=run.images)  # type: ignore[call-arg]
            else:
                turn_stream = session.start_turn(run.prompt)

            async for event in turn_stream:
                if event.kind == "session_started" and event.session_id:
                    if thread.harness_session_id != event.session_id:
                        with suppress(ServiceError):
                            latest_t = await self.services.work.get_thread(thread.id)
                            thread = WorkThread.model_validate(
                                await self.services.json_request(
                                    "Tsuchi",
                                    "PUT",
                                    f"/api/work/threads/{thread.id}",
                                    json={
                                        "harness_session_id": event.session_id,
                                        "expected_version": latest_t.version,
                                    },
                                )
                            )
                elif event.kind == "text_delta":
                    if reasoning_buf.has_pending:
                        reasoning_buf.cancel_timer()
                        await reasoning_buf.flush(finalize=True)
                    await assistant_buf.append(event.text)
                    final_text += event.text
                elif event.kind == "reasoning_delta":
                    if assistant_buf.has_pending:
                        assistant_buf.cancel_timer()
                        await assistant_buf.flush(finalize=True)
                    await reasoning_buf.append(event.text)
                elif event.kind == "assistant_message":
                    if reasoning_buf.has_pending:
                        reasoning_buf.cancel_timer()
                        await reasoning_buf.flush(finalize=True)
                    if event.text:
                        final_text = event.text
                    assistant_buf.cancel_timer()
                    if assistant_buf.has_pending:
                        await assistant_buf.flush(
                            finalize=True,
                            override_text=event.text if event.text else None,
                        )
                    elif event.text:
                        await self._append_activity(
                            thread.id,
                            [
                                {
                                    "id": next_id(),
                                    "run_id": str(run.id),
                                    "kind": "assistant_message",
                                    "text": event.text,
                                    "data": {},
                                }
                            ],
                        )
                elif event.kind in {
                    "tool_call",
                    "tool_result",
                    "file_change",
                    "status",
                    "error",
                }:
                    await flush_buffers()
                    activity_id = next_id()
                    data: dict[str, Any] = {}
                    if event.call_id:
                        data["call_id"] = event.call_id
                    if event.tool_name:
                        data["tool_name"] = event.tool_name
                    if event.arguments is not None:
                        data["arguments"] = event.arguments
                    if event.file_path:
                        data["file_path"] = event.file_path
                    if event.change_type:
                        data["change_type"] = event.change_type
                    if event.is_error:
                        data["is_error"] = True
                    if event.kind == "status" and event.raw:
                        for diag_key in ("telemetry", "compaction", "guardrail"):
                            if diag_key in event.raw:
                                data[diag_key] = event.raw[diag_key]
                    await self._append_activity(
                        thread.id,
                        [
                            {
                                "id": activity_id,
                                "run_id": str(run.id),
                                "kind": event.kind,
                                "text": event.text or event.error or "",
                                "data": data,
                            }
                        ],
                    )
                elif event.kind in {"pending_question", "pending_approval"}:
                    await flush_buffers()
                    req_id = event.request_id or f"req-{run.id}-{seq + 1}"
                    pending_kind = (
                        "question" if event.kind == "pending_question" else "approval"
                    )
                    # Emit idempotent chat/parent wakeup before flipping thread to `waiting`
                    # so observers that see `waiting` also observe the queued wakeup.
                    await self._emit_chat_wakeup(
                        thread,
                        event_id=uuid5(run.id, f"work-pending-{req_id}"),
                        payload={
                            "event_type": f"pending_{pending_kind}",
                            "request_id": req_id,
                            "title": event.title,
                            "prompt": event.text,
                            "tool_name": event.tool_name,
                            "options": event.options,
                        },
                    )
                    if (
                        pending_kind == "question"
                        and thread.parent_thread_id is not None
                    ):
                        await self._wake_parent_for_question(
                            thread,
                            request_id=req_id,
                            title=event.title,
                            prompt=event.text,
                            options=event.options,
                        )
                    thread = WorkThread.model_validate(
                        await self.services.json_request(
                            "Tsuchi",
                            "POST",
                            f"/api/work/threads/{thread.id}/pending-requests",
                            json={
                                "id": req_id,
                                "run_id": str(run.id),
                                "kind": pending_kind,
                                "title": event.title,
                                "prompt": event.text,
                                "options": event.options,
                                "tool_name": event.tool_name,
                                "arguments": event.arguments,
                            },
                        )
                    )
                    seq += 1
                    await self._append_activity(
                        thread.id,
                        [
                            {
                                "id": f"run-{run.id}-pending-{req_id}",
                                "run_id": str(run.id),
                                "kind": "pending_request",
                                "text": event.text,
                                "data": {
                                    "request_id": req_id,
                                    "pending_kind": pending_kind,
                                    "title": event.title,
                                    "tool_name": event.tool_name,
                                },
                            }
                        ],
                    )
                    run = await self._update_run(
                        active, status="waiting", keep_lease=True
                    )

                    answer = await self._wait_for_pending_response(active, req_id)
                    if answer is None:
                        await session.interrupt()
                        final_status = "cancelled"
                        break
                    await session.respond_pending(req_id, answer)
                    run = await self._update_run(
                        active, status="running", keep_lease=True
                    )
                elif event.kind == "turn_completed":
                    await flush_buffers()
                    if event.text:
                        final_text = event.text
                    final_status = event.terminal_status or "completed"
                    error_msg = event.error
                    break
            else:
                await flush_buffers()
                if final_status == "failed" and not error_msg:
                    final_status = "interrupted" if active.cancelled else "completed"

        except asyncio.CancelledError:
            final_status = "cancelled"
            if session is not None:
                with suppress(Exception):
                    await session.interrupt()
        except (HarnessError, ServiceError) as exc:
            final_status = "failed"
            error_msg = str(exc)
            if thread is not None:
                with suppress(Exception):
                    await flush_buffers(
                        finalize_reasoning=True, finalize_assistant=True
                    )
                await self._append_activity(
                    thread.id,
                    [
                        {
                            "id": f"run-{run.id}-error",
                            "run_id": str(run.id),
                            "kind": "error",
                            "text": error_msg,
                            "data": {},
                        }
                    ],
                )
        except Exception as exc:
            logger.exception("Work run %s failed unexpectedly", run.id)
            final_status = "failed"
            error_msg = str(exc) or "Unexpected harness error."
        finally:
            if reasoning_buf is not None:
                await reasoning_buf.aclose()
            if assistant_buf is not None:
                await assistant_buf.aclose()
            # Final flush so partially streamed text survives cancellation/errors.
            with suppress(Exception):
                await flush_buffers(finalize_reasoning=True, finalize_assistant=True)
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

            if session is not None:
                with suppress(Exception):
                    await session.close()
                active.session = None
            self._mcp_bridge.unregister_token(mcp_token)

            await self._finish_run(active, thread, final_status, final_text, error_msg)

    async def _finish_run(
        self,
        active: _ActiveExecution,
        thread: WorkThread | None,
        final_status: str,
        final_text: str,
        error_msg: str | None,
    ) -> None:
        # Retry transient 5xx/unreachable errors when a turn finishes naturally
        # (for example while the local Host API is bouncing during an app restart),
        # but do not stall cancellation/shutdown.
        delays = () if active.cancelled else FINISH_RETRY_DELAYS
        for attempt in range(len(delays) + 1):
            try:
                await self._finish_run_once(
                    active, thread, final_status, final_text, error_msg
                )
                return
            except ServiceError as exc:
                if exc.status < 500 or attempt >= len(delays):
                    logger.warning(
                        "Could not persist terminal state for Work run %s: %s",
                        active.run.id,
                        exc,
                    )
                    return
                await asyncio.sleep(delays[attempt])

    async def _finish_run_once(
        self,
        active: _ActiveExecution,
        thread: WorkThread | None,
        final_status: str,
        final_text: str,
        error_msg: str | None,
    ) -> None:
        run = active.run
        if self.machine_id is not None:
            latest_run = WorkRun.model_validate(
                await self.services.json_request(
                    "Tsuchi", "GET", f"/api/work/runs/{run.id}"
                )
            )
            if (
                latest_run.owner_id != self.owner_id
                and latest_run.status != "cancelled"
            ):
                return

        # Emit terminal chat wakeup before persisting terminal run status so
        # observers that see `completed`/`failed` also observe the queued wakeup.
        # Top-level threads with still-running subagents defer chat settlement
        # until their children finish and wake them back up.
        wakeup_delivered = False
        if thread is not None and not active.run.wakeup_delivered:
            latest_thread = thread
            with suppress(ServiceError):
                latest_thread = await self.services.work.get_thread(thread.id)
            if latest_thread.active_subagent_count == 0:
                wakeup_delivered = await self._emit_chat_wakeup(
                    latest_thread,
                    event_id=uuid5(run.id, "work-done"),
                    payload={
                        "event_type": "thread_settled",
                        "status": final_status,
                        "message": final_text[:MAX_WAKEUP_SUMMARY_CHARS],
                        "error": error_msg,
                    },
                )

        async with active.run_lock:
            latest_run = WorkRun.model_validate(
                await self.services.json_request(
                    "Tsuchi", "GET", f"/api/work/runs/{run.id}"
                )
            )
            active.run = latest_run
        if (
            self.machine_id is not None
            and latest_run.owner_id != self.owner_id
            and latest_run.status != "cancelled"
        ):
            return
        if latest_run.status in {"queued", "preparing", "running", "waiting"}:
            await self._update_run(
                active,
                status=final_status,
                keep_lease=False,
                error=error_msg,
                final_message=final_text[:MAX_WAKEUP_SUMMARY_CHARS] or None,
                wakeup_delivered=(
                    True if wakeup_delivered else latest_run.wakeup_delivered
                ),
            )
        elif wakeup_delivered and not latest_run.wakeup_delivered:
            await self._update_run(
                active,
                status=latest_run.status,
                keep_lease=False,
                error=latest_run.error,
                final_message=latest_run.final_message,
                wakeup_delivered=True,
            )

        if thread is not None and thread.parent_thread_id is not None:
            await self._maybe_wake_parent_for_children(thread.parent_thread_id)

    def _parent_wakeup_lock(self, parent_thread_id: UUID) -> asyncio.Lock:
        lock = self._wakeup_locks.get(parent_thread_id)
        if lock is None:
            lock = asyncio.Lock()
            self._wakeup_locks[parent_thread_id] = lock
        return lock

    async def _wake_parent_for_question(
        self,
        child: WorkThread,
        *,
        request_id: str,
        title: str,
        prompt: str,
        options: list[dict[str, Any]],
    ) -> None:
        if child.parent_thread_id is None:
            return
        lines = [
            f"Subagent '{child.title}' (task_id: {child.id}) paused with a question:",
        ]
        if title:
            lines.append(f"Topic: {title}")
        lines.append(prompt or "(No question text provided.)")
        if options:
            labels = [
                str(opt.get("label") or opt.get("value") or "").strip()
                for opt in options
                if isinstance(opt, dict)
            ]
            labels = [label for label in labels if label]
            if labels:
                lines.append(f"Options: {', '.join(labels)}")
        lines.append(
            f'If you know the answer, call message_task(task_id="{child.id}", message="<your answer>") '
            "to reply directly. Only ask the user if you need their decision."
        )
        with suppress(ServiceError):
            await self.services.work.send_message(
                child.parent_thread_id,
                WorkRunCreate(
                    prompt="\n".join(lines),
                    mode="queue",
                    client_request_id=f"{SUBAGENT_QUESTION_PREFIX}{child.id}:{request_id}",
                ),
            )

    async def _maybe_wake_parent_for_children(self, parent_thread_id: UUID) -> None:
        """Coalesce sibling completions and wake the parent once all active children settle."""
        async with self._parent_wakeup_lock(parent_thread_id):
            try:
                children = await self.services.work.list_threads(
                    parent_thread_id=parent_thread_id, limit=200
                )
            except ServiceError as exc:
                logger.warning(
                    "Could not inspect subagents for parent %s: %s",
                    parent_thread_id,
                    exc,
                )
                return
            if not children:
                return
            # Wait while any direct child is still running or waiting on nested children.
            for child in children:
                if (
                    child.run_status in ACTIVE_SUBAGENT_STATUSES
                    or child.active_subagent_count > 0
                ):
                    return

            settled: list[tuple[WorkThread, WorkRun]] = []
            for child in children:
                try:
                    raw_runs = await self.services.json_request(
                        "Tsuchi", "GET", f"/api/work/threads/{child.id}/runs"
                    )
                except ServiceError:
                    continue
                runs = [WorkRun.model_validate(item) for item in raw_runs]
                if not runs:
                    continue
                latest = runs[-1]
                if latest.status in ACTIVE_SUBAGENT_STATUSES:
                    return
                if not latest.wakeup_delivered:
                    settled.append((child, latest))

            if not settled:
                return

            run_key = ",".join(sorted(str(run.id) for _, run in settled))
            digest = hashlib.sha256(
                f"{parent_thread_id}:{run_key}".encode()
            ).hexdigest()[:24]
            lines = [
                f"Subagent updates ({len(settled)} completed):"
                if len(settled) > 1
                else "Subagent update:"
            ]
            for child, run in settled:
                model_tag = (
                    f"{child.harness}/{child.model}" if child.model else child.harness
                )
                role_tag = (
                    f", role={child.subagent_role}" if child.subagent_role else ""
                )
                lines.append(
                    f"- {child.title} (task_id: {child.id}, {model_tag}{role_tag}) [{run.status}]"
                )
                if run.final_message:
                    lines.append(f"  Result: {run.final_message.strip()}")
                if run.error:
                    lines.append(f"  Error: {run.error.strip()}")
            wakeup_prompt = "\n".join(lines)

            try:
                await self.services.work.send_message(
                    parent_thread_id,
                    WorkRunCreate(
                        prompt=wakeup_prompt,
                        mode="queue",
                        client_request_id=f"{SUBAGENT_WAKEUP_PREFIX}{digest}",
                    ),
                )
            except ServiceError as exc:
                logger.warning(
                    "Could not wake parent thread %s after subagents settled: %s",
                    parent_thread_id,
                    exc,
                )
                return

            machine_scope = (
                {"machine_id": str(self.machine_id)} if self.machine_id else {}
            )
            for _, run in settled:
                with suppress(ServiceError):
                    await self.services.json_request(
                        "Tsuchi",
                        "PUT",
                        f"/api/work/runs/{run.id}",
                        json={
                            **machine_scope,
                            "status": run.status,
                            "owner_id": None,
                            "lease_expires_at": None,
                            "error": run.error,
                            "final_message": run.final_message,
                            "wakeup_delivered": True,
                            "expected_version": run.version,
                        },
                    )

"""Unit tests for always-on 1-minute Decision-powered Heartbeat with cooldown and pet pulse."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs
from uuid import UUID, uuid4

import httpx
import pytest

from kadan.api.config import ServiceError, Settings
from kadan.api.pydantic_models.agent_runs import AgentRun
from kadan.api.pydantic_models.resources import Message, Resource, ResourceKind
from kadan.api.pydantic_models.routines import (
    AgentHeartbeatPulseUpdate,
    AgentHeartbeatState,
    AgentHeartbeatStateUpdate,
    AgentRoutine,
    OnceTimerSchedule,
    RecurringFixedSchedule,
    RoutineRun,
    RoutineRunCreate,
    RoutineRunPage,
    RoutineTriggerResult,
)
from kadan.api.pydantic_models.work import WorkPendingRequest, WorkThread
from kadan.api.routine_schedules import host_local_timezone
from kadan.api.services import LocalServices
from kadan.runner.agent_inference import AgentInference
from kadan.runner.config import RunnerSettings
from kadan.runner.heartbeat import (
    HEARTBEAT_COOLDOWN_SECONDS,
    HEARTBEAT_INTERVAL_SECONDS,
    HEARTBEAT_PULSE_TTL_SECONDS,
    HEARTBEAT_WAKE_THRESHOLD,
    MAX_HEARTBEAT_STATE_CHARS,
    AgentHeartbeat,
    build_heartbeat_decision_questions,
    build_heartbeat_state_snapshot,
    heartbeat_idempotency_key,
    select_heartbeat_wake_category,
)
from kadan.runner.service import AgentRunner, RunnerServices, serve


class _ScriptedDecisionInference:
    """Deterministic fake AgentInference for /v1/decisions without running inference."""

    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def evaluate_decisions(
        self,
        state: str,
        questions,
        *,
        weight_variant=None,
        task_class=None,
    ) -> dict[str, float]:
        call = {
            "state": state,
            "questions": list(questions),
            "weight_variant": weight_variant,
            "task_class": task_class,
        }
        self.calls.append(call)
        result = self._handler(call)
        if asyncio.iscoroutine(result):
            return await result
        return result


class _MockHeartbeatTsuchi:
    """In-memory Tsuchi HTTP simulator matching Tsuchi's heartbeat, routine, and work contracts."""

    def __init__(self, agent_keys: list[str] | None = None):
        now = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        self.agent_keys = list(agent_keys or ["nova"])
        self.agents: dict[str, dict[str, Any]] = {
            key: {"key": key, "name": key.title(), "created_at": now.isoformat()}
            for key in self.agent_keys
        }
        self.resources: dict[UUID, dict[str, Any]] = {}
        self.agent_runs: list[AgentRun] = []
        self.active_image_jobs: list[dict[str, Any]] = []
        self.routines: dict[UUID, AgentRoutine] = {}
        self.routine_runs: dict[UUID, RoutineRun] = {}
        self.work_threads: list[WorkThread] = []
        self.heartbeat_states: dict[str, AgentHeartbeatState] = {
            key: AgentHeartbeatState(agent_key=key) for key in self.agent_keys
        }
        self.pulse_events: list[tuple[str, bool, int]] = []
        self.state_updates: list[tuple[str, dict[str, Any]]] = []
        self.created_runs: list[RoutineRun] = []
        self.conflict_next_create = False
        self.on_request = None

        for key in self.agent_keys:
            conv_id = uuid4()
            self.resources[conv_id] = {
                "id": str(conv_id),
                "agent_key": key,
                "kind": "conversation",
                "title": "Chat",
                "markdown": "",
                "tags": [],
                "messages": [],
                "compacted_summary": None,
                "version": 1,
                "created_at": now.isoformat(),
                "updated_at": now.isoformat(),
                "deleted_at": None,
            }

    def primary_conversation(self, agent_key: str) -> dict[str, Any]:
        for res in self.resources.values():
            if res["agent_key"] == agent_key and res["kind"] == "conversation":
                return res
        raise KeyError(agent_key)

    def add_memory(
        self,
        agent_key: str,
        title: str,
        markdown: str,
        *,
        tags: list[str] | None = None,
        updated_at: datetime | None = None,
    ) -> UUID:
        ts = (updated_at or datetime(2026, 11, 29, 17, 0, tzinfo=UTC)).isoformat()
        mid = uuid4()
        self.resources[mid] = {
            "id": str(mid),
            "agent_key": agent_key,
            "kind": "memory",
            "title": title,
            "markdown": markdown,
            "tags": tags if tags is not None else ["core"],
            "messages": [],
            "version": 1,
            "created_at": ts,
            "updated_at": ts,
            "deleted_at": None,
        }
        return mid

    def add_message(
        self,
        agent_key: str,
        role: str,
        content: str,
        *,
        created_at: datetime,
    ) -> None:
        conv = self.primary_conversation(agent_key)
        conv["messages"].append(
            {
                "id": str(uuid4()),
                "role": role,
                "content": content,
                "attachment_ids": [],
                "created_at": created_at.astimezone(UTC).isoformat(),
            }
        )
        conv["updated_at"] = created_at.astimezone(UTC).isoformat()

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.on_request is not None:
            self.on_request(request)
        method = request.method
        path = request.url.path
        params = parse_qs(request.url.query.decode("utf-8"))
        body = (
            json.loads(request.content.decode("utf-8"))
            if request.content
            and request.headers.get("content-type", "").startswith("application/json")
            else None
        )
        now = datetime.now(UTC)

        if path == "/api/agents" and method == "GET":
            return httpx.Response(200, json=list(self.agents.values()))

        if path == "/api/agent-runs" and method == "GET":
            return httpx.Response(
                200, json=[run.model_dump(mode="json") for run in self.agent_runs]
            )

        if path == "/api/image-jobs" and method == "GET":
            return httpx.Response(200, json=list(self.active_image_jobs))
        if path == "/api/plugin-jobs" and method == "GET":
            return httpx.Response(
                200, json=list(getattr(self, "active_plugin_jobs", []))
            )

        if path == "/api/work/threads" and method == "GET":
            return httpx.Response(
                200, json=[t.model_dump(mode="json") for t in self.work_threads]
            )

        if path == "/api/work/runs" and method == "GET":
            return httpx.Response(200, json=[])

        if path.startswith("/api/runners/") and path.endswith("/due-routines"):
            due_raw = params.get("due_before", [None])[0]
            due_before = datetime.fromisoformat(due_raw) if due_raw is not None else now
            due = [
                r.model_dump(mode="json")
                for r in self.routines.values()
                if r.next_run_at.astimezone(UTC) <= due_before.astimezone(UTC)
            ]
            return httpx.Response(200, json=due)

        if path.startswith("/api/agents/"):
            rest = path.removeprefix("/api/agents/")
            parts = rest.split("/")
            agent_key = parts[0]
            if agent_key not in self.agents:
                return httpx.Response(404, json={"detail": "Agent not found"})

            # Heartbeat pulse
            if (
                len(parts) == 3
                and parts[1] == "heartbeat"
                and parts[2] == "pulse"
                and method == "PUT"
            ):
                upd = AgentHeartbeatPulseUpdate.model_validate(body)
                self.pulse_events.append((agent_key, upd.pulsing, upd.ttl_seconds))
                current = self.heartbeat_states[agent_key]
                if upd.pulsing:
                    updated = current.model_copy(
                        update={
                            "pulsing": True,
                            "pulse_until": now + timedelta(seconds=upd.ttl_seconds),
                        }
                    )
                else:
                    updated = current.model_copy(
                        update={"pulsing": False, "pulse_until": None}
                    )
                self.heartbeat_states[agent_key] = updated
                return httpx.Response(200, json=updated.model_dump(mode="json"))

            # Heartbeat durable state
            if len(parts) == 2 and parts[1] == "heartbeat":
                if method == "GET":
                    return httpx.Response(
                        200,
                        json=self.heartbeat_states[agent_key].model_dump(mode="json"),
                    )
                if method == "PUT":
                    self.state_updates.append((agent_key, dict(body)))
                    upd = AgentHeartbeatStateUpdate.model_validate(body)
                    current = self.heartbeat_states[agent_key]
                    changes: dict[str, Any] = {"updated_at": now}
                    for field in (
                        "last_heartbeat_at",
                        "last_wake_at",
                        "last_decision_reason",
                    ):
                        if field in upd.model_fields_set:
                            changes[field] = getattr(upd, field)
                    if upd.clear_pulse:
                        changes["pulsing"] = False
                        changes["pulse_until"] = None
                    updated = current.model_copy(update=changes)
                    self.heartbeat_states[agent_key] = updated
                    return httpx.Response(200, json=updated.model_dump(mode="json"))

            # Resources (conversations / memories)
            if len(parts) == 2 and parts[1] == "resources" and method == "GET":
                kinds = set(params.get("kinds", []))
                items = [
                    r
                    for r in self.resources.values()
                    if r["agent_key"] == agent_key
                    and r["deleted_at"] is None
                    and (not kinds or r["kind"] in kinds)
                ]
                return httpx.Response(200, json=items)

            # Routines
            if len(parts) == 2 and parts[1] == "routines" and method == "GET":
                items = [
                    r.model_dump(mode="json")
                    for r in self.routines.values()
                    if r.agent_key == agent_key
                ]
                return httpx.Response(200, json=items)

            if (
                len(parts) == 4
                and parts[1] == "routines"
                and parts[3] == "trigger"
                and method == "POST"
            ):
                rid = UUID(parts[2])
                routine = self.routines.get(rid)
                if routine is None:
                    return httpx.Response(404, json={"detail": "Routine not found"})
                run = RoutineRun(
                    id=uuid4(),
                    agent_key=agent_key,
                    source="routine",
                    routine_id=rid,
                    idempotency_key=body.get("idempotency_key"),
                    routine_title_snapshot=routine.title,
                    trigger_reason=body.get("trigger_reason", "scheduled"),
                    scheduled_for=routine.next_run_at,
                    instructions_snapshot=routine.instructions,
                    status="queued",
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self.routine_runs[run.id] = run
                if body.get("next_run_at"):
                    routine = routine.model_copy(
                        update={
                            "next_run_at": datetime.fromisoformat(body["next_run_at"]),
                            "last_run_at": now,
                            "version": routine.version + 1,
                        }
                    )
                    self.routines[rid] = routine
                else:
                    self.routines.pop(rid, None)
                    routine = None
                result = RoutineTriggerResult(triggered=True, routine=routine, run=run)
                return httpx.Response(200, json=result.model_dump(mode="json"))

            # Routine runs
            if len(parts) == 2 and parts[1] == "routine-runs":
                if method == "GET":
                    bucket = params.get("bucket", [None])[0]
                    source = params.get("source", [None])[0]
                    limit = int(params.get("limit", ["50"])[0])
                    items = [
                        run
                        for run in self.routine_runs.values()
                        if run.agent_key == agent_key
                    ]
                    if bucket == "running":
                        items = [r for r in items if r.status in {"queued", "running"}]
                    elif bucket == "settled":
                        items = [
                            r
                            for r in items
                            if r.status in {"completed", "failed", "cancelled"}
                        ]
                    if source is not None:
                        items = [r for r in items if r.source == source]
                    items.sort(key=lambda r: r.updated_at, reverse=True)
                    page = RoutineRunPage(
                        items=items[:limit],
                        total=len(items),
                        has_more=len(items) > limit,
                    )
                    return httpx.Response(200, json=page.model_dump(mode="json"))

                if method == "POST":
                    if self.conflict_next_create:
                        self.conflict_next_create = False
                        return httpx.Response(
                            409,
                            json={"detail": "This idempotency key is already in use"},
                        )
                    payload = RoutineRunCreate.model_validate(body)
                    if payload.idempotency_key is not None:
                        for existing in self.routine_runs.values():
                            if (
                                existing.agent_key == agent_key
                                and existing.idempotency_key == payload.idempotency_key
                            ):
                                if (
                                    existing.source == payload.source
                                    and existing.routine_id == payload.routine_id
                                    and existing.routine_title_snapshot
                                    == payload.routine_title_snapshot
                                    and existing.trigger_reason
                                    == payload.trigger_reason
                                    and existing.instructions_snapshot
                                    == payload.instructions_snapshot
                                ):
                                    return httpx.Response(
                                        201, json=existing.model_dump(mode="json")
                                    )
                                return httpx.Response(
                                    409,
                                    json={
                                        "detail": "This idempotency key is already in use"
                                    },
                                )
                    run = RoutineRun(
                        id=payload.id or uuid4(),
                        agent_key=agent_key,
                        source=payload.source,
                        routine_id=payload.routine_id,
                        idempotency_key=payload.idempotency_key,
                        routine_title_snapshot=payload.routine_title_snapshot,
                        trigger_reason=payload.trigger_reason,
                        scheduled_for=payload.scheduled_for,
                        instructions_snapshot=payload.instructions_snapshot,
                        status="queued",
                        version=1,
                        created_at=now,
                        updated_at=now,
                    )
                    self.routine_runs[run.id] = run
                    self.created_runs.append(run)
                    return httpx.Response(201, json=run.model_dump(mode="json"))

        return httpx.Response(404, json={"detail": f"Unhandled {method} {path}"})


def _make_services(
    tsuchi: _MockHeartbeatTsuchi,
    *,
    inference_state: str = "ready",
) -> tuple[httpx.AsyncClient, RunnerServices]:
    async def transport_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "tsuchi":
            return tsuchi.handle(request)
        if request.url.host == "hikari" and request.url.path == "/v1/models":
            if inference_state == "unavailable":
                return httpx.Response(503, json={"detail": "Hikari offline"})
            status = "complete" if inference_state == "ready" else "not_downloaded"
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": status,
                            "inference_available": inference_state != "unavailable",
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"detail": f"Unhandled {request.url}"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(transport_handler))
    settings = Settings(
        tsuchi_url="http://tsuchi",
        hikari_url="http://hikari",
        _env_file=None,
    )
    services = RunnerServices(client, settings, uuid4(), runner_id="runner-1")
    return client, services


# ── 1. Defaults, env tuning, & Tsuchi client contract ────────────────────────


def test_heartbeat_defaults_and_env_overrides(monkeypatch):
    monkeypatch.delenv("KADAN_HEARTBEAT_INTERVAL_SECONDS", raising=False)
    monkeypatch.delenv("KADAN_HEARTBEAT_COOLDOWN_SECONDS", raising=False)

    async def check():
        tsuchi = _MockHeartbeatTsuchi()
        client, services = _make_services(tsuchi)
        async with client:
            hb = AgentHeartbeat(services)
            assert hb.interval_seconds == HEARTBEAT_INTERVAL_SECONDS == 60.0
            assert hb.cooldown_seconds == HEARTBEAT_COOLDOWN_SECONDS == 900.0
            assert hb.pulse_ttl_seconds == HEARTBEAT_PULSE_TTL_SECONDS == 6
            assert hb.wake_threshold == HEARTBEAT_WAKE_THRESHOLD == 0.75

            monkeypatch.setenv("KADAN_HEARTBEAT_INTERVAL_SECONDS", "45")
            monkeypatch.setenv("KADAN_HEARTBEAT_COOLDOWN_SECONDS", "600")
            tuned = AgentHeartbeat(services)
            assert tuned.interval_seconds == 45.0
            assert tuned.cooldown_seconds == 600.0

            monkeypatch.setenv("KADAN_HEARTBEAT_INTERVAL_SECONDS", "-5")
            monkeypatch.setenv("KADAN_HEARTBEAT_COOLDOWN_SECONDS", "not-a-number")
            fallback = AgentHeartbeat(services)
            assert fallback.interval_seconds == 60.0
            assert fallback.cooldown_seconds == 900.0

    asyncio.run(check())


def test_routines_client_heartbeat_methods_preserve_unset_fields_and_validate_agent_key():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        t1 = t0 + timedelta(minutes=2)
        client, services = _make_services(tsuchi)
        async with client:
            initial = await services.routines.get_heartbeat_state("nova")
            assert initial.agent_key == "nova"
            assert initial.last_heartbeat_at is None
            assert initial.pulsing is False

            pulsed = await services.routines.update_heartbeat_pulse(
                "nova", AgentHeartbeatPulseUpdate(pulsing=True, ttl_seconds=6)
            )
            assert pulsed.pulsing is True
            assert pulsed.pulse_until is not None

            woke = await services.routines.update_heartbeat_state(
                "nova",
                AgentHeartbeatStateUpdate(
                    last_heartbeat_at=t0,
                    last_wake_at=t0,
                    last_decision_reason="wake:followup",
                ),
            )
            assert woke.last_wake_at == t0
            assert woke.pulsing is True  # clear_pulse defaulted to False

            # Updating only last_heartbeat_at must omit last_wake_at so Tsuchi preserves it.
            quiet = await services.routines.update_heartbeat_state(
                "nova",
                AgentHeartbeatStateUpdate(
                    last_heartbeat_at=t1,
                    last_decision_reason="quiet",
                ),
            )
            assert quiet.last_heartbeat_at == t1
            assert quiet.last_wake_at == t0
            assert "last_wake_at" not in tsuchi.state_updates[-1][1]

            cleared = await services.routines.update_heartbeat_pulse(
                "nova", AgentHeartbeatPulseUpdate(pulsing=False)
            )
            assert cleared.pulsing is False

        # Mismatched agent_key returned by Tsuchi raises 502.
        def bad_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"agent_key": "other"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(bad_handler)
        ) as bad_client:
            bad_services = LocalServices(
                bad_client,
                Settings(
                    tsuchi_url="http://tsuchi",
                    hikari_url="http://hikari",
                    _env_file=None,
                ),
            )
            with pytest.raises(ServiceError) as exc_info:
                await bad_services.routines.get_heartbeat_state("nova")
            assert exc_info.value.status == 502

    asyncio.run(check())


# ── 2. State snapshot construction & strict <= 8000 / <= 16000 bounding ──────


def test_state_snapshot_includes_all_context_and_late_night_cue():
    tz = timezone(timedelta(hours=-5))
    now_late = datetime(2026, 11, 29, 23, 30, tzinfo=tz)  # 11:30 PM local
    last_user_at = now_late - timedelta(hours=3, minutes=15)

    conv = Resource(
        id=uuid4(),
        agent_key="nova",
        kind=ResourceKind.CONVERSATION,
        title="Chat",
        compacted_summary="User is renovating the greenhouse and asked to follow up on cedar pricing.",
        messages=[
            Message(
                id=uuid4(),
                role="user",
                content="Can you check back tomorrow about the cedar quotes?",
                created_at=last_user_at.astimezone(UTC),
            ),
            Message(
                id=uuid4(),
                role="assistant",
                content="Sure, I will keep an eye on it.",
                created_at=(last_user_at + timedelta(minutes=1)).astimezone(UTC),
            ),
        ],
        version=2,
        created_at=last_user_at.astimezone(UTC),
        updated_at=last_user_at.astimezone(UTC),
    )
    mem = Resource(
        id=uuid4(),
        agent_key="nova",
        kind=ResourceKind.MEMORY,
        title="Standing Clearance",
        markdown="Allowed to check in during daytime hours about active greenhouse work.",
        tags=["core"],
        version=1,
        created_at=last_user_at.astimezone(UTC),
        updated_at=last_user_at.astimezone(UTC),
    )
    thread = WorkThread(
        id=uuid4(),
        project_id=uuid4(),
        title="Greenhouse BOM calculator",
        harness="inkling",
        run_status="completed",
        bucket="default",
        origin_agent_key="nova",
        pending_requests=[
            WorkPendingRequest(
                id="req-1",
                kind="question",
                title="Units",
                prompt="Inches or mm?",
                status="pending",
                created_at=last_user_at.astimezone(UTC),
            )
        ],
        version=1,
        created_at=last_user_at.astimezone(UTC),
        updated_at=(now_late - timedelta(minutes=10)).astimezone(UTC),
    )
    routine = AgentRoutine(
        id=uuid4(),
        agent_key="nova",
        title="Morning briefing",
        instructions="Summarize weather and calendar.",
        schedule=RecurringFixedSchedule(cadence="daily", time_of_day="08:00"),
        next_run_at=(now_late + timedelta(hours=8, minutes=30)).astimezone(UTC),
        version=1,
        created_at=last_user_at.astimezone(UTC),
        updated_at=last_user_at.astimezone(UTC),
    )
    settled_run = RoutineRun(
        id=uuid4(),
        agent_key="nova",
        source="heartbeat",
        routine_title_snapshot="Heartbeat follow-up",
        trigger_reason="heartbeat:followup",
        instructions_snapshot="Check on cedar quotes.",
        status="completed",
        posted_to_primary_chat=True,
        version=2,
        created_at=(now_late - timedelta(hours=5)).astimezone(UTC),
        updated_at=(now_late - timedelta(hours=5)).astimezone(UTC),
        finished_at=(now_late - timedelta(hours=5)).astimezone(UTC),
    )
    hb_state = AgentHeartbeatState(
        agent_key="nova",
        last_wake_at=(now_late - timedelta(hours=5)).astimezone(UTC),
    )

    snapshot = build_heartbeat_state_snapshot(
        now=now_late.astimezone(UTC),
        conversation=conv,
        memories=[mem],
        work_threads=[thread],
        routines=[routine],
        recent_runs=[settled_run],
        heartbeat_state=hb_state,
        tz=tz,
        tz_name="America/New_York",
    )

    assert "Sunday, 2026-11-29 23:30 (America/New_York)" in snapshot
    assert "Quiet-hours notice" in snapshot
    assert "3 hours, 15 minutes ago" in snapshot
    assert "Standing Clearance" in snapshot
    assert "renocating" not in snapshot and "cedar pricing" in snapshot
    assert "Can you check back tomorrow about the cedar quotes?" in snapshot
    assert "Greenhouse BOM calculator" in snapshot
    assert "pending_requests=1" in snapshot
    assert "Morning briefing" in snapshot
    assert "[heartbeat/completed]" in snapshot
    assert "posted_to_chat=yes" in snapshot
    assert len(snapshot) <= MAX_HEARTBEAT_STATE_CHARS

    # Daytime snapshot does NOT emit the late-night quiet-hours notice.
    now_day = datetime(2026, 11, 29, 14, 15, tzinfo=tz)
    day_snapshot = build_heartbeat_state_snapshot(
        now=now_day.astimezone(UTC),
        conversation=conv,
        tz=tz,
        tz_name="America/New_York",
    )
    assert "Quiet-hours notice" not in day_snapshot

    # Late-night snapshot right after user chatted notes recent chat instead of strict quiet-hours.
    recent_late_conv = conv.model_copy(
        update={
            "messages": [
                Message(
                    id=uuid4(),
                    role="user",
                    content="Still up working on this!",
                    created_at=(now_late - timedelta(minutes=5)).astimezone(UTC),
                )
            ]
        }
    )
    active_late_snapshot = build_heartbeat_state_snapshot(
        now=now_late.astimezone(UTC),
        conversation=recent_late_conv,
        tz=tz,
        tz_name="America/New_York",
    )
    assert "Quiet-hours notice" not in active_late_snapshot
    assert "chatted recently" in active_late_snapshot


def test_state_snapshot_strictly_bounded_for_hikari_decisions_limits():
    now = datetime(2026, 11, 29, 15, 0, tzinfo=UTC)
    giant_messages = [
        Message(
            id=uuid4(),
            role="user" if i % 2 == 0 else "assistant",
            content=f"Message {i}: " + ("x" * 2000),
            created_at=now - timedelta(minutes=60 - i),
        )
        for i in range(40)
    ]
    conv = Resource(
        id=uuid4(),
        agent_key="nova",
        kind=ResourceKind.CONVERSATION,
        title="Huge chat",
        compacted_summary="Summary: " + ("S" * 10000),
        messages=giant_messages,
        version=5,
        created_at=now - timedelta(days=2),
        updated_at=now,
    )
    giant_memories = [
        Resource(
            id=uuid4(),
            agent_key="nova",
            kind=ResourceKind.MEMORY,
            title=f"Core Memory {i} " + ("T" * 120),
            markdown="Detail " + ("M" * 2000),
            tags=["core"],
            version=1,
            created_at=now - timedelta(hours=i + 1),
            updated_at=now - timedelta(hours=i + 1),
        )
        for i in range(25)
    ]
    giant_threads = [
        WorkThread(
            id=uuid4(),
            project_id=uuid4(),
            title=f"Thread {i} " + ("W" * 300),
            harness="inkling",
            run_status="running" if i < 3 else "completed",
            bucket="working" if i < 3 else "settled",
            error="E" * 400,
            version=1,
            created_at=now - timedelta(hours=i + 1),
            updated_at=now - timedelta(minutes=i + 1),
        )
        for i in range(25)
    ]
    giant_routines = [
        AgentRoutine(
            id=uuid4(),
            agent_key="nova",
            title=f"Routine {i} " + ("R" * 200),
            instructions="I" * 500,
            schedule=RecurringFixedSchedule(cadence="daily", time_of_day="09:00"),
            next_run_at=now + timedelta(hours=i + 1),
            version=1,
            created_at=now,
            updated_at=now,
        )
        for i in range(25)
    ]
    giant_runs = [
        RoutineRun(
            id=uuid4(),
            agent_key="nova",
            source="routine",
            routine_title_snapshot=f"Run {i} " + ("H" * 200),
            trigger_reason="reason:" + ("Z" * 200),
            instructions_snapshot="Run instructions",
            status="completed",
            version=1,
            created_at=now - timedelta(hours=i + 1),
            updated_at=now - timedelta(hours=i + 1),
            finished_at=now - timedelta(hours=i + 1),
        )
        for i in range(25)
    ]

    snapshot = build_heartbeat_state_snapshot(
        now=now,
        conversation=conv,
        memories=giant_memories,
        work_threads=giant_threads,
        routines=giant_routines,
        recent_runs=giant_runs,
        tz=host_local_timezone(),
    )
    questions = build_heartbeat_decision_questions()
    payload = {"state": snapshot, "questions": questions}
    serialized = json.dumps(payload, ensure_ascii=False)

    assert len(snapshot) <= MAX_HEARTBEAT_STATE_CHARS <= 8000
    assert 1 <= len(questions) <= 8
    assert all(q["type"] == "Noul" for q in questions)
    assert len(serialized) <= 16000


def test_state_snapshot_keeps_newest_recent_messages_within_budget():
    now = datetime(2026, 11, 29, 15, 0, tzinfo=UTC)
    long_messages = [
        Message(
            id=uuid4(),
            role="user" if i % 2 == 0 else "assistant",
            content=f"MARKER_{i}_START " + ("a" * 260) + f" MARKER_{i}_END",
            created_at=now - timedelta(minutes=60 - i * 5),
        )
        for i in range(1, 7)
    ]
    conv = Resource(
        id=uuid4(),
        agent_key="nova",
        kind=ResourceKind.CONVERSATION,
        title="Long chat",
        messages=long_messages,
        version=1,
        created_at=now - timedelta(hours=2),
        updated_at=now,
    )

    snapshot = build_heartbeat_state_snapshot(
        now=now,
        conversation=conv,
        tz=UTC,
        tz_name="UTC",
    )

    # Newest messages (6, 5, 4, 3) must be preserved in chronological order, while
    # the oldest messages (1, 2) are dropped to stay within _RECENT_MESSAGES_BUDGET.
    assert "MARKER_6_START" in snapshot
    assert "MARKER_5_START" in snapshot
    assert "MARKER_1_START" not in snapshot
    assert "MARKER_2_START" not in snapshot
    assert snapshot.index("MARKER_5_START") < snapshot.index("MARKER_6_START")
    assert len(snapshot) <= MAX_HEARTBEAT_STATE_CHARS


def test_evaluate_decisions_sends_valid_hikari_payload_without_forbidden_fields():
    seen_bodies: list[dict[str, Any]] = []

    async def check():
        def respond(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/v1/decisions"
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "answers": [
                        {"key": "should_wake", "type": "Noul", "value": 0.12},
                        {"key": "has_pending_followup", "type": "Noul", "value": 0.05},
                        {
                            "key": "has_authorized_proactive_work",
                            "type": "Noul",
                            "value": 0.08,
                        },
                        {"key": "should_check_in", "type": "Noul", "value": 0.10},
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            inference = AgentInference(client, "http://hikari")
            scores = await inference.evaluate_decisions(
                "Local time: 14:00",
                build_heartbeat_decision_questions(),
            )
            assert scores["should_wake"] == pytest.approx(0.12)

    asyncio.run(check())
    assert len(seen_bodies) == 1
    assert set(seen_bodies[0].keys()) == {"state", "questions"}
    assert "priority" not in seen_bodies[0]


# ── 3. Cadence, skipping guards, & quiet no-op ───────────────────────────────


def test_heartbeat_skips_when_hikari_unavailable_or_model_not_downloaded():
    async def check():
        for state in ("unavailable", "model_required"):
            tsuchi = _MockHeartbeatTsuchi(["nova"])
            client, services = _make_services(tsuchi, inference_state=state)
            fake = _ScriptedDecisionInference(lambda _: {"should_wake": 0.99})
            hb = AgentHeartbeat(services, agent_keys=lambda: ["nova"], inference=fake)
            async with client:
                evaluated = await hb.tick(now=datetime(2026, 11, 29, 18, 0, tzinfo=UTC))
                assert evaluated == 0
                assert fake.calls == []
                assert tsuchi.pulse_events == []
                assert tsuchi.created_runs == []

    asyncio.run(check())


def test_heartbeat_1_minute_cadence_and_quiet_noop_creates_zero_runs():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        prior_wake = t0 - timedelta(hours=4)
        tsuchi.heartbeat_states["nova"] = AgentHeartbeatState(
            agent_key="nova",
            last_heartbeat_at=t0 - timedelta(minutes=2),
            last_wake_at=prior_wake,
        )
        client, services = _make_services(tsuchi)
        fake = _ScriptedDecisionInference(
            lambda _: {
                "should_wake": 0.22,
                "has_pending_followup": 0.10,
                "has_authorized_proactive_work": 0.15,
                "should_check_in": 0.20,
            }
        )
        woke_callbacks: list[bool] = []
        hb = AgentHeartbeat(
            services,
            agent_keys=lambda: ["nova"],
            inference=fake,
            on_wake=lambda: woke_callbacks.append(True),
        )
        async with client:
            # First tick: 2m elapsed >= 60s -> evaluates -> quiet no-op
            assert await hb.tick(now=t0) == 1
            assert len(fake.calls) == 1
            assert tsuchi.created_runs == []
            assert tsuchi.routine_runs == {}
            assert woke_callbacks == []
            assert tsuchi.pulse_events == [("nova", True, HEARTBEAT_PULSE_TTL_SECONDS)]
            state = tsuchi.heartbeat_states["nova"]
            assert state.last_heartbeat_at == t0
            assert state.last_wake_at == prior_wake  # preserved!
            assert state.last_decision_reason == "quiet (should_wake=0.22)"
            assert state.pulsing is True  # short TTL left alive for UI polling

            # 30s later: within 60s interval -> skipped without inference or pulse
            assert await hb.tick(now=t0 + timedelta(seconds=30)) == 0
            assert len(fake.calls) == 1
            assert len(tsuchi.pulse_events) == 1
            assert hb._next_wait == pytest.approx(30.0)

            # 60s later: eligible again -> evaluates
            assert await hb.tick(now=t0 + timedelta(seconds=60)) == 1
            assert len(fake.calls) == 2
            assert tsuchi.created_runs == []

    asyncio.run(check())


def test_heartbeat_skips_when_interactive_chat_or_heartbeat_run_is_active():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["busy_chat", "busy_hb", "idle_agent"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        # Active interactive chat run for busy_chat suppresses ALL agents globally
        # so heartbeat never thrashes against reconcile()'s GPU-protecting preemption.
        tsuchi.agent_runs.append(
            AgentRun(
                id=uuid4(),
                agent_key="busy_chat",
                conversation_id=uuid4(),
                status="running",
                owner_id=uuid4(),
                lease_expires_at=t0 + timedelta(seconds=60),
                version=1,
                created_at=t0,
                updated_at=t0,
            )
        )
        # Queued heartbeat run for busy_hb
        hb_run = RoutineRun(
            id=uuid4(),
            agent_key="busy_hb",
            source="heartbeat",
            routine_title_snapshot="Heartbeat check-in",
            trigger_reason="heartbeat:check_in",
            instructions_snapshot="Check in.",
            status="queued",
            version=1,
            created_at=t0,
            updated_at=t0,
        )
        tsuchi.routine_runs[hb_run.id] = hb_run

        client, services = _make_services(tsuchi)
        fake = _ScriptedDecisionInference(lambda _: {"should_wake": 0.15})
        hb = AgentHeartbeat(
            services,
            agent_keys=lambda: ["busy_chat", "busy_hb", "idle_agent"],
            inference=fake,
        )
        async with client:
            # 1. Global interactive-chat deferral: no agent pulses or evaluates while
            #    any interactive chat run is queued/running.
            assert await hb.tick(now=t0) == 0
            assert fake.calls == []
            assert tsuchi.pulse_events == []
            assert tsuchi.heartbeat_states["busy_chat"].last_heartbeat_at is None
            assert tsuchi.heartbeat_states["busy_hb"].last_heartbeat_at is None
            assert tsuchi.heartbeat_states["idle_agent"].last_heartbeat_at is None

            # 2. Once interactive chat completes, per-agent active-heartbeat-run deferral
            #    still skips busy_hb while evaluating busy_chat and idle_agent.
            tsuchi.agent_runs[0] = tsuchi.agent_runs[0].model_copy(
                update={
                    "status": "completed",
                    "owner_id": None,
                    "lease_expires_at": None,
                }
            )
            assert await hb.tick(now=t0) == 2
            assert [ev[0] for ev in tsuchi.pulse_events] == ["busy_chat", "idle_agent"]
            assert tsuchi.heartbeat_states["busy_chat"].last_heartbeat_at == t0
            assert tsuchi.heartbeat_states["busy_hb"].last_heartbeat_at is None
            assert tsuchi.heartbeat_states["idle_agent"].last_heartbeat_at == t0

    asyncio.run(check())


# ── 4. Wake-up, idempotency, cooldown, and scheduled routine independence ────


def test_heartbeat_wakeup_enqueues_idempotent_run_enforces_cooldown_and_keeps_routines_unaffected():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        t0 = datetime(2026, 11, 29, 18, 5, 12, tzinfo=UTC)
        # Add a scheduled routine due at t0 + 2m (during heartbeat cooldown)
        routine_due = t0 + timedelta(minutes=2)
        scheduled_routine = AgentRoutine(
            id=uuid4(),
            agent_key="nova",
            title="Water the seedlings",
            instructions="Remind the user to water the seedlings.",
            schedule=OnceTimerSchedule(duration_seconds=120, run_at=routine_due),
            next_run_at=routine_due,
            version=1,
            created_at=t0,
            updated_at=t0,
        )
        tsuchi.routines[scheduled_routine.id] = scheduled_routine

        client, services = _make_services(tsuchi)
        fake = _ScriptedDecisionInference(
            lambda _: {
                "should_wake": 0.91,
                "has_pending_followup": 0.88,
                "has_authorized_proactive_work": 0.30,
                "should_check_in": 0.40,
            }
        )
        woke_count = 0

        def on_wake():
            nonlocal woke_count
            woke_count += 1

        hb = AgentHeartbeat(
            services,
            agent_keys=lambda: ["nova"],
            inference=fake,
            on_wake=on_wake,
        )
        async with client:
            # 1. Eligible wake-up at t0
            assert await hb.tick(now=t0) == 1
            assert woke_count == 1
            assert len(tsuchi.created_runs) == 1
            run = tsuchi.created_runs[0]
            assert run.source == "heartbeat"
            assert run.routine_id is None
            assert run.routine_title_snapshot == "Heartbeat follow-up"
            assert run.trigger_reason == "heartbeat:followup"
            assert run.idempotency_key == heartbeat_idempotency_key("nova", t0)
            assert run.idempotency_key == "heartbeat:nova:20261129T1805Z"
            assert "send_to_primary_chat" in run.instructions_snapshot
            assert "create_routine" in run.instructions_snapshot
            assert "finish" in run.instructions_snapshot

            hb_state = tsuchi.heartbeat_states["nova"]
            assert hb_state.last_heartbeat_at == t0
            assert hb_state.last_wake_at == t0
            assert hb_state.last_decision_reason == "wake:followup (should_wake=0.91)"

            # Mark the heartbeat run completed so only cooldown guards the next tick.
            tsuchi.routine_runs[run.id] = run.model_copy(
                update={
                    "status": "completed",
                    "finished_at": t0 + timedelta(seconds=20),
                }
            )

            # 2. During 15-minute cooldown (t0 + 2m):
            #    - Heartbeat does NOT wake, does NOT call /v1/decisions, updates last_heartbeat_at,
            #      preserves last_wake_at.
            #    - Scheduled Routines in RoutineScheduler are UNAFFECTED and still fire!
            t_cooldown = t0 + timedelta(minutes=2)
            assert await hb.tick(now=t_cooldown) == 0
            assert (
                len(fake.calls) == 1
            )  # zero wasted /v1/decisions calls during cooldown
            assert len(tsuchi.created_runs) == 1
            assert tsuchi.heartbeat_states["nova"].last_heartbeat_at == t_cooldown
            assert tsuchi.heartbeat_states["nova"].last_wake_at == t0
            assert tsuchi.heartbeat_states["nova"].last_decision_reason == "cooldown"

            triggered = await services.routine_scheduler.tick(now=t_cooldown)
            assert triggered == 1
            routine_runs = [
                r for r in tsuchi.routine_runs.values() if r.source == "routine"
            ]
            assert len(routine_runs) == 1
            assert routine_runs[0].routine_id == scheduled_routine.id

            # 3. Still in cooldown at t0 + 14m and t0 + 15m (run finished at t0 + 20s)
            t_still_cool = t0 + timedelta(minutes=14)
            assert await hb.tick(now=t_still_cool) == 0
            assert len(fake.calls) == 1

            t_still_cool_after_start = t0 + timedelta(minutes=15)
            assert await hb.tick(now=t_still_cool_after_start) == 0
            assert len(fake.calls) == 1

            # 4. At the next interval after finished_at + 15m (t0 + 16m): cooldown expired -> wakes!
            t_after_cool = t0 + timedelta(minutes=16)
            assert await hb.tick(now=t_after_cool) == 1
            assert len(fake.calls) == 2
            assert len(tsuchi.created_runs) == 2
            assert tsuchi.heartbeat_states["nova"].last_wake_at == t_after_cool

    asyncio.run(check())


def test_heartbeat_category_selection_and_409_idempotency_conflict_handled_cleanly():
    assert select_heartbeat_wake_category(
        {
            "has_pending_followup": 0.2,
            "has_authorized_proactive_work": 0.85,
            "should_check_in": 0.4,
        }
    ) == ("proactive_work", "heartbeat:proactive_work", "Heartbeat proactive work")
    assert select_heartbeat_wake_category(
        {
            "has_pending_followup": 0.2,
            "has_authorized_proactive_work": 0.2,
            "should_check_in": 0.2,
        }
    ) == ("check_in", "heartbeat:check_in", "Heartbeat check-in")

    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        tsuchi.conflict_next_create = True
        t0 = datetime(2026, 11, 29, 18, 10, tzinfo=UTC)
        client, services = _make_services(tsuchi)
        fake = _ScriptedDecisionInference(
            lambda _: {"should_wake": 0.90, "should_check_in": 0.80}
        )
        hb = AgentHeartbeat(services, agent_keys=lambda: ["nova"], inference=fake)
        async with client:
            assert await hb.tick(now=t0) == 1
            # 409 idempotency conflict is absorbed cleanly and still persists cooldown state.
            assert tsuchi.heartbeat_states["nova"].last_wake_at == t0

    asyncio.run(check())


# ── 5. Pulse clearing on error, preemption, and concurrent interactive chat ──


def test_heartbeat_clears_pulse_on_decision_error():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        client, services = _make_services(tsuchi)

        def fail_decision(_):
            raise ServiceError("Hikari disconnected", 503, "inference_unavailable")

        hb = AgentHeartbeat(
            services,
            agent_keys=lambda: ["nova"],
            inference=_ScriptedDecisionInference(fail_decision),
        )
        async with client:
            assert await hb.tick(now=t0) == 0
            assert tsuchi.pulse_events == [
                ("nova", True, HEARTBEAT_PULSE_TTL_SECONDS),
                ("nova", False, 15),
            ]
            assert tsuchi.heartbeat_states["nova"].pulsing is False
            assert tsuchi.created_runs == []

    asyncio.run(check())


def test_heartbeat_rechecks_interactive_chat_before_enqueue_and_cancels_wake():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova", "other"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        client, services = _make_services(tsuchi)

        async def arrive_mid_eval(_):
            # Simulate a user message arriving (even on another agent sharing the local
            # worker) while /v1/decisions is running!
            tsuchi.agent_runs.append(
                AgentRun(
                    id=uuid4(),
                    agent_key="other",
                    conversation_id=uuid4(),
                    status="queued",
                    version=1,
                    created_at=t0,
                    updated_at=t0,
                )
            )
            return {"should_wake": 0.95, "has_pending_followup": 0.95}

        woke = False

        def on_wake():
            nonlocal woke
            woke = True

        hb = AgentHeartbeat(
            services,
            agent_keys=lambda: ["nova"],
            inference=_ScriptedDecisionInference(arrive_mid_eval),
            on_wake=on_wake,
        )
        async with client:
            assert await hb.tick(now=t0) == 0
            assert woke is False
            assert tsuchi.created_runs == []
            assert tsuchi.heartbeat_states["nova"].last_wake_at is None
            assert tsuchi.heartbeat_states["nova"].pulsing is False
            assert tsuchi.pulse_events == [
                ("nova", True, HEARTBEAT_PULSE_TTL_SECONDS),
                ("nova", False, 15),
            ]

    asyncio.run(check())


def test_heartbeat_preempt_cancels_inflight_evaluation_and_clears_live_pulse():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        client, services = _make_services(tsuchi)
        started = asyncio.Event()
        gate = asyncio.Event()

        async def slow_decision(_):
            started.set()
            await gate.wait()
            return {"should_wake": 0.99}

        hb = AgentHeartbeat(
            services,
            agent_keys=lambda: ["nova"],
            inference=_ScriptedDecisionInference(slow_decision),
        )
        async with client:
            tick_task = asyncio.create_task(hb.tick(now=t0))
            await asyncio.wait_for(started.wait(), timeout=2.0)
            assert tsuchi.heartbeat_states["nova"].pulsing is True

            # Preempt due to interactive chat starting
            assert hb.preempt() is True
            result = await asyncio.wait_for(tick_task, timeout=2.0)
            assert result == 0
            assert tsuchi.created_runs == []
            assert tsuchi.heartbeat_states["nova"].pulsing is False
            assert tsuchi.pulse_events == [
                ("nova", True, HEARTBEAT_PULSE_TTL_SECONDS),
                ("nova", False, 15),
            ]

            # Also verify preempt clears a still-live post-tick pulse (e.g. interactive chat
            # starts 1 second after a quiet tick finished).
            hb2 = AgentHeartbeat(
                services,
                agent_keys=lambda: ["nova"],
                inference=_ScriptedDecisionInference(lambda _: {"should_wake": 0.1}),
            )
            assert await hb2.tick(now=t0) == 1
            assert tsuchi.heartbeat_states["nova"].pulsing is True
            hb2.preempt("nova")
            await hb2.close()
            assert tsuchi.heartbeat_states["nova"].pulsing is False

    asyncio.run(check())


def test_heartbeat_repeated_preempt_does_not_abort_pulse_cleanup():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        client, services = _make_services(tsuchi)
        eval_started = asyncio.Event()
        eval_gate = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_release = asyncio.Event()
        cleanup_aborted = False

        orig_update_pulse = services.routines.update_heartbeat_pulse

        async def tracked_update_pulse(key: str, value: AgentHeartbeatPulseUpdate):
            nonlocal cleanup_aborted
            if not value.pulsing:
                cleanup_started.set()
                try:
                    await cleanup_release.wait()
                except asyncio.CancelledError:
                    cleanup_aborted = True
                    raise
            return await orig_update_pulse(key, value)

        services.routines.update_heartbeat_pulse = tracked_update_pulse  # type: ignore[method-assign]

        async def slow_decision(_):
            eval_started.set()
            await eval_gate.wait()
            return {"should_wake": 0.99}

        hb = AgentHeartbeat(
            services,
            agent_keys=lambda: ["nova"],
            inference=_ScriptedDecisionInference(slow_decision),
        )
        async with client:
            tick_task = asyncio.create_task(hb.tick(now=t0))
            await asyncio.wait_for(eval_started.wait(), timeout=2.0)

            # First preempt cancels the active evaluation and triggers pulse cleanup.
            assert hb.preempt() is True
            await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)

            # Repeated preempt() calls (as reconcile() ticks every 0.5s) must NOT
            # double-cancel the in-flight pulse-clear HTTP request or duplicate it.
            assert hb.preempt() is False
            assert hb.preempt("nova") is False

            cleanup_release.set()
            result = await asyncio.wait_for(tick_task, timeout=2.0)
            assert result == 0
            assert cleanup_aborted is False
            assert tsuchi.heartbeat_states["nova"].pulsing is False
            assert tsuchi.pulse_events == [
                ("nova", True, HEARTBEAT_PULSE_TTL_SECONDS),
                ("nova", False, 15),
            ]

    asyncio.run(check())


# ── 6. Runner service.py lifecycle & preemption wiring ───────────────────────


def test_runner_services_and_reconcile_wire_and_preempt_heartbeat():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        client, services = _make_services(tsuchi)
        async with client:
            assert isinstance(services.heartbeat, AgentHeartbeat)
            assert services.heartbeat.on_wake == services.routine_runs.wakeup.set

            preempted = []
            owner = uuid4()
            run = AgentRun(
                id=uuid4(),
                agent_key="nova",
                conversation_id=uuid4(),
                status="queued",
                version=1,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )

            class _Boundary:
                def __init__(self):
                    self.runs = SimpleNamespace(owner=owner, process=self._process)
                    self.memory_queue = SimpleNamespace(preempt=lambda: None)
                    self.heartbeat = SimpleNamespace(
                        preempt=lambda: preempted.append("heartbeat")
                    )

                async def _process(self, _run):
                    await asyncio.sleep(10)

                async def json_request(self, service, method, path, **kwargs):
                    if path == "/api/agent-runs":
                        return [run.model_dump(mode="json")]
                    return {
                        "runner_id": "runner-1",
                        "worker_id": str(owner),
                        "capacity": 5,
                        "lease_expires_at": (
                            datetime.now(UTC) + timedelta(seconds=60)
                        ).isoformat(),
                        "agent_keys": ["nova"],
                    }

            runner = AgentRunner(_Boundary(), RunnerSettings(_env_file=None))
            try:
                await runner.reconcile()
                assert preempted == ["heartbeat"]
            finally:
                await runner.close()

    asyncio.run(check())


def test_serve_starts_and_closes_heartbeat_cleanly(monkeypatch):
    events: list[str] = []

    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        client, _ = _make_services(tsuchi)
        settings = Settings(
            tsuchi_url="http://tsuchi",
            hikari_url="http://hikari",
            _env_file=None,
        )
        runner_settings = RunnerSettings(_env_file=None)
        stop = asyncio.Event()

        orig_start = AgentHeartbeat.start
        orig_close = AgentHeartbeat.close
        orig_set_provider = AgentHeartbeat.set_agent_keys_provider

        def wrapped_set_provider(self, provider):
            events.append("set_provider")
            return orig_set_provider(self, provider)

        def wrapped_start(self):
            events.append("start")
            return orig_start(self)

        async def wrapped_close(self):
            events.append("close")
            return await orig_close(self)

        async def immediate_run(self, stop_event):
            events.append("runner_run")
            stop_event.set()

        monkeypatch.setattr(
            AgentHeartbeat, "set_agent_keys_provider", wrapped_set_provider
        )
        monkeypatch.setattr(AgentHeartbeat, "start", wrapped_start)
        monkeypatch.setattr(AgentHeartbeat, "close", wrapped_close)
        monkeypatch.setattr(AgentRunner, "run", immediate_run)

        async with client:
            await serve(client, settings, runner_settings, stop)

    asyncio.run(check())
    assert events == ["set_provider", "start", "runner_run", "close"]


def test_heartbeat_cooldown_counts_from_long_run_completion():
    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        client, services = _make_services(tsuchi)
        fake = _ScriptedDecisionInference(
            lambda _: {"should_wake": 0.90, "has_pending_followup": 0.85}
        )
        hb = AgentHeartbeat(services, agent_keys=lambda: ["nova"], inference=fake)

        async with client:
            # First wake at t0.
            assert await hb.tick(now=t0) == 1
            assert len(tsuchi.created_runs) == 1
            run = tsuchi.created_runs[0]

            # Simulate a long-running wake run that finishes 12 minutes later.
            finished = t0 + timedelta(minutes=12)
            tsuchi.routine_runs[run.id] = run.model_copy(
                update={
                    "status": "completed",
                    "finished_at": finished,
                    "updated_at": finished,
                }
            )

            # At t0 + 15m (only 3m after completion): must still be in cooldown!
            t_after_start_window = t0 + timedelta(minutes=15)
            assert await hb.tick(now=t_after_start_window) == 0
            assert len(fake.calls) == 1
            assert tsuchi.heartbeat_states["nova"].last_decision_reason == "cooldown"

            # At finished + 14m (t0 + 26m): still in cooldown!
            assert await hb.tick(now=finished + timedelta(minutes=14)) == 0
            assert len(fake.calls) == 1

            # At finished + 15m (t0 + 27m): full post-completion cooldown elapsed -> wakes!
            assert await hb.tick(now=finished + timedelta(minutes=15)) == 1
            assert len(fake.calls) == 2
            assert len(tsuchi.created_runs) == 2

    asyncio.run(check())


def test_heartbeat_defers_while_local_inkling_work_is_active():
    questions = {q["key"]: q for q in build_heartbeat_decision_questions()}
    assert "Work thread" in questions["should_wake"]["falseWhen"]
    assert "Work thread" in questions["has_pending_followup"]["falseWhen"]

    async def check():
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        t0 = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
        project_id = uuid4()
        active_inkling = WorkThread(
            id=uuid4(),
            project_id=project_id,
            title="Fix memory allocator",
            harness="inkling",
            run_status="running",
            bucket="working",
            origin_agent_key="nova",
            pending_requests=[],
            version=1,
            created_at=t0 - timedelta(minutes=5),
            updated_at=t0 - timedelta(seconds=10),
        )
        tsuchi.work_threads = [active_inkling]
        client, services = _make_services(tsuchi)
        fake = _ScriptedDecisionInference(
            lambda _: {"should_wake": 0.90, "has_pending_followup": 0.85}
        )
        hb = AgentHeartbeat(services, agent_keys=lambda: ["nova"], inference=fake)

        async with client:
            # 1. Actively running local Inkling Work thread defers Heartbeat cleanly.
            assert await hb.tick(now=t0) == 0
            assert len(fake.calls) == 0
            assert tsuchi.pulse_events == []

            # 2. If the local Inkling Work thread pauses waiting on user input,
            #    Heartbeat is allowed to evaluate again.
            tsuchi.work_threads = [
                active_inkling.model_copy(
                    update={
                        "run_status": "waiting",
                        "pending_requests": [
                            WorkPendingRequest(
                                id="req-1",
                                kind="question",
                                prompt="Approve schema change?",
                                status="pending",
                                created_at=t0,
                            )
                        ],
                    }
                )
            ]
            assert await hb.tick(now=t0 + timedelta(minutes=1)) == 1
            assert len(fake.calls) == 1

            # 3. External-harness Work threads (e.g. Claude) do not contend with
            #    local Inkling GPU, so Heartbeat is not suppressed by them.
            tsuchi.routine_runs.clear()
            tsuchi.heartbeat_states["nova"] = tsuchi.heartbeat_states[
                "nova"
            ].model_copy(update={"last_wake_at": None})
            tsuchi.work_threads = [
                active_inkling.model_copy(
                    update={"harness": "claude", "run_status": "running"}
                )
            ]
            assert await hb.tick(now=t0 + timedelta(minutes=3)) == 1
            assert len(fake.calls) == 2

            # 4. If a local Inkling Work thread becomes active mid-evaluation,
            #    Heartbeat skips enqueuing the wake-up and clears its pulse.
            tsuchi.routine_runs.clear()
            tsuchi.heartbeat_states["nova"] = tsuchi.heartbeat_states[
                "nova"
            ].model_copy(update={"last_wake_at": None})
            tsuchi.work_threads = []
            tsuchi.pulse_events.clear()

            def activate_local_work(_: str) -> dict[str, float]:
                tsuchi.work_threads = [active_inkling]
                return {"should_wake": 0.95, "has_pending_followup": 0.90}

            hb.inference = _ScriptedDecisionInference(activate_local_work)
            runs_before = len(tsuchi.created_runs)
            assert await hb.tick(now=t0 + timedelta(minutes=5)) == 0
            assert len(tsuchi.created_runs) == runs_before
            assert tsuchi.pulse_events[-1][:2] == ("nova", False)

    asyncio.run(check())


def test_heartbeat_defers_while_image_job_is_active():
    async def check():
        t0 = datetime(2026, 11, 29, 19, 0, tzinfo=UTC)
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        tsuchi.active_image_jobs = [{"id": str(uuid4()), "status": "running"}]
        client, services = _make_services(tsuchi)
        fake = _ScriptedDecisionInference(
            lambda _: {"should_wake": 0.90, "has_pending_followup": 0.85}
        )
        hb = AgentHeartbeat(services, agent_keys=lambda: ["nova"], inference=fake)

        async with client:
            # Active image generation defers Heartbeat before calling /v1/decisions.
            assert await hb.tick(now=t0) == 0
            assert len(fake.calls) == 0
            assert tsuchi.pulse_events == []

            # Once image generation finishes, Heartbeat evaluates normally.
            tsuchi.active_image_jobs = []
            assert await hb.tick(now=t0 + timedelta(minutes=1)) == 1
            assert len(fake.calls) == 1

            # If an image job starts mid-evaluation, Heartbeat skips wake-up and clears pulse.
            tsuchi.routine_runs.clear()
            tsuchi.heartbeat_states["nova"] = tsuchi.heartbeat_states[
                "nova"
            ].model_copy(update={"last_wake_at": None})
            tsuchi.pulse_events.clear()

            def start_image(_: str) -> dict[str, float]:
                tsuchi.active_image_jobs = [{"id": str(uuid4()), "status": "queued"}]
                return {"should_wake": 0.95, "has_pending_followup": 0.90}

            hb.inference = _ScriptedDecisionInference(start_image)
            runs_before = len(tsuchi.created_runs)
            assert await hb.tick(now=t0 + timedelta(minutes=3)) == 0
            assert len(tsuchi.created_runs) == runs_before
            assert tsuchi.pulse_events[-1][:2] == ("nova", False)

    asyncio.run(check())


def test_heartbeat_defers_while_chatgpt_import_is_active():
    async def check():
        t0 = datetime(2026, 11, 29, 19, 0, tzinfo=UTC)
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        client, services = _make_services(tsuchi)
        active_imports = {"nova"}
        services.chatgpt_importer = SimpleNamespace(
            active_agent_keys=lambda: set(active_imports)
        )
        fake = _ScriptedDecisionInference(
            lambda _: {"should_wake": 0.90, "has_pending_followup": 0.85}
        )
        hb = AgentHeartbeat(services, agent_keys=lambda: ["nova"], inference=fake)

        async with client:
            assert await hb.tick(now=t0) == 0
            assert len(fake.calls) == 0
            assert tsuchi.pulse_events == []

            active_imports.clear()
            assert await hb.tick(now=t0 + timedelta(minutes=1)) == 1
            assert len(fake.calls) == 1

    asyncio.run(check())


def test_heartbeat_defers_while_memory_dreamer_is_active():
    async def check():
        t0 = datetime(2026, 11, 29, 19, 0, tzinfo=UTC)
        tsuchi = _MockHeartbeatTsuchi(["nova"])
        client, services = _make_services(tsuchi)
        active_dreams = {"nova"}
        services.memory_dreamer = SimpleNamespace(
            active_agent_keys=lambda: set(active_dreams)
        )
        fake = _ScriptedDecisionInference(
            lambda _: {"should_wake": 0.90, "has_pending_followup": 0.85}
        )
        hb = AgentHeartbeat(services, agent_keys=lambda: ["nova"], inference=fake)

        async with client:
            assert await hb.tick(now=t0) == 0
            assert len(fake.calls) == 0
            assert tsuchi.pulse_events == []

            active_dreams.clear()
            assert await hb.tick(now=t0 + timedelta(minutes=1)) == 1
            assert len(fake.calls) == 1

    asyncio.run(check())

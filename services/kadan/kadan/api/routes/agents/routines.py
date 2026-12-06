"""Kadan API routes for scheduled agent routines, audit logs, and heartbeat state."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field, JsonValue, field_validator, model_validator

from ...config import ServiceError
from ...owner_auth import require_owner_auth
from ...pydantic_models.pet_expression import PetExpressionState
from ...pydantic_models.resources import AgentKey
from ...pydantic_models.routines import (
    AgentHeartbeatState,
    AgentRoutine,
    AgentRoutineInput,
    AgentRoutineUpdate,
    OnceExactSchedule,
    RecurringFixedSchedule,
    RecurringFuzzySchedule,
    RoutineCallEntry,
    RoutineMessageEntry,
    RoutineModel,
    RoutineObservationEntry,
    RoutineResultEntry,
    RoutineRun,
    RoutineRunBucket,
    RoutineRunEventKind,
    RoutineRunSource,
    RoutineRunStatus,
    RoutineSchedule,
    RoutineTriggerInput,
    Title,
)
from ...routine_schedules import (
    auto_routine_title,
    format_next_run_local,
    format_schedule_summary,
    local_timezone_name,
    resolve_timezone,
)

router = APIRouter(dependencies=[Depends(require_owner_auth)])

_RECENT_RUNS_LIMIT = 10
_MAX_ERROR_SUMMARY_CHARS = 300
_MAX_ERROR_DETAILS_CHARS = 4000

_INTERNAL_TOKEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:worker_id|runner_id|owner_id|lease_expires_at|trace_parent|idempotency_key)\s*[=:]\s*[^\s,;)}\]]+",
            re.IGNORECASE,
        ),
        "[internal detail omitted]",
    ),
    (
        re.compile(r"\b(?:kdn_own_|kdn_gcc_|kdn_mcp_)[A-Za-z0-9._-]+\b"),
        "[redacted]",
    ),
    (
        re.compile(r"\bx-kadan-local-token\s*[:=]\s*\S+", re.IGNORECASE),
        "[redacted]",
    ),
)

_TECHNICAL_ERROR_MARKERS = (
    "traceback (most recent call last)",
    'file "',
    "validationerror",
    "pydantic",
    "oserror",
    "runtimeerror",
    "keyerror",
    "typeerror",
    "valueerror",
    "http://127.0.0.1",
    "http://localhost",
    "connectionerror",
    "connecterror",
    "httpx.",
)


class RoutineCreateRequest(RoutineModel):
    title: str | None = Field(default=None, max_length=500)
    instructions: str = Field(min_length=1, max_length=32000)
    schedule: RoutineSchedule
    only_when_idle: bool = Field(default=False, strict=True)

    @field_validator("instructions")
    @classmethod
    def nonblank_instructions(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Instructions cannot be blank")
        return value


class RoutineUpdateRequest(RoutineModel):
    title: str | None = Field(default=None, max_length=500)
    instructions: str | None = Field(default=None, min_length=1, max_length=32000)
    schedule: RoutineSchedule | None = None
    only_when_idle: bool | None = Field(default=None, strict=True)
    expected_version: int | None = Field(default=None, ge=1, strict=True)

    @field_validator("instructions")
    @classmethod
    def nonblank_instructions(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Instructions cannot be blank")
        return value

    @model_validator(mode="after")
    def require_any_change(self) -> Self:
        if (
            self.title is None
            and self.instructions is None
            and self.schedule is None
            and self.only_when_idle is None
        ):
            raise ValueError("Provide at least one field to update")
        return self


class RoutineView(BaseModel):
    id: UUID
    agent_key: AgentKey
    title: Title
    instructions: str
    schedule: RoutineSchedule
    schedule_summary: str
    only_when_idle: bool
    next_run_at: datetime
    next_run_local: str
    bucket: Literal["upcoming", "later"]
    last_run_at: datetime | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class RoutineListResponse(BaseModel):
    host_timezone: str
    items: list[RoutineView]


class RoutineRunSummary(BaseModel):
    id: UUID
    source: RoutineRunSource
    routine_id: UUID | None = None
    routine_title_snapshot: Title
    trigger_reason: str
    scheduled_for: datetime | None = None
    status: RoutineRunStatus
    error: str | None = None
    error_seen_at: datetime | None = None
    posted_to_primary_chat: bool = False
    primary_chat_message_ids: list[UUID] = Field(default_factory=list)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class RoutineDetailResponse(BaseModel):
    routine: RoutineView
    host_timezone: str
    recent_runs: list[RoutineRunSummary]


class RoutineRunListResponse(BaseModel):
    items: list[RoutineRunSummary]
    total: int = Field(ge=0)
    has_more: bool = False
    next_cursor: str | None = None
    unread_failed_count: int = Field(default=0, ge=0)


class RoutineAuditEntry(BaseModel):
    kind: Literal["assistant", "tool_call", "tool_result", "event", "observation"]
    created_at: datetime
    content: str | None = None
    attachment_ids: list[UUID] = Field(default_factory=list)
    call_id: str | None = None
    tool: str | None = None
    arguments: dict[str, JsonValue] | None = None
    name: str | None = None
    data: dict[str, JsonValue] | list[JsonValue] | None = None


class RoutineRunEventSummary(BaseModel):
    id: UUID
    kind: RoutineRunEventKind
    content: str
    created_at: datetime
    consumed_at: datetime | None = None


class RoutineRunDetail(RoutineRunSummary):
    instructions_snapshot: str
    routine_exists: bool
    error_details: str | None = None
    transcript: list[RoutineAuditEntry] = Field(default_factory=list)
    events: list[RoutineRunEventSummary] = Field(default_factory=list)


class RoutineRunAcknowledgeResponse(BaseModel):
    run: RoutineRunSummary
    unread_failed_count: int = Field(ge=0)


class AgentHeartbeatView(BaseModel):
    agent_key: AgentKey
    pulsing: bool = False
    pulse_until: datetime | None = None
    pet_expression: PetExpressionState | None = None
    last_heartbeat_at: datetime | None = None
    last_wake_at: datetime | None = None
    last_decision_reason: str | None = None


def _apply_default_timezone(
    schedule: RoutineSchedule,
    *,
    existing: RoutineSchedule | None = None,
) -> RoutineSchedule:
    if isinstance(schedule, OnceExactSchedule):
        if schedule.timezone is not None:
            return schedule
        existing_tz = getattr(existing, "timezone", None)
        return schedule.model_copy(
            update={"timezone": existing_tz or local_timezone_name()}
        )

    if isinstance(schedule, (RecurringFixedSchedule, RecurringFuzzySchedule)):
        if schedule.cadence == "interval":
            if schedule.timezone is None:
                return schedule
            return schedule.model_copy(update={"timezone": None})
        if schedule.timezone is not None:
            return schedule
        existing_tz = getattr(existing, "timezone", None)
        return schedule.model_copy(
            update={"timezone": existing_tz or local_timezone_name()}
        )

    return schedule


def _routine_bucket(
    next_run_at: datetime, *, now: datetime, host_tz_name: str
) -> Literal["upcoming", "later"]:
    host_tz = resolve_timezone(host_tz_name)
    today_local = now.astimezone(host_tz).date()
    due_local = next_run_at.astimezone(host_tz).date()
    return "upcoming" if due_local <= today_local + timedelta(days=1) else "later"


def _to_routine_view(
    routine: AgentRoutine,
    *,
    now: datetime | None = None,
    host_tz_name: str | None = None,
) -> RoutineView:
    reference = (now or datetime.now(UTC)).astimezone(UTC)
    resolved_host_tz = host_tz_name or local_timezone_name()
    display_tz = getattr(routine.schedule, "timezone", None) or resolved_host_tz
    return RoutineView(
        id=routine.id,
        agent_key=routine.agent_key,
        title=routine.title,
        instructions=routine.instructions,
        schedule=routine.schedule,
        schedule_summary=format_schedule_summary(routine.schedule),
        only_when_idle=routine.only_when_idle,
        next_run_at=routine.next_run_at,
        next_run_local=format_next_run_local(routine.next_run_at, display_tz),
        bucket=_routine_bucket(
            routine.next_run_at, now=reference, host_tz_name=resolved_host_tz
        ),
        last_run_at=routine.last_run_at,
        version=routine.version,
        created_at=routine.created_at,
        updated_at=routine.updated_at,
    )


def _scrub_internal_error_text(raw: str) -> str:
    cleaned = raw.strip()
    for pattern, replacement in _INTERNAL_TOKEN_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    if len(cleaned) > _MAX_ERROR_DETAILS_CHARS:
        return cleaned[: _MAX_ERROR_DETAILS_CHARS - 1].rstrip() + "…"
    return cleaned


def _sanitize_run_error(raw: str | None) -> tuple[str | None, str | None]:
    if raw is None or not raw.strip():
        return None, None
    details = _scrub_internal_error_text(raw)
    lowered = details.casefold()
    looks_technical = any(marker in lowered for marker in _TECHNICAL_ERROR_MARKERS) or (
        "[internal detail omitted]" in details
    )
    if looks_technical:
        if any(
            word in lowered
            for word in (
                "unavailable",
                "timed out",
                "timeout",
                "connection refused",
                "connecterror",
                "hikari",
                "tsuchi",
            )
        ):
            summary = "This run couldn't finish because a local Kadan service was unavailable or timed out."
        elif any(word in lowered for word in ("memory", "vram", "context", "fit")):
            summary = "This run couldn't finish because the request didn't fit in available memory."
        else:
            summary = "This run ran into an unexpected problem and couldn't finish. Open details to inspect what happened."
        return summary, details

    first_line = next(
        (line.strip() for line in details.splitlines() if line.strip()),
        details,
    )
    if len(first_line) > _MAX_ERROR_SUMMARY_CHARS:
        summary = first_line[: _MAX_ERROR_SUMMARY_CHARS - 1].rstrip() + "…"
    else:
        summary = first_line
    return summary, details


def _to_run_summary(run: RoutineRun) -> RoutineRunSummary:
    plain_error, _ = _sanitize_run_error(run.error)
    return RoutineRunSummary(
        id=run.id,
        source=run.source,
        routine_id=run.routine_id,
        routine_title_snapshot=run.routine_title_snapshot,
        trigger_reason=run.trigger_reason,
        scheduled_for=run.scheduled_for,
        status=run.status,
        error=plain_error,
        error_seen_at=run.error_seen_at,
        posted_to_primary_chat=run.posted_to_primary_chat,
        primary_chat_message_ids=list(run.primary_chat_message_ids),
        started_at=run.started_at,
        finished_at=run.finished_at,
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


def _to_audit_transcript(run: RoutineRun) -> list[RoutineAuditEntry]:
    entries: list[RoutineAuditEntry] = []
    tool_by_call_id: dict[str, str] = {}
    for item in run.transcript:
        if isinstance(item, RoutineMessageEntry):
            # Omit internal system prompt and synthetic task wrapper; instructions_snapshot
            # is already returned cleanly on the run detail payload.
            if item.role != "assistant":
                continue
            entries.append(
                RoutineAuditEntry(
                    kind="assistant",
                    created_at=item.created_at,
                    content=item.content,
                    attachment_ids=list(item.attachment_ids),
                )
            )
        elif isinstance(item, RoutineCallEntry):
            tool_by_call_id[item.call_id] = item.command.tool
            entries.append(
                RoutineAuditEntry(
                    kind="tool_call",
                    created_at=item.created_at,
                    call_id=item.call_id,
                    tool=item.command.tool,
                    arguments=dict(item.command.arguments),
                )
            )
        elif isinstance(item, RoutineResultEntry):
            tool_name = tool_by_call_id.get(item.call_id)
            if tool_name is None and isinstance(item.data.get("tool"), str):
                tool_name = str(item.data["tool"])
            entries.append(
                RoutineAuditEntry(
                    kind="tool_result",
                    created_at=item.created_at,
                    call_id=item.call_id,
                    tool=tool_name,
                    data=dict(item.data),
                )
            )
        elif isinstance(item, RoutineObservationEntry):
            if item.role == "event":
                event_content = (
                    str(item.data["content"])
                    if isinstance(item.data, dict)
                    and isinstance(item.data.get("content"), str)
                    else None
                )
                entries.append(
                    RoutineAuditEntry(
                        kind="event",
                        created_at=item.created_at,
                        name=item.name,
                        content=event_content,
                        data=item.data,
                    )
                )
            else:
                entries.append(
                    RoutineAuditEntry(
                        kind="observation",
                        created_at=item.created_at,
                        name=item.name,
                        data=item.data,
                    )
                )
    return entries


def _to_run_detail(run: RoutineRun, *, routine_exists: bool) -> RoutineRunDetail:
    plain_error, error_details = _sanitize_run_error(run.error)
    return RoutineRunDetail(
        id=run.id,
        source=run.source,
        routine_id=run.routine_id,
        routine_title_snapshot=run.routine_title_snapshot,
        trigger_reason=run.trigger_reason,
        scheduled_for=run.scheduled_for,
        status=run.status,
        error=plain_error,
        error_details=error_details,
        error_seen_at=run.error_seen_at,
        posted_to_primary_chat=run.posted_to_primary_chat,
        primary_chat_message_ids=list(run.primary_chat_message_ids),
        started_at=run.started_at,
        finished_at=run.finished_at,
        created_at=run.created_at,
        updated_at=run.updated_at,
        instructions_snapshot=run.instructions_snapshot,
        routine_exists=routine_exists,
        transcript=_to_audit_transcript(run),
        events=[
            RoutineRunEventSummary(
                id=ev.id,
                kind=ev.kind,
                content=ev.content,
                created_at=ev.created_at,
                consumed_at=ev.consumed_at,
            )
            for ev in run.events
        ],
    )


def _to_heartbeat_view(state: AgentHeartbeatState) -> AgentHeartbeatView:
    return AgentHeartbeatView(
        agent_key=state.agent_key,
        pulsing=state.pulsing,
        pulse_until=state.pulse_until,
        pet_expression=state.pet_expression,
        last_heartbeat_at=state.last_heartbeat_at,
        last_wake_at=state.last_wake_at,
        last_decision_reason=state.last_decision_reason,
    )


def _translate_error(
    error: ServiceError,
    *,
    resource: Literal["agent", "routine", "routine_run", "heartbeat"],
    conflict_detail: str | None = None,
    conflict_code: str | None = None,
) -> ServiceError:
    message = str(error)
    lowered = message.casefold()
    if error.status == 404:
        if (
            "agent namespace" in lowered
            or ("agent" in lowered and "routine" not in lowered)
            or resource in {"agent", "heartbeat"}
        ):
            return ServiceError(
                "That agent could not be found.", 404, "agent_not_found"
            )
        if resource == "routine":
            return ServiceError(
                "That routine could not be found. It may have already been deleted.",
                404,
                "routine_not_found",
            )
        if resource == "routine_run":
            return ServiceError(
                "That routine run could not be found.", 404, "routine_run_not_found"
            )
        return ServiceError(
            "The requested record could not be found.", 404, "not_found"
        )
    if error.status == 409:
        if conflict_detail is not None and conflict_code is not None:
            return ServiceError(conflict_detail, 409, conflict_code)
        return ServiceError(
            "This routine changed somewhere else. Reload it before saving your changes.",
            409,
            "version_conflict",
        )
    if error.status == 422:
        if "cursor" in lowered:
            return ServiceError(
                "That page link is no longer valid. Reload the run list and try again.",
                422,
                "invalid_cursor",
            )
        return ServiceError(message, 422, "validation_error")
    if error.status == 503:
        return ServiceError(
            "Kadan couldn't reach local storage right now. Wait a moment and try again.",
            503,
            "storage_unavailable",
        )
    return error


def _wake_scheduler(services: object) -> None:
    scheduler = getattr(services, "routine_scheduler", None)
    if scheduler is not None and hasattr(scheduler, "wakeup"):
        scheduler.wakeup.set()


# ── Routine Management Routes ────────────────────────────────────────────────


@router.get("/api/agents/{key}/routines", response_model=RoutineListResponse)
async def list_routines(
    key: AgentKey,
    request: Request,
    q: Annotated[str, Query(max_length=500)] = "",
) -> RoutineListResponse:
    services = request.app.state.services
    try:
        routines = await services.routines.list_routines(key, q=q)
    except ServiceError as error:
        raise _translate_error(error, resource="agent") from error

    if any(item.agent_key != key for item in routines):
        raise ServiceError(
            "Local storage returned routines for another agent.",
            502,
            "invalid_response",
        )
    now = datetime.now(UTC)
    host_tz = local_timezone_name()
    return RoutineListResponse(
        host_timezone=host_tz,
        items=[
            _to_routine_view(item, now=now, host_tz_name=host_tz) for item in routines
        ],
    )


@router.post("/api/agents/{key}/routines", response_model=RoutineView, status_code=201)
async def create_routine(
    key: AgentKey,
    value: RoutineCreateRequest,
    request: Request,
) -> RoutineView:
    services = request.app.state.services
    resolved_title = (
        value.title.strip()
        if value.title is not None and value.title.strip()
        else auto_routine_title(value.instructions)
    )
    resolved_schedule = _apply_default_timezone(value.schedule)
    payload = AgentRoutineInput(
        title=resolved_title,
        instructions=value.instructions,
        schedule=resolved_schedule,
        only_when_idle=value.only_when_idle,
    )
    try:
        created = await services.routines.create_routine(key, payload)
    except ServiceError as error:
        raise _translate_error(
            error,
            resource="agent",
            conflict_detail="A routine with this ID already exists. Try creating it again.",
            conflict_code="routine_conflict",
        ) from error

    if created.agent_key != key:
        raise ServiceError(
            "Local storage returned a routine for another agent.",
            502,
            "invalid_response",
        )
    _wake_scheduler(services)
    return _to_routine_view(created)


@router.get(
    "/api/agents/{key}/routines/{routine_id}", response_model=RoutineDetailResponse
)
async def get_routine(
    key: AgentKey,
    routine_id: UUID,
    request: Request,
) -> RoutineDetailResponse:
    services = request.app.state.services
    try:
        routine = await services.routines.get_routine(key, routine_id)
    except ServiceError as error:
        raise _translate_error(error, resource="routine") from error

    try:
        recent_page = await services.routines.list_routine_runs(
            key,
            bucket="settled",
            routine_id=routine_id,
            limit=_RECENT_RUNS_LIMIT,
        )
    except ServiceError as error:
        raise _translate_error(error, resource="routine_run") from error

    if any(item.agent_key != key for item in recent_page.items):
        raise ServiceError(
            "Local storage returned routine runs for another agent.",
            502,
            "invalid_response",
        )
    now = datetime.now(UTC)
    host_tz = local_timezone_name()
    return RoutineDetailResponse(
        routine=_to_routine_view(routine, now=now, host_tz_name=host_tz),
        host_timezone=host_tz,
        recent_runs=[_to_run_summary(item) for item in recent_page.items],
    )


@router.put("/api/agents/{key}/routines/{routine_id}", response_model=RoutineView)
async def update_routine(
    key: AgentKey,
    routine_id: UUID,
    value: RoutineUpdateRequest,
    request: Request,
) -> RoutineView:
    services = request.app.state.services
    try:
        current = await services.routines.get_routine(key, routine_id)
    except ServiceError as error:
        raise _translate_error(error, resource="routine") from error

    if value.expected_version is not None and value.expected_version != current.version:
        raise ServiceError(
            "This routine changed somewhere else. Reload it before saving your changes.",
            409,
            "version_conflict",
        )

    resolved_instructions = (
        value.instructions if value.instructions is not None else current.instructions
    )
    if value.title is None:
        resolved_title = current.title
    elif value.title.strip():
        resolved_title = value.title.strip()
    else:
        resolved_title = auto_routine_title(resolved_instructions)

    resolved_schedule = (
        _apply_default_timezone(value.schedule, existing=current.schedule)
        if value.schedule is not None
        else current.schedule
    )
    resolved_only_when_idle = (
        value.only_when_idle
        if value.only_when_idle is not None
        else current.only_when_idle
    )
    expected_version = (
        value.expected_version
        if value.expected_version is not None
        else current.version
    )
    payload = AgentRoutineUpdate(
        title=resolved_title,
        instructions=resolved_instructions,
        schedule=resolved_schedule,
        only_when_idle=resolved_only_when_idle,
        expected_version=expected_version,
    )
    try:
        updated = await services.routines.update_routine(key, routine_id, payload)
    except ServiceError as error:
        raise _translate_error(error, resource="routine") from error

    if updated.agent_key != key or updated.id != routine_id:
        raise ServiceError(
            "Local storage returned the wrong routine.",
            502,
            "invalid_response",
        )
    _wake_scheduler(services)
    return _to_routine_view(updated)


@router.post(
    "/api/agents/{key}/routines/{routine_id}/run-now",
    response_model=RoutineRunSummary,
    status_code=202,
)
async def run_routine_now(
    key: AgentKey,
    routine_id: UUID,
    request: Request,
) -> RoutineRunSummary:
    """Queue one run of a routine right away, leaving its schedule as it was.

    The runner picks the queued run up on its next poll. A routine that is already running
    is refused rather than stacked, the same rule scheduled runs follow.
    """
    services = request.app.state.services
    try:
        current = await services.routines.get_routine(key, routine_id)
        now = datetime.now(UTC)
        result = await services.routines.trigger_routine(
            key,
            routine_id,
            RoutineTriggerInput(
                idempotency_key=f"routine:{routine_id}:manual:{uuid4()}",
                trigger_reason="Run now",
                scheduled_for=now,
                next_run_at=current.next_run_at,
                expected_version=current.version,
                advance_on_skip=False,
            ),
        )
    except ServiceError as error:
        raise _translate_error(error, resource="routine") from error

    if not result.triggered or result.run is None:
        if result.skipped_reason == "already_running":
            raise ServiceError(
                "This routine is already running. Wait for it to finish, then try again.",
                409,
                "already_running",
            )
        raise ServiceError(
            "This routine couldn't be started right now. Reload and try again.",
            409,
            result.skipped_reason or "routine_not_triggered",
        )
    _wake_scheduler(services)
    return _to_run_summary(result.run)


@router.delete("/api/agents/{key}/routines/{routine_id}", status_code=204)
async def delete_routine(
    key: AgentKey,
    routine_id: UUID,
    request: Request,
    expected_version: Annotated[int | None, Query(ge=1)] = None,
) -> None:
    services = request.app.state.services
    try:
        await services.routines.delete_routine(
            key, routine_id, expected_version=expected_version
        )
    except ServiceError as error:
        raise _translate_error(error, resource="routine") from error


# ── Routine Run Audit & Control Routes ───────────────────────────────────────


@router.get("/api/agents/{key}/routine-runs", response_model=RoutineRunListResponse)
async def list_routine_runs(
    key: AgentKey,
    request: Request,
    bucket: RoutineRunBucket | None = None,
    routine_id: UUID | None = None,
    status: RoutineRunStatus | None = None,
    source: RoutineRunSource | None = None,
    q: Annotated[str, Query(max_length=500)] = "",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> RoutineRunListResponse:
    services = request.app.state.services
    try:
        page = await services.routines.list_routine_runs(
            key,
            bucket=bucket,
            routine_id=routine_id,
            status=status,
            source=source,
            q=q,
            limit=limit,
            cursor=cursor,
        )
    except ServiceError as error:
        raise _translate_error(error, resource="routine_run") from error

    if any(item.agent_key != key for item in page.items):
        raise ServiceError(
            "Local storage returned routine runs for another agent.",
            502,
            "invalid_response",
        )
    return RoutineRunListResponse(
        items=[_to_run_summary(item) for item in page.items],
        total=page.total,
        has_more=page.has_more,
        next_cursor=page.next_cursor,
        unread_failed_count=page.unread_failed_count,
    )


@router.get("/api/agents/{key}/routine-runs/{run_id}", response_model=RoutineRunDetail)
async def get_routine_run(
    key: AgentKey,
    run_id: UUID,
    request: Request,
) -> RoutineRunDetail:
    services = request.app.state.services
    try:
        run = await services.routines.get_routine_run(key, run_id)
    except ServiceError as error:
        raise _translate_error(error, resource="routine_run") from error

    routine_exists = False
    if run.routine_id is not None:
        try:
            await services.routines.get_routine(key, run.routine_id)
            routine_exists = True
        except ServiceError:
            routine_exists = False

    return _to_run_detail(run, routine_exists=routine_exists)


@router.post(
    "/api/agents/{key}/routine-runs/{run_id}/stop", response_model=RoutineRunSummary
)
async def stop_routine_run(
    key: AgentKey,
    run_id: UUID,
    request: Request,
) -> RoutineRunSummary:
    services = request.app.state.services
    try:
        run = await services.routines.stop_routine_run(key, run_id)
    except ServiceError as error:
        raise _translate_error(error, resource="routine_run") from error

    if run.agent_key != key or run.id != run_id:
        raise ServiceError(
            "Local storage returned the wrong routine run.",
            502,
            "invalid_response",
        )
    return _to_run_summary(run)


@router.post(
    "/api/agents/{key}/routine-runs/{run_id}/acknowledge",
    response_model=RoutineRunAcknowledgeResponse,
)
async def acknowledge_routine_run(
    key: AgentKey,
    run_id: UUID,
    request: Request,
) -> RoutineRunAcknowledgeResponse:
    services = request.app.state.services
    try:
        run = await services.routines.acknowledge_routine_run_error(key, run_id)
    except ServiceError as error:
        raise _translate_error(
            error,
            resource="routine_run",
            conflict_detail="Only failed routine runs can be marked as seen.",
            conflict_code="run_not_failed",
        ) from error

    if run.agent_key != key or run.id != run_id:
        raise ServiceError(
            "Local storage returned the wrong routine run.",
            502,
            "invalid_response",
        )
    unread_failed_count = 0
    try:
        page = await services.routines.list_routine_runs(
            key, bucket="settled", status="failed", limit=1
        )
        unread_failed_count = page.unread_failed_count
    except ServiceError:
        unread_failed_count = 0
    return RoutineRunAcknowledgeResponse(
        run=_to_run_summary(run),
        unread_failed_count=unread_failed_count,
    )


# ── Heartbeat Status Route ───────────────────────────────────────────────────


@router.get(
    "/api/agents/{key}/pet-expression", response_model=PetExpressionState | None
)
async def get_pet_expression(
    key: AgentKey, request: Request
) -> PetExpressionState | None:
    return await request.app.state.services.routines.get_pet_expression(key)


@router.get("/api/agents/{key}/heartbeat", response_model=AgentHeartbeatView)
async def get_heartbeat(key: AgentKey, request: Request) -> AgentHeartbeatView:
    services = request.app.state.services
    try:
        state = await services.routines.get_heartbeat_state(key)
    except ServiceError as error:
        raise _translate_error(error, resource="heartbeat") from error
    return _to_heartbeat_view(state)

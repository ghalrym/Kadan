"""Pydantic models for durable agent routines, routine runs, events, and heartbeat state."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from ..routine_schedules import (
    validate_local_datetime,
    validate_time_of_day,
    validate_timezone,
)
from .agent_runs import ToolCommand
from .pet_expression import PetExpressionState
from .resources import AgentKey

# Dedicated origin_conversation_id sentinel used by WorkThread and T3ThreadWatch
# records created from a routine run so async completions and clarifying questions
# route to `/api/agents/{key}/routine-runs/{origin_run_id}/events` instead of
# primary chat.
ROUTINE_RUN_ORIGIN_CONVERSATION_ID = UUID("00000000-0000-4000-8000-000000000001")
MAX_ROUTINE_EVENT_CONTENT_CHARS = 20000


def serialize_routine_event_content(
    payload: dict[str, Any], *, max_chars: int = MAX_ROUTINE_EVENT_CONTENT_CHARS
) -> str:
    """Serialize a routine event payload into JSON guaranteed <= max_chars."""
    serialized = json.dumps(payload, ensure_ascii=False, default=str)
    if len(serialized) <= max_chars:
        return serialized

    compact: dict[str, Any] = {"truncated": True}
    for key in (
        "event_type",
        "status",
        "thread_id",
        "thread_title",
        "thread_url",
        "thread_link",
        "harness",
        "request_id",
        "job_id",
        "asset_id",
    ):
        if key in payload and payload[key] is not None:
            value = payload[key]
            compact[key] = value[:1000] if isinstance(value, str) else value

    base = json.dumps(compact, ensure_ascii=False, default=str)
    remaining = max_chars - len(base) - 64
    if remaining > 0:
        for text_key in ("message", "prompt", "error", "question"):
            if text_key not in payload or payload[text_key] is None:
                continue
            raw_val = (
                payload[text_key]
                if isinstance(payload[text_key], str)
                else json.dumps(payload[text_key], ensure_ascii=False, default=str)
            )
            if remaining <= 32:
                break
            excerpt = raw_val[: min(len(raw_val), max(0, remaining // 2))]
            compact[text_key] = excerpt
            candidate = json.dumps(compact, ensure_ascii=False, default=str)
            if len(candidate) > max_chars:
                compact.pop(text_key, None)
                break
            remaining = max_chars - len(candidate) - 32

    final = json.dumps(compact, ensure_ascii=False, default=str)
    if len(final) <= max_chars:
        return final
    return final[:max_chars]


RecurringCadence = Literal["interval", "daily", "weekdays", "weekly", "monthly"]
RoutineRunSource = Literal["routine", "heartbeat"]
RoutineRunStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
RoutineRunBucket = Literal["running", "settled"]
RoutineRunEventKind = Literal["work", "t3", "image", "group_chat", "system", "plugin"]

Title = Annotated[str, Field(min_length=1, max_length=500)]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _require_aware(value: datetime | None, label: str) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} requires a timezone")
    return value.astimezone(UTC)


class RoutineModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class OnceExactSchedule(RoutineModel):
    kind: Literal["once_exact"] = "once_exact"
    local_datetime: str = Field(min_length=16, max_length=32)
    timezone: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("local_datetime")
    @classmethod
    def valid_local_datetime(cls, value: str) -> str:
        return validate_local_datetime(value)

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str | None) -> str | None:
        return validate_timezone(value)


class OnceTimerSchedule(RoutineModel):
    kind: Literal["once_timer"] = "once_timer"
    duration_seconds: int = Field(ge=1, le=31_536_000, strict=True)
    run_at: datetime | None = None

    @field_validator("run_at")
    @classmethod
    def aware_run_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Timer run_at")


class _RecurringScheduleBase(RoutineModel):
    """Recurring schedule rules; weekdays use ISO 0=Monday through 6=Sunday."""

    cadence: RecurringCadence
    interval_minutes: int | None = Field(default=None, ge=1, le=43200, strict=True)
    time_of_day: str | None = Field(default=None, min_length=5, max_length=5)
    weekdays: list[Annotated[int, Field(ge=0, le=6, strict=True)]] | None = Field(
        default=None, max_length=7
    )
    day_of_month: int | None = Field(default=None, ge=1, le=31, strict=True)
    timezone: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("time_of_day")
    @classmethod
    def valid_time_of_day(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_time_of_day(value)

    @field_validator("weekdays")
    @classmethod
    def normalized_weekdays(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        return sorted(set(value))

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str | None) -> str | None:
        return validate_timezone(value)

    @model_validator(mode="after")
    def valid_cadence_fields(self) -> Self:
        if self.cadence == "interval":
            if self.interval_minutes is None:
                raise ValueError("Interval routines require interval_minutes")
            if (
                self.time_of_day is not None
                or self.weekdays is not None
                or self.day_of_month is not None
            ):
                raise ValueError(
                    "Interval routines cannot set time_of_day, weekdays, or day_of_month"
                )
            return self
        if self.interval_minutes is not None:
            raise ValueError("Only interval routines can set interval_minutes")
        if self.time_of_day is None:
            raise ValueError(f"{self.cadence} routines require time_of_day")
        if self.cadence in {"daily", "weekdays"}:
            if self.weekdays is not None or self.day_of_month is not None:
                raise ValueError(
                    f"{self.cadence} routines cannot set weekdays or day_of_month"
                )
        elif self.cadence == "weekly":
            if not self.weekdays:
                raise ValueError("Weekly routines require at least one weekday (0-6)")
            if self.day_of_month is not None:
                raise ValueError("Weekly routines cannot set day_of_month")
        elif self.cadence == "monthly":
            if self.day_of_month is None:
                raise ValueError("Monthly routines require day_of_month (1-31)")
            if self.weekdays is not None:
                raise ValueError("Monthly routines cannot set weekdays")
        return self


class RecurringFixedSchedule(_RecurringScheduleBase):
    kind: Literal["recurring_fixed"] = "recurring_fixed"


class RecurringFuzzySchedule(_RecurringScheduleBase):
    kind: Literal["recurring_fuzzy"] = "recurring_fuzzy"
    jitter_minutes: int = Field(default=10, ge=1, le=180, strict=True)


RoutineSchedule = Annotated[
    OnceExactSchedule
    | OnceTimerSchedule
    | RecurringFixedSchedule
    | RecurringFuzzySchedule,
    Field(discriminator="kind"),
]


class AgentRoutineInput(RoutineModel):
    id: UUID | None = None
    title: Title
    instructions: str = Field(min_length=1, max_length=32000)
    schedule: RoutineSchedule
    only_when_idle: bool = False
    next_run_at: datetime | None = None

    @field_validator("title")
    @classmethod
    def nonblank_routine_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("instructions")
    @classmethod
    def nonblank_instructions(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Instructions cannot be blank")
        return value

    @field_validator("next_run_at")
    @classmethod
    def aware_next_run_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "next_run_at")


class AgentRoutineUpdate(RoutineModel):
    title: Title
    instructions: str = Field(min_length=1, max_length=32000)
    schedule: RoutineSchedule
    only_when_idle: bool = False
    next_run_at: datetime | None = None
    expected_version: int = Field(ge=1)

    @field_validator("title")
    @classmethod
    def nonblank_routine_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("instructions")
    @classmethod
    def nonblank_instructions(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Instructions cannot be blank")
        return value

    @field_validator("next_run_at")
    @classmethod
    def aware_next_run_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "next_run_at")


class AgentRoutine(BaseModel):
    id: UUID
    agent_key: AgentKey
    title: Title
    instructions: str = Field(min_length=1, max_length=32000)
    schedule: RoutineSchedule
    only_when_idle: bool = False
    next_run_at: datetime
    last_run_at: datetime | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class RoutineMessageEntry(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=1000000)
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)
    created_at: datetime = Field(default_factory=_utc_now)


class RoutineCallEntry(BaseModel):
    role: Literal["call"] = "call"
    call_id: str = Field(
        default_factory=lambda: uuid4().hex, min_length=1, max_length=120
    )
    command: ToolCommand
    created_at: datetime = Field(default_factory=_utc_now)


class RoutineResultEntry(BaseModel):
    role: Literal["result"] = "result"
    call_id: str = Field(min_length=1, max_length=120)
    data: dict[str, JsonValue]
    created_at: datetime = Field(default_factory=_utc_now)


class RoutineObservationEntry(BaseModel):
    role: Literal["observation", "rejection", "event"] = "observation"
    name: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_.:-]+$")
    data: dict[str, JsonValue] | list[JsonValue]
    created_at: datetime = Field(default_factory=_utc_now)


RoutineTranscriptEntry = Annotated[
    RoutineMessageEntry
    | RoutineCallEntry
    | RoutineResultEntry
    | RoutineObservationEntry,
    Field(discriminator="role"),
]


class RoutineRunEventInput(RoutineModel):
    id: UUID | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    kind: RoutineRunEventKind
    content: str = Field(min_length=1, max_length=20000)
    data: dict[str, JsonValue] = Field(default_factory=dict)


class RoutineRunEvent(BaseModel):
    id: UUID
    idempotency_key: str | None = None
    kind: RoutineRunEventKind
    content: str = Field(min_length=1, max_length=20000)
    data: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime
    consumed_at: datetime | None = None


class RoutineRunCreate(RoutineModel):
    id: UUID | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    source: RoutineRunSource
    routine_id: UUID | None = None
    routine_title_snapshot: Title
    trigger_reason: str = Field(min_length=1, max_length=500)
    scheduled_for: datetime | None = None
    instructions_snapshot: str = Field(min_length=1, max_length=32000)


class RoutineRunClaim(RoutineModel):
    worker_id: UUID
    lease_seconds: int = Field(default=60, ge=5, le=300, strict=True)
    agent_key: AgentKey | None = None


class RoutineRunUpdate(RoutineModel):
    status: RoutineRunStatus
    worker_id: UUID
    lease_expires_at: datetime | None = None
    transcript: list[RoutineTranscriptEntry] | None = Field(
        default=None, max_length=2000
    )
    append_transcript: list[RoutineTranscriptEntry] | None = Field(
        default=None, max_length=200
    )
    consume_event_ids: list[UUID] = Field(default_factory=list, max_length=100)
    error: str | None = Field(default=None, max_length=10000)
    expected_version: int = Field(ge=1)


class RoutinePrimaryChatDelivery(RoutineModel):
    worker_id: UUID
    message_id: UUID


class RoutineRun(BaseModel):
    trace_parent: str | None = Field(
        default=None, pattern=r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$"
    )
    id: UUID
    agent_key: AgentKey
    source: RoutineRunSource
    routine_id: UUID | None = None
    idempotency_key: str | None = None
    routine_title_snapshot: Title
    trigger_reason: str = Field(min_length=1, max_length=500)
    scheduled_for: datetime | None = None
    instructions_snapshot: str = Field(min_length=1, max_length=32000)
    status: RoutineRunStatus = "queued"
    error: str | None = Field(default=None, max_length=10000)
    error_seen_at: datetime | None = None
    posted_to_primary_chat: bool = False
    primary_chat_message_ids: list[UUID] = Field(default_factory=list)
    transcript: list[RoutineTranscriptEntry] = Field(
        default_factory=list, max_length=2000
    )
    events: list[RoutineRunEvent] = Field(default_factory=list, max_length=200)
    runner_id: AgentKey | None = None
    worker_id: UUID | None = None
    lease_expires_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class RoutineRunPage(BaseModel):
    items: list[RoutineRun]
    total: int = Field(ge=0)
    has_more: bool = False
    next_cursor: str | None = None
    unread_failed_count: int = Field(default=0, ge=0)


class RoutineTriggerInput(RoutineModel):
    run_id: UUID | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    trigger_reason: str = Field(default="scheduled", min_length=1, max_length=500)
    scheduled_for: datetime | None = None
    next_run_at: datetime | None = None
    expected_version: int | None = Field(default=None, ge=1)
    advance_on_skip: bool = True
    only_if_due: bool = False


class RoutineTriggerResult(BaseModel):
    triggered: bool
    skipped_reason: Literal["already_running", "not_due"] | None = None
    routine: AgentRoutine | None = None
    run: RoutineRun | None = None


class AgentHeartbeatState(BaseModel):
    agent_key: AgentKey
    last_heartbeat_at: datetime | None = None
    last_wake_at: datetime | None = None
    last_decision_reason: str | None = Field(default=None, max_length=1000)
    updated_at: datetime | None = None
    pulsing: bool = False
    pulse_until: datetime | None = None
    pet_expression: PetExpressionState | None = None


class AgentHeartbeatStateUpdate(RoutineModel):
    last_heartbeat_at: datetime | None = None
    last_wake_at: datetime | None = None
    last_decision_reason: str | None = Field(default=None, max_length=1000)
    clear_pulse: bool = False

    @field_validator("last_heartbeat_at", "last_wake_at")
    @classmethod
    def aware_heartbeat_update_timestamps(
        cls, value: datetime | None
    ) -> datetime | None:
        return _require_aware(value, "Heartbeat timestamp")


class AgentHeartbeatPulseUpdate(RoutineModel):
    pulsing: bool = True
    ttl_seconds: int = Field(default=15, ge=1, le=60, strict=True)

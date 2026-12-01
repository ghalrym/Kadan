"""Owner-authenticated Kadan API routes for Sleep & Dreaming v1."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Annotated, Self
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from ...config import ServiceError
from ...owner_auth import require_owner_auth
from ...pydantic_models.agent_runs import AgentRun
from ...pydantic_models.dreaming import (
    MIN_WARMUP_EXAMPLES,
    AdapterResetScope,
    AgentDreamDatasetItem,
    AgentDreamRun,
    AgentDreamRunInterrupt,
    AgentDreamSettings,
    AgentDreamSettingsUpdate,
    DomainWarmupStatus,
    DreamDatasetCategory,
    DreamDomain,
    DreamRunStatus,
    DreamStage,
    HardwareSuitability,
    SleepPhase,
)
from ...pydantic_models.pet_expression import PetExpressionState
from ...pydantic_models.resources import AgentKey
from ...routine_schedules import (
    local_timezone_name,
    validate_time_of_day,
    validate_timezone,
)
from ...sleep_schedule import evaluate_sleep_state, format_local_clock

router = APIRouter(dependencies=[Depends(require_owner_auth)])
logger = logging.getLogger(__name__)


class DreamingSettingsResponse(BaseModel):
    agent_key: AgentKey
    enabled: bool
    sleep_time: str
    wake_time: str
    timezone: str | None = None
    effective_timezone: str
    web_curiosity_enabled: bool
    deep_dreaming_enabled: bool = False
    only_when_idle_and_plugged_in: bool = False
    deferred_until: datetime | None = None
    woken_early_until: datetime | None = None
    needs_cognitive_adapter_rebuild: bool = False
    needs_chat_adapter_rebuild: bool = False
    needs_harness_adapter_rebuild: bool = False
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, record: AgentDreamSettings) -> Self:
        return cls(
            agent_key=record.agent_key,
            enabled=record.enabled,
            sleep_time=record.sleep_time,
            wake_time=record.wake_time,
            timezone=record.timezone,
            effective_timezone=record.timezone or local_timezone_name(),
            web_curiosity_enabled=record.web_curiosity_enabled,
            deep_dreaming_enabled=record.deep_dreaming_enabled,
            only_when_idle_and_plugged_in=record.only_when_idle_and_plugged_in,
            deferred_until=record.deferred_until,
            woken_early_until=record.woken_early_until,
            needs_cognitive_adapter_rebuild=record.needs_cognitive_adapter_rebuild,
            needs_chat_adapter_rebuild=record.needs_chat_adapter_rebuild,
            needs_harness_adapter_rebuild=record.needs_harness_adapter_rebuild,
            version=record.version,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class DreamingSettingsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    sleep_time: str | None = None
    wake_time: str | None = None
    timezone: str | None = None
    web_curiosity_enabled: bool | None = None
    deep_dreaming_enabled: bool | None = None
    only_when_idle_and_plugged_in: bool | None = None
    deferred_until: datetime | None = None
    clear_deferral: bool = False
    expected_version: int | None = Field(default=None, ge=1, strict=True)

    @field_validator("sleep_time", "wake_time")
    @classmethod
    def valid_wall_time(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return validate_time_of_day(value)
        except ValueError as error:
            raise ValueError(
                "Choose a valid time in 24-hour HH:MM format, such as 23:00 or 07:00."
            ) from error

    @field_validator("timezone")
    @classmethod
    def valid_tz(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return validate_timezone(value)
        except ValueError as error:
            raise ValueError("Choose a valid timezone for this schedule.") from error

    @field_validator("deferred_until")
    @classmethod
    def aware_deferred(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Deferred bedtime must include a timezone offset.")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def valid_combination(self) -> Self:
        if self.deferred_until is not None and self.clear_deferral:
            raise ValueError("Set a deferred bedtime or clear it, not both.")
        if (
            self.sleep_time is not None
            and self.wake_time is not None
            and self.sleep_time == self.wake_time
        ):
            raise ValueError("Bedtime and wake time must be different.")
        return self


class DreamingStatusResponse(BaseModel):
    agent_key: AgentKey
    enabled: bool
    phase: SleepPhase
    active_stage: DreamStage | None = None
    active_run_id: UUID | None = None
    active_run_status: DreamRunStatus | None = None
    timezone: str
    next_bedtime_at: datetime | None = None
    next_bedtime_local: str | None = None
    next_wake_at: datetime | None = None
    next_wake_local: str | None = None
    sleep_window_start: datetime | None = None
    sleep_window_end: datetime | None = None
    minutes_until_bedtime: int | None = None
    queued_message_count: int = Field(default=0, ge=0)
    deferred: bool = False
    woken_early: bool = False
    web_curiosity_enabled: bool = True
    deep_dreaming_enabled: bool = False
    only_when_idle_and_plugged_in: bool = False
    suitability: HardwareSuitability | None = None
    domains: list[DomainWarmupStatus] = Field(default_factory=list)


class DreamingWakeResponse(BaseModel):
    woken: bool
    interrupted_run_id: UUID | None = None
    status: DreamingStatusResponse


class DreamingRollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: DreamDomain


class DreamingRollbackResponse(BaseModel):
    domain: DreamDomain
    previous_active_id: UUID | None = None
    active_adapter_id: UUID | None = None
    staging_cleared: bool = False
    message: str


class DreamingResetHabitsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: AdapterResetScope = "all"


class DreamingResetHabitsResponse(BaseModel):
    scope: AdapterResetScope
    cleared_domains: list[DreamDomain] = Field(default_factory=list)
    deactivated_count: int = Field(default=0, ge=0)
    cleared_staging_count: int = Field(default=0, ge=0)
    message: str


class DreamJournalEntry(BaseModel):
    id: UUID
    agent_key: AgentKey
    sleep_window_start: datetime
    sleep_window_end: datetime
    status: DreamRunStatus
    current_stage: DreamStage | None = None
    journal_summary: str | None = None
    journal_highlights: dict[str, JsonValue] = Field(default_factory=dict)
    skip_reason: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_run(cls, run: AgentDreamRun) -> Self:
        return cls(
            id=run.id,
            agent_key=run.agent_key,
            sleep_window_start=run.sleep_window_start,
            sleep_window_end=run.sleep_window_end,
            status=run.status,
            current_stage=run.current_stage,
            journal_summary=run.journal_summary,
            journal_highlights=run.journal_highlights,
            skip_reason=run.skip_reason,
            started_at=run.started_at,
            finished_at=run.finished_at,
            created_at=run.created_at,
            updated_at=run.updated_at,
        )


class DreamJournalPage(BaseModel):
    items: list[DreamJournalEntry] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    has_more: bool = False
    next_cursor: str | None = None


class DreamDatasetPageResponse(BaseModel):
    items: list[AgentDreamDatasetItem] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    has_more: bool = False
    next_cursor: str | None = None
    counts_by_domain: dict[DreamDomain, int] = Field(default_factory=dict)


async def _count_queued_primary_messages(services, key: str) -> int:
    try:
        raw_runs = await services.json_request("Tsuchi", "GET", "/api/agent-runs")
    except ServiceError:
        return 0
    if not isinstance(raw_runs, list):
        return 0
    count = 0
    for item in raw_runs:
        try:
            run = AgentRun.model_validate(item)
        except ValidationError:
            continue
        if (
            run.agent_key == key
            and run.status == "queued"
            and run.trigger_message_id is not None
            and (
                run.trigger_event is None
                or getattr(run.trigger_event, "kind", None) != "group_chat"
            )
        ):
            count += 1
    return count


_DOMAIN_LABELS: dict[DreamDomain, str] = {
    "cognitive": "Thinking & learning",
    "chat": "Chat habits & learned topics",
    "harness": "Coding habits & technical topics",
}


async def _fetch_suitability_best_effort(services) -> HardwareSuitability | None:
    try:
        raw = await services.json_request("Hikari", "GET", "/v1/adapters/suitability")
        return HardwareSuitability.model_validate(raw)
    except (
        ServiceError,
        ValidationError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ):
        return None


async def _build_domain_warmup_statuses(
    services, key: str, settings: AgentDreamSettings
) -> list[DomainWarmupStatus]:
    counts: dict[DreamDomain, int] = {"cognitive": 0, "chat": 0, "harness": 0}
    try:
        page = await services.dreaming.list_dataset(key, active_only=True, limit=1)
        for dom in ("cognitive", "chat", "harness"):
            counts[dom] = int(page.counts_by_domain.get(dom, 0))
    except (
        ServiceError,
        ValidationError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ):
        logger.debug("Dream dataset counts unavailable for %s", key)

    active_by_domain = {}
    staging_by_domain = {}
    snapshot_counts: dict[DreamDomain, int] = {"cognitive": 0, "chat": 0, "harness": 0}
    if hasattr(services.dreaming, "list_adapters"):
        try:
            listing = await services.dreaming.list_adapters(key)
            active_by_domain = dict(listing.active_by_domain)
            staging_by_domain = dict(listing.staging_by_domain)
            for item in listing.items:
                if item.promoted_at is not None:
                    snapshot_counts[item.domain] = (
                        snapshot_counts.get(item.domain, 0) + 1
                    )
        except (
            ServiceError,
            ValidationError,
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
        ):
            logger.debug("Dream adapter listing unavailable for %s", key)

    rebuild_map: dict[DreamDomain, bool] = {
        "cognitive": settings.needs_cognitive_adapter_rebuild,
        "chat": settings.needs_chat_adapter_rebuild,
        "harness": settings.needs_harness_adapter_rebuild,
    }
    statuses: list[DomainWarmupStatus] = []
    for dom in ("cognitive", "chat", "harness"):
        active = active_by_domain.get(dom)
        staging = staging_by_domain.get(dom)
        min_req = MIN_WARMUP_EXAMPLES[dom]
        statuses.append(
            DomainWarmupStatus(
                domain=dom,
                example_count=counts[dom],
                minimum_required=min_req,
                ready=counts[dom] >= min_req,
                has_active_adapter=active is not None,
                active_adapter_id=active.id if active is not None else None,
                active_promoted_at=active.promoted_at if active is not None else None,
                snapshot_count=snapshot_counts[dom],
                needs_rebuild=rebuild_map[dom],
                staging_status=staging.status if staging is not None else "idle",
                staging_completed_steps=(
                    staging.completed_steps if staging is not None else 0
                ),
                staging_total_steps=staging.total_steps if staging is not None else 0,
            )
        )
    return statuses


async def build_dreaming_status(
    services,
    key: str,
    *,
    now: datetime | None = None,
) -> DreamingStatusResponse:
    current = (now or datetime.now(UTC)).astimezone(UTC)
    settings, runs_page, queued_count, suitability = await asyncio.gather(
        services.dreaming.get_settings(key),
        services.dreaming.list_runs(key, limit=5),
        _count_queued_primary_messages(services, key),
        _fetch_suitability_best_effort(services),
    )
    domains = await _build_domain_warmup_statuses(services, key, settings)
    sleep_state = evaluate_sleep_state(settings, now=current)
    active_run = next(
        (run for run in runs_page.items if run.status in {"running", "paused"}),
        None,
    )
    tz_name = sleep_state.timezone or local_timezone_name()
    return DreamingStatusResponse(
        agent_key=key,
        enabled=settings.enabled,
        phase=sleep_state.phase,
        active_stage=(
            active_run.current_stage
            if active_run is not None and sleep_state.phase == "sleeping"
            else None
        ),
        active_run_id=(
            active_run.id
            if active_run is not None and sleep_state.phase == "sleeping"
            else None
        ),
        active_run_status=(
            active_run.status
            if active_run is not None and sleep_state.phase == "sleeping"
            else None
        ),
        timezone=tz_name,
        next_bedtime_at=sleep_state.next_bedtime_at,
        next_bedtime_local=(
            format_local_clock(sleep_state.next_bedtime_at, tz_name)
            if sleep_state.next_bedtime_at is not None
            else None
        ),
        next_wake_at=sleep_state.next_wake_at,
        next_wake_local=(
            format_local_clock(sleep_state.next_wake_at, tz_name)
            if sleep_state.next_wake_at is not None
            else None
        ),
        sleep_window_start=sleep_state.sleep_window_start,
        sleep_window_end=sleep_state.sleep_window_end,
        minutes_until_bedtime=sleep_state.minutes_until_bedtime,
        queued_message_count=queued_count,
        deferred=sleep_state.deferred,
        woken_early=sleep_state.woken_early,
        web_curiosity_enabled=settings.web_curiosity_enabled,
        deep_dreaming_enabled=settings.deep_dreaming_enabled,
        only_when_idle_and_plugged_in=settings.only_when_idle_and_plugged_in,
        suitability=suitability,
        domains=domains,
    )


@router.get("/api/agents/{key}/dreaming/settings")
async def get_dreaming_settings(
    key: AgentKey, request: Request
) -> DreamingSettingsResponse:
    record = await request.app.state.services.dreaming.get_settings(key)
    return DreamingSettingsResponse.from_record(record)


@router.put("/api/agents/{key}/dreaming/settings")
async def update_dreaming_settings(
    key: AgentKey, value: DreamingSettingsUpdateRequest, request: Request
) -> DreamingSettingsResponse:
    services = request.app.state.services
    patch: dict[str, object] = {}
    for field_name in (
        "enabled",
        "sleep_time",
        "wake_time",
        "timezone",
        "web_curiosity_enabled",
        "deep_dreaming_enabled",
        "only_when_idle_and_plugged_in",
        "expected_version",
    ):
        if field_name in value.model_fields_set:
            patch[field_name] = getattr(value, field_name)
    if value.clear_deferral:
        patch["deferred_until"] = None
    elif "deferred_until" in value.model_fields_set:
        patch["deferred_until"] = value.deferred_until
    try:
        updated = await services.dreaming.update_settings(
            key, AgentDreamSettingsUpdate(**patch)
        )
    except ServiceError as error:
        if error.status == 409:
            raise ServiceError(
                "Sleep settings changed in another window. Reload and try saving again.",
                409,
                "version_conflict",
            ) from error
        if error.status == 422:
            raise ServiceError(
                "Bedtime and wake time must be valid and different.",
                422,
                "invalid_schedule",
            ) from error
        raise
    return DreamingSettingsResponse.from_record(updated)


@router.get("/api/agents/{key}/dreaming/status")
async def get_dreaming_status(
    key: AgentKey, request: Request
) -> DreamingStatusResponse:
    return await build_dreaming_status(request.app.state.services, key)


@router.post("/api/agents/{key}/dreaming/wake")
async def wake_agent_early(key: AgentKey, request: Request) -> DreamingWakeResponse:
    services = request.app.state.services
    now = datetime.now(UTC)
    settings = await services.dreaming.get_settings(key)
    sleep_state = evaluate_sleep_state(settings, now=now)

    interrupted_run_id: UUID | None = None
    for status_filter in ("running", "paused"):
        page = await services.dreaming.list_runs(key, status=status_filter, limit=5)
        for dream_run in page.items:
            await services.dreaming.interrupt_run(
                key,
                dream_run.id,
                AgentDreamRunInterrupt(
                    reason="wake_early",
                    journal_summary=dream_run.journal_summary
                    or "Woke up early at your request.",
                ),
            )
            if interrupted_run_id is None:
                interrupted_run_id = dream_run.id

    # Best-effort cancel any active Deep Dreaming training job for this agent so GPU frees at once.
    try:
        active_job = await services.json_request("Hikari", "GET", "/v1/adapters/train")
        if (
            isinstance(active_job, dict)
            and active_job.get("agent_key") == key
            and active_job.get("status") in {"queued", "running"}
            and active_job.get("job_id")
        ):
            await services.json_request(
                "Hikari",
                "POST",
                f"/v1/adapters/train/{active_job['job_id']}/cancel",
            )
    except (ServiceError, AttributeError, KeyError, TypeError, ValueError):
        logger.debug("Active adapter training cancel skipped during wake for %s", key)

    woken = False
    if sleep_state.phase == "sleeping" and sleep_state.sleep_window_end is not None:
        await services.dreaming.update_settings(
            key,
            AgentDreamSettingsUpdate(
                woken_early_until=sleep_state.sleep_window_end,
                expected_version=settings.version,
            ),
        )
        woken = True
        routines = getattr(services, "routines", None)
        if routines is not None and hasattr(routines, "put_pet_expression"):
            try:
                await routines.put_pet_expression(
                    key,
                    PetExpressionState(
                        state="startled",
                        intensity=1,
                        source="sleep",
                        set_at=now,
                        expires_at=now + timedelta(seconds=8),
                    ),
                )
            except ServiceError:
                pass

    status = await build_dreaming_status(services, key, now=now)
    return DreamingWakeResponse(
        woken=woken or interrupted_run_id is not None,
        interrupted_run_id=interrupted_run_id,
        status=status,
    )


@router.get("/api/agents/{key}/dreaming/journal")
async def list_dream_journal(
    key: AgentKey,
    request: Request,
    status: DreamRunStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 25,
    cursor: str | None = None,
) -> DreamJournalPage:
    page = await request.app.state.services.dreaming.list_runs(
        key, status=status, limit=limit, cursor=cursor
    )
    return DreamJournalPage(
        items=[DreamJournalEntry.from_run(run) for run in page.items],
        total=page.total,
        has_more=page.has_more,
        next_cursor=page.next_cursor,
    )


@router.get("/api/agents/{key}/dreaming/journal/{run_id}")
async def get_dream_journal_entry(
    key: AgentKey, run_id: UUID, request: Request
) -> DreamJournalEntry:
    run = await request.app.state.services.dreaming.get_run(key, run_id)
    return DreamJournalEntry.from_run(run)


@router.get("/api/agents/{key}/dreaming/dataset")
async def list_dream_dataset(
    key: AgentKey,
    request: Request,
    domain: DreamDomain | None = None,
    category: DreamDatasetCategory | None = None,
    active_only: bool = True,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: str | None = None,
) -> DreamDatasetPageResponse:
    page = await request.app.state.services.dreaming.list_dataset(
        key,
        domain=domain,
        category=category,
        active_only=active_only,
        limit=limit,
        cursor=cursor,
    )
    return DreamDatasetPageResponse(
        items=page.items,
        total=page.total,
        has_more=page.has_more,
        next_cursor=page.next_cursor,
        counts_by_domain=page.counts_by_domain,
    )


@router.delete("/api/agents/{key}/dreaming/dataset/{item_id}", status_code=204)
async def delete_dream_dataset_item(
    key: AgentKey, item_id: UUID, request: Request
) -> None:
    await request.app.state.services.dreaming.delete_dataset_item(key, item_id)


@router.post("/api/agents/{key}/dreaming/rollback")
async def rollback_dreaming_domain(
    key: AgentKey, value: DreamingRollbackRequest, request: Request
) -> DreamingRollbackResponse:
    services = request.app.state.services
    try:
        result = await services.dreaming.rollback_adapter(key, value.domain)
    except ServiceError as error:
        if error.status in {404, 409}:
            label = _DOMAIN_LABELS[value.domain]
            raise ServiceError(
                f"There isn't an earlier saved version of {label} to restore yet.",
                error.status,
                "rollback_unavailable",
            ) from error
        raise
    label = _DOMAIN_LABELS[value.domain]
    if result.active_adapter is not None:
        message = f"Restored the previous saved version of {label}."
    else:
        message = f"Returned {label} to the clean baseline."
    return DreamingRollbackResponse(
        domain=result.domain,
        previous_active_id=result.previous_active_id,
        active_adapter_id=(
            result.active_adapter.id if result.active_adapter is not None else None
        ),
        staging_cleared=result.staging_cleared,
        message=message,
    )


@router.post("/api/agents/{key}/dreaming/reset-habits")
async def reset_dreaming_habits(
    key: AgentKey, value: DreamingResetHabitsRequest, request: Request
) -> DreamingResetHabitsResponse:
    services = request.app.state.services
    result = await services.dreaming.reset_adapters(key, value.scope)
    if value.scope == "all":
        message = (
            "Reset all learned overnight habits back to the clean baseline. "
            "Your memories and conversations were kept."
        )
    else:
        label = _DOMAIN_LABELS[value.scope]
        message = (
            f"Reset {label} back to the clean baseline. "
            "Your memories and conversations were kept."
        )
    return DreamingResetHabitsResponse(
        scope=result.scope,
        cleared_domains=result.cleared_domains,
        deactivated_count=result.deactivated_count,
        cleared_staging_count=result.cleared_staging_count,
        message=message,
    )

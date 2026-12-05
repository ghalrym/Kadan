"""Pydantic models for Sleep & Dreaming v1 settings, runs, status, and datasets."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from ..routine_schedules import validate_time_of_day, validate_timezone
from .resources import AgentKey

LOCAL_TRAINABLE_HARNESSES: frozenset[str] = frozenset({"kadan", "inkling"})

SleepPhase = Literal["awake", "drowsy", "sleeping"]
DreamDomain = Literal["cognitive", "chat", "harness"]
DreamDatasetCategory = Literal[
    "efficient_reasoning",
    "web_synthesis",
    "correction_replay",
    "conversation_variation",
    "in_character_wildcard",
    "domain_fluency",
    "harness_correction",
    "harness_tool_efficiency",
    "anchor",
]
DreamWeightVariant = Literal["abliterated", "base"]
DreamPromptOrigin = Literal[
    "chat",
    "local_work",
    "user_work_replay",
    "web_curiosity",
    "anchor",
]
DreamRunStatus = Literal[
    "running",
    "paused",
    "completed",
    "skipped",
    "interrupted",
    "failed",
]
DreamStage = Literal[
    "day_review",
    "memory_consolidation",
    "web_research",
    "dataset_curation",
    "adapter_training",
    "rollout_gate",
]
AdapterKind = Literal["lora", "lora_plus_residual_ffn"]
AdapterQuant = Literal["iq4_nl", "q8_0"]
AdapterHiddenDim = Literal[128, 256]
AdapterStagingStatus = Literal[
    "idle",
    "training",
    "paused",
    "ready_for_judge",
    "failed",
]
AdapterResetScope = Literal["cognitive", "chat", "harness", "all"]
AdapterSlotMode = Literal["off", "active", "candidate"]

MIN_WARMUP_EXAMPLES: dict[DreamDomain, int] = {
    "cognitive": 25,
    "chat": 25,
    "harness": 25,
}


def _require_aware(value: datetime | None, label: str) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must include a timezone offset.")
    return value.astimezone(UTC)


class _DreamModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class AgentDreamSettings(_DreamModel):
    agent_key: AgentKey
    enabled: bool = False
    sleep_time: str = "23:00"
    wake_time: str = "07:00"
    timezone: str | None = None
    web_curiosity_enabled: bool = True
    deep_dreaming_enabled: bool = False
    only_when_idle_and_plugged_in: bool = False
    deferred_until: datetime | None = None
    woken_early_until: datetime | None = None
    needs_cognitive_adapter_rebuild: bool = False
    needs_chat_adapter_rebuild: bool = False
    needs_harness_adapter_rebuild: bool = False
    version: int = Field(default=1, ge=1)
    created_at: datetime
    updated_at: datetime

    @field_validator("sleep_time", "wake_time")
    @classmethod
    def valid_wall_times(cls, value: str) -> str:
        return validate_time_of_day(value)

    @field_validator("timezone")
    @classmethod
    def valid_tz(cls, value: str | None) -> str | None:
        return validate_timezone(value)

    @field_validator("created_at", "updated_at")
    @classmethod
    def aware_required(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Dream settings timestamp")
        assert result is not None
        return result

    @field_validator("deferred_until", "woken_early_until")
    @classmethod
    def aware_optional(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Dream settings timestamp")

    @model_validator(mode="after")
    def distinct_times(self) -> Self:
        if self.sleep_time == self.wake_time:
            raise ValueError("sleep_time and wake_time must be different.")
        return self


class AgentDreamSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    sleep_time: str | None = None
    wake_time: str | None = None
    timezone: str | None = None
    web_curiosity_enabled: bool | None = None
    deep_dreaming_enabled: bool | None = None
    only_when_idle_and_plugged_in: bool | None = None
    deferred_until: datetime | None = None
    woken_early_until: datetime | None = None
    needs_cognitive_adapter_rebuild: bool | None = None
    needs_chat_adapter_rebuild: bool | None = None
    needs_harness_adapter_rebuild: bool | None = None
    expected_version: int | None = Field(default=None, ge=1)

    @field_validator("sleep_time", "wake_time")
    @classmethod
    def valid_wall_times(cls, value: str | None) -> str | None:
        return None if value is None else validate_time_of_day(value)

    @field_validator("timezone")
    @classmethod
    def valid_tz(cls, value: str | None) -> str | None:
        return validate_timezone(value)

    @field_validator("deferred_until", "woken_early_until")
    @classmethod
    def aware_optional(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Dream settings timestamp")


class AgentDreamRun(_DreamModel):
    id: UUID
    agent_key: AgentKey
    sleep_window_start: datetime
    sleep_window_end: datetime
    status: DreamRunStatus
    current_stage: DreamStage | None = None
    stage_checkpoint: dict[str, JsonValue] = Field(default_factory=dict)
    journal_summary: str | None = None
    journal_highlights: dict[str, JsonValue] = Field(default_factory=dict)
    skip_reason: str | None = None
    error: str | None = None
    runner_id: AgentKey | None = None
    worker_id: UUID | None = None
    lease_expires_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class AgentDreamRunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID | None = None
    sleep_window_start: datetime
    sleep_window_end: datetime
    status: Literal["running", "paused", "skipped"] = "running"
    current_stage: DreamStage | None = "day_review"
    stage_checkpoint: dict[str, JsonValue] = Field(default_factory=dict)
    journal_summary: str | None = Field(default=None, max_length=16000)
    journal_highlights: dict[str, JsonValue] = Field(default_factory=dict)
    skip_reason: str | None = Field(default=None, max_length=500)
    runner_id: AgentKey | None = None
    worker_id: UUID | None = None
    lease_seconds: int = Field(default=60, ge=5, le=300, strict=True)


class AgentDreamRunClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_id: UUID
    lease_seconds: int = Field(default=60, ge=5, le=300, strict=True)
    runner_id: AgentKey | None = None
    expected_version: int | None = Field(default=None, ge=1)


class AgentDreamRunUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=1)
    worker_id: UUID | None = None
    runner_id: AgentKey | None = None
    status: DreamRunStatus | None = None
    current_stage: DreamStage | None = None
    stage_checkpoint: dict[str, JsonValue] | None = None
    journal_summary: str | None = Field(default=None, max_length=16000)
    journal_highlights: dict[str, JsonValue] | None = None
    skip_reason: str | None = Field(default=None, max_length=500)
    error: str | None = Field(default=None, max_length=10000)
    lease_expires_at: datetime | None = None


class AgentDreamRunInterrupt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=500)
    journal_summary: str | None = Field(default=None, max_length=16000)


class AgentDreamRunPage(_DreamModel):
    items: list[AgentDreamRun] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    has_more: bool = False
    next_cursor: str | None = None


class AgentDreamDatasetItem(_DreamModel):
    id: UUID
    agent_key: AgentKey
    domain: DreamDomain
    category: DreamDatasetCategory
    messages_json: str
    quality_score: float = Field(ge=0.0, le=1.0)
    weight_variant: DreamWeightVariant
    source_harness_id: str | None = None
    prompt_origin: DreamPromptOrigin
    source_work_thread_id: UUID | None = None
    source_message_ids: list[UUID] = Field(default_factory=list)
    source_memory_ids: list[UUID] = Field(default_factory=list)
    original_thinking_tokens: int | None = None
    compressed_thinking_tokens: int | None = None
    sample_weight: float = Field(default=1.0, gt=0.0, le=100.0)
    rejected_reasoning: str | None = None
    created_at: datetime
    active: bool = True


class AgentDreamDatasetItemCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID | None = None
    domain: DreamDomain
    category: DreamDatasetCategory
    messages_json: str
    quality_score: float = Field(default=1.0, ge=0.0, le=1.0)
    weight_variant: DreamWeightVariant
    source_harness_id: str | None = Field(default=None, max_length=64)
    prompt_origin: DreamPromptOrigin
    source_work_thread_id: UUID | None = None
    source_message_ids: list[UUID] = Field(default_factory=list, max_length=500)
    source_memory_ids: list[UUID] = Field(default_factory=list, max_length=500)
    original_thinking_tokens: int | None = Field(default=None, ge=0)
    compressed_thinking_tokens: int | None = Field(default=None, ge=0)
    sample_weight: float = Field(default=1.0, gt=0.0, le=100.0)
    rejected_reasoning: str | None = Field(default=None, max_length=100_000)
    active: bool = True


class AgentDreamDatasetPage(_DreamModel):
    items: list[AgentDreamDatasetItem] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    has_more: bool = False
    next_cursor: str | None = None
    counts_by_domain: dict[DreamDomain, int] = Field(default_factory=dict)


class SleepLifecycleState(_DreamModel):
    """Computed live sleep window & phase state for one agent."""

    enabled: bool = False
    phase: SleepPhase = "awake"
    timezone: str | None = None
    sleep_window_start: datetime | None = None
    effective_sleep_start: datetime | None = None
    sleep_window_end: datetime | None = None
    dream_cutoff_at: datetime | None = None
    past_dream_cutoff: bool = False
    next_bedtime_at: datetime | None = None
    next_wake_at: datetime | None = None
    minutes_until_bedtime: int | None = None
    deferred: bool = False
    woken_early: bool = False


class AgentLoraAdapterCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID | None = None
    domain: DreamDomain
    adapter_kind: AdapterKind = "lora"
    base_model_id: str = Field(min_length=1, max_length=128)
    weight_variant: DreamWeightVariant
    quant: AdapterQuant = "iq4_nl"
    rank: int = Field(default=16, ge=1, le=128, strict=True)
    hidden_dim: AdapterHiddenDim | None = None
    dataset_fingerprint: str = Field(min_length=1, max_length=128)
    asset_path: str = Field(min_length=1, max_length=1024)
    parent_adapter_id: UUID | None = None
    cognitive_parent_id: UUID | None = None
    eval_scores: dict[str, JsonValue] = Field(default_factory=dict)
    promote: bool = False


class AgentLoraAdapter(_DreamModel):
    id: UUID
    agent_key: AgentKey
    domain: DreamDomain
    adapter_kind: AdapterKind = "lora"
    base_model_id: str
    weight_variant: DreamWeightVariant
    quant: AdapterQuant = "iq4_nl"
    rank: int = Field(ge=1, le=128)
    hidden_dim: AdapterHiddenDim | None = None
    dataset_fingerprint: str
    asset_path: str
    parent_adapter_id: UUID | None = None
    cognitive_parent_id: UUID | None = None
    eval_scores: dict[str, JsonValue] = Field(default_factory=dict)
    active: bool = False
    promoted_at: datetime | None = None
    created_at: datetime


class AgentAdapterStagingUpsert(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter_kind: AdapterKind = "lora"
    base_model_id: str = Field(min_length=1, max_length=128)
    weight_variant: DreamWeightVariant
    quant: AdapterQuant = "iq4_nl"
    rank: int = Field(default=16, ge=1, le=128, strict=True)
    hidden_dim: AdapterHiddenDim | None = None
    dataset_fingerprint: str = Field(min_length=1, max_length=128)
    completed_steps: int = Field(default=0, ge=0, strict=True)
    total_steps: int = Field(ge=1, strict=True)
    checkpoint_path: str = Field(min_length=1, max_length=1024)
    staged_adapter_path: str | None = Field(default=None, max_length=1024)
    status: AdapterStagingStatus = "training"
    last_loss: float | None = None
    last_error: str | None = Field(default=None, max_length=4000)


class AgentAdapterStaging(_DreamModel):
    agent_key: AgentKey
    domain: DreamDomain
    adapter_kind: AdapterKind = "lora"
    base_model_id: str
    weight_variant: DreamWeightVariant
    quant: AdapterQuant = "iq4_nl"
    rank: int = Field(ge=1, le=128)
    hidden_dim: AdapterHiddenDim | None = None
    dataset_fingerprint: str
    completed_steps: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    checkpoint_path: str
    staged_adapter_path: str | None = None
    status: AdapterStagingStatus = "idle"
    last_loss: float | None = None
    last_error: str | None = None
    updated_at: datetime


class AgentLoraAdapterList(_DreamModel):
    items: list[AgentLoraAdapter] = Field(default_factory=list)
    active_by_domain: dict[DreamDomain, AgentLoraAdapter] = Field(default_factory=dict)
    staging_by_domain: dict[DreamDomain, AgentAdapterStaging] = Field(
        default_factory=dict
    )


class AgentAdapterPromoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eval_scores: dict[str, JsonValue] | None = None


class AgentAdapterRollbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: DreamDomain


class AgentAdapterRollbackResult(_DreamModel):
    domain: DreamDomain
    previous_active_id: UUID | None = None
    active_adapter: AgentLoraAdapter | None = None
    staging_cleared: bool = False


class AgentAdapterResetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: AdapterResetScope = "all"


class AgentAdapterResetResult(_DreamModel):
    scope: AdapterResetScope
    cleared_domains: list[DreamDomain] = Field(default_factory=list)
    deactivated_count: int = Field(default=0, ge=0)
    cleared_staging_count: int = Field(default=0, ge=0)


class HardwareSuitability(_DreamModel):
    supported: bool = False
    tier: Literal["full", "compact", "unsupported"] = "unsupported"
    recommended_residual_ffn_dim: AdapterHiddenDim | None = None
    recommended_lora_rank: int = Field(default=16, ge=1, le=128)
    estimated_training_vram_bytes: int = Field(default=0, ge=0)
    estimated_daytime_vram_bytes: int = Field(default=0, ge=0)
    available_vram_bytes: int | None = None
    total_vram_bytes: int | None = None
    summary: str = ""
    recommend_light_dreaming: bool = True


class DomainWarmupStatus(_DreamModel):
    domain: DreamDomain
    example_count: int = Field(default=0, ge=0)
    minimum_required: int = Field(default=25, ge=1)
    ready: bool = False
    has_active_adapter: bool = False
    active_adapter_id: UUID | None = None
    active_promoted_at: datetime | None = None
    snapshot_count: int = Field(default=0, ge=0)
    needs_rebuild: bool = False
    staging_status: AdapterStagingStatus = "idle"
    staging_completed_steps: int = Field(default=0, ge=0)
    staging_total_steps: int = Field(default=0, ge=0)

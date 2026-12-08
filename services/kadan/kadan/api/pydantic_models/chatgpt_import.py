"""Pydantic models for ChatGPT export staging, inspection, import jobs, and ledger."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from .resources import AgentKey

ChatGptImportCategory = Literal[
    "dot_chat",
    "regular_chat",
    "spaces_pages",
    "images_library",
    "sites",
]
CHATGPT_IMPORT_CATEGORY_ORDER: tuple[ChatGptImportCategory, ...] = (
    "dot_chat",
    "regular_chat",
    "spaces_pages",
    "images_library",
    "sites",
)
ChatGptImportJobStatus = Literal["queued", "running", "completed", "failed"]
ChatGptImportCategoryStatus = Literal[
    "pending", "running", "completed", "skipped", "failed"
]
ChatGptImportSourceType = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]


def _require_aware_utc(value: datetime | None, label: str) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} requires a timezone")
    return value.astimezone(UTC)


class ChatGptImportModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class ChatGptImportCategoryProgress(ChatGptImportModel):
    status: ChatGptImportCategoryStatus = "pending"
    total_items: int = Field(default=0, ge=0)
    processed_items: int = Field(default=0, ge=0)
    imported_items: int = Field(default=0, ge=0)
    skipped_items: int = Field(default=0, ge=0)
    failed_items: int = Field(default=0, ge=0)
    memory_total: int = Field(default=0, ge=0)
    memory_processed: int = Field(default=0, ge=0)
    detail: str | None = Field(default=None, max_length=1000)


class ChatGptImportProgress(ChatGptImportModel):
    phase: str = Field(default="queued", max_length=64)
    current_category: ChatGptImportCategory | None = None
    categories: dict[ChatGptImportCategory, ChatGptImportCategoryProgress] = Field(
        default_factory=dict
    )
    memory_total: int = Field(default=0, ge=0)
    memory_processed: int = Field(default=0, ge=0)
    message: str | None = Field(default=None, max_length=1000)


class ChatGptImportCategorySummary(ChatGptImportModel):
    imported: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    memories_learned: int = Field(default=0, ge=0)


class ChatGptImportSummary(ChatGptImportModel):
    imported_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    memories_learned: int = Field(default=0, ge=0)
    categories: dict[ChatGptImportCategory, ChatGptImportCategorySummary] = Field(
        default_factory=dict
    )
    warnings: list[str] = Field(default_factory=list, max_length=500)
    errors: list[str] = Field(default_factory=list, max_length=500)
    unresolved_assets: list[str] = Field(default_factory=list, max_length=2000)
    headline: str | None = Field(default=None, max_length=1000)


class ChatGptImportJob(ChatGptImportModel):
    """Per-agent resumable ChatGPT export import job (runs straight through to completion)."""

    id: UUID
    agent_key: AgentKey
    status: ChatGptImportJobStatus = "queued"
    selected_categories: list[ChatGptImportCategory] = Field(min_length=1, max_length=5)
    selected_dot_room_id: str | None = Field(default=None, max_length=256)
    staged_zip_path: str | None = Field(default=None, max_length=4096)
    source_filename: str | None = Field(default=None, max_length=512)
    progress: ChatGptImportProgress = Field(default_factory=ChatGptImportProgress)
    checkpoint: dict[str, JsonValue] = Field(default_factory=dict)
    summary: ChatGptImportSummary = Field(default_factory=ChatGptImportSummary)
    error: str | None = Field(default=None, max_length=4000)
    version: int = Field(default=1, ge=1)
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None

    @field_validator("created_at", "updated_at")
    @classmethod
    def aware_required_timestamps(cls, value: datetime) -> datetime:
        normalized = _require_aware_utc(value, "ChatGPT import job timestamp")
        assert normalized is not None
        return normalized

    @field_validator("completed_at")
    @classmethod
    def aware_optional_completed_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware_utc(value, "ChatGPT import job completed_at")


class ChatGptImportJobCreate(ChatGptImportModel):
    id: UUID | None = None
    selected_categories: list[ChatGptImportCategory] = Field(min_length=1, max_length=5)
    selected_dot_room_id: str | None = Field(default=None, max_length=256)
    staged_zip_path: str | None = Field(default=None, max_length=4096)
    source_filename: str | None = Field(default=None, max_length=512)
    progress: ChatGptImportProgress | None = None
    checkpoint: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("selected_categories")
    @classmethod
    def unique_selected_categories(
        cls, value: list[ChatGptImportCategory]
    ) -> list[ChatGptImportCategory]:
        deduped = list(dict.fromkeys(value))
        if not deduped:
            raise ValueError("Select at least one import category")
        return deduped

    @field_validator("selected_dot_room_id", "staged_zip_path", "source_filename")
    @classmethod
    def normalize_optional_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class ChatGptImportJobUpdate(ChatGptImportModel):
    status: ChatGptImportJobStatus | None = None
    selected_dot_room_id: str | None = Field(default=None, max_length=256)
    clear_selected_dot_room_id: bool = False
    staged_zip_path: str | None = Field(default=None, max_length=4096)
    clear_staged_zip_path: bool = False
    progress: ChatGptImportProgress | None = None
    checkpoint: dict[str, JsonValue] | None = None
    summary: ChatGptImportSummary | None = None
    error: str | None = Field(default=None, max_length=4000)
    clear_error: bool = False
    completed_at: AwareDatetime | None = None
    expected_version: int | None = Field(default=None, ge=1)

    @field_validator("selected_dot_room_id", "staged_zip_path", "error")
    @classmethod
    def normalize_optional_update_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def validate_clear_flags(self) -> Self:
        if self.selected_dot_room_id is not None and self.clear_selected_dot_room_id:
            raise ValueError(
                "Set selected_dot_room_id or clear_selected_dot_room_id, not both"
            )
        if self.staged_zip_path is not None and self.clear_staged_zip_path:
            raise ValueError("Set staged_zip_path or clear_staged_zip_path, not both")
        if self.error is not None and self.clear_error:
            raise ValueError("Set error or clear_error, not both")
        return self


class ChatGptImportLedgerKey(ChatGptImportModel):
    source_type: ChatGptImportSourceType
    source_id: str = Field(min_length=1, max_length=512)

    @field_validator("source_id")
    @classmethod
    def nonblank_source_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("source_id cannot be blank")
        return stripped


class ChatGptImportLedgerEntry(ChatGptImportModel):
    agent_key: AgentKey
    source_type: ChatGptImportSourceType
    source_id: str = Field(min_length=1, max_length=512)
    kadan_id: str = Field(min_length=1, max_length=256)
    source_updated_at: datetime | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class ChatGptImportLedgerEntryInput(ChatGptImportModel):
    source_type: ChatGptImportSourceType
    source_id: str = Field(min_length=1, max_length=512)
    kadan_id: str = Field(min_length=1, max_length=256)
    source_updated_at: AwareDatetime | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("source_id", "kadan_id")
    @classmethod
    def nonblank_identifiers(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Identifier cannot be blank")
        return stripped


class ChatGptImportLedgerLookupRequest(ChatGptImportModel):
    items: list[ChatGptImportLedgerKey] = Field(default_factory=list, max_length=5000)
    source_type: ChatGptImportSourceType | None = None
    source_ids: list[str] = Field(default_factory=list, max_length=5000)

    @field_validator("source_ids")
    @classmethod
    def nonblank_source_ids(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for entry in value:
            stripped = entry.strip()
            if not stripped:
                raise ValueError("source_ids cannot contain blank entries")
            if len(stripped) > 512:
                raise ValueError("source_ids entries cannot exceed 512 characters")
            cleaned.append(stripped)
        return cleaned

    @model_validator(mode="after")
    def validate_lookup_inputs(self) -> Self:
        if self.source_ids and self.source_type is None:
            raise ValueError("source_type is required when source_ids is provided")
        total = len(self.items) + len(self.source_ids)
        if total > 5000:
            raise ValueError("Lookup cannot exceed 5000 keys per request")
        return self


class ChatGptImportLedgerLookupResponse(ChatGptImportModel):
    entries: list[ChatGptImportLedgerEntry] = Field(default_factory=list)
    missing: list[ChatGptImportLedgerKey] = Field(default_factory=list)


class ChatGptImportLedgerBulkUpsertRequest(ChatGptImportModel):
    entries: list[ChatGptImportLedgerEntryInput] = Field(min_length=1, max_length=5000)


class ChatGptImportLedgerBulkUpsertResponse(ChatGptImportModel):
    entries: list[ChatGptImportLedgerEntry] = Field(default_factory=list)
    inserted: int = Field(default=0, ge=0)
    updated: int = Field(default=0, ge=0)


# ── Kadan API Staging, Inspection & Start Request Models ──────────────────────


class ChatGptDotRoomCandidate(ChatGptImportModel):
    """A candidate chat room detected in `group_chats.json` for Dot Chat selection."""

    room_id: str = Field(min_length=1, max_length=256)
    title: str = Field(min_length=1, max_length=500)
    message_count: int = Field(default=0, ge=0)
    preview: str | None = Field(default=None, max_length=500)
    updated_at: datetime | None = None
    participant_count: int | None = Field(default=None, ge=0)


class ChatGptCategoryInspection(ChatGptImportModel):
    present: bool = False
    count: int = Field(default=0, ge=0)
    summary: str | None = Field(default=None, max_length=256)
    details: dict[str, JsonValue] = Field(default_factory=dict)


class ChatGptArchiveInspection(ChatGptImportModel):
    """Result of streaming-staging and lazily inspecting an uploaded ChatGPT .zip."""

    upload_id: UUID
    filename: str = Field(min_length=1, max_length=512)
    size_bytes: int = Field(ge=0)
    categories: dict[ChatGptImportCategory, ChatGptCategoryInspection]
    dot_rooms: list[ChatGptDotRoomCandidate] = Field(default_factory=list)
    requires_dot_room_picker: bool = False
    warnings: list[str] = Field(default_factory=list, max_length=200)


class ChatGptImportStartRequest(ChatGptImportModel):
    """Request to start a durable ChatGPT import job from a staged archive."""

    upload_id: UUID
    selected_categories: list[ChatGptImportCategory] = Field(min_length=1, max_length=5)
    selected_dot_room_id: str | None = Field(default=None, max_length=256)
    job_id: UUID | None = None

    @field_validator("selected_categories")
    @classmethod
    def unique_categories(
        cls, value: list[ChatGptImportCategory]
    ) -> list[ChatGptImportCategory]:
        deduped = list(dict.fromkeys(value))
        if not deduped:
            raise ValueError("Select at least one import category")
        return deduped

    @field_validator("selected_dot_room_id")
    @classmethod
    def normalize_room_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

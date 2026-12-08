"""Strict Pydantic models for Kadan Regular Chat threads, messages, imports, and neutral turns."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .resources import AgentKey, SourceLink, Title

DEFAULT_REGULAR_CHAT_TITLE = "New chat"
RegularChatScope = Literal["regular_chat"]
RegularChatRole = Literal["user", "assistant"]
RegularChatPersonaMode = Literal["neutral"]
RegularChatTurnStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
RegularChatEventKind = Literal[
    "message_saved",
    "turn_started",
    "delta",
    "sources",
    "title_updated",
    "turn_completed",
    "turn_failed",
    "turn_cancelled",
]


def _normalize_optional_identifier(value: str | None, label: str) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{label} cannot be blank")
    return stripped


def _require_aware_utc(value: datetime | None, label: str) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} requires a timezone")
    return value.astimezone(UTC)


class RegularChatModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class RegularChatThread(RegularChatModel):
    id: UUID
    agent_key: AgentKey
    conversation_scope: RegularChatScope = "regular_chat"
    title: Title
    external_source: str | None = Field(default=None, min_length=1, max_length=64)
    external_id: str | None = Field(default=None, min_length=1, max_length=256)
    memory_cursor: UUID | None = None
    memory_cursor_seq: int = Field(default=0, ge=0)
    message_count: int = Field(default=0, ge=0)
    last_message_at: datetime | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("external_source")
    @classmethod
    def normalize_external_source(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_source")

    @field_validator("external_id")
    @classmethod
    def normalize_external_id(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_id")

    @field_validator("created_at", "updated_at")
    @classmethod
    def aware_required_timestamps(cls, value: datetime) -> datetime:
        normalized = _require_aware_utc(value, "Regular chat timestamp")
        assert normalized is not None
        return normalized

    @field_validator("last_message_at")
    @classmethod
    def aware_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        return _require_aware_utc(value, "Regular chat timestamp")

    @model_validator(mode="after")
    def validate_thread_invariants(self) -> Self:
        if (self.external_source is None) != (self.external_id is None):
            raise ValueError("external_source and external_id must be set together")
        if self.memory_cursor is None and self.memory_cursor_seq != 0:
            raise ValueError("memory_cursor_seq must be 0 when memory_cursor is unset")
        if self.memory_cursor is not None and self.memory_cursor_seq < 1:
            raise ValueError(
                "memory_cursor_seq must be at least 1 when memory_cursor is set"
            )
        return self


class RegularChatThreadCreate(RegularChatModel):
    id: UUID | None = None
    title: Title = DEFAULT_REGULAR_CHAT_TITLE
    external_source: str | None = Field(default=None, min_length=1, max_length=64)
    external_id: str | None = Field(default=None, min_length=1, max_length=256)
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("external_source")
    @classmethod
    def normalize_external_source(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_source")

    @field_validator("external_id")
    @classmethod
    def normalize_external_id(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_id")

    @field_validator("created_at", "updated_at")
    @classmethod
    def aware_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        return _require_aware_utc(value, "Regular chat timestamp")

    @model_validator(mode="after")
    def validate_pair_and_order(self) -> Self:
        if (self.external_source is None) != (self.external_id is None):
            raise ValueError("external_source and external_id must be set together")
        if (
            self.created_at is not None
            and self.updated_at is not None
            and self.updated_at < self.created_at
        ):
            raise ValueError("updated_at cannot precede created_at")
        return self


class RegularChatThreadRename(RegularChatModel):
    title: Title
    expected_version: int | None = Field(default=None, ge=1)
    preserve_updated_at: bool = False

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()


class RegularChatThreadWriteResult(RegularChatModel):
    thread: RegularChatThread
    created: bool


class RegularChatThreadPage(RegularChatModel):
    items: list[RegularChatThread]
    total: int = Field(ge=0)
    has_more: bool = False
    next_cursor: str | None = None


class RegularChatAttachment(RegularChatModel):
    """Resolved attachment metadata returned alongside Regular Chat messages."""

    id: UUID
    title: str
    filename: str
    media_type: str
    size_bytes: int = Field(ge=0)
    is_image: bool
    content_url: str
    available: bool = True


class RegularChatMessage(RegularChatModel):
    id: UUID
    thread_id: UUID
    agent_key: AgentKey
    seq: int = Field(ge=1)
    role: RegularChatRole
    content: str = Field(max_length=1_000_000)
    created_at: datetime
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)
    sources: list[SourceLink] = Field(default_factory=list, max_length=100)
    external_id: str | None = Field(default=None, min_length=1, max_length=256)

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        normalized = _require_aware_utc(value, "Regular chat message timestamp")
        assert normalized is not None
        return normalized

    @field_validator("attachment_ids")
    @classmethod
    def unique_attachment_ids(cls, value: list[UUID]) -> list[UUID]:
        return list(dict.fromkeys(value))

    @field_validator("external_id")
    @classmethod
    def normalize_external_id(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_id")


class RegularChatMessageView(RegularChatMessage):
    attachments: list[RegularChatAttachment] = Field(default_factory=list)


class RegularChatMessageInput(RegularChatModel):
    id: UUID | None = None
    role: RegularChatRole
    content: str = Field(default="", max_length=1_000_000)
    created_at: datetime | None = None
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)
    sources: list[SourceLink] = Field(default_factory=list, max_length=100)
    external_id: str | None = Field(default=None, min_length=1, max_length=256)
    expected_version: int | None = Field(default=None, ge=1)

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware_utc(value, "Regular chat message timestamp")

    @field_validator("attachment_ids")
    @classmethod
    def unique_attachment_ids(cls, value: list[UUID]) -> list[UUID]:
        return list(dict.fromkeys(value))

    @field_validator("external_id")
    @classmethod
    def normalize_external_id(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_id")


class RegularChatMessageWriteResult(RegularChatModel):
    thread: RegularChatThread
    message: RegularChatMessage
    created: bool


class RegularChatMessagesPage(RegularChatModel):
    thread: RegularChatThread
    messages: list[RegularChatMessage]
    total: int = Field(ge=0)
    latest_seq: int = Field(default=0, ge=0)
    has_more: bool = False
    next_after_seq: int | None = None
    next_before_seq: int | None = None


class RegularChatUserMessageCreate(RegularChatModel):
    """User prompt submitted to an interactive Regular Chat thread."""

    message_id: UUID = Field(default_factory=uuid4)
    content: str = Field(default="", max_length=1_000_000)
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)
    expected_version: int | None = Field(default=None, ge=1)
    external_id: str | None = Field(default=None, min_length=1, max_length=256)
    auto_title: bool = True
    trigger_reply: bool = True

    @field_validator("attachment_ids")
    @classmethod
    def unique_attachment_ids(cls, value: list[UUID]) -> list[UUID]:
        if len(set(value)) != len(value):
            raise ValueError("Attachment IDs must be unique")
        return value

    @field_validator("external_id")
    @classmethod
    def normalize_external_id(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_id")

    @model_validator(mode="after")
    def require_content_or_attachment(self) -> Self:
        if not self.content.strip() and not self.attachment_ids:
            raise ValueError("Message requires text or at least one attachment")
        return self


class RegularChatMessageImportRequest(RegularChatModel):
    """Idempotent chronological bulk upsert of historical messages (e.g. ChatGPT Import)."""

    messages: list[RegularChatMessageInput] = Field(min_length=1, max_length=500)
    expected_version: int | None = Field(default=None, ge=1)


class RegularChatMessageImportResult(RegularChatModel):
    thread: RegularChatThread
    messages: list[RegularChatMessage]
    created_count: int = Field(ge=0)
    existing_count: int = Field(ge=0)


class RegularChatMemoryCursorUpdate(RegularChatModel):
    memory_cursor: UUID
    expected_version: int | None = Field(default=None, ge=1)


class RegularChatTurn(RegularChatModel):
    """Neutral, persona-free assistant reply turn for a Regular Chat thread."""

    id: UUID
    agent_key: AgentKey
    thread_id: UUID
    user_message_id: UUID
    conversation_scope: RegularChatScope = "regular_chat"
    persona_mode: RegularChatPersonaMode = "neutral"
    auto_title: bool = False
    status: RegularChatTurnStatus = "queued"
    worker_id: UUID | None = None
    assistant_content: str = ""
    assistant_message_id: UUID | None = None
    sources: list[SourceLink] = Field(default_factory=list)
    title_suggestion: Title | None = None
    error: str | None = None
    error_code: str | None = None
    events_url: str
    created_at: datetime
    updated_at: datetime


class RegularChatThreadDetail(RegularChatModel):
    thread: RegularChatThread
    messages: list[RegularChatMessageView]
    total: int = Field(ge=0)
    latest_seq: int = Field(default=0, ge=0)
    has_more: bool = False
    next_after_seq: int | None = None
    next_before_seq: int | None = None
    active_turn: RegularChatTurn | None = None


class RegularChatMessagePostResponse(RegularChatModel):
    thread: RegularChatThread
    message: RegularChatMessageView
    created: bool
    turn: RegularChatTurn | None = None


class RegularChatTurnClaimRequest(RegularChatModel):
    worker_id: UUID
    agent_keys: list[AgentKey] = Field(default_factory=list, max_length=200)
    wait_seconds: float = Field(default=0.0, ge=0.0, le=25.0)


class RegularChatTurnEventInput(RegularChatModel):
    kind: Literal["delta", "sources", "title_updated"]
    delta: str | None = Field(default=None, max_length=200_000)
    sources: list[SourceLink] | None = Field(default=None, max_length=100)
    title: Title | None = None
    apply_title: bool = True

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @model_validator(mode="after")
    def validate_payload_for_kind(self) -> Self:
        if self.kind == "delta":
            if not self.delta:
                raise ValueError("delta event requires non-empty delta text")
            if self.sources is not None or self.title is not None:
                raise ValueError("delta event cannot include sources or title")
        elif self.kind == "sources":
            if self.sources is None:
                raise ValueError("sources event requires a sources list")
            if self.delta is not None or self.title is not None:
                raise ValueError("sources event cannot include delta or title")
        elif self.kind == "title_updated":
            if self.title is None:
                raise ValueError("title_updated event requires title")
            if self.delta is not None or self.sources is not None:
                raise ValueError("title_updated event cannot include delta or sources")
        return self


class RegularChatTurnCompleteInput(RegularChatModel):
    content: str | None = Field(default=None, max_length=1_000_000)
    message_id: UUID | None = None
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)
    sources: list[SourceLink] | None = Field(default=None, max_length=100)
    title: Title | None = None
    already_persisted_message_id: UUID | None = None

    @field_validator("attachment_ids")
    @classmethod
    def unique_attachment_ids(cls, value: list[UUID]) -> list[UUID]:
        return list(dict.fromkeys(value))

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()


class RegularChatTurnCompleteResponse(RegularChatModel):
    turn: RegularChatTurn
    thread: RegularChatThread
    message: RegularChatMessageView


class RegularChatTurnFailInput(RegularChatModel):
    error: str = Field(min_length=1, max_length=4000)
    code: str = Field(default="turn_failed", min_length=1, max_length=120)

    @field_validator("error")
    @classmethod
    def nonblank_error(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Error message cannot be blank")
        return value.strip()

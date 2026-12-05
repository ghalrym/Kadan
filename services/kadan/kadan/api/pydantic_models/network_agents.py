"""Pydantic models for Network Kadan Agents, arrival-order 1-on-1 chat sync/queue, and live relay."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, Field, field_validator

NetworkAgentRole = Literal["host", "remote"]
NetworkAgentModelReadiness = Literal[
    "ready", "downloading", "needs_download", "stopped", "unknown"
]
NetworkAgentQueuedStatus = Literal["queued", "delivered", "failed", "cancelled"]
RelayHttpMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]


class NetworkAgent(BaseModel):
    machine_id: UUID
    computer_name: str
    role: NetworkAgentRole = "remote"
    agent_enabled: bool = False
    display_name: str = "Kadan Agent"
    online: bool = False
    last_seen_at: datetime | None = None
    model_readiness: NetworkAgentModelReadiness = "unknown"
    pet_id: UUID | None = None
    pet_name: str | None = None
    pet_hash: str | None = None
    has_cached_pet: bool = False
    last_agent_seq: int = Field(default=0, ge=0)
    message_count: int = Field(default=0, ge=0)
    queued_count: int = Field(default=0, ge=0)
    group_chat_participant_id: UUID | None = None
    version: int = Field(default=1, ge=1)
    created_at: datetime
    updated_at: datetime


class NetworkAgentPublic(NetworkAgent):
    """Browser-facing network agent projection with disambiguated display name."""

    effective_display_name: str
    pet_url: str | None = None


class FederatedModelEntry(BaseModel):
    """One ready LLM model advertised by a Kadan host or connected computer."""

    id: str = Field(min_length=1, max_length=200)
    label: str = Field(min_length=1, max_length=200)
    kind: str = "llm"
    status: str = "complete"
    inference_available: bool = True
    context_limit: int = Field(default=32768, ge=1024)
    architecture_context_limit: int = Field(default=65536, ge=1024)
    recommended_parallel_slots: int = Field(default=1, ge=1, le=32)
    max_concurrent_llm_slots: int = Field(default=2, ge=1, le=32)
    options: dict[str, list[str]] = Field(default_factory=dict)
    default_options: dict[str, str] = Field(default_factory=dict)


class PooledModelSummary(BaseModel):
    """One distinct model aggregated across all online workers in the Kadan pool."""

    id: str
    label: str
    context_limit: int = 32768
    architecture_context_limit: int = 65536
    options: dict[str, list[str]] = Field(default_factory=dict)
    default_options: dict[str, str] = Field(default_factory=dict)
    worker_count: int = Field(default=1, ge=0)
    recommended_parallel_slots: int = Field(default=1, ge=0)
    worker_names: list[str] = Field(default_factory=list)
    available: bool = True
    unavailable_reason: str | None = None


class NetworkModelPoolSnapshot(BaseModel):
    """Unified model list across the Kadan Server and all connected computers."""

    models: list[PooledModelSummary] = Field(default_factory=list)
    default_model_id: str | None = None
    total_recommended_parallel_slots: int = Field(default=1, ge=0)
    total_workers: int = Field(default=0, ge=0)


class NetworkAgentUpsert(BaseModel):
    computer_name: str = Field(min_length=1, max_length=500)
    role: NetworkAgentRole = "remote"
    agent_enabled: bool
    display_name: str = Field(default="Kadan Agent", min_length=1, max_length=500)
    online: bool = True
    model_readiness: NetworkAgentModelReadiness = "unknown"
    pet_id: UUID | None = None
    pet_name: str | None = Field(default=None, max_length=200)
    pet_hash: str | None = Field(default=None, max_length=128)
    last_seen_at: AwareDatetime | None = None
    # Live federated LLM pool metadata (optional for backwards compatibility).
    llm_models: list[FederatedModelEntry] | None = None
    selected_model_id: str | None = Field(default=None, max_length=200)
    recommended_parallel_slots: int | None = Field(default=None, ge=1, le=32)
    max_concurrent_llm_slots: int | None = Field(default=None, ge=1, le=32)

    @field_validator("computer_name", "display_name")
    @classmethod
    def nonblank_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Name cannot be blank")
        return stripped


class NetworkAgentPetUpload(BaseModel):
    pet_hash: str = Field(min_length=8, max_length=128)
    manifest: dict[str, Any] = Field(default_factory=dict)
    sprite_png_base64: str | None = Field(default=None, max_length=8_000_000)


class NetworkAgentPetRecord(BaseModel):
    machine_id: UUID
    pet_hash: str
    manifest: dict[str, Any]
    has_sprite: bool = False
    updated_at: datetime


class NetworkAgentChatMessage(BaseModel):
    machine_id: UUID
    message_id: UUID
    agent_seq: int = Field(ge=1)
    role: Literal["user", "assistant"]
    content: str
    client_request_id: str | None = None
    sent_at: datetime | None = None
    received_at: datetime
    created_at: datetime
    attachments: list[dict[str, Any]] = Field(default_factory=list)


class NetworkAgentChatSyncItem(BaseModel):
    message_id: UUID
    agent_seq: int = Field(ge=1)
    role: Literal["user", "assistant"]
    content: str = Field(max_length=200_000)
    client_request_id: str | None = Field(default=None, max_length=200)
    sent_at: AwareDatetime | None = None
    received_at: AwareDatetime
    created_at: AwareDatetime
    attachments: list[dict[str, Any]] = Field(default_factory=list)


class NetworkAgentChatSyncRequest(BaseModel):
    messages: list[NetworkAgentChatSyncItem] = Field(
        default_factory=list, max_length=500
    )


class NetworkAgentChatSyncResult(BaseModel):
    machine_id: UUID
    synced: int = Field(ge=0)
    last_agent_seq: int = Field(ge=0)
    delivered_queued_ids: list[UUID] = Field(default_factory=list)


class NetworkAgentQueuedMessage(BaseModel):
    id: UUID
    machine_id: UUID
    client_request_id: str
    content: str
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    status: NetworkAgentQueuedStatus = "queued"
    sent_at: datetime
    delivered_at: datetime | None = None
    delivered_message_id: UUID | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class NetworkAgentQueuedMessageInput(BaseModel):
    client_request_id: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=200_000)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    sent_at: AwareDatetime | None = None

    @field_validator("content")
    @classmethod
    def nonblank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank")
        return value


class NetworkAgentQueuedMessageAck(BaseModel):
    status: Literal["delivered", "failed", "cancelled"]
    delivered_message_id: UUID | None = None
    delivered_at: AwareDatetime | None = None
    error: str | None = Field(default=None, max_length=2000)


class NetworkAgentChatSnapshot(BaseModel):
    machine_id: UUID
    last_agent_seq: int = Field(ge=0)
    messages: list[NetworkAgentChatMessage] = Field(default_factory=list)
    queued_messages: list[NetworkAgentQueuedMessage] = Field(default_factory=list)


class NetworkAgentRelayRequest(BaseModel):
    id: UUID
    method: RelayHttpMethod
    path: str
    query: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    body_base64: str | None = None
    stream: bool = False


class NetworkAgentRelayResponse(BaseModel):
    ok: bool = True
    status: int = Field(default=200, ge=100, le=599)
    headers: dict[str, str] = Field(default_factory=dict)
    body_base64: str | None = None
    error: str | None = None
    error_code: str | None = None


class NetworkAgentPollResult(BaseModel):
    relay_requests: list[NetworkAgentRelayRequest] = Field(default_factory=list)
    queued_messages: list[NetworkAgentQueuedMessage] = Field(default_factory=list)
    group_chat_wakeup: bool = False
    group_chat_participant_id: UUID | None = None
    group_chat_latest_seq: int = Field(default=0, ge=0)


class NetworkAgentGroupChatCursorUpdate(BaseModel):
    cursor_seq: int = Field(ge=0)


class NetworkAgentGroupChatReplyRequest(BaseModel):
    content: str = Field(min_length=1, max_length=200_000)
    handoff_to_participant_ids: list[UUID] = Field(default_factory=list)
    reply_to_message_id: UUID | None = None
    client_request_id: str | None = Field(default=None, max_length=200)
    cursor_seq: int | None = Field(default=None, ge=0)

    @field_validator("content")
    @classmethod
    def nonblank_reply(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Reply cannot be blank")
        return value

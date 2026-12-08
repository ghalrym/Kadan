from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    JsonValue,
    TypeAdapter,
    field_validator,
    model_validator,
)

from .pet_expression import PetExpressionState
from .routine_schedules import (
    validate_local_datetime,
    validate_time_of_day,
    validate_timezone,
)

AgentKey = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
Title = Annotated[str, Field(min_length=1, max_length=500)]


def utc_now() -> datetime:
    return datetime.now(UTC)


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class AgentInput(Model):
    key: AgentKey
    name: Title

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Name cannot be blank")
        return value.strip()


class AgentRename(Model):
    name: Title
    expected_name: Title

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Name cannot be blank")
        return value.strip()


class Agent(AgentInput):
    created_at: datetime
    selected_pet_id: UUID | None = None
    persona_id: UUID | None = None


class OwnedPersonaUpdate(Model):
    title: str = Field(min_length=1, max_length=200)
    markdown: str = Field(min_length=1, max_length=16000)
    expected_version: int | None = Field(ge=1)

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("markdown")
    @classmethod
    def nonblank_markdown(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Persona cannot be blank")
        return value


class Runner(Model):
    runner_id: AgentKey
    worker_id: UUID
    capacity: int = Field(default=5, ge=1, strict=True)
    lease_expires_at: datetime
    agent_keys: list[AgentKey] = Field(default_factory=list)


class SourceLink(Model):
    label: str = Field(max_length=500)
    url: HttpUrl


class ResourceKind(StrEnum):
    PERSONA = "persona"
    MEMORY = "memory"
    SPACE = "space"
    DECK = "deck"
    CONVERSATION = "conversation"
    # Groups pages, slide decks, files and other folders; it has no content.
    FOLDER = "folder"


MemoryType = Literal[
    "identity",
    "preference",
    "project",
    "correction",
    "event",
    "person",
    "fact",
]

ProfileSlot = Literal[
    "identity",
    "preferences",
    "projects",
    "corrections",
]


class Slide(Model):
    id: UUID
    layout: Literal["title", "text", "split", "image"]
    title: str = Field(default="", max_length=2000)
    body: str = Field(default="", max_length=100000)
    notes: str = Field(default="", max_length=100000)
    image_asset_id: UUID | None = None


class Deck(Model):
    schema_version: Literal[1] = 1
    width: Literal[1920] = 1920
    height: Literal[1080] = 1080
    slides: list[Slide] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def unique_slide_ids(self) -> Self:
        if len({slide.id for slide in self.slides}) != len(self.slides):
            raise ValueError("Slide IDs must be unique")
        return self


class Message(Model):
    id: UUID
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(max_length=1000000)
    created_at: datetime
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)
    resource_ids: list[UUID] = Field(default_factory=list, max_length=100)
    sources: list[SourceLink] = Field(default_factory=list, max_length=100)

    @field_validator("created_at")
    @classmethod
    def aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Message timestamps require a timezone")
        return value.astimezone(UTC)


class Metadata(Model):
    title: Title
    tags: list[Annotated[str, Field(min_length=1, max_length=100)]] = Field(
        default_factory=list, max_length=100
    )
    sources: list[SourceLink] = Field(default_factory=list, max_length=100)
    # Records saved before pinning existed load as unpinned.
    pinned: bool = False

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, tags: list[str]) -> list[str]:
        return list(dict.fromkeys(tag.strip() for tag in tags if tag.strip()))


class ResourceContent(Metadata):
    markdown: str = Field(default="", max_length=2000000)
    parent_id: UUID | None = None
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)


class MarkdownContent(ResourceContent):
    kind: Literal[
        ResourceKind.PERSONA,
        ResourceKind.MEMORY,
        ResourceKind.SPACE,
        ResourceKind.FOLDER,
    ]
    deck: None = None
    messages: list[Message] = Field(default_factory=list, max_length=0)
    # Optional v2 cognitive memory metadata (only meaningful on ResourceKind.MEMORY).
    memory_type: MemoryType = "fact"
    profile_slot: ProfileSlot | None = None
    entities: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list, max_length=64
    )
    cues: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list, max_length=64
    )
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    superseded_by_id: UUID | None = None
    supersedes_id: UUID | None = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source_conversation_id: UUID | None = None
    source_message_id: UUID | None = None
    last_recalled_at: datetime | None = None
    recall_count: int = Field(default=0, ge=0)

    @field_validator("entities", "cues", mode="before")
    @classmethod
    def normalize_string_lists(cls, items: Any) -> list[str]:
        if not isinstance(items, list):
            return items
        seen: set[str] = set()
        out: list[str] = []
        for raw in items:
            if not isinstance(raw, str):
                continue
            cleaned = " ".join(raw.split()).strip()[:120]
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key not in seen:
                seen.add(key)
                out.append(cleaned)
        # Keep the newest 64 items so heavily-updated memories (v10+) never fail validation.
        return out[-64:]

    @field_validator("valid_from", "valid_until", "last_recalled_at")
    @classmethod
    def aware_memory_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Memory timestamps require a timezone")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def empty_folder(self) -> Self:
        if self.kind == ResourceKind.FOLDER and (self.markdown or self.attachment_ids):
            raise ValueError("Folders cannot hold text or attachments")
        return self


class DeckContent(ResourceContent):
    kind: Literal[ResourceKind.DECK]
    deck: Deck
    messages: list[Message] = Field(default_factory=list, max_length=0)


class ConversationContent(ResourceContent):
    kind: Literal[ResourceKind.CONVERSATION]
    deck: None = None
    messages: list[Message] = Field(default_factory=list)
    compacted_summary: str | None = Field(default=None, max_length=200000)
    compacted_through_message_id: UUID | None = None
    compacted_at: datetime | None = None
    memory_extracted_through_message_id: UUID | None = None
    core_memories_snapshot: str | None = Field(default=None, max_length=32000)
    core_memories_refreshed_at: datetime | None = None

    @field_validator("compacted_at")
    @classmethod
    def aware_compacted_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Compaction timestamp requires a timezone")
        return value.astimezone(UTC)

    @field_validator("core_memories_refreshed_at")
    @classmethod
    def aware_core_memories_refreshed_at(
        cls, value: datetime | None
    ) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Core memories timestamp requires a timezone")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def unique_message_ids(self) -> Self:
        if len({message.id for message in self.messages}) != len(self.messages):
            raise ValueError("Message IDs must be unique")
        if (self.compacted_summary is None) != (
            self.compacted_through_message_id is None
        ):
            raise ValueError(
                "Compacted summary and compacted_through_message_id must be set together"
            )
        if self.compacted_summary is not None and not self.compacted_summary.strip():
            raise ValueError("Compacted summary cannot be blank")
        if self.compacted_at is not None and self.compacted_summary is None:
            raise ValueError("Compaction timestamp requires a compacted summary")
        if (
            self.core_memories_refreshed_at is not None
            and self.core_memories_snapshot is None
        ):
            raise ValueError(
                "Core memories timestamp requires a core memories snapshot"
            )
        return self


ResourceInput = Annotated[
    MarkdownContent | DeckContent | ConversationContent, Field(discriminator="kind")
]
resource_input_adapter = TypeAdapter(ResourceInput)


class VersionInput(Model):
    expected_version: int = Field(ge=1)


class ChatResultInput(Model):
    title: Title

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()


class MarkdownUpdate(MarkdownContent, VersionInput):
    pass


class DeckUpdate(DeckContent, VersionInput):
    pass


class ConversationUpdate(ConversationContent, VersionInput):
    pass


ResourceUpdate = Annotated[
    MarkdownUpdate | DeckUpdate | ConversationUpdate, Field(discriminator="kind")
]


class ResourceRecord(Model):
    id: UUID
    agent_key: AgentKey
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None = None


class MarkdownResource(MarkdownContent, ResourceRecord):
    pass


class DeckResource(DeckContent, ResourceRecord):
    pass


class ConversationResource(ConversationContent, ResourceRecord):
    pass


Resource = Annotated[
    MarkdownResource | DeckResource | ConversationResource, Field(discriminator="kind")
]
resource_adapter = TypeAdapter(Resource)


class ResourceVersion(Model):
    version: int = Field(ge=1)
    created_at: datetime
    snapshot: Resource


class MessageAppend(VersionInput):
    message: Message


class ConversationCompactionUpdate(VersionInput):
    compacted_summary: str = Field(min_length=1, max_length=200000)
    compacted_through_message_id: UUID
    compacted_at: datetime | None = None
    core_memories_snapshot: str | None = Field(default=None, max_length=32000)
    core_memories_refreshed_at: datetime | None = None
    require_idle: bool = False

    @field_validator("compacted_summary")
    @classmethod
    def nonblank_summary(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Compacted summary cannot be blank")
        return value.strip()

    @field_validator("compacted_at")
    @classmethod
    def aware_compacted_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Compaction timestamp requires a timezone")
        return value.astimezone(UTC)

    @field_validator("core_memories_refreshed_at")
    @classmethod
    def aware_core_memories_refreshed_at(
        cls, value: datetime | None
    ) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Core memories timestamp requires a timezone")
        return value.astimezone(UTC)


class ConversationMemoryStateUpdate(Model):
    expected_version: int | None = Field(default=None, ge=1)
    memory_extracted_through_message_id: UUID | None = None
    core_memories_snapshot: str | None = Field(default=None, max_length=32000)
    core_memories_refreshed_at: datetime | None = None
    only_if_snapshot_unset: bool = False
    require_idle: bool = False

    @field_validator("core_memories_refreshed_at")
    @classmethod
    def aware_core_memories_refreshed_at(
        cls, value: datetime | None
    ) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Core memories timestamp requires a timezone")
        return value.astimezone(UTC)


class MemoryRecallRequest(Model):
    query: str = Field(default="", max_length=4000)
    recent_context: str = Field(default="", max_length=4000)
    exclude_ids: list[UUID] = Field(default_factory=list, max_length=200)
    memory_types: list[MemoryType] | None = None
    include_superseded: bool = False
    limit: int = Field(default=8, ge=1, le=50)
    touch_recalled: bool = False


class MemoryRecallHit(Model):
    memory: MarkdownResource
    score: float
    match_reasons: list[str] = Field(default_factory=list)


class MemoryRecallResponse(Model):
    hits: list[MemoryRecallHit] = Field(default_factory=list)


class MemoryReplacementInput(Model):
    title: Title
    markdown: str = Field(default="", max_length=2000000)
    tags: list[Annotated[str, Field(min_length=1, max_length=100)]] = Field(
        default_factory=list, max_length=100
    )
    memory_type: MemoryType = "fact"
    profile_slot: ProfileSlot | None = None
    entities: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list, max_length=64
    )
    cues: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list, max_length=64
    )
    valid_from: datetime | None = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    pinned: bool = False
    source_conversation_id: UUID | None = None
    source_message_id: UUID | None = None

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("valid_from")
    @classmethod
    def aware_valid_from(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Memory timestamps require a timezone")
        return value.astimezone(UTC)


class MemorySupersedeInput(Model):
    expected_version: int | None = Field(default=None, ge=1)
    valid_until: datetime | None = None
    replacement: MemoryReplacementInput | None = None
    preserve_memory_snapshot: bool = True

    @field_validator("valid_until")
    @classmethod
    def aware_valid_until(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Memory timestamps require a timezone")
        return value.astimezone(UTC)


class MemorySupersedeResult(Model):
    superseded: MarkdownResource
    replacement: MarkdownResource | None = None


class MemoryObservationInput(Model):
    observed_date: str = Field(min_length=4, max_length=32)
    content: str = Field(min_length=1, max_length=4000)
    entities: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list, max_length=32
    )
    importance: float = Field(default=0.6, ge=0.0, le=1.0)
    conversation_id: UUID | None = None
    source_through_message_id: UUID | None = None

    @field_validator("content")
    @classmethod
    def nonblank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Observation content cannot be blank")
        return value.strip()


class MemoryObservation(Model):
    id: UUID
    agent_key: AgentKey
    conversation_id: UUID | None = None
    observed_date: str
    created_at: datetime
    content: str
    entities: list[str] = Field(default_factory=list)
    importance: float = 0.6
    compacted: bool = False
    source_through_message_id: UUID | None = None


class MemoryObservationReflectInput(Model):
    compacted_ids: list[UUID] = Field(min_length=1, max_length=200)
    summary_observations: list[MemoryObservationInput] = Field(
        default_factory=list, max_length=20
    )


class MemoryDuplicatePair(Model):
    first: MarkdownResource
    second: MarkdownResource
    similarity: float


class AssetMetadata(Metadata):
    folder_id: UUID | None = None


class AssetUpdate(AssetMetadata):
    expected_version: int = Field(ge=1)


class Asset(AssetMetadata):
    id: UUID
    agent_key: AgentKey
    filename: str
    media_type: str
    size_bytes: int
    sha256: str
    is_image: bool
    version: int
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None = None


class Activity(Model):
    id: UUID
    action: str
    entity_type: Literal["agent", "resource", "asset"]
    entity_id: str
    title: str
    created_at: datetime


class Stats(Model):
    resources: dict[ResourceKind, int]
    assets: int
    images: int
    trashed_resources: int
    trashed_assets: int
    storage_bytes: int
    database_bytes: int
    revisions: int


class ExportRevision(ResourceVersion):
    resource_id: UUID

    @model_validator(mode="after")
    def matches_snapshot(self) -> Self:
        if (
            self.resource_id != self.snapshot.id
            or self.version != self.snapshot.version
        ):
            raise ValueError(
                "Export revision must identify its resource snapshot and version"
            )
        return self


PET_ANIMATIONS = (
    "idle",
    "running-right",
    "running-left",
    "waving",
    "jumping",
    "failed",
    "waiting",
    "running",
    "review",
)
PET_FRAME_COUNTS = {
    "idle": 6,
    "running-right": 8,
    "running-left": 8,
    "waving": 4,
    "jumping": 5,
    "failed": 8,
    "waiting": 6,
    "running": 6,
    "review": 6,
    "look-0": 8,
    "look-1": 8,
}
PET_STEP_NAMES = (
    "base",
    *(
        f"{name}/{frame}"
        for name, count in PET_FRAME_COUNTS.items()
        for frame in range(count)
    ),
)
PET_EXPRESSIVE_DURATIONS = {
    "drowsy": (220, 180, 260, 220, 180, 260),
    "sleeping": (320, 260, 260, 320, 260, 260),
    "dreaming": (280, 200, 180, 280, 200, 240),
    "stretching": (180, 180, 260, 220, 180, 240),
    "reading": (220, 180, 180, 220, 180, 220),
    "writing": (150, 150, 150, 150, 150, 240),
    "happy": (140, 130, 130, 140, 130, 220),
    "proud": (180, 150, 160, 180, 150, 260),
    "excited": (110, 110, 110, 110, 110, 180),
    "laughing": (120, 120, 120, 120, 120, 220),
    "flirty": (180, 160, 180, 180, 160, 260),
    "shy": (180, 160, 160, 180, 160, 260),
    "caring": (200, 180, 180, 200, 180, 260),
    "confused": (180, 160, 180, 180, 160, 260),
    "startled": (100, 120, 140, 140, 220),
    "smug": (180, 160, 160, 180, 160, 260),
    "sad": (220, 200, 220, 220, 200, 280),
    "annoyed": (160, 140, 160, 160, 140, 240),
}
PET_STRIP_STEP_NAMES = ("base", *PET_FRAME_COUNTS.keys())
PetReferenceMode = Literal["template_strips", "single_image", "character_sheet"]
PetStatus = Literal[
    "queued", "running", "cancelling", "cancelled", "interrupted", "failed", "ready"
]


def pet_step_order(reference_mode: PetReferenceMode) -> tuple[str, ...]:
    if reference_mode == "template_strips":
        return PET_STRIP_STEP_NAMES
    if reference_mode == "character_sheet":
        return ("character-sheet", *PET_STEP_NAMES)
    return PET_STEP_NAMES


class PetAnimation(Model):
    name: str
    row: int = Field(ge=0, le=28)
    durations: list[Annotated[int, Field(ge=16, le=10000)]] = Field(
        min_length=1, max_length=8
    )


class PetManifest(Model):
    schema_version: Literal[1] = 1
    sprite_version: Literal[1, 2, 3] = 2
    atlas_asset_id: UUID
    # Imported atlases have no generated base artwork.
    base_asset_id: UUID | None = None
    cell_width: Literal[192] = 192
    cell_height: Literal[208] = 208
    columns: Literal[8] = 8
    rows: Literal[9, 11, 29] = 11
    pixelated: bool = False
    animations: list[PetAnimation] = Field(min_length=9, max_length=27)

    @model_validator(mode="after")
    def canonical_rows(self) -> Self:
        expected = list(enumerate(PET_ANIMATIONS))
        if self.sprite_version == 3:
            expected.extend(enumerate(PET_EXPRESSIVE_DURATIONS, start=11))
        if [(item.row, item.name) for item in self.animations] != expected:
            raise ValueError("Pet animations must use the canonical atlas rows")
        if any(
            tuple(item.durations) != PET_EXPRESSIVE_DURATIONS[item.name]
            for item in self.animations[9:]
        ):
            raise ValueError("Expressive pet animations must use canonical timings")
        if self.rows != {1: 9, 2: 11, 3: 29}[self.sprite_version]:
            raise ValueError("Pet atlas row count must match its sprite version")
        if self.atlas_asset_id == self.base_asset_id:
            raise ValueError("Pet atlas and base artwork must be separate assets")
        return self


class PetStep(Model):
    method: Literal["generated", "canonical"] = "generated"
    name: str = Field(min_length=1, max_length=100)
    source_asset_id: UUID | None = None
    output_asset_id: UUID
    raw_asset_id: UUID
    provenance_asset_id: UUID
    prompt: str = Field(min_length=1, max_length=20000)
    request_id: UUID
    model_id: str = Field(min_length=1, max_length=500)
    seed: int | None = None
    strength: float | None = Field(default=None, ge=0, le=1)
    meta: str = Field(default="", max_length=2000000)


class PetRejection(Model):
    step: PetStep
    reason: str = Field(min_length=1, max_length=10000)

    @field_validator("reason")
    @classmethod
    def nonblank_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Describe why the frame needs repair")
        return value.strip()


class PetPendingFrame(Model):
    name: str
    request_id: UUID
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


class PetState(Model):
    origin: Literal["generated", "imported"] = "generated"
    reference_mode: PetReferenceMode = "single_image"
    status: PetStatus = "queued"
    stage: str = Field(default="queued", min_length=1, max_length=500)
    completed_steps: int = Field(default=0, ge=0, le=75)
    total_steps: Literal[12, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 74, 75] = (
        74
    )
    error: str | None = Field(default=None, max_length=10000)
    cancel_requested: bool = False
    steps: list[PetStep] = Field(default_factory=list, max_length=75)
    parent_pet_id: UUID | None = None
    preserved_atlas_id: UUID | None = None
    preserved_row_repairs: dict[str, str] = Field(default_factory=dict)
    rejections: list[PetRejection] = Field(default_factory=list)
    manifest: PetManifest | None = None
    pending_step_name: str | None = Field(default=None, max_length=100)
    pending_request_id: UUID | None = None
    pending_seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    # The primary pending fields identify the earliest unfinished frame. This list
    # contains only the other members of its bounded concurrent cohort.
    additional_pending_frames: list[PetPendingFrame] = Field(
        default_factory=list, max_length=31
    )
    owner_id: UUID | None = None
    lease_expires_at: datetime | None = None

    @property
    def pending_images(self) -> list[PetPendingFrame]:
        primary = (
            [
                PetPendingFrame(
                    name=self.pending_step_name,
                    request_id=self.pending_request_id,
                    seed=self.pending_seed,
                )
            ]
            if self.pending_request_id is not None
            else []
        )
        return [*primary, *self.additional_pending_frames]

    @field_validator("lease_expires_at")
    @classmethod
    def aware_lease(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("Lease expiry requires a timezone")
        return value

    @model_validator(mode="after")
    def valid_progress(self) -> Self:
        sheet_mode = self.reference_mode == "character_sheet"
        step_order = pet_step_order(self.reference_mode)
        if self.preserved_atlas_id is not None:
            if (
                self.origin != "generated"
                or self.parent_pet_id is None
                or self.reference_mode != "template_strips"
                or not self.steps
                or not self.preserved_row_repairs.keys() <= set(PET_FRAME_COUNTS)
            ):
                raise ValueError(
                    "An upgrade needs its parent atlas and saved base artwork"
                )
            step_order = (
                "base",
                *(
                    name
                    for name in PET_FRAME_COUNTS
                    if name in self.preserved_row_repairs
                ),
                *PET_EXPRESSIVE_DURATIONS,
            )
        elif self.preserved_row_repairs:
            raise ValueError("Preserved row repairs require a saved version 2 atlas")
        elif self.reference_mode == "template_strips" and self.total_steps == 30:
            step_order = (*step_order, *PET_EXPRESSIVE_DURATIONS)
        if self.total_steps != len(step_order):
            raise ValueError("Pet total steps must match its reference mode")
        if self.completed_steps != len(self.steps):
            raise ValueError("Completed steps must match persisted step outputs")
        names = [step.name for step in self.steps]
        if (
            names != [name for name in step_order if name in names]
            or (names and names[0] != step_order[0])
            or (
                any(name not in {"base", "character-sheet"} for name in names)
                and "base" not in names
            )
        ):
            raise ValueError("Pet steps must follow the canonical creation order")
        if len({step.output_asset_id for step in self.steps}) != len(self.steps):
            raise ValueError("Each pet step must have separate output artwork")
        if any(step.source_asset_id == step.output_asset_id for step in self.steps):
            raise ValueError("Source and output artwork must be separate assets")
        history = [*self.steps, *(rejection.step for rejection in self.rejections)]
        base = next((step for step in self.steps if step.name == "base"), None)
        for step in history:
            if step.name not in step_order:
                raise ValueError("Pet history must reference canonical frames")
            if step.method == "canonical" and (
                step.name not in {"idle/0", "idle/5"}
                or base is None
                or step.source_asset_id != base.output_asset_id
                or step.output_asset_id == step.source_asset_id
            ):
                raise ValueError(
                    "Canonical frames must copy the base into idle/0 or idle/5"
                )
        image_ids = {step.output_asset_id for step in history}
        image_ids.update(step.raw_asset_id for step in history)
        image_ids.update(
            step.source_asset_id for step in history if step.source_asset_id
        )
        provenance_ids = {step.provenance_asset_id for step in history}
        if image_ids & provenance_ids:
            raise ValueError("Provenance and artwork must be separate assets")
        if len({step.provenance_asset_id for step in self.steps}) != len(self.steps):
            raise ValueError("Each pet step must have separate provenance")
        if any(step.raw_asset_id == step.output_asset_id for step in self.steps):
            raise ValueError("Raw and prepared artwork must be separate assets")
        if (self.pending_step_name is None) != (self.pending_request_id is None):
            raise ValueError(
                "Pending step name and request ID must be supplied together"
            )
        if self.pending_seed is not None and self.pending_request_id is None:
            raise ValueError("Pending seed requires a pending request")
        if self.pending_step_name is not None:
            next_step = next(
                (name for name in step_order if name not in names), "atlas"
            )
            if self.pending_step_name != next_step:
                raise ValueError("Pending step must be the next unfinished step")
        if self.additional_pending_frames and self.pending_request_id is None:
            raise ValueError("Additional pending frames require a primary request")
        pending = self.pending_images
        pending_names = [frame.name for frame in pending]
        if pending_names != [
            name for name in step_order if name in pending_names and name not in names
        ] or len({frame.request_id for frame in pending}) != len(pending):
            raise ValueError(
                "Pending frames must be distinct unfinished frames in order"
            )
        if self.additional_pending_frames and (
            not self.steps
            or any(name in {"base", "character-sheet"} for name in pending_names)
            or any(name in {"idle/0", "idle/5"} for name in pending_names)
        ):
            raise ValueError("Only independent generated poses can share a cohort")
        if self.status in {"running", "cancelling"}:
            if self.owner_id is None or self.lease_expires_at is None:
                raise ValueError("Running jobs require an owner and lease")
        elif self.owner_id is not None or self.lease_expires_at is not None:
            raise ValueError("Only running jobs can retain an owner or lease")
        if self.status in {"cancelling", "cancelled"} and not self.cancel_requested:
            raise ValueError("Cancellation states require a cancellation request")
        if self.origin == "imported":
            if (
                self.status != "ready"
                or sheet_mode
                or self.steps
                or self.rejections
                or self.parent_pet_id is not None
                or self.pending_step_name is not None
                or self.cancel_requested
                or self.manifest is None
                or self.manifest.base_asset_id is not None
            ):
                raise ValueError(
                    "Imported pets are ready atlases without generation history"
                )
            return self
        if self.status == "ready":
            if (
                self.cancel_requested
                or self.manifest is None
                or len(self.steps) != len(step_order)
                or self.pending_step_name is not None
            ):
                raise ValueError("Ready pets require every step and an atlas manifest")
            sprite_version = (
                3 if self.preserved_atlas_id or self.total_steps == 30 else 2
            )
            if self.manifest.sprite_version != sprite_version:
                raise ValueError("Pet atlas version must match its generation steps")
            if self.manifest.atlas_asset_id == self.preserved_atlas_id:
                raise ValueError("An upgrade needs a separate atlas asset")
            if self.manifest.base_asset_id != base.output_asset_id:
                raise ValueError("Manifest must reference the generated base artwork")
            if self.manifest.atlas_asset_id in image_ids | provenance_ids:
                raise ValueError("Atlas must be assembled into a separate asset")
        elif self.manifest is not None:
            raise ValueError("Only ready pets can contain an atlas manifest")
        return self

    def asset_references(self) -> set[UUID]:
        history = [*self.steps, *(rejection.step for rejection in self.rejections)]
        refs = {step.output_asset_id for step in history}
        refs.update(step.raw_asset_id for step in history)
        refs.update(step.provenance_asset_id for step in history)
        refs.update(step.source_asset_id for step in history if step.source_asset_id)
        if self.preserved_atlas_id:
            refs.add(self.preserved_atlas_id)
        if self.manifest:
            refs.add(self.manifest.atlas_asset_id)
            if self.manifest.base_asset_id:
                refs.add(self.manifest.base_asset_id)
        return refs


class PetJob(PetState):
    trace_parent: str | None = Field(
        default=None, pattern=r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$"
    )
    id: UUID
    agent_key: AgentKey
    prompt: str = Field(min_length=1, max_length=10000)
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class RequestReference(Model):
    resource_id: UUID
    expected_version: int = Field(ge=1, strict=True)


class ReferenceSnapshot(Model):
    resource_id: UUID
    kind: Literal["space", "memory"]
    title: str = Field(min_length=1, max_length=500)
    version: int = Field(ge=1)
    markdown: str = Field(max_length=12000)


class RunMessage(Model):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=1000000)
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)


class ToolCommand(Model):
    """An action selected by the agent."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tool: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_]+$")
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class RunCall(Model):
    role: Literal["call"] = "call"
    call_id: str = Field(
        default_factory=lambda: uuid4().hex, min_length=1, max_length=120
    )
    command: ToolCommand


class RunResult(Model):
    role: Literal["result"] = "result"
    call_id: str = Field(min_length=1, max_length=120)
    data: dict[str, JsonValue]


class RunObservation(Model):
    role: Literal["observation", "rejection"] = "observation"
    name: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_]+$")
    data: dict[str, JsonValue] | list[JsonValue]


class MigratedMarker(Model):
    """Occupies a retired scheduling row so saved side-effect identities stay valid."""

    role: Literal["retired"] = "retired"


class UnrecoveredRecord(Model):
    """Original journal row whose safe replay could not be established."""

    role: Literal["unrecovered"] = "unrecovered"
    original: JsonValue


TranscriptEntry = Annotated[
    RunMessage
    | RunCall
    | RunResult
    | RunObservation
    | MigratedMarker
    | UnrecoveredRecord,
    Field(discriminator="role"),
]


class RunEvent(Model):
    """An external event that wakes the agent; Kadan owns its content."""

    kind: Literal["codex", "computer", "t3", "work", "group_chat", "plugin"]
    content: str = Field(min_length=1, max_length=20000)


class AgentRunState(Model):
    status: Literal["queued", "running", "completed", "failed", "cancelled"] = "queued"
    transcript: list[TranscriptEntry] = Field(default_factory=list, max_length=1000)
    owner_id: UUID | None = None
    lease_expires_at: datetime | None = None
    read_at: datetime | None = None
    error: str | None = Field(default=None, max_length=10000)

    @model_validator(mode="after")
    def valid_lease(self) -> Self:
        if self.status == "running":
            if self.owner_id is None or self.lease_expires_at is None:
                raise ValueError("Running agent runs require an owner and lease")
        elif self.owner_id is not None or self.lease_expires_at is not None:
            raise ValueError("Only running agent runs can retain an owner or lease")
        if (
            self.lease_expires_at is not None
            and self.lease_expires_at.utcoffset() is None
        ):
            raise ValueError("Lease timestamps require a timezone")
        if self.read_at is not None and self.read_at.utcoffset() is None:
            raise ValueError("Read timestamps require a timezone")
        return self


class AgentRun(AgentRunState):
    trace_parent: str | None = Field(
        default=None, pattern=r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$"
    )
    id: UUID
    agent_key: AgentKey
    conversation_id: UUID
    trigger_message_id: UUID | None = None
    trigger_job_id: UUID | None = None
    trigger_event: RunEvent | None = None
    persona_id: UUID | None = None
    references: list[ReferenceSnapshot] = Field(default_factory=list, max_length=3)
    delivered_message_ids: list[UUID] = Field(default_factory=list)
    draft: str | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class ImageJobState(Model):
    status: Literal[
        "queued", "running", "completed", "failed", "cancelling", "cancelled"
    ] = "queued"
    upload_status: Literal["not_started", "pending", "completed", "failed"] = (
        "not_started"
    )
    owner_id: UUID | None = None
    lease_expires_at: datetime | None = None
    asset_id: UUID | None = None
    error: str | None = Field(default=None, max_length=10000)

    @model_validator(mode="after")
    def valid_result_and_lease(self) -> Self:
        if self.status in {"running", "cancelling"}:
            if self.owner_id is None or self.lease_expires_at is None:
                raise ValueError("Active image jobs require an owner and lease")
        elif self.owner_id is not None or self.lease_expires_at is not None:
            raise ValueError("Only active image jobs can retain an owner or lease")
        if (
            self.lease_expires_at is not None
            and self.lease_expires_at.utcoffset() is None
        ):
            raise ValueError("Lease timestamps require a timezone")
        if (self.status == "completed") != (self.asset_id is not None):
            raise ValueError("Only completed image jobs require an image asset")
        if self.upload_status == "pending" and self.status in {
            "completed",
            "failed",
            "cancelled",
        }:
            raise ValueError("An unresolved upload must remain recoverable")
        if self.status == "completed" and self.upload_status == "failed":
            raise ValueError("A failed upload cannot complete an image job")
        return self


class ImageJob(ImageJobState):
    trace_parent: str | None = Field(
        default=None, pattern=r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$"
    )
    id: UUID
    agent_key: AgentKey
    run_id: UUID
    conversation_id: UUID
    prompt: str = Field(min_length=1, max_length=10000)
    request_id: UUID
    event_run_id: UUID
    delivered_message_id: UUID | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class ConversationTaskStatus(Model):
    id: UUID
    kind: str = Field(min_length=1, max_length=64)
    status: Literal[
        "queued", "running", "cancelling", "completed", "failed", "cancelled"
    ]
    updated_at: datetime
    request_excerpt: str
    outcome_excerpt: str | None


class ConversationTaskPage(Model):
    tasks: list[ConversationTaskStatus]
    next_offset: int | None


BuiltinPluginSlug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,47}$")]


class BuiltinPluginStateInput(Model):
    enabled: bool = False
    config: dict[str, JsonValue] = Field(default_factory=dict)
    expected_version: int | None = Field(default=None, ge=1)


class BuiltinPluginState(Model):
    slug: BuiltinPluginSlug
    enabled: bool = False
    config: dict[str, JsonValue] = Field(default_factory=dict)
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class PluginJobState(Model):
    status: Literal[
        "queued", "running", "completed", "failed", "cancelling", "cancelled"
    ] = "queued"
    upload_status: Literal["not_started", "pending", "completed", "failed"] = (
        "not_started"
    )
    owner_id: UUID | None = None
    lease_expires_at: datetime | None = None
    asset_id: UUID | None = None
    result_metadata: dict[str, JsonValue] = Field(default_factory=dict)
    error: str | None = Field(default=None, max_length=10000)

    @model_validator(mode="after")
    def valid_result_and_lease(self) -> Self:
        if self.status in {"running", "cancelling"}:
            if self.owner_id is None or self.lease_expires_at is None:
                raise ValueError("Active plugin jobs require an owner and lease")
        elif self.owner_id is not None or self.lease_expires_at is not None:
            raise ValueError("Only active plugin jobs can retain an owner or lease")
        if (
            self.lease_expires_at is not None
            and self.lease_expires_at.utcoffset() is None
        ):
            raise ValueError("Lease timestamps require a timezone")
        if self.status != "completed" and self.asset_id is not None:
            raise ValueError("Only completed plugin jobs may hold an asset")
        if self.upload_status == "pending" and self.status in {
            "completed",
            "failed",
            "cancelled",
        }:
            raise ValueError("An unresolved upload must remain recoverable")
        if self.status == "completed" and self.upload_status == "failed":
            raise ValueError("A failed upload cannot complete a plugin job")
        return self


class PluginJob(PluginJobState):
    trace_parent: str | None = Field(
        default=None, pattern=r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$"
    )
    id: UUID
    plugin_slug: BuiltinPluginSlug
    job_kind: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=120)
    agent_key: AgentKey
    run_id: UUID
    conversation_id: UUID
    prompt: str = Field(min_length=1, max_length=10000)
    input_payload: dict[str, JsonValue] = Field(default_factory=dict)
    expects_asset: bool = True
    hide_tools_on_wake: list[str] = Field(default_factory=list, max_length=32)
    silent_on_cancel: bool = True
    request_id: UUID
    event_run_id: UUID
    delivered_message_id: UUID | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


McpSlug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,47}$")]


class McpEventInfo(Model):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)
    input_schema: dict[str, JsonValue] = Field(default_factory=dict)
    payload_schema: dict[str, JsonValue] = Field(default_factory=dict)
    delivery: list[str] = Field(default_factory=lambda: ["webhook"], max_length=16)


class McpToolInfo(Model):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)
    input_schema: dict[str, JsonValue] = Field(default_factory=dict)
    read_only: bool = False
    idempotent: bool = False
    accepts_client_request_id: bool = False


class McpAuthState(Model):
    bearer_token: str | None = Field(default=None, max_length=16000)
    client_id: str | None = Field(default=None, max_length=2000)
    client_secret: str | None = Field(default=None, max_length=8000)
    access_token: str | None = Field(default=None, max_length=16000)
    refresh_token: str | None = Field(default=None, max_length=16000)
    token_type: str | None = Field(default=None, max_length=100)
    expires_at: datetime | None = None
    authorization_endpoint: str | None = Field(default=None, max_length=2000)
    token_endpoint: str | None = Field(default=None, max_length=2000)
    registration_endpoint: str | None = Field(default=None, max_length=2000)
    registered_redirect_uri: str | None = Field(default=None, max_length=2000)
    scope: str | None = Field(default=None, max_length=1000)


class McpServerInput(Model):
    slug: McpSlug
    name: Title
    preset: Literal["t3_code", "custom"] = "custom"
    url: str = Field(min_length=1, max_length=2000)
    app_url: str | None = Field(default=None, max_length=2000)
    auth_type: Literal["oauth", "bearer", "none"] = "oauth"
    auth_state: McpAuthState = Field(default_factory=McpAuthState)
    enabled: bool = True
    status: Literal["disconnected", "connected", "error"] = "disconnected"
    status_error: str | None = Field(default=None, max_length=4000)
    pinned_tools: list[str] = Field(default_factory=list, max_length=200)
    tools: list[McpToolInfo] = Field(default_factory=list, max_length=500)
    tools_synced_at: datetime | None = None
    supports_events: bool = False
    events: list[McpEventInfo] = Field(default_factory=list, max_length=200)

    @field_validator("name")
    @classmethod
    def nonblank_server_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Server name cannot be blank")
        return value.strip()


class McpServerUpdate(McpServerInput):
    expected_version: int = Field(ge=1)


class McpServer(McpServerInput):
    id: UUID
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class McpOAuthState(Model):
    state: str = Field(min_length=16, max_length=256)
    server_id: UUID
    code_verifier: str = Field(min_length=32, max_length=256)
    redirect_uri: str = Field(min_length=1, max_length=2000)
    token_endpoint: str = Field(min_length=1, max_length=2000)
    client_id: str = Field(min_length=1, max_length=2000)
    client_secret: str | None = Field(default=None, max_length=8000)
    expires_at: datetime
    created_at: datetime = Field(default_factory=utc_now)


class T3ThreadWatchInput(Model):
    id: UUID
    server_id: UUID
    thread_id: str = Field(min_length=1, max_length=256)
    run_id: str | None = Field(default=None, max_length=256)
    environment_id: str | None = Field(default=None, max_length=256)
    thread_link: str | None = Field(default=None, max_length=2000)
    thread_title: str | None = Field(default=None, max_length=1000)
    origin_agent_key: AgentKey
    origin_conversation_id: UUID
    origin_run_id: UUID


class T3ThreadWatchUpdate(Model):
    status: Literal["watching", "delivered", "dropped"]
    run_id: str | None = Field(default=None, max_length=256)
    thread_link: str | None = Field(default=None, max_length=2000)
    thread_title: str | None = Field(default=None, max_length=1000)
    last_pending_request_id: str | None = Field(default=None, max_length=256)
    expected_version: int = Field(ge=1)


class T3ThreadWatch(T3ThreadWatchInput):
    status: Literal["watching", "delivered", "dropped"] = "watching"
    last_pending_request_id: str | None = Field(default=None, max_length=256)
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


McpEventSubscriptionStatus = Literal["active", "expired", "revoked", "failed"]


class McpEventSubscriptionInput(Model):
    id: UUID
    server_id: UUID
    event_name: str = Field(min_length=1, max_length=200)
    remote_subscription_id: str | None = Field(default=None, max_length=256)
    callback_url: str = Field(min_length=1, max_length=2000)
    signing_secret: str = Field(min_length=1, max_length=512)
    filters: dict[str, JsonValue] = Field(default_factory=dict)
    expires_at: datetime
    refresh_before: datetime | None = None
    last_cursor: str | None = Field(default=None, max_length=512)

    @field_validator("expires_at")
    @classmethod
    def aware_expires_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Subscription expiry")
        assert result is not None
        return result

    @field_validator("refresh_before")
    @classmethod
    def aware_refresh_before(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Subscription refresh time")


class McpEventSubscriptionUpdate(Model):
    status: McpEventSubscriptionStatus | None = None
    remote_subscription_id: str | None = Field(default=None, max_length=256)
    expires_at: datetime | None = None
    refresh_before: datetime | None = None
    last_cursor: str | None = Field(default=None, max_length=512)
    last_error: str | None = Field(default=None, max_length=4000)
    set_last_error: bool = False
    expected_version: int = Field(ge=1)

    @field_validator("expires_at")
    @classmethod
    def aware_expires_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Subscription expiry")

    @field_validator("refresh_before")
    @classmethod
    def aware_refresh_before(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Subscription refresh time")


class McpEventSubscription(McpEventSubscriptionInput):
    status: McpEventSubscriptionStatus = "active"
    last_error: str | None = Field(default=None, max_length=4000)
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


PluginWatchMode = Literal["webhook", "poll"]
PluginWatchStatus = Literal["watching", "delivered", "dropped"]


class PluginWatchInput(Model):
    id: UUID
    server_id: UUID
    plugin_slug: McpSlug
    mode: PluginWatchMode = "webhook"
    event_name: str | None = Field(default=None, max_length=200)
    subscription_id: UUID | None = None
    external_ref: str = Field(min_length=1, max_length=256)
    poll_tool: str | None = Field(default=None, max_length=200)
    poll_args: dict[str, JsonValue] = Field(default_factory=dict)
    origin_agent_key: AgentKey
    origin_conversation_id: UUID
    origin_run_id: UUID
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class PluginWatchUpdate(Model):
    status: PluginWatchStatus
    last_event_id: str | None = Field(default=None, max_length=256)
    cursor: str | None = Field(default=None, max_length=512)
    metadata: dict[str, JsonValue] | None = None
    expected_version: int = Field(ge=1)


class PluginWatch(PluginWatchInput):
    status: PluginWatchStatus = "watching"
    last_event_id: str | None = Field(default=None, max_length=256)
    cursor: str | None = Field(default=None, max_length=512)
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


WorkBucket = Literal["default", "working", "snoozed", "settled"]
WorkRunStatus = Literal[
    "idle",
    "preparing",
    "queued",
    "running",
    "waiting",
    "completed",
    "failed",
    "interrupted",
    "cancelled",
]
WorkHarnessId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,47}$")]
WorkActivityKind = Literal[
    "user_message",
    "assistant_message",
    "reasoning",
    "tool_call",
    "tool_result",
    "file_change",
    "pending_request",
    "status",
    "error",
]


def _require_aware(value: datetime | None, label: str) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} requires a timezone")
    return value.astimezone(UTC)


WorkMachineRole = Literal["host", "remote"]
WorkMachineOS = Literal["linux", "windows", "macos"]
WorkMachineStatus = Literal["online", "offline"]
WorkMachineName = Annotated[str, Field(min_length=1, max_length=500, pattern=r"\S")]


def work_machine_online(
    status: WorkMachineStatus, last_seen_at: datetime, now: datetime
) -> bool:
    return status == "online" and last_seen_at > now - timedelta(seconds=35)


class WorkMachineRegister(Model):
    id: UUID
    role: WorkMachineRole
    os: WorkMachineOS
    hostname: WorkMachineName
    display_name: WorkMachineName | None = None
    app_version: str = ""
    harnesses: list[dict[str, JsonValue]] | None = None


class WorkMachineHeartbeat(Model):
    os: WorkMachineOS | None = None
    hostname: WorkMachineName | None = None
    app_version: str | None = None
    harnesses: list[dict[str, JsonValue]] | None = None


class WorkMachineUpdate(Model):
    display_name: WorkMachineName
    expected_version: int = Field(ge=1)


class WorkMachine(Model):
    id: UUID
    display_name: WorkMachineName
    role: WorkMachineRole
    os: WorkMachineOS
    hostname: WorkMachineName
    app_version: str = ""
    status: WorkMachineStatus
    online: bool = False
    harnesses: list[dict[str, JsonValue]] = Field(default_factory=list)
    last_seen_at: datetime
    created_at: datetime
    updated_at: datetime
    version: int = Field(ge=1)

    def with_effective_status(self, now: datetime) -> Self:
        online = work_machine_online(self.status, self.last_seen_at, now)
        return self.model_copy(
            update={"online": online, "status": "online" if online else "offline"}
        )


class WorkProjectInput(Model):
    title: Title
    root_path: str = Field(min_length=1, max_length=4000)
    machine_id: UUID | None = None

    @field_validator("title", "root_path")
    @classmethod
    def nonblank_project_field(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank")
        return stripped


class WorkProjectUpdate(WorkProjectInput):
    expected_version: int = Field(ge=1)


class WorkProject(WorkProjectInput):
    id: UUID
    machine_id: UUID
    machine_name: str | None = None
    machine_online: bool = False
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class WorkPendingRequest(Model):
    id: str = Field(min_length=1, max_length=256)
    run_id: UUID | None = None
    kind: Literal["question", "approval"]
    title: str = Field(default="", max_length=500)
    prompt: str = Field(min_length=1, max_length=16000)
    options: list[dict[str, JsonValue]] = Field(default_factory=list, max_length=50)
    tool_name: str | None = Field(default=None, max_length=256)
    arguments: dict[str, JsonValue] | None = None
    status: Literal["pending", "answered", "cancelled"] = "pending"
    response: dict[str, JsonValue] | None = None
    created_at: datetime = Field(default_factory=utc_now)
    resolved_at: datetime | None = None

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Pending request timestamp")
        assert result is not None
        return result

    @field_validator("resolved_at")
    @classmethod
    def aware_resolved_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Resolved timestamp")


class WorkPendingRequestResponse(Model):
    response: dict[str, JsonValue]
    expected_version: int | None = Field(default=None, ge=1)


class WorkThreadInput(Model):
    id: UUID | None = None
    client_request_id: str | None = Field(default=None, min_length=1, max_length=256)
    project_id: UUID
    title: Title
    harness: WorkHarnessId
    model: str | None = Field(default=None, max_length=256)
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    run_status: WorkRunStatus = "idle"
    bucket: WorkBucket = "default"
    snoozed_until: datetime | None = None
    origin_agent_key: AgentKey | None = None
    origin_conversation_id: UUID | None = None
    origin_run_id: UUID | None = None
    origin_participant_id: UUID | None = None
    parent_thread_id: UUID | None = None
    parent_run_id: UUID | None = None
    subagent_role: str | None = Field(default=None, max_length=64)
    subagent_depth: int = Field(default=0, ge=0, le=32)
    harness_session_id: str | None = Field(default=None, max_length=512)
    pending_requests: list[WorkPendingRequest] = Field(
        default_factory=list, max_length=100
    )
    error: str | None = Field(default=None, max_length=10000)

    @field_validator("title")
    @classmethod
    def nonblank_thread_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("snoozed_until")
    @classmethod
    def aware_snoozed_until(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Snooze wakeup time")

    @model_validator(mode="after")
    def valid_bucket_state(self) -> Self:
        if self.bucket == "snoozed" and self.snoozed_until is None:
            raise ValueError("Snoozed threads require snoozed_until")
        if self.bucket != "snoozed" and self.snoozed_until is not None:
            raise ValueError("Only snoozed threads may set snoozed_until")
        return self


class WorkThreadUpdate(Model):
    title: Title | None = None
    harness: WorkHarnessId | None = None
    model: str | None = Field(default=None, max_length=256)
    model_options: dict[str, JsonValue] | None = None
    run_status: WorkRunStatus | None = None
    bucket: WorkBucket | None = None
    snoozed_until: datetime | None = None
    harness_session_id: str | None = Field(default=None, max_length=512)
    pending_requests: list[WorkPendingRequest] | None = None
    error: str | None = Field(default=None, max_length=10000)
    expected_version: int = Field(ge=1)

    @field_validator("title")
    @classmethod
    def nonblank_optional_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @field_validator("snoozed_until")
    @classmethod
    def aware_snoozed_until(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Snooze wakeup time")


class WorkThreadOrganize(Model):
    bucket: WorkBucket
    snoozed_until: datetime | None = None
    expected_version: int | None = Field(default=None, ge=1)

    @field_validator("snoozed_until")
    @classmethod
    def aware_snoozed_until(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Snooze wakeup time")

    @model_validator(mode="after")
    def valid_organize(self) -> Self:
        if self.bucket == "snoozed" and self.snoozed_until is None:
            raise ValueError("Snoozing a thread requires snoozed_until")
        if self.bucket != "snoozed" and self.snoozed_until is not None:
            raise ValueError("Only snooze may include snoozed_until")
        return self


class WorkThread(Model):
    id: UUID
    client_request_id: str | None = None
    project_id: UUID
    machine_id: UUID
    machine_name: str | None = None
    machine_online: bool = False
    title: Title
    harness: WorkHarnessId
    model: str | None = None
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    run_status: WorkRunStatus = "idle"
    bucket: WorkBucket = "default"
    snoozed_until: datetime | None = None
    origin_agent_key: AgentKey | None = None
    origin_conversation_id: UUID | None = None
    origin_run_id: UUID | None = None
    origin_participant_id: UUID | None = None
    parent_thread_id: UUID | None = None
    parent_run_id: UUID | None = None
    subagent_role: str | None = None
    subagent_depth: int = Field(default=0, ge=0, le=32)
    subagent_count: int = Field(default=0, ge=0)
    active_subagent_count: int = Field(default=0, ge=0)
    harness_session_id: str | None = None
    pending_requests: list[WorkPendingRequest] = Field(default_factory=list)
    error: str | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


def _validate_work_images(images: list[str]) -> list[str]:
    for item in images:
        if not item.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
            raise ValueError("Work image attachments must be PNG or JPEG data URLs")
        if len(item) > 28_000_000:
            raise ValueError("Image attachment exceeds the 20 MiB limit")
    return images


class WorkRunInput(Model):
    id: UUID | None = None
    client_request_id: str | None = Field(default=None, min_length=1, max_length=256)
    mode: Literal["send", "steer", "queue"] = "send"
    prompt: str = Field(min_length=1, max_length=200000)
    images: list[str] = Field(default_factory=list, max_length=16)

    @field_validator("images")
    @classmethod
    def valid_images(cls, value: list[str]) -> list[str]:
        return _validate_work_images(value)


class WorkRunClaimInput(Model):
    machine_id: UUID
    owner_id: UUID
    lease_expires_at: AwareDatetime
    stale_before: AwareDatetime | None = None


class WorkRunUpdate(Model):
    status: WorkRunStatus
    machine_id: UUID | None = None
    owner_id: UUID | None = None
    lease_expires_at: datetime | None = None
    error: str | None = Field(default=None, max_length=10000)
    final_message: str | None = Field(default=None, max_length=200000)
    wakeup_delivered: bool | None = None
    expected_version: int = Field(ge=1)

    @field_validator("lease_expires_at")
    @classmethod
    def aware_lease(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Lease expiry")

    @model_validator(mode="after")
    def valid_lease(self) -> Self:
        if self.status in {"preparing", "running", "waiting"}:
            if self.owner_id is None or self.lease_expires_at is None:
                raise ValueError("Active work runs require an owner and lease")
        elif self.owner_id is not None or self.lease_expires_at is not None:
            raise ValueError("Only active work runs can retain an owner or lease")
        return self


class WorkRun(Model):
    id: UUID
    thread_id: UUID
    machine_id: UUID
    ordinal: int = Field(ge=1)
    client_request_id: str | None = None
    mode: Literal["send", "steer", "queue"] = "send"
    prompt: str = Field(min_length=1, max_length=200000)
    images: list[str] = Field(default_factory=list, max_length=16)
    status: WorkRunStatus = "queued"
    owner_id: UUID | None = None
    lease_expires_at: datetime | None = None
    error: str | None = None
    final_message: str | None = None
    wakeup_delivered: bool = False
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class WorkActivityInput(Model):
    id: str = Field(min_length=1, max_length=256)
    run_id: UUID | None = None
    kind: WorkActivityKind
    text: str = Field(default="", max_length=200000)
    data: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Activity timestamp")
        assert result is not None
        return result


class WorkActivityItem(WorkActivityInput):
    thread_id: UUID
    position: int = Field(ge=0)


class WorkHarnessConfigInput(Model):
    credential: str | None = Field(default=None, max_length=65536)
    auth_mode: str | None = Field(default=None, max_length=64)
    account_label: str | None = Field(default=None, max_length=256)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class WorkHarnessConfig(WorkHarnessConfigInput):
    harness: WorkHarnessId
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


WorkPermissionMode = Literal["ask", "full_auto"]


class WorkSettings(Model):
    """Persisted defaults for native Work coding assistants."""

    default_permission_mode: WorkPermissionMode = "full_auto"
    max_subagent_depth: int = Field(default=2, ge=1, le=10)
    prefer_kadan_subagents: bool = False
    updated_at: datetime | None = None


class WorkSettingsUpdate(Model):
    default_permission_mode: WorkPermissionMode | None = None
    max_subagent_depth: int | None = Field(default=None, ge=1, le=10)
    prefer_kadan_subagents: bool | None = None


class WorkSyncProjectInput(Model):
    id: UUID
    title: Title
    root_path: str = Field(min_length=1, max_length=4000)
    created_at: datetime
    updated_at: datetime

    @field_validator("title", "root_path")
    @classmethod
    def nonblank_sync_project_field(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank")
        return stripped

    @field_validator("created_at", "updated_at")
    @classmethod
    def aware_project_timestamps(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Project timestamp")
        assert result is not None
        return result


class WorkSyncThreadInput(Model):
    id: UUID
    client_request_id: str | None = Field(default=None, min_length=1, max_length=256)
    project_id: UUID
    title: Title
    harness: WorkHarnessId
    model: str | None = Field(default=None, max_length=256)
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    run_status: WorkRunStatus = "idle"
    bucket: WorkBucket = "default"
    snoozed_until: datetime | None = None
    origin_agent_key: AgentKey | None = None
    origin_conversation_id: UUID | None = None
    origin_run_id: UUID | None = None
    origin_participant_id: UUID | None = None
    parent_thread_id: UUID | None = None
    parent_run_id: UUID | None = None
    subagent_role: str | None = Field(default=None, max_length=64)
    subagent_depth: int = Field(default=0, ge=0, le=32)
    harness_session_id: str | None = Field(default=None, max_length=512)
    pending_requests: list[WorkPendingRequest] = Field(
        default_factory=list, max_length=100
    )
    error: str | None = Field(default=None, max_length=10000)
    created_at: datetime
    updated_at: datetime

    @field_validator("title")
    @classmethod
    def nonblank_sync_thread_title(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Title cannot be blank")
        return stripped

    @field_validator("created_at", "updated_at")
    @classmethod
    def aware_thread_timestamps(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Thread timestamp")
        assert result is not None
        return result

    @field_validator("snoozed_until")
    @classmethod
    def aware_sync_snoozed_until(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Snooze wakeup time")

    @model_validator(mode="after")
    def valid_sync_bucket_state(self) -> Self:
        if self.bucket == "snoozed" and self.snoozed_until is None:
            raise ValueError("Snoozed threads require snoozed_until")
        if self.bucket != "snoozed" and self.snoozed_until is not None:
            raise ValueError("Only snoozed threads may set snoozed_until")
        return self


class WorkSyncRunInput(Model):
    id: UUID
    thread_id: UUID
    ordinal: int = Field(ge=1)
    client_request_id: str | None = Field(default=None, min_length=1, max_length=256)
    mode: Literal["send", "steer", "queue"] = "send"
    prompt: str = Field(min_length=1, max_length=200000)
    images: list[str] = Field(default_factory=list, max_length=16)
    status: WorkRunStatus = "completed"
    error: str | None = Field(default=None, max_length=10000)
    final_message: str | None = Field(default=None, max_length=200000)
    wakeup_delivered: bool = False
    created_at: datetime
    updated_at: datetime

    @field_validator("images")
    @classmethod
    def valid_sync_images(cls, value: list[str]) -> list[str]:
        return _validate_work_images(value)

    @field_validator("created_at", "updated_at")
    @classmethod
    def aware_run_timestamps(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Run timestamp")
        assert result is not None
        return result


class WorkSyncActivityInput(WorkActivityInput):
    thread_id: UUID
    position: int | None = Field(default=None, ge=0)


class WorkSyncRequest(Model):
    machine_id: UUID
    projects: list[WorkSyncProjectInput] = Field(default_factory=list)
    threads: list[WorkSyncThreadInput] = Field(default_factory=list)
    runs: list[WorkSyncRunInput] = Field(default_factory=list)
    activity: list[WorkSyncActivityInput] = Field(default_factory=list)
    deleted_thread_ids: list[UUID] = Field(default_factory=list)
    deleted_project_ids: list[UUID] = Field(default_factory=list)
    settings: WorkSettings | None = None


class WorkSyncResponse(Model):
    project_id_map: dict[UUID, UUID] = Field(default_factory=dict)
    thread_id_map: dict[UUID, UUID] = Field(default_factory=dict)
    synced_project_ids: list[UUID] = Field(default_factory=list)
    synced_thread_ids: list[UUID] = Field(default_factory=list)
    synced_run_ids: list[UUID] = Field(default_factory=list)
    synced_activity_count: int = 0
    deleted_thread_ids: list[UUID] = Field(default_factory=list)
    deleted_project_ids: list[UUID] = Field(default_factory=list)


class WorkSyncSnapshot(Model):
    machine: WorkMachine | None = None
    projects: list[WorkProject] = Field(default_factory=list)
    threads: list[WorkThread] = Field(default_factory=list)
    runs: list[WorkRun] = Field(default_factory=list)
    activity: list[WorkActivityItem] = Field(default_factory=list)
    settings: WorkSettings = Field(default_factory=WorkSettings)
    snapshot_at: datetime = Field(default_factory=utc_now)


class WorkSyncImportRequest(Model):
    snapshot: WorkSyncSnapshot
    preserve_project_ids: list[UUID] = Field(default_factory=list)
    preserve_thread_ids: list[UUID] = Field(default_factory=list)


# ── Agent Routines, Routine Runs, and Heartbeat State ────────────────────────

RecurringCadence = Literal["interval", "daily", "weekdays", "weekly", "monthly"]
RoutineRunSource = Literal["routine", "heartbeat"]
RoutineRunStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
RoutineRunBucket = Literal["running", "settled"]
RoutineRunEventKind = Literal["work", "t3", "image", "group_chat", "system", "plugin"]


class OnceExactSchedule(Model):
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


class OnceTimerSchedule(Model):
    kind: Literal["once_timer"] = "once_timer"
    duration_seconds: int = Field(ge=1, le=31_536_000, strict=True)
    run_at: datetime | None = None

    @field_validator("run_at")
    @classmethod
    def aware_run_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Timer run_at")


class _RecurringScheduleBase(Model):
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


class AgentRoutineInput(Model):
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


class AgentRoutineUpdate(Model):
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


class AgentRoutine(Model):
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

    @field_validator("next_run_at", "created_at", "updated_at")
    @classmethod
    def aware_required_timestamps(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Routine timestamp")
        assert result is not None
        return result

    @field_validator("last_run_at")
    @classmethod
    def aware_last_run_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "last_run_at")


class RoutineMessageEntry(Model):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=1000000)
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=100)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Transcript entry timestamp")
        assert result is not None
        return result


class RoutineCallEntry(Model):
    role: Literal["call"] = "call"
    call_id: str = Field(
        default_factory=lambda: uuid4().hex, min_length=1, max_length=120
    )
    command: ToolCommand
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Transcript entry timestamp")
        assert result is not None
        return result


class RoutineResultEntry(Model):
    role: Literal["result"] = "result"
    call_id: str = Field(min_length=1, max_length=120)
    data: dict[str, JsonValue]
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Transcript entry timestamp")
        assert result is not None
        return result


class RoutineObservationEntry(Model):
    role: Literal["observation", "rejection", "event"] = "observation"
    name: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_.:-]+$")
    data: dict[str, JsonValue] | list[JsonValue]
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Transcript entry timestamp")
        assert result is not None
        return result


RoutineTranscriptEntry = Annotated[
    RoutineMessageEntry
    | RoutineCallEntry
    | RoutineResultEntry
    | RoutineObservationEntry,
    Field(discriminator="role"),
]


class RoutineRunEventInput(Model):
    id: UUID | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    kind: RoutineRunEventKind
    content: str = Field(min_length=1, max_length=20000)
    data: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def nonblank_event_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Event content cannot be blank")
        return value

    @field_validator("idempotency_key")
    @classmethod
    def normalize_idempotency_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("idempotency_key cannot be blank")
        return stripped


class RoutineRunEvent(Model):
    id: UUID
    idempotency_key: str | None = None
    kind: RoutineRunEventKind
    content: str = Field(min_length=1, max_length=20000)
    data: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime
    consumed_at: datetime | None = None

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Event timestamp")
        assert result is not None
        return result

    @field_validator("consumed_at")
    @classmethod
    def aware_consumed_at(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Event consumed timestamp")


class RoutineRunCreate(Model):
    id: UUID | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    source: RoutineRunSource
    routine_id: UUID | None = None
    routine_title_snapshot: Title
    trigger_reason: str = Field(min_length=1, max_length=500)
    scheduled_for: datetime | None = None
    instructions_snapshot: str = Field(min_length=1, max_length=32000)

    @field_validator("routine_title_snapshot", "trigger_reason")
    @classmethod
    def nonblank_metadata_field(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field cannot be blank")
        return value.strip()

    @field_validator("instructions_snapshot")
    @classmethod
    def nonblank_instructions_snapshot(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("instructions_snapshot cannot be blank")
        return value

    @field_validator("idempotency_key")
    @classmethod
    def normalize_idempotency_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("idempotency_key cannot be blank")
        return stripped

    @field_validator("scheduled_for")
    @classmethod
    def aware_scheduled_for(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "scheduled_for")

    @model_validator(mode="after")
    def valid_source_fields(self) -> Self:
        if self.source == "heartbeat" and self.routine_id is not None:
            raise ValueError("Heartbeat runs cannot reference a routine_id")
        return self


class RoutineRunClaim(Model):
    worker_id: UUID
    lease_seconds: int = Field(default=60, ge=5, le=300, strict=True)
    agent_key: AgentKey | None = None


class RoutineRunUpdate(Model):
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

    @field_validator("lease_expires_at")
    @classmethod
    def aware_lease(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Lease expiry")

    @model_validator(mode="after")
    def valid_update_state(self) -> Self:
        if self.transcript is not None and self.append_transcript is not None:
            raise ValueError("Specify transcript or append_transcript, not both")
        if self.status == "running":
            if self.lease_expires_at is None:
                raise ValueError("Running routine runs require lease_expires_at")
        elif self.lease_expires_at is not None:
            raise ValueError("Only running routine runs can set lease_expires_at")
        return self


class RoutinePrimaryChatDelivery(Model):
    worker_id: UUID
    message_id: UUID


class RoutineRun(Model):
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

    @field_validator("created_at", "updated_at")
    @classmethod
    def aware_required_timestamps(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Routine run timestamp")
        assert result is not None
        return result

    @field_validator(
        "scheduled_for",
        "error_seen_at",
        "lease_expires_at",
        "started_at",
        "finished_at",
    )
    @classmethod
    def aware_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Routine run timestamp")

    @model_validator(mode="after")
    def valid_lease_and_delivery(self) -> Self:
        if self.status == "running":
            if (
                self.runner_id is None
                or self.worker_id is None
                or self.lease_expires_at is None
            ):
                raise ValueError(
                    "Running routine runs require runner_id, worker_id, and lease_expires_at"
                )
        elif (
            self.runner_id is not None
            or self.worker_id is not None
            or self.lease_expires_at is not None
        ):
            raise ValueError(
                "Only running routine runs can retain runner ownership or a lease"
            )
        if self.primary_chat_message_ids and not self.posted_to_primary_chat:
            raise ValueError(
                "posted_to_primary_chat must be true when primary_chat_message_ids is non-empty"
            )
        return self


class RoutineRunPage(Model):
    items: list[RoutineRun]
    total: int = Field(ge=0)
    has_more: bool = False
    next_cursor: str | None = None
    unread_failed_count: int = Field(default=0, ge=0)


class RoutineTriggerInput(Model):
    run_id: UUID | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    trigger_reason: str = Field(default="scheduled", min_length=1, max_length=500)
    scheduled_for: datetime | None = None
    next_run_at: datetime | None = None
    expected_version: int | None = Field(default=None, ge=1)
    advance_on_skip: bool = True
    only_if_due: bool = False

    @field_validator("trigger_reason")
    @classmethod
    def nonblank_trigger_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("trigger_reason cannot be blank")
        return value.strip()

    @field_validator("idempotency_key")
    @classmethod
    def normalize_idempotency_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("idempotency_key cannot be blank")
        return stripped

    @field_validator("scheduled_for", "next_run_at")
    @classmethod
    def aware_optional_times(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Trigger timestamp")


class RoutineTriggerResult(Model):
    triggered: bool
    skipped_reason: Literal["already_running", "not_due"] | None = None
    routine: AgentRoutine | None = None
    run: RoutineRun | None = None


class AgentHeartbeatState(Model):
    agent_key: AgentKey
    last_heartbeat_at: datetime | None = None
    last_wake_at: datetime | None = None
    last_decision_reason: str | None = Field(default=None, max_length=1000)
    updated_at: datetime | None = None
    pulsing: bool = False
    pulse_until: datetime | None = None
    pet_expression: PetExpressionState | None = None

    @field_validator("last_heartbeat_at", "last_wake_at", "updated_at", "pulse_until")
    @classmethod
    def aware_heartbeat_timestamps(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Heartbeat timestamp")


class AgentHeartbeatStateUpdate(Model):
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


class AgentHeartbeatPulseUpdate(Model):
    pulsing: bool = True
    ttl_seconds: int = Field(default=15, ge=1, le=60, strict=True)


SiteSlug = Annotated[str, Field(pattern=r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")]
SiteSource = Literal["agent", "work", "import", "manual"]

SITE_STATE_MAX_KEY_LENGTH = 128
SITE_STATE_MAX_VALUE_BYTES = 64 * 1024
SITE_STATE_MAX_KEYS = 256
SITE_STATE_MAX_TOTAL_BYTES = 1 * 1024 * 1024


class SiteFileInput(Model):
    path: str = Field(min_length=1, max_length=512)
    content: str | None = None
    content_base64: str | None = None

    @model_validator(mode="after")
    def require_single_payload(self) -> Self:
        has_text = self.content is not None
        has_b64 = self.content_base64 is not None
        if has_text == has_b64:
            raise ValueError(
                "Provide exactly one of 'content' or 'content_base64' for each site file"
            )
        return self


class SiteFileEntry(Model):
    path: str
    size_bytes: int = Field(ge=0)
    sha256: str
    media_type: str


class SiteVersion(Model):
    id: UUID
    site_id: UUID
    version_number: int = Field(ge=1)
    summary: str = ""
    entry_file: str = "index.html"
    file_count: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    source: SiteSource
    created_at: datetime


class SiteVersionDetail(SiteVersion):
    files: list[SiteFileEntry] = Field(default_factory=list)


class Site(Model):
    id: UUID
    agent_key: AgentKey
    slug: SiteSlug
    title: Title
    description: str = ""
    current_version_id: UUID | None = None
    current_version: SiteVersion | None = None
    state_revision: int = Field(default=0, ge=0)
    created_at: datetime
    updated_at: datetime


class SiteCreate(Model):
    slug: SiteSlug
    title: Title
    description: str = Field(default="", max_length=4000)
    summary: str = Field(default="", max_length=2000)
    entry_file: str = Field(default="index.html", min_length=1, max_length=512)
    source: SiteSource = "agent"
    files: list[SiteFileInput] | None = None

    @field_validator("title")
    @classmethod
    def nonblank_site_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()

    @model_validator(mode="after")
    def non_empty_files_when_provided(self) -> Self:
        if self.files is not None and len(self.files) == 0:
            raise ValueError("A site version must include at least one file")
        return self


class SiteUpdate(Model):
    slug: SiteSlug | None = None
    title: Title | None = None
    description: str | None = Field(default=None, max_length=4000)

    @field_validator("title")
    @classmethod
    def nonblank_optional_site_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()


class SiteVersionCreate(Model):
    summary: str = Field(default="", max_length=2000)
    entry_file: str = Field(default="index.html", min_length=1, max_length=512)
    source: SiteSource = "agent"
    files: list[SiteFileInput] = Field(min_length=1)
    activate: bool = True


class SiteRollback(Model):
    version_id: UUID | None = None
    version_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def require_single_target(self) -> Self:
        if (self.version_id is None) == (self.version_number is None):
            raise ValueError("Provide exactly one of 'version_id' or 'version_number'")
        return self


class SiteStateItem(Model):
    key: str = Field(min_length=1, max_length=SITE_STATE_MAX_KEY_LENGTH)
    value: JsonValue
    size_bytes: int = Field(ge=0)
    updated_at: datetime


class SiteStateEntry(SiteStateItem):
    site_id: UUID
    revision: int = Field(ge=0)


class SiteStateSnapshot(Model):
    site_id: UUID
    revision: int = Field(ge=0)
    updated_at: datetime | None = None
    values: dict[str, JsonValue] = Field(default_factory=dict)
    entries: list[SiteStateItem] = Field(default_factory=list)
    key_count: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)


class SiteStatePut(Model):
    values: dict[str, JsonValue] = Field(default_factory=dict)
    expected_revision: int | None = Field(default=None, ge=0)


class SiteStateKeyPut(Model):
    value: JsonValue
    expected_revision: int | None = Field(default=None, ge=0)


class SiteStatePatch(Model):
    values: dict[str, JsonValue] = Field(default_factory=dict)
    delete_keys: list[str] = Field(default_factory=list)
    expected_revision: int | None = Field(default=None, ge=0)


class SiteStateKeyDeleteResult(Model):
    site_id: UUID
    key: str
    deleted: bool
    revision: int = Field(ge=0)
    updated_at: datetime | None = None


class ExportSite(Model):
    site: Site
    versions: list[SiteVersionDetail] = Field(default_factory=list)
    state_revision: int = Field(default=0, ge=0)
    state_updated_at: datetime | None = None
    state: list[SiteStateItem] = Field(default_factory=list)


RegularChatScope = Literal["regular_chat"]
RegularChatRole = Literal["user", "assistant"]


def _normalize_optional_identifier(value: str | None, label: str) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{label} cannot be blank")
    return stripped


class RegularChatThread(Model):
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
        result = _require_aware(value, "Regular chat timestamp")
        assert result is not None
        return result

    @field_validator("last_message_at")
    @classmethod
    def aware_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value, "Regular chat timestamp")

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


class RegularChatThreadInput(Model):
    id: UUID | None = None
    title: Title = "New chat"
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
        return _require_aware(value, "Regular chat timestamp")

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


class RegularChatThreadUpdate(Model):
    title: Title
    expected_version: int | None = Field(default=None, ge=1)
    preserve_updated_at: bool = False

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()


class RegularChatThreadWriteResult(Model):
    thread: RegularChatThread
    created: bool


class RegularChatThreadPage(Model):
    items: list[RegularChatThread]
    total: int = Field(ge=0)
    has_more: bool = False
    next_cursor: str | None = None


class RegularChatMessage(Model):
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
        result = _require_aware(value, "Regular chat message timestamp")
        assert result is not None
        return result

    @field_validator("attachment_ids")
    @classmethod
    def unique_attachment_ids(cls, value: list[UUID]) -> list[UUID]:
        return list(dict.fromkeys(value))

    @field_validator("external_id")
    @classmethod
    def normalize_external_id(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_id")


class RegularChatMessageInput(Model):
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
        return _require_aware(value, "Regular chat message timestamp")

    @field_validator("attachment_ids")
    @classmethod
    def unique_attachment_ids(cls, value: list[UUID]) -> list[UUID]:
        return list(dict.fromkeys(value))

    @field_validator("external_id")
    @classmethod
    def normalize_external_id(cls, value: str | None) -> str | None:
        return _normalize_optional_identifier(value, "external_id")


class RegularChatMessageWriteResult(Model):
    thread: RegularChatThread
    message: RegularChatMessage
    created: bool


class RegularChatMessageBatchInput(Model):
    messages: list[RegularChatMessageInput] = Field(min_length=1, max_length=500)
    expected_version: int | None = Field(default=None, ge=1)


class RegularChatMessageBatchResult(Model):
    thread: RegularChatThread
    messages: list[RegularChatMessage]
    created_count: int = Field(ge=0)
    existing_count: int = Field(ge=0)


class RegularChatMessagesPage(Model):
    thread: RegularChatThread
    messages: list[RegularChatMessage]
    total: int = Field(ge=0)
    latest_seq: int = Field(default=0, ge=0)
    has_more: bool = False
    next_after_seq: int | None = None
    next_before_seq: int | None = None


class RegularChatMemoryCursorUpdate(Model):
    memory_cursor: UUID
    expected_version: int | None = Field(default=None, ge=1)


class ExportManifest(Model):
    schema_version: Literal[1] = 1
    exported_at: datetime
    agent: Agent
    resources: list[Resource] = Field(default_factory=list)
    versions: list[ExportRevision] = Field(default_factory=list)
    assets: list[Asset] = Field(default_factory=list)
    activity: list[Activity] = Field(default_factory=list)
    pet_jobs: list[PetJob] = Field(default_factory=list)
    agent_runs: list[AgentRun] = Field(default_factory=list)
    image_jobs: list[ImageJob] = Field(default_factory=list)
    agent_routines: list[AgentRoutine] = Field(default_factory=list)
    agent_routine_runs: list[RoutineRun] = Field(default_factory=list)
    heartbeat_state: AgentHeartbeatState | None = None
    sites: list[ExportSite] = Field(default_factory=list)
    regular_chat_threads: list[RegularChatThread] = Field(default_factory=list)
    regular_chat_messages: list[RegularChatMessage] = Field(default_factory=list)


DEFAULT_GROUP_CHAT_ROOM_ID = UUID("00000000-0000-0000-0000-000000000001")
DEFAULT_MAX_CONSECUTIVE_AGENT_TURNS = 6
GroupChatHandle = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,47}$")]
GroupChatParticipantKind = Literal["kadan_agent", "external_agent"]
GroupChatSenderKind = Literal["user", "kadan_agent", "external_agent"]
GroupChatEventName = Literal["group_chat.turn_requested", "work.thread_updated"]
GroupChatSubscriptionStatus = Literal["active", "expired", "failed", "revoked"]
GroupChatDeliveryStatus = Literal["pending", "delivered", "failed", "dropped"]
GroupChatRoomKind = Literal["group", "direct"]


class GroupChatRoom(Model):
    id: UUID
    title: Title = "Group Chat"
    kind: GroupChatRoomKind = "group"
    # A direct room is the private chat between the user and this external agent.
    direct_participant_id: UUID | None = None
    consecutive_agent_turns: int = Field(default=0, ge=0)
    max_consecutive_agent_turns: int = Field(
        default=DEFAULT_MAX_CONSECUTIVE_AGENT_TURNS, ge=1, le=100
    )
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class GroupChatDirectRoomSummary(Model):
    room: GroupChatRoom
    latest_seq: int = Field(default=0, ge=0)
    last_message_at: datetime | None = None


class GroupChatRoomUpdate(Model):
    title: Title | None = None
    max_consecutive_agent_turns: int | None = Field(default=None, ge=1, le=100)
    expected_version: int = Field(ge=1)

    @field_validator("title")
    @classmethod
    def nonblank_room_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Title cannot be blank")
        return value.strip()


class PetRef(Model):
    """A ready pet in an agent's pet library, borrowed by a person or another agent."""

    agent_key: AgentKey
    pet_id: UUID


class UserProfile(Model):
    display_name: Title = "You"
    pet: PetRef | None = None
    version: int = Field(default=0, ge=0)
    updated_at: datetime | None = None


class UserProfileUpdate(Model):
    display_name: Title | None = None
    pet: PetRef | None = None
    clear_pet: bool = False
    expected_version: int = Field(ge=0)

    @field_validator("display_name")
    @classmethod
    def nonblank_display_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Name cannot be blank")
        return value.strip()

    @model_validator(mode="after")
    def one_pet_change(self) -> Self:
        if self.pet is not None and self.clear_pet:
            raise ValueError("Choose a pet or clear it, not both")
        return self


class GroupChatParticipant(Model):
    """Persisted participant record. Bearer token hashes are never exposed here."""

    id: UUID
    room_id: UUID
    handle: GroupChatHandle
    display_name: Title
    kind: GroupChatParticipantKind
    agent_key: AgentKey | None = None
    machine_id: UUID | None = None
    description: str = Field(default="", max_length=500)
    enabled: bool = True
    revoked_at: datetime | None = None
    last_seen_at: datetime | None = None
    cursor_seq: int = Field(default=0, ge=0)
    pet: PetRef | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class GroupChatParticipantInput(Model):
    id: UUID | None = None
    handle: GroupChatHandle | None = None
    display_name: Title
    kind: GroupChatParticipantKind
    agent_key: AgentKey | None = None
    machine_id: UUID | None = None
    description: str = Field(default="", max_length=500)
    token_hash: str | None = Field(default=None, min_length=32, max_length=128)
    enabled: bool = True

    @field_validator("display_name")
    @classmethod
    def nonblank_display_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Display name cannot be blank")
        return value.strip()

    @field_validator("description")
    @classmethod
    def trim_description(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_kind_fields(self) -> Self:
        if self.kind == "external_agent":
            if not self.token_hash:
                raise ValueError("External agents require a token hash")
            if self.agent_key is not None or self.machine_id is not None:
                raise ValueError("External agents cannot set agent_key or machine_id")
        else:
            if not self.agent_key and self.machine_id is None:
                raise ValueError("Kadan agents require an agent_key or machine_id")
            if self.token_hash is not None:
                raise ValueError("Kadan agents do not use external bearer tokens")
        return self


class GroupChatParticipantUpdate(Model):
    display_name: Title | None = None
    handle: GroupChatHandle | None = None
    description: str | None = Field(default=None, max_length=500)
    enabled: bool | None = None
    token_hash: str | None = Field(default=None, min_length=32, max_length=128)
    revoke: bool = False
    pet: PetRef | None = None
    clear_pet: bool = False
    expected_version: int = Field(ge=1)

    @field_validator("display_name")
    @classmethod
    def nonblank_update_display_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Display name cannot be blank")
        return value.strip()

    @field_validator("description")
    @classmethod
    def trim_update_description(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def one_pet_change(self) -> Self:
        if self.pet is not None and self.clear_pet:
            raise ValueError("Choose a pet or clear it, not both")
        return self


class GroupChatParticipantTouch(Model):
    last_seen_at: datetime | None = None
    cursor_seq: int | None = Field(default=None, ge=0)

    @field_validator("last_seen_at")
    @classmethod
    def aware_last_seen(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _require_aware(value, "last_seen_at")


class GroupChatTokenAuth(Model):
    token_hash: str = Field(min_length=32, max_length=128)


class GroupChatMessage(Model):
    id: UUID
    room_id: UUID
    seq: int = Field(ge=1)
    sender_kind: GroupChatSenderKind
    participant_id: UUID | None = None
    sender_name: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=100000)
    handoff_to_participant_ids: list[UUID] = Field(default_factory=list, max_length=20)
    handoff_suppressed: bool = False
    reply_to_message_id: UUID | None = None
    client_request_id: str | None = Field(default=None, max_length=256)
    created_at: datetime


class GroupChatMessageInput(Model):
    id: UUID | None = None
    sender_kind: GroupChatSenderKind
    participant_id: UUID | None = None
    sender_name: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=100000)
    handoff_to_participant_ids: list[UUID] = Field(default_factory=list, max_length=20)
    reply_to_message_id: UUID | None = None
    client_request_id: str | None = Field(default=None, max_length=256)

    @field_validator("sender_name")
    @classmethod
    def nonblank_sender_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Sender name cannot be blank")
        return value.strip()

    @field_validator("content")
    @classmethod
    def nonblank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content cannot be blank")
        return value

    @field_validator("client_request_id")
    @classmethod
    def normalize_client_request_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def validate_sender(self) -> Self:
        if self.sender_kind == "user":
            if self.participant_id is not None:
                raise ValueError("User messages cannot set participant_id")
        elif self.participant_id is None:
            raise ValueError("Agent messages require participant_id")
        return self


class GroupChatMessageWriteResult(Model):
    message: GroupChatMessage
    room: GroupChatRoom
    effective_handoff_to_participant_ids: list[UUID] = Field(default_factory=list)
    turn_cap_reached: bool = False
    handoff_suppressed: bool = False
    idempotent_replay: bool = False
    enqueued_delivery_ids: list[UUID] = Field(default_factory=list)


class GroupChatMessagesPage(Model):
    room: GroupChatRoom
    messages: list[GroupChatMessage]
    latest_seq: int = Field(ge=0)
    has_more: bool = False


class GroupChatEventSubscription(Model):
    id: UUID
    room_id: UUID
    participant_id: UUID
    event_name: GroupChatEventName = "group_chat.turn_requested"
    filters: dict[str, JsonValue] = Field(default_factory=dict)
    callback_url: str = Field(min_length=1, max_length=2000)
    signing_secret: str = Field(min_length=1, max_length=512)
    status: GroupChatSubscriptionStatus = "active"
    expires_at: datetime
    last_delivered_seq: int = Field(default=0, ge=0)
    last_error: str | None = Field(default=None, max_length=2000)
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class GroupChatEventSubscriptionInput(Model):
    id: UUID | None = None
    participant_id: UUID
    event_name: GroupChatEventName = "group_chat.turn_requested"
    filters: dict[str, JsonValue] = Field(default_factory=dict)
    callback_url: str = Field(min_length=1, max_length=2000)
    signing_secret: str = Field(min_length=1, max_length=512)
    expires_at: datetime

    @field_validator("expires_at")
    @classmethod
    def aware_expires_at(cls, value: datetime) -> datetime:
        return _require_aware(value, "expires_at")


class GroupChatEventSubscriptionUpdate(Model):
    status: GroupChatSubscriptionStatus | None = None
    expires_at: datetime | None = None
    last_delivered_seq: int | None = Field(default=None, ge=0)
    last_error: str | None = Field(default=None, max_length=2000)
    expected_version: int = Field(ge=1)

    @field_validator("expires_at")
    @classmethod
    def aware_update_expires_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _require_aware(value, "expires_at")


class GroupChatWebhookDelivery(Model):
    id: UUID
    subscription_id: UUID
    room_id: UUID
    participant_id: UUID
    seq: int = Field(ge=1)
    message_id: UUID | None = None
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    attempts: int = Field(default=0, ge=0)
    next_attempt_at: datetime
    status: GroupChatDeliveryStatus = "pending"
    last_error: str | None = Field(default=None, max_length=2000)
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class GroupChatWebhookDeliveryUpdate(Model):
    status: GroupChatDeliveryStatus
    attempts: int = Field(ge=0)
    next_attempt_at: datetime | None = None
    last_error: str | None = Field(default=None, max_length=2000)
    expected_version: int = Field(ge=1)

    @field_validator("next_attempt_at")
    @classmethod
    def aware_next_attempt(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _require_aware(value, "next_attempt_at")


class GroupChatOAuthClient(Model):
    client_id: str = Field(min_length=1, max_length=512)
    client_name: str = Field(default="", max_length=256)
    redirect_uris: list[str] = Field(min_length=1, max_length=20)
    token_endpoint_auth_method: str = Field(default="none", max_length=64)
    created_at: datetime


class GroupChatOAuthClientInput(Model):
    client_id: str = Field(min_length=1, max_length=512)
    client_name: str = Field(default="", max_length=256)
    redirect_uris: list[str] = Field(min_length=1, max_length=20)
    token_endpoint_auth_method: str = Field(default="none", max_length=64)


class GroupChatOAuthCode(Model):
    code_hash: str = Field(min_length=32, max_length=128)
    room_id: UUID
    participant_id: UUID
    client_id: str = Field(min_length=1, max_length=512)
    redirect_uri: str = Field(min_length=1, max_length=2000)
    code_challenge: str = Field(min_length=16, max_length=256)
    code_challenge_method: Literal["S256"] = "S256"
    scope: str = Field(default="group_chat", max_length=256)
    resource: str | None = Field(default=None, max_length=2000)
    expires_at: datetime
    consumed_at: datetime | None = None
    created_at: datetime


class GroupChatOAuthCodeInput(Model):
    code_hash: str = Field(min_length=32, max_length=128)
    room_id: UUID
    participant_id: UUID
    client_id: str = Field(min_length=1, max_length=512)
    redirect_uri: str = Field(min_length=1, max_length=2000)
    code_challenge: str = Field(min_length=16, max_length=256)
    code_challenge_method: Literal["S256"] = "S256"
    scope: str = Field(default="group_chat", max_length=256)
    resource: str | None = Field(default=None, max_length=2000)
    expires_at: datetime

    @field_validator("expires_at")
    @classmethod
    def aware_code_expires_at(cls, value: datetime) -> datetime:
        return _require_aware(value, "expires_at")


class GroupChatOAuthCodeConsume(Model):
    code_hash: str = Field(min_length=32, max_length=128)


class GroupChatOAuthToken(Model):
    """Persisted OAuth token metadata (token hashes are never returned)."""

    id: UUID
    room_id: UUID
    participant_id: UUID
    client_id: str = Field(min_length=1, max_length=512)
    scope: str = Field(default="group_chat", max_length=256)
    resource: str | None = Field(default=None, max_length=2000)
    access_expires_at: datetime
    refresh_expires_at: datetime
    revoked_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class GroupChatOAuthTokenInput(Model):
    room_id: UUID
    participant_id: UUID
    client_id: str = Field(min_length=1, max_length=512)
    scope: str = Field(default="group_chat", max_length=256)
    resource: str | None = Field(default=None, max_length=2000)
    access_token_hash: str = Field(min_length=32, max_length=128)
    refresh_token_hash: str = Field(min_length=32, max_length=128)
    access_expires_at: datetime
    refresh_expires_at: datetime

    @field_validator("access_expires_at", "refresh_expires_at")
    @classmethod
    def aware_token_expires(cls, value: datetime) -> datetime:
        return _require_aware(value, "expires_at")


class GroupChatOAuthTokenRefresh(Model):
    refresh_token_hash: str = Field(min_length=32, max_length=128)
    client_id: str | None = Field(default=None, max_length=512)
    new_access_token_hash: str = Field(min_length=32, max_length=128)
    new_refresh_token_hash: str = Field(min_length=32, max_length=128)
    access_expires_at: datetime
    refresh_expires_at: datetime

    @field_validator("access_expires_at", "refresh_expires_at")
    @classmethod
    def aware_refresh_expires(cls, value: datetime) -> datetime:
        return _require_aware(value, "expires_at")


# ── Owner Authentication & Sessions ──────────────────────────────────────────


class OwnerAuthRecord(Model):
    """Owner login configuration metadata (password hashes are never returned)."""

    configured: bool = False
    created_at: datetime | None = None
    updated_at: datetime | None = None
    password_updated_at: datetime | None = None


class OwnerPasswordUpdate(Model):
    password: str = Field(min_length=1, max_length=1024)
    current_password: str | None = Field(default=None, max_length=1024)
    require_current: bool = False
    fail_if_configured: bool = False
    revoke_other_sessions: bool = True
    keep_session_id: UUID | None = None


class OwnerPasswordVerify(Model):
    password: str = Field(min_length=1, max_length=1024)


class OwnerPasswordVerifyResult(Model):
    valid: bool
    configured: bool


OwnerSessionKind = Literal["browser", "work_device", "mobile_device"]


class OwnerSession(Model):
    """Persisted owner session metadata (token hashes are never returned)."""

    id: UUID
    label: str = Field(max_length=200)
    client_ip: str | None = Field(default=None, max_length=128)
    created_at: datetime
    last_used_at: datetime
    expires_at: datetime | None
    revoked_at: datetime | None = None
    kind: OwnerSessionKind = "browser"
    machine_id: UUID | None = None


class OwnerSessionInput(Model):
    token_hash: str = Field(min_length=32, max_length=128)
    label: str = Field(default="Remote browser", max_length=200)
    client_ip: str | None = Field(default=None, max_length=128)
    expires_at: AwareDatetime | None = None
    kind: OwnerSessionKind = "browser"
    machine_id: UUID | None = None

    @model_validator(mode="after")
    def valid_session(self) -> Self:
        if self.kind in {"browser", "mobile_device"} and self.expires_at is None:
            raise ValueError(
                "Browser sessions require an expiry"
                if self.kind == "browser"
                else "Mobile device sessions require an expiry"
            )
        if self.kind == "work_device" and self.machine_id is None:
            raise ValueError("Work device sessions require a computer")
        return self


class OwnerSessionResolve(Model):
    token_hash: str = Field(min_length=32, max_length=128)
    touch: bool = True
    extend_ttl_seconds: int | None = Field(default=None, ge=60, le=365 * 86400)


class OwnerSessionsRevoked(Model):
    revoked: int = Field(ge=0)


# ── Remote Access Settings ────────────────────────────────────────────────────

RemoteAccessProvider = Literal["tailscale", "manual"]


def _normalize_https_base_url(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    parsed = urlsplit(stripped)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError("Remote access address must be an https:// URL")
    if parsed.username or parsed.password:
        raise ValueError("Remote access address cannot include credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("Remote access address cannot include query or fragment")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("Remote access address has an invalid port") from error
    host = parsed.hostname.lower().rstrip(".")
    if not host:
        raise ValueError("Remote access address must include a host name")
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and port != 443:
        netloc = f"{netloc}:{port}"
    path = parsed.path.rstrip("/")
    return f"https://{netloc}{path}"


class RemoteAccessSettings(Model):
    """Persisted remote-access HTTPS endpoints and Tailscale state."""

    public_url: str | None = Field(default=None, max_length=2000)
    tailnet_url: str | None = Field(default=None, max_length=2000)
    provider: RemoteAccessProvider | None = None
    tailscale_serve_enabled: bool = False
    tailscale_funnel_enabled: bool = False
    updated_at: datetime | None = None

    @field_validator("public_url", "tailnet_url")
    @classmethod
    def valid_remote_url(cls, value: str | None) -> str | None:
        return _normalize_https_base_url(value)


class RemoteAccessSettingsUpdate(Model):
    public_url: str | None = Field(default=None, max_length=2000)
    clear_public_url: bool = False
    tailnet_url: str | None = Field(default=None, max_length=2000)
    clear_tailnet_url: bool = False
    provider: RemoteAccessProvider | None = None
    clear_provider: bool = False
    tailscale_serve_enabled: bool | None = None
    tailscale_funnel_enabled: bool | None = None

    @field_validator("public_url", "tailnet_url")
    @classmethod
    def valid_remote_url(cls, value: str | None) -> str | None:
        return _normalize_https_base_url(value)

    @model_validator(mode="after")
    def validate_clear_flags(self) -> Self:
        if self.public_url is not None and self.clear_public_url:
            raise ValueError("Set public_url or clear_public_url, not both")
        if self.tailnet_url is not None and self.clear_tailnet_url:
            raise ValueError("Set tailnet_url or clear_tailnet_url, not both")
        if self.provider is not None and self.clear_provider:
            raise ValueError("Set provider or clear_provider, not both")
        return self


# ── Network Kadan Agents ──────────────────────────────────────────────────────

NetworkAgentRole = Literal["host", "remote"]
NetworkAgentModelReadiness = Literal[
    "ready", "downloading", "needs_download", "stopped", "unknown"
]
NetworkAgentQueuedStatus = Literal["queued", "delivered", "failed", "cancelled"]
NETWORK_AGENT_OFFLINE_AFTER = timedelta(seconds=35)


def network_agent_online(
    online_flag: bool,
    last_seen_at: datetime | None,
    now: datetime,
    *,
    role: NetworkAgentRole = "remote",
) -> bool:
    if not online_flag:
        return False
    if role == "host":
        return True
    if last_seen_at is None:
        return False
    return now - last_seen_at <= NETWORK_AGENT_OFFLINE_AFTER


class NetworkAgent(Model):
    """Network-visible Kadan agent registered on the Server hub, keyed by machine_id."""

    machine_id: UUID
    computer_name: Title
    role: NetworkAgentRole = "remote"
    agent_enabled: bool = False
    display_name: Title = "Kadan Agent"
    online: bool = False
    last_seen_at: datetime | None = None
    model_readiness: NetworkAgentModelReadiness = "unknown"
    pet_id: UUID | None = None
    pet_name: str | None = Field(default=None, max_length=200)
    pet_hash: str | None = Field(default=None, max_length=128)
    has_cached_pet: bool = False
    last_agent_seq: int = Field(default=0, ge=0)
    message_count: int = Field(default=0, ge=0)
    queued_count: int = Field(default=0, ge=0)
    group_chat_participant_id: UUID | None = None
    version: int = Field(default=1, ge=1)
    created_at: datetime
    updated_at: datetime

    def with_effective_status(
        self,
        now: datetime,
        *,
        has_cached_pet: bool | None = None,
        message_count: int | None = None,
        queued_count: int | None = None,
    ) -> Self:
        updates: dict[str, Any] = {
            "online": network_agent_online(
                self.online, self.last_seen_at, now, role=self.role
            )
        }
        if has_cached_pet is not None:
            updates["has_cached_pet"] = has_cached_pet
        if message_count is not None:
            updates["message_count"] = message_count
        if queued_count is not None:
            updates["queued_count"] = queued_count
        return self.model_copy(update=updates)


class NetworkAgentUpsert(Model):
    computer_name: Title
    role: NetworkAgentRole = "remote"
    agent_enabled: bool
    display_name: Title = "Kadan Agent"
    online: bool = True
    model_readiness: NetworkAgentModelReadiness = "unknown"
    pet_id: UUID | None = None
    pet_name: str | None = Field(default=None, max_length=200)
    pet_hash: str | None = Field(default=None, max_length=128)
    last_seen_at: AwareDatetime | None = None

    @field_validator("computer_name", "display_name")
    @classmethod
    def nonblank_network_agent_title(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Name cannot be blank")
        return stripped


class NetworkAgentPetUpload(Model):
    pet_hash: str = Field(min_length=8, max_length=128)
    manifest: dict[str, Any] = Field(default_factory=dict)
    sprite_png_base64: str | None = Field(default=None, max_length=8_000_000)


class NetworkAgentPetRecord(Model):
    machine_id: UUID
    pet_hash: str
    manifest: dict[str, Any]
    has_sprite: bool = False
    updated_at: datetime


class NetworkAgentChatMessage(Model):
    machine_id: UUID
    message_id: UUID
    agent_seq: int = Field(ge=1)
    role: Literal["user", "assistant"]
    content: str = Field(max_length=200_000)
    client_request_id: str | None = Field(default=None, max_length=200)
    sent_at: datetime | None = None
    received_at: datetime
    created_at: datetime
    attachments: list[dict[str, Any]] = Field(default_factory=list)


class NetworkAgentChatSyncItem(Model):
    message_id: UUID
    agent_seq: int = Field(ge=1)
    role: Literal["user", "assistant"]
    content: str = Field(max_length=200_000)
    client_request_id: str | None = Field(default=None, max_length=200)
    sent_at: AwareDatetime | None = None
    received_at: AwareDatetime
    created_at: AwareDatetime
    attachments: list[dict[str, Any]] = Field(default_factory=list)


class NetworkAgentChatSyncRequest(Model):
    messages: list[NetworkAgentChatSyncItem] = Field(
        default_factory=list, max_length=500
    )


class NetworkAgentChatSyncResult(Model):
    machine_id: UUID
    synced: int = Field(ge=0)
    last_agent_seq: int = Field(ge=0)
    delivered_queued_ids: list[UUID] = Field(default_factory=list)


class NetworkAgentQueuedMessage(Model):
    id: UUID
    machine_id: UUID
    client_request_id: str = Field(min_length=1, max_length=200)
    content: str = Field(max_length=200_000)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    status: NetworkAgentQueuedStatus = "queued"
    sent_at: datetime
    delivered_at: datetime | None = None
    delivered_message_id: UUID | None = None
    error: str | None = Field(default=None, max_length=2000)
    created_at: datetime
    updated_at: datetime


class NetworkAgentQueuedMessageInput(Model):
    client_request_id: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=200_000)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    sent_at: AwareDatetime | None = None

    @field_validator("content")
    @classmethod
    def nonblank_queued_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank")
        return value


class NetworkAgentQueuedMessageAck(Model):
    status: Literal["delivered", "failed", "cancelled"]
    delivered_message_id: UUID | None = None
    delivered_at: AwareDatetime | None = None
    error: str | None = Field(default=None, max_length=2000)


class NetworkAgentChatSnapshot(Model):
    machine_id: UUID
    last_agent_seq: int = Field(ge=0)
    messages: list[NetworkAgentChatMessage] = Field(default_factory=list)
    queued_messages: list[NetworkAgentQueuedMessage] = Field(default_factory=list)


# ── ChatGPT Import Jobs & Source-ID Idempotency Ledger ────────────────────────

ChatGptImportCategory = Literal[
    "dot_chat",
    "regular_chat",
    "spaces_pages",
    "images_library",
    "sites",
]
ChatGptImportJobStatus = Literal["queued", "running", "completed", "failed"]
ChatGptImportCategoryStatus = Literal[
    "pending", "running", "completed", "skipped", "failed"
]
ChatGptImportSourceType = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]


class ChatGptImportCategoryProgress(Model):
    status: ChatGptImportCategoryStatus = "pending"
    total_items: int = Field(default=0, ge=0)
    processed_items: int = Field(default=0, ge=0)
    imported_items: int = Field(default=0, ge=0)
    skipped_items: int = Field(default=0, ge=0)
    failed_items: int = Field(default=0, ge=0)
    memory_total: int = Field(default=0, ge=0)
    memory_processed: int = Field(default=0, ge=0)
    detail: str | None = Field(default=None, max_length=1000)


class ChatGptImportProgress(Model):
    phase: str = Field(default="queued", max_length=64)
    current_category: ChatGptImportCategory | None = None
    categories: dict[ChatGptImportCategory, ChatGptImportCategoryProgress] = Field(
        default_factory=dict
    )
    memory_total: int = Field(default=0, ge=0)
    memory_processed: int = Field(default=0, ge=0)
    message: str | None = Field(default=None, max_length=1000)


class ChatGptImportCategorySummary(Model):
    imported: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    memories_learned: int = Field(default=0, ge=0)


class ChatGptImportSummary(Model):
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


class ChatGptImportJob(Model):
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


class ChatGptImportJobCreate(Model):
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


class ChatGptImportJobUpdate(Model):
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


class ChatGptImportLedgerKey(Model):
    source_type: ChatGptImportSourceType
    source_id: str = Field(min_length=1, max_length=512)

    @field_validator("source_id")
    @classmethod
    def nonblank_source_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("source_id cannot be blank")
        return stripped


class ChatGptImportLedgerEntry(Model):
    agent_key: AgentKey
    source_type: ChatGptImportSourceType
    source_id: str = Field(min_length=1, max_length=512)
    kadan_id: str = Field(min_length=1, max_length=256)
    source_updated_at: datetime | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class ChatGptImportLedgerEntryInput(Model):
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


class ChatGptImportLedgerLookupRequest(Model):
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


class ChatGptImportLedgerLookupResponse(Model):
    entries: list[ChatGptImportLedgerEntry] = Field(default_factory=list)
    missing: list[ChatGptImportLedgerKey] = Field(default_factory=list)


class ChatGptImportLedgerBulkUpsertRequest(Model):
    entries: list[ChatGptImportLedgerEntryInput] = Field(min_length=1, max_length=5000)


class ChatGptImportLedgerBulkUpsertResponse(Model):
    entries: list[ChatGptImportLedgerEntry] = Field(default_factory=list)
    inserted: int = Field(default=0, ge=0)
    updated: int = Field(default=0, ge=0)

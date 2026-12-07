import json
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


# ── Sleep & Dreaming (v1) ────────────────────────────────────────────────────

LOCAL_TRAINABLE_HARNESSES: frozenset[str] = frozenset({"kadan", "inkling"})
DEFAULT_DREAM_DATASET_RETENTION_CAP = 500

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

DREAM_DOMAIN_CATEGORIES: dict[str, frozenset[str]] = {
    "cognitive": frozenset({"efficient_reasoning", "web_synthesis", "anchor"}),
    "chat": frozenset(
        {
            "correction_replay",
            "conversation_variation",
            "in_character_wildcard",
            "domain_fluency",
            "anchor",
        }
    ),
    "harness": frozenset(
        {
            "harness_correction",
            "harness_tool_efficiency",
            "domain_fluency",
            "anchor",
        }
    ),
}
WORK_PROMPT_ORIGINS: frozenset[str] = frozenset({"local_work", "user_work_replay"})


def _normalize_dream_messages_json(value: Any) -> str:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("messages_json cannot be blank")
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as error:
            raise ValueError(f"messages_json must be valid JSON: {error.msg}") from None
    elif isinstance(value, list):
        parsed = value
    else:
        raise TypeError("messages_json must be a JSON string or list of messages")

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("messages_json must be a non-empty JSON array of messages")
    for idx, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            raise TypeError(f"messages_json[{idx}] must be an object")
        role = entry.get("role")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"messages_json[{idx}].role must be a non-empty string")
    serialized = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) > 200_000:
        raise ValueError("messages_json exceeds maximum length (200000 characters)")
    return serialized


def _validate_dream_dataset_guardrails(
    *,
    domain: str,
    category: str,
    weight_variant: str,
    source_harness_id: str | None,
    prompt_origin: str,
    source_work_thread_id: UUID | None,
    source_message_ids: list[UUID],
    source_memory_ids: list[UUID],
) -> None:
    allowed_categories = DREAM_DOMAIN_CATEGORIES.get(domain, frozenset())
    if category not in allowed_categories:
        raise ValueError(
            f"Category '{category}' is not valid for dream dataset domain '{domain}'"
        )

    if domain in {"cognitive", "harness"} and weight_variant != "base":
        raise ValueError(
            f"Dream dataset domain '{domain}' requires weight_variant='base'"
        )

    if (
        source_harness_id is not None
        and source_harness_id not in LOCAL_TRAINABLE_HARNESSES
    ):
        raise ValueError(
            f"Harness '{source_harness_id}' is not in LOCAL_TRAINABLE_HARNESSES; "
            "external harness transcripts cannot enter any Dream Dataset"
        )

    is_work_sourced = (
        prompt_origin in WORK_PROMPT_ORIGINS or source_work_thread_id is not None
    )
    if (domain == "harness" or is_work_sourced) and (
        source_harness_id is None or source_harness_id not in LOCAL_TRAINABLE_HARNESSES
    ):
        raise ValueError(
            "Work-sourced and harness Dream Dataset items require a local "
            f"trainable source_harness_id ({sorted(LOCAL_TRAINABLE_HARNESSES)})"
        )

    if domain == "cognitive":
        if source_memory_ids:
            raise ValueError(
                "domain='cognitive' cannot reference private source_memory_ids"
            )
        if source_message_ids:
            raise ValueError(
                "domain='cognitive' cannot reference private chat source_message_ids"
            )
        if prompt_origin == "chat":
            raise ValueError("domain='cognitive' cannot use prompt_origin='chat'")


class AgentDreamSettings(Model):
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
    def aware_required_timestamps(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Dream settings timestamp")
        assert result is not None
        return result.astimezone(UTC)

    @field_validator("deferred_until", "woken_early_until")
    @classmethod
    def aware_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        result = _require_aware(value, "Dream settings timestamp")
        return result.astimezone(UTC) if result is not None else None

    @model_validator(mode="after")
    def distinct_sleep_and_wake(self) -> Self:
        if self.sleep_time == self.wake_time:
            raise ValueError("sleep_time and wake_time must be different")
        return self


class AgentDreamSettingsUpdate(Model):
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
    def aware_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        result = _require_aware(value, "Dream settings timestamp")
        return result.astimezone(UTC) if result is not None else None


class AgentDreamRunCreate(Model):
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

    @field_validator("sleep_window_start", "sleep_window_end")
    @classmethod
    def aware_window(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Sleep window timestamp")
        assert result is not None
        return result.astimezone(UTC)

    @field_validator("skip_reason")
    @classmethod
    def normalize_skip_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("skip_reason cannot be blank")
        return stripped

    @model_validator(mode="after")
    def valid_initial_state(self) -> Self:
        if self.sleep_window_end <= self.sleep_window_start:
            raise ValueError("sleep_window_end must be after sleep_window_start")
        if self.status == "running":
            if self.worker_id is None:
                raise ValueError("Running dream runs require worker_id")
            if self.current_stage is None:
                self.current_stage = "day_review"
            if self.skip_reason is not None:
                raise ValueError("Running dream runs cannot set skip_reason")
        elif self.status == "skipped":
            if self.skip_reason is None:
                raise ValueError("Skipped dream runs require skip_reason")
            if self.worker_id is not None or self.runner_id is not None:
                raise ValueError("Skipped dream runs cannot retain worker ownership")
            self.current_stage = None
        else:
            if self.worker_id is not None or self.runner_id is not None:
                raise ValueError("Paused dream runs cannot retain worker ownership")
        return self


class AgentDreamRunClaim(Model):
    worker_id: UUID
    lease_seconds: int = Field(default=60, ge=5, le=300, strict=True)
    runner_id: AgentKey | None = None
    expected_version: int | None = Field(default=None, ge=1)


class AgentDreamRunUpdate(Model):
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

    @field_validator("lease_expires_at")
    @classmethod
    def aware_lease(cls, value: datetime | None) -> datetime | None:
        result = _require_aware(value, "Dream run lease expiry")
        return result.astimezone(UTC) if result is not None else None

    @field_validator("skip_reason")
    @classmethod
    def normalize_skip_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("skip_reason cannot be blank")
        return stripped


class AgentDreamRunInterrupt(Model):
    reason: str | None = Field(default=None, max_length=500)
    journal_summary: str | None = Field(default=None, max_length=16000)


class AgentDreamRun(Model):
    id: UUID
    agent_key: AgentKey
    sleep_window_start: datetime
    sleep_window_end: datetime
    status: DreamRunStatus = "running"
    current_stage: DreamStage | None = "day_review"
    stage_checkpoint: dict[str, JsonValue] = Field(default_factory=dict)
    journal_summary: str | None = Field(default=None, max_length=16000)
    journal_highlights: dict[str, JsonValue] = Field(default_factory=dict)
    skip_reason: str | None = Field(default=None, max_length=500)
    error: str | None = Field(default=None, max_length=10000)
    runner_id: AgentKey | None = None
    worker_id: UUID | None = None
    lease_expires_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime

    @field_validator(
        "sleep_window_start",
        "sleep_window_end",
        "created_at",
        "updated_at",
    )
    @classmethod
    def aware_required_timestamps(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Dream run timestamp")
        assert result is not None
        return result.astimezone(UTC)

    @field_validator("lease_expires_at", "started_at", "finished_at")
    @classmethod
    def aware_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        result = _require_aware(value, "Dream run timestamp")
        return result.astimezone(UTC) if result is not None else None

    @model_validator(mode="after")
    def valid_lease_and_window(self) -> Self:
        if self.sleep_window_end <= self.sleep_window_start:
            raise ValueError("sleep_window_end must be after sleep_window_start")
        if self.status == "running":
            if self.worker_id is None or self.lease_expires_at is None:
                raise ValueError(
                    "Running dream runs require worker_id and lease_expires_at"
                )
        elif (
            self.runner_id is not None
            or self.worker_id is not None
            or self.lease_expires_at is not None
        ):
            raise ValueError(
                "Only running dream runs can retain worker ownership or a lease"
            )
        return self


class AgentDreamRunPage(Model):
    items: list[AgentDreamRun]
    total: int = Field(ge=0)
    has_more: bool = False
    next_cursor: str | None = None


class AgentDreamDatasetItemCreate(Model):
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

    @field_validator("messages_json", mode="before")
    @classmethod
    def valid_messages_json(cls, value: Any) -> str:
        return _normalize_dream_messages_json(value)

    @field_validator("source_harness_id")
    @classmethod
    def normalize_source_harness_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("source_harness_id cannot be blank")
        return stripped

    @field_validator("source_message_ids", "source_memory_ids")
    @classmethod
    def dedupe_source_ids(cls, value: list[UUID]) -> list[UUID]:
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def enforce_guardrails(self) -> Self:
        _validate_dream_dataset_guardrails(
            domain=self.domain,
            category=self.category,
            weight_variant=self.weight_variant,
            source_harness_id=self.source_harness_id,
            prompt_origin=self.prompt_origin,
            source_work_thread_id=self.source_work_thread_id,
            source_message_ids=self.source_message_ids,
            source_memory_ids=self.source_memory_ids,
        )
        return self


class AgentDreamDatasetItem(Model):
    id: UUID
    agent_key: AgentKey
    domain: DreamDomain
    category: DreamDatasetCategory
    messages_json: str
    quality_score: float = Field(ge=0.0, le=1.0)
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
    created_at: datetime
    active: bool = True

    @field_validator("messages_json", mode="before")
    @classmethod
    def valid_messages_json(cls, value: Any) -> str:
        return _normalize_dream_messages_json(value)

    @field_validator("source_harness_id")
    @classmethod
    def normalize_source_harness_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("source_harness_id cannot be blank")
        return stripped

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Dream dataset timestamp")
        assert result is not None
        return result.astimezone(UTC)

    @model_validator(mode="after")
    def enforce_guardrails(self) -> Self:
        _validate_dream_dataset_guardrails(
            domain=self.domain,
            category=self.category,
            weight_variant=self.weight_variant,
            source_harness_id=self.source_harness_id,
            prompt_origin=self.prompt_origin,
            source_work_thread_id=self.source_work_thread_id,
            source_message_ids=self.source_message_ids,
            source_memory_ids=self.source_memory_ids,
        )
        return self


class AgentDreamDatasetPage(Model):
    items: list[AgentDreamDatasetItem]
    total: int = Field(ge=0)
    has_more: bool = False
    next_cursor: str | None = None
    counts_by_domain: dict[DreamDomain, int] = Field(default_factory=dict)


class AgentDreamDatasetPurgeInput(Model):
    memory_ids: list[UUID] = Field(default_factory=list, max_length=500)
    message_ids: list[UUID] = Field(default_factory=list, max_length=500)
    work_thread_ids: list[UUID] = Field(default_factory=list, max_length=500)


class AgentDreamDatasetPurgeResult(Model):
    purged_count: int = Field(ge=0)
    rebuilt_domains: list[Literal["chat", "harness"]] = Field(default_factory=list)


# ── Deep Dreaming v2 Adapters & Staged Training ─────────────────────────────

AdapterKind = Literal["lora", "residual_ffn", "bundle"]
AdapterQuant = Literal["iq4-nl", "q8-0"]
AdapterHiddenDim = Literal[128, 256]
AdapterStagingStatus = Literal[
    "idle", "running", "paused", "preempted", "ready_for_judge", "failed"
]
AdapterResetScope = Literal["cognitive", "chat", "harness", "all"]
DEFAULT_ADAPTER_SNAPSHOT_RETENTION = 7


def _validate_adapter_domain_rules(
    *,
    domain: DreamDomain,
    adapter_kind: AdapterKind,
    weight_variant: DreamWeightVariant,
    rank: int,
    hidden_dim: int | None,
    parent_cognitive_adapter_id: UUID | None,
) -> None:
    if domain == "cognitive":
        if adapter_kind != "lora" or hidden_dim is not None:
            raise ValueError(
                "domain='cognitive' uses dense LoRA only (hidden_dim must be omitted)"
            )
        if weight_variant != "base":
            raise ValueError("domain='cognitive' requires weight_variant='base'")
        if parent_cognitive_adapter_id is not None:
            raise ValueError(
                "domain='cognitive' cannot reference parent_cognitive_adapter_id"
            )
    elif domain == "harness" and weight_variant != "base":
        raise ValueError("domain='harness' requires weight_variant='base'")

    if adapter_kind in ("lora", "bundle") and rank <= 0:
        raise ValueError(f"adapter_kind='{adapter_kind}' requires rank >= 1")
    if adapter_kind == "lora" and hidden_dim is not None:
        raise ValueError("adapter_kind='lora' cannot specify hidden_dim")
    if adapter_kind in ("residual_ffn", "bundle") and hidden_dim is None:
        raise ValueError(
            f"adapter_kind='{adapter_kind}' requires hidden_dim (128 or 256)"
        )


class AgentLoraAdapterCreate(Model):
    id: UUID | None = None
    domain: DreamDomain
    adapter_kind: AdapterKind
    dream_run_id: UUID | None = None
    base_model_id: str = Field(min_length=1, max_length=160)
    weight_variant: DreamWeightVariant
    quant: AdapterQuant = "iq4-nl"
    rank: int = Field(default=16, ge=0, le=64)
    hidden_dim: AdapterHiddenDim | None = None
    parent_cognitive_adapter_id: UUID | None = None
    dataset_fingerprint: str = Field(min_length=1, max_length=256)
    judge_gate_passed: bool = False
    judge_metrics_json: dict[str, JsonValue] = Field(default_factory=dict)
    asset_path: str = Field(min_length=1, max_length=1024)
    promote: bool = False

    @model_validator(mode="after")
    def validate_domain_rules(self) -> Self:
        _validate_adapter_domain_rules(
            domain=self.domain,
            adapter_kind=self.adapter_kind,
            weight_variant=self.weight_variant,
            rank=self.rank,
            hidden_dim=self.hidden_dim,
            parent_cognitive_adapter_id=self.parent_cognitive_adapter_id,
        )
        return self


class AgentLoraAdapter(Model):
    id: UUID
    agent_key: AgentKey
    domain: DreamDomain
    adapter_kind: AdapterKind
    dream_run_id: UUID | None = None
    base_model_id: str = Field(min_length=1, max_length=160)
    weight_variant: DreamWeightVariant
    quant: AdapterQuant = "iq4-nl"
    rank: int = Field(default=16, ge=0, le=64)
    hidden_dim: AdapterHiddenDim | None = None
    parent_cognitive_adapter_id: UUID | None = None
    dataset_fingerprint: str = Field(min_length=1, max_length=256)
    judge_gate_passed: bool = False
    judge_metrics_json: dict[str, JsonValue] = Field(default_factory=dict)
    active: bool = False
    asset_path: str = Field(min_length=1, max_length=1024)
    promoted_at: datetime | None = None
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def aware_created_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Adapter timestamp")
        assert result is not None
        return result.astimezone(UTC)

    @field_validator("promoted_at")
    @classmethod
    def aware_promoted_at(cls, value: datetime | None) -> datetime | None:
        result = _require_aware(value, "Adapter timestamp")
        return result.astimezone(UTC) if result is not None else None


class AgentAdapterStagingUpsert(Model):
    adapter_id: UUID | None = None
    adapter_kind: AdapterKind
    base_model_id: str = Field(min_length=1, max_length=160)
    weight_variant: DreamWeightVariant
    quant: AdapterQuant = "iq4-nl"
    rank: int = Field(default=16, ge=0, le=64)
    hidden_dim: AdapterHiddenDim | None = None
    parent_cognitive_adapter_id: UUID | None = None
    staging_checkpoint_path: str = Field(min_length=1, max_length=1024)
    staging_adapter_path: str = Field(min_length=1, max_length=1024)
    completed_steps: int = Field(default=0, ge=0)
    total_steps: int = Field(default=100, ge=1)
    dataset_fingerprint: str = Field(min_length=1, max_length=256)
    status: AdapterStagingStatus = "idle"
    mean_loss: float | None = None
    last_error: str | None = Field(default=None, max_length=2000)


class AgentAdapterStaging(Model):
    agent_key: AgentKey
    domain: DreamDomain
    adapter_id: UUID | None = None
    adapter_kind: AdapterKind
    base_model_id: str = Field(min_length=1, max_length=160)
    weight_variant: DreamWeightVariant
    quant: AdapterQuant = "iq4-nl"
    rank: int = Field(default=16, ge=0, le=64)
    hidden_dim: AdapterHiddenDim | None = None
    parent_cognitive_adapter_id: UUID | None = None
    staging_checkpoint_path: str = Field(min_length=1, max_length=1024)
    staging_adapter_path: str = Field(min_length=1, max_length=1024)
    completed_steps: int = Field(default=0, ge=0)
    total_steps: int = Field(default=100, ge=1)
    dataset_fingerprint: str = Field(min_length=1, max_length=256)
    status: AdapterStagingStatus = "idle"
    mean_loss: float | None = None
    last_error: str | None = Field(default=None, max_length=2000)
    updated_at: datetime

    @field_validator("updated_at")
    @classmethod
    def aware_updated_at(cls, value: datetime) -> datetime:
        result = _require_aware(value, "Adapter staging timestamp")
        assert result is not None
        return result.astimezone(UTC)

    @model_validator(mode="after")
    def validate_domain_rules(self) -> Self:
        _validate_adapter_domain_rules(
            domain=self.domain,
            adapter_kind=self.adapter_kind,
            weight_variant=self.weight_variant,
            rank=self.rank,
            hidden_dim=self.hidden_dim,
            parent_cognitive_adapter_id=self.parent_cognitive_adapter_id,
        )
        return self


class AgentLoraAdapterList(Model):
    items: list[AgentLoraAdapter] = Field(default_factory=list)
    active_by_domain: dict[DreamDomain, AgentLoraAdapter | None] = Field(
        default_factory=lambda: {"cognitive": None, "chat": None, "harness": None}
    )
    staging_by_domain: dict[DreamDomain, AgentAdapterStaging | None] = Field(
        default_factory=lambda: {"cognitive": None, "chat": None, "harness": None}
    )


class AgentAdapterPromoteInput(Model):
    judge_gate_passed: bool = True
    judge_metrics_json: dict[str, JsonValue] = Field(default_factory=dict)


class AgentAdapterRollbackInput(Model):
    domain: DreamDomain
    target_adapter_id: UUID | None = None


class AgentAdapterRollbackResult(Model):
    domain: DreamDomain
    previous_active_id: UUID | None = None
    active_adapter: AgentLoraAdapter | None = None
    cascaded_rebuild_domains: list[DreamDomain] = Field(default_factory=list)


class AgentAdapterResetInput(Model):
    scope: AdapterResetScope


class AgentAdapterResetResult(Model):
    scope: AdapterResetScope
    cleared_domains: list[DreamDomain] = Field(default_factory=list)
    deleted_adapter_count: int = Field(default=0, ge=0)
    cleared_staging_count: int = Field(default=0, ge=0)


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
    dream_settings: AgentDreamSettings | None = None
    agent_dream_runs: list[AgentDreamRun] = Field(default_factory=list)
    agent_dream_dataset: list[AgentDreamDatasetItem] = Field(default_factory=list)
    agent_lora_adapters: list[AgentLoraAdapter] = Field(default_factory=list)
    agent_adapter_staging: list[AgentAdapterStaging] = Field(default_factory=list)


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

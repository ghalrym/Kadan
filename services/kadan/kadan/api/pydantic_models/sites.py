"""Pydantic models for Kadan Sites management, sessions, and per-site state."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from .resources import AgentKey, Title

SiteSlug = Annotated[str, Field(pattern=r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")]
SiteSource = Literal["agent", "work", "import", "manual"]

SITE_STATE_MAX_KEY_LENGTH = 128


class SiteModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SiteFileInput(SiteModel):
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


class SiteFileEntry(BaseModel):
    path: str
    size_bytes: int = Field(ge=0)
    sha256: str
    media_type: str


class SiteVersion(BaseModel):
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


class Site(BaseModel):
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


class SiteCreate(SiteModel):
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


class DirectSiteCreate(SiteCreate):
    agent_key: AgentKey = "kadan"


class SiteUpdate(SiteModel):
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


class SiteVersionCreate(SiteModel):
    summary: str = Field(default="", max_length=2000)
    entry_file: str = Field(default="index.html", min_length=1, max_length=512)
    source: SiteSource = "agent"
    files: list[SiteFileInput] = Field(min_length=1)
    activate: bool = True


class SiteRollback(SiteModel):
    version_id: UUID | None = None
    version_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def require_single_target(self) -> Self:
        if (self.version_id is None) == (self.version_number is None):
            raise ValueError("Provide exactly one of 'version_id' or 'version_number'")
        return self


class SiteSessionRequest(SiteModel):
    version_id: UUID | None = None
    ttl_seconds: int | None = Field(default=None, ge=60, le=1800)


class SiteSessionResponse(BaseModel):
    token: str
    site_id: UUID
    slug: SiteSlug
    version_id: UUID | None = None
    expires_at: datetime
    expires_in: int = Field(ge=1)
    content_url: str
    shell_url: str


class SiteStateItem(BaseModel):
    key: str = Field(min_length=1, max_length=SITE_STATE_MAX_KEY_LENGTH)
    value: JsonValue
    size_bytes: int = Field(ge=0)
    updated_at: datetime


class SiteStateEntry(SiteStateItem):
    site_id: UUID
    revision: int = Field(ge=0)


class SiteStateSnapshot(BaseModel):
    site_id: UUID
    revision: int = Field(ge=0)
    updated_at: datetime | None = None
    values: dict[str, JsonValue] = Field(default_factory=dict)
    entries: list[SiteStateItem] = Field(default_factory=list)
    key_count: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)


class SiteStatePut(SiteModel):
    values: dict[str, JsonValue] = Field(default_factory=dict)
    expected_revision: int | None = Field(default=None, ge=0)


class SiteStateKeyPut(SiteModel):
    value: JsonValue
    expected_revision: int | None = Field(default=None, ge=0)


class SiteStatePatch(SiteModel):
    values: dict[str, JsonValue] = Field(default_factory=dict)
    delete_keys: list[str] = Field(default_factory=list)
    expected_revision: int | None = Field(default=None, ge=0)


class SiteStateKeyDeleteResult(BaseModel):
    site_id: UUID
    key: str
    deleted: bool
    revision: int = Field(ge=0)
    updated_at: datetime | None = None

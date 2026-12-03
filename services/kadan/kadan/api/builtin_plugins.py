"""Built-in Kadan plugins (starting with Images) with durable toggle state and Hikari readiness."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import ServiceError

if TYPE_CHECKING:
    from .services import LocalServices


@dataclass(frozen=True)
class BuiltinPluginToolSpec:
    name: str
    description: str
    read_only: bool = False
    idempotent: bool = False


@dataclass(frozen=True)
class BuiltinPluginSpec:
    slug: str
    name: str
    description: str
    model_requirement: str | None
    default_enabled: bool
    hikari_capability: str | None
    job_kind: str
    job_label: str
    supports_wake: bool
    ends_run_on_submit: bool
    hide_during_own_wake: bool
    silent_on_user_cancel: bool
    submit_tools: tuple[str, ...]
    tools: tuple[BuiltinPluginToolSpec, ...]


IMAGES_PLUGIN_SPEC = BuiltinPluginSpec(
    slug="images",
    name="Images",
    description=(
        "Let your agent create images in chat and routines. Images run in the "
        "background and wake your agent automatically when ready."
    ),
    model_requirement=(
        "You must have the Images model downloaded in Settings › AI models "
        "to use this plugin."
    ),
    default_enabled=False,
    hikari_capability="image",
    job_kind="image",
    job_label="image",
    supports_wake=True,
    ends_run_on_submit=True,
    hide_during_own_wake=True,
    silent_on_user_cancel=True,
    submit_tools=("generate_image",),
    tools=(
        BuiltinPluginToolSpec(
            name="generate_image",
            description="Start background image generation and wake the agent on completion.",
            read_only=False,
            idempotent=False,
        ),
        BuiltinPluginToolSpec(
            name="read_task_status",
            description="Check status of recorded background generation work in this conversation.",
            read_only=True,
            idempotent=True,
        ),
    ),
)

BUILTIN_PLUGINS: tuple[BuiltinPluginSpec, ...] = (IMAGES_PLUGIN_SPEC,)
BUILTIN_PLUGINS_BY_SLUG: dict[str, BuiltinPluginSpec] = {
    spec.slug: spec for spec in BUILTIN_PLUGINS
}


class BuiltinPluginStateRecord(BaseModel):
    slug: str
    enabled: bool = False
    config: dict[str, Any] = Field(default_factory=dict)
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class BuiltinPluginToolPublic(BaseModel):
    name: str
    description: str
    read_only: bool = False
    idempotent: bool = False


class BuiltinPluginPublic(BaseModel):
    slug: str
    name: str
    description: str
    model_requirement: str | None = None
    enabled: bool
    supports_wake: bool = True
    model_state: Literal[
        "ready", "downloading", "model_required", "unavailable", "not_applicable"
    ] = "not_applicable"
    model_download_state: str | None = None
    model_message: str | None = None
    tools: list[BuiltinPluginToolPublic] = Field(default_factory=list)
    version: int | None = None
    updated_at: datetime | None = None


class BuiltinPluginPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    expected_version: int | None = Field(default=None, ge=1)


class BuiltinPluginClient:
    """Manages durable built-in plugin toggle state in Tsuchi and live Hikari readiness."""

    def __init__(self, services: LocalServices):
        self.services = services

    async def _persisted_states(self) -> dict[str, BuiltinPluginStateRecord]:
        try:
            raw = await self.services.json_request(
                "Tsuchi", "GET", "/api/builtin-plugins"
            )
        except ServiceError as error:
            if error.status == 404:
                return {}
            raise
        if not isinstance(raw, list):
            return {}
        out: dict[str, BuiltinPluginStateRecord] = {}
        for item in raw:
            record = BuiltinPluginStateRecord.model_validate(item)
            out[record.slug] = record
        return out

    async def _readiness_for(
        self, spec: BuiltinPluginSpec
    ) -> tuple[
        Literal[
            "ready", "downloading", "model_required", "unavailable", "not_applicable"
        ],
        str | None,
        str | None,
    ]:
        if spec.hikari_capability is None:
            return "not_applicable", None, None
        if spec.hikari_capability == "image":
            status = await self.services.image_inference_status()
            if status.state == "ready":
                return "ready", status.download_state, status.message
            if status.download_state == "downloading":
                return "downloading", status.download_state, status.message
            if status.state == "model_required":
                return "model_required", status.download_state, status.message
            return "unavailable", status.download_state, status.message
        return "unavailable", None, None

    async def list_plugins(
        self, *, include_readiness: bool = True
    ) -> list[BuiltinPluginPublic]:
        persisted = await self._persisted_states()
        results: list[BuiltinPluginPublic] = []
        for spec in BUILTIN_PLUGINS:
            saved = persisted.get(spec.slug)
            enabled = saved.enabled if saved is not None else spec.default_enabled
            if include_readiness:
                model_state, download_state, message = await self._readiness_for(spec)
            else:
                model_state, download_state, message = "not_applicable", None, None
            results.append(
                BuiltinPluginPublic(
                    slug=spec.slug,
                    name=spec.name,
                    description=spec.description,
                    model_requirement=spec.model_requirement,
                    enabled=enabled,
                    supports_wake=spec.supports_wake,
                    model_state=model_state,
                    model_download_state=download_state,
                    model_message=message,
                    tools=[
                        BuiltinPluginToolPublic(
                            name=t.name,
                            description=t.description,
                            read_only=t.read_only,
                            idempotent=t.idempotent,
                        )
                        for t in spec.tools
                    ],
                    version=saved.version if saved is not None else None,
                    updated_at=saved.updated_at if saved is not None else None,
                )
            )
        return results

    async def enabled_slugs(self) -> set[str]:
        persisted = await self._persisted_states()
        enabled: set[str] = set()
        for spec in BUILTIN_PLUGINS:
            saved = persisted.get(spec.slug)
            if saved is not None:
                if saved.enabled:
                    enabled.add(spec.slug)
            elif spec.default_enabled:
                enabled.add(spec.slug)
        return enabled

    async def is_enabled(self, slug: str) -> bool:
        return slug in await self.enabled_slugs()

    async def update_plugin(
        self, slug: str, patch: BuiltinPluginPatch
    ) -> BuiltinPluginPublic:
        spec = BUILTIN_PLUGINS_BY_SLUG.get(slug)
        if spec is None:
            raise ServiceError("Built-in plugin not found.", 404, "not_found")
        payload: dict[str, Any] = {"enabled": patch.enabled, "config": {}}
        if patch.expected_version is not None:
            payload["expected_version"] = patch.expected_version
        raw = await self.services.json_request(
            "Tsuchi", "PUT", f"/api/builtin-plugins/{slug}", json=payload
        )
        saved = BuiltinPluginStateRecord.model_validate(raw)
        model_state, download_state, message = await self._readiness_for(spec)
        return BuiltinPluginPublic(
            slug=spec.slug,
            name=spec.name,
            description=spec.description,
            model_requirement=spec.model_requirement,
            enabled=saved.enabled,
            supports_wake=spec.supports_wake,
            model_state=model_state,
            model_download_state=download_state,
            model_message=message,
            tools=[
                BuiltinPluginToolPublic(
                    name=t.name,
                    description=t.description,
                    read_only=t.read_only,
                    idempotent=t.idempotent,
                )
                for t in spec.tools
            ],
            version=saved.version,
            updated_at=saved.updated_at,
        )

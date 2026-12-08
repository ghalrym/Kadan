"""Tsuchi client for Kadan Sites, version bundles, and per-site state."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from uuid import UUID

import httpx
from pydantic import ValidationError

from .config import ServiceError
from .pydantic_models.sites import (
    Site,
    SiteCreate,
    SiteFileEntry,
    SiteRollback,
    SiteStateEntry,
    SiteStateKeyDeleteResult,
    SiteStateKeyPut,
    SiteStatePatch,
    SiteStatePut,
    SiteStateSnapshot,
    SiteUpdate,
    SiteVersion,
    SiteVersionCreate,
    SiteVersionDetail,
)

if TYPE_CHECKING:
    from .services import LocalServices


def _quote_path_segments(rel_path: str) -> str:
    return "/".join(quote(segment, safe="") for segment in rel_path.split("/"))


def _quote_segment(segment: str) -> str:
    return quote(segment, safe="")


class SitesClient:
    def __init__(self, services: LocalServices):
        self.services = services

    @staticmethod
    def _base(agent_key: str | None = None) -> str:
        if agent_key is not None:
            return f"/api/agents/{_quote_segment(agent_key)}/sites"
        return "/api/sites"

    @staticmethod
    def _parse(model_cls, value: Any, label: str):
        try:
            return model_cls.model_validate(value)
        except ValidationError as error:
            raise ServiceError(
                f"Tsuchi returned an invalid {label}.", 502, "invalid_response"
            ) from error

    @staticmethod
    def _parse_list(model_cls, value: Any, label: str) -> list:
        if not isinstance(value, list):
            raise ServiceError(
                f"Tsuchi returned an invalid {label} list.", 502, "invalid_response"
            )
        return [SitesClient._parse(model_cls, item, label) for item in value]

    # ── Site metadata & lifecycle ────────────────────────────────────────────

    async def list_sites(
        self, agent_key: str | None = None, *, q: str = ""
    ) -> list[Site]:
        params: dict[str, Any] = {}
        if q:
            params["q"] = q
        if agent_key is not None:
            raw = await self.services.json_request(
                "Tsuchi",
                "GET",
                self._base(agent_key),
                params=params or None,
            )
        else:
            raw = await self.services.json_request(
                "Tsuchi",
                "GET",
                "/api/sites",
                params=params or None,
            )
        return self._parse_list(Site, raw, "site")

    async def create_site(self, agent_key: str, value: SiteCreate) -> Site:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self._base(agent_key),
            json=value.model_dump(mode="json", exclude_none=True),
            timeout=60,
        )
        return self._parse(Site, raw, "site")

    async def get_site(self, site_id: UUID, *, agent_key: str | None = None) -> Site:
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"{self._base(agent_key)}/{site_id}",
        )
        return self._parse(Site, raw, "site")

    async def get_site_by_slug(
        self, slug: str, *, agent_key: str | None = None
    ) -> Site:
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"{self._base(agent_key)}/by-slug/{_quote_segment(slug)}",
        )
        return self._parse(Site, raw, "site")

    async def update_site(
        self, site_id: UUID, value: SiteUpdate, *, agent_key: str | None = None
    ) -> Site:
        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"{self._base(agent_key)}/{site_id}",
            json=value.model_dump(mode="json", exclude_unset=True),
        )
        return self._parse(Site, raw, "site")

    async def delete_site(self, site_id: UUID, *, agent_key: str | None = None) -> None:
        await self.services.json_request(
            "Tsuchi",
            "DELETE",
            f"{self._base(agent_key)}/{site_id}",
        )

    # ── Versions & files ─────────────────────────────────────────────────────

    async def list_versions(
        self, site_id: UUID, *, agent_key: str | None = None
    ) -> list[SiteVersion]:
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"{self._base(agent_key)}/{site_id}/versions",
        )
        return self._parse_list(SiteVersion, raw, "site version")

    async def publish_version(
        self,
        site_id: UUID,
        value: SiteVersionCreate,
        *,
        agent_key: str | None = None,
    ) -> SiteVersionDetail:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"{self._base(agent_key)}/{site_id}/versions",
            json=value.model_dump(mode="json", exclude_none=True),
            timeout=60,
        )
        return self._parse(SiteVersionDetail, raw, "site version")

    async def get_version(
        self,
        site_id: UUID,
        version_id: UUID,
        *,
        agent_key: str | None = None,
    ) -> SiteVersionDetail:
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"{self._base(agent_key)}/{site_id}/versions/{version_id}",
        )
        return self._parse(SiteVersionDetail, raw, "site version")

    async def list_version_files(
        self,
        site_id: UUID,
        version_id: UUID,
        *,
        agent_key: str | None = None,
    ) -> list[SiteFileEntry]:
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"{self._base(agent_key)}/{site_id}/versions/{version_id}/files",
        )
        return self._parse_list(SiteFileEntry, raw, "site file entry")

    async def list_current_files(
        self, site_id: UUID, *, agent_key: str | None = None
    ) -> list[SiteFileEntry]:
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"{self._base(agent_key)}/{site_id}/files",
        )
        return self._parse_list(SiteFileEntry, raw, "site file entry")

    async def read_file(
        self,
        site_id: UUID,
        file_path: str,
        *,
        version_id: UUID | None = None,
        agent_key: str | None = None,
    ) -> tuple[bytes, str]:
        encoded_path = _quote_path_segments(file_path)
        if version_id is not None:
            path = (
                f"{self._base(agent_key)}/{site_id}/versions/{version_id}/files/"
                f"{encoded_path}"
            )
        else:
            path = f"{self._base(agent_key)}/{site_id}/files/{encoded_path}"

        from .services import response_error

        headers = self.services.auth_headers()
        try:
            response = await self.services.client.request(
                "GET",
                self.services.settings.tsuchi_url + path,
                headers=headers or None,
                timeout=httpx.Timeout(30, connect=3),
            )
        except httpx.RequestError as error:
            raise ServiceError(
                "Tsuchi is unavailable. Check that its local service is running."
            ) from error
        if not response.is_success:
            raise response_error(response, "Tsuchi")
        media_type = (
            response.headers.get("content-type", "application/octet-stream")
            .split(";", 1)[0]
            .strip()
            or "application/octet-stream"
        )
        return response.content, media_type

    async def rollback_site(
        self,
        site_id: UUID,
        value: SiteRollback,
        *,
        agent_key: str | None = None,
    ) -> Site:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"{self._base(agent_key)}/{site_id}/rollback",
            json=value.model_dump(mode="json", exclude_none=True),
        )
        return self._parse(Site, raw, "site")

    # ── Scoped per-site state ────────────────────────────────────────────────

    async def get_state(
        self, site_id: UUID, *, agent_key: str | None = None
    ) -> SiteStateSnapshot:
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"{self._base(agent_key)}/{site_id}/state",
        )
        return self._parse(SiteStateSnapshot, raw, "site state")

    async def put_state(
        self,
        site_id: UUID,
        value: SiteStatePut,
        *,
        agent_key: str | None = None,
    ) -> SiteStateSnapshot:
        payload: dict[str, Any] = {"values": value.values}
        if value.expected_revision is not None:
            payload["expected_revision"] = value.expected_revision
        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"{self._base(agent_key)}/{site_id}/state",
            json=payload,
        )
        return self._parse(SiteStateSnapshot, raw, "site state")

    async def patch_state(
        self,
        site_id: UUID,
        value: SiteStatePatch,
        *,
        agent_key: str | None = None,
    ) -> SiteStateSnapshot:
        payload: dict[str, Any] = {
            "values": value.values,
            "delete_keys": value.delete_keys,
        }
        if value.expected_revision is not None:
            payload["expected_revision"] = value.expected_revision
        raw = await self.services.json_request(
            "Tsuchi",
            "PATCH",
            f"{self._base(agent_key)}/{site_id}/state",
            json=payload,
        )
        return self._parse(SiteStateSnapshot, raw, "site state")

    async def clear_state(
        self,
        site_id: UUID,
        *,
        expected_revision: int | None = None,
        agent_key: str | None = None,
    ) -> SiteStateSnapshot:
        params = (
            {"expected_revision": expected_revision}
            if expected_revision is not None
            else None
        )
        raw = await self.services.json_request(
            "Tsuchi",
            "DELETE",
            f"{self._base(agent_key)}/{site_id}/state",
            params=params,
        )
        return self._parse(SiteStateSnapshot, raw, "site state")

    async def get_state_key(
        self, site_id: UUID, state_key: str, *, agent_key: str | None = None
    ) -> SiteStateEntry:
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"{self._base(agent_key)}/{site_id}/state/{_quote_segment(state_key)}",
        )
        return self._parse(SiteStateEntry, raw, "site state entry")

    async def put_state_key(
        self,
        site_id: UUID,
        state_key: str,
        value: SiteStateKeyPut,
        *,
        agent_key: str | None = None,
    ) -> SiteStateEntry:
        payload: dict[str, Any] = {"value": value.value}
        if value.expected_revision is not None:
            payload["expected_revision"] = value.expected_revision
        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"{self._base(agent_key)}/{site_id}/state/{_quote_segment(state_key)}",
            json=payload,
        )
        return self._parse(SiteStateEntry, raw, "site state entry")

    async def delete_state_key(
        self,
        site_id: UUID,
        state_key: str,
        *,
        expected_revision: int | None = None,
        agent_key: str | None = None,
    ) -> SiteStateKeyDeleteResult:
        params = (
            {"expected_revision": expected_revision}
            if expected_revision is not None
            else None
        )
        raw = await self.services.json_request(
            "Tsuchi",
            "DELETE",
            f"{self._base(agent_key)}/{site_id}/state/{_quote_segment(state_key)}",
            params=params,
        )
        return self._parse(SiteStateKeyDeleteResult, raw, "site state delete result")

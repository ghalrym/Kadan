"""Tsuchi client for Sleep & Dreaming v1 settings, runs, and Dream Dataset."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from .config import ServiceError
from .pydantic_models.dreaming import (
    AdapterResetScope,
    AgentAdapterPromoteInput,
    AgentAdapterResetInput,
    AgentAdapterResetResult,
    AgentAdapterRollbackInput,
    AgentAdapterRollbackResult,
    AgentAdapterStaging,
    AgentAdapterStagingUpsert,
    AgentDreamDatasetItem,
    AgentDreamDatasetItemCreate,
    AgentDreamDatasetPage,
    AgentDreamRun,
    AgentDreamRunClaim,
    AgentDreamRunCreate,
    AgentDreamRunInterrupt,
    AgentDreamRunPage,
    AgentDreamRunUpdate,
    AgentDreamSettings,
    AgentDreamSettingsUpdate,
    AgentLoraAdapter,
    AgentLoraAdapterCreate,
    AgentLoraAdapterList,
    DreamDatasetCategory,
    DreamDomain,
    DreamRunStatus,
)

if TYPE_CHECKING:
    from .services import LocalServices


class DreamingClient:
    """Typed HTTP wrapper for Tsuchi's Sleep & Dreaming storage routes."""

    def __init__(self, services: LocalServices):
        self.services = services

    @staticmethod
    def settings_path(key: str) -> str:
        return f"/api/agents/{key}/dream-settings"

    @staticmethod
    def runs_path(key: str, run_id: UUID | None = None) -> str:
        base = f"/api/agents/{key}/dream-runs"
        return base if run_id is None else f"{base}/{run_id}"

    @staticmethod
    def dataset_path(key: str, item_id: UUID | None = None) -> str:
        base = f"/api/agents/{key}/dream-dataset"
        return base if item_id is None else f"{base}/{item_id}"

    async def get_settings(self, key: str) -> AgentDreamSettings:
        raw = await self.services.json_request("Tsuchi", "GET", self.settings_path(key))
        settings = AgentDreamSettings.model_validate(raw)
        if settings.agent_key != key:
            raise ServiceError(
                "Tsuchi returned dreaming settings for another agent.", 502
            )
        return settings

    async def update_settings(
        self, key: str, value: AgentDreamSettingsUpdate
    ) -> AgentDreamSettings:
        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            self.settings_path(key),
            json=value.model_dump(mode="json", exclude_unset=True),
        )
        settings = AgentDreamSettings.model_validate(raw)
        if settings.agent_key != key:
            raise ServiceError(
                "Tsuchi returned dreaming settings for another agent.", 502
            )
        return settings

    async def list_runs(
        self,
        key: str,
        *,
        status: DreamRunStatus | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> AgentDreamRunPage:
        params: dict[str, Any] = {"limit": limit}
        if status is not None:
            params["status"] = status
        if cursor is not None:
            params["cursor"] = cursor
        raw = await self.services.json_request(
            "Tsuchi", "GET", self.runs_path(key), params=params
        )
        return AgentDreamRunPage.model_validate(raw)

    async def get_run(self, key: str, run_id: UUID) -> AgentDreamRun:
        raw = await self.services.json_request(
            "Tsuchi", "GET", self.runs_path(key, run_id)
        )
        run = AgentDreamRun.model_validate(raw)
        if run.agent_key != key or run.id != run_id:
            raise ServiceError("Tsuchi returned the wrong dream run.", 502)
        return run

    async def create_run(self, key: str, value: AgentDreamRunCreate) -> AgentDreamRun:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.runs_path(key),
            json=value.model_dump(mode="json", exclude_none=True),
        )
        return AgentDreamRun.model_validate(raw)

    async def claim_run(
        self, key: str, run_id: UUID, value: AgentDreamRunClaim
    ) -> AgentDreamRun:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.runs_path(key, run_id) + "/claim",
            json=value.model_dump(mode="json", exclude_none=True),
        )
        return AgentDreamRun.model_validate(raw)

    async def update_run(
        self, key: str, run_id: UUID, value: AgentDreamRunUpdate
    ) -> AgentDreamRun:
        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            self.runs_path(key, run_id),
            json=value.model_dump(mode="json", exclude_unset=True),
        )
        return AgentDreamRun.model_validate(raw)

    async def interrupt_run(
        self,
        key: str,
        run_id: UUID,
        value: AgentDreamRunInterrupt | None = None,
    ) -> AgentDreamRun:
        payload = (
            value.model_dump(mode="json", exclude_none=True)
            if value is not None
            else {}
        )
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.runs_path(key, run_id) + "/interrupt",
            json=payload,
        )
        return AgentDreamRun.model_validate(raw)

    async def list_dataset(
        self,
        key: str,
        *,
        domain: DreamDomain | None = None,
        category: DreamDatasetCategory | None = None,
        active_only: bool = True,
        limit: int = 50,
        cursor: str | None = None,
    ) -> AgentDreamDatasetPage:
        params: dict[str, Any] = {"limit": limit, "active_only": active_only}
        if domain is not None:
            params["domain"] = domain
        if category is not None:
            params["category"] = category
        if cursor is not None:
            params["cursor"] = cursor
        raw = await self.services.json_request(
            "Tsuchi", "GET", self.dataset_path(key), params=params
        )
        return AgentDreamDatasetPage.model_validate(raw)

    async def create_dataset_item(
        self, key: str, value: AgentDreamDatasetItemCreate
    ) -> AgentDreamDatasetItem:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.dataset_path(key),
            json=value.model_dump(mode="json", exclude_none=True),
        )
        return AgentDreamDatasetItem.model_validate(raw)

    async def get_dataset_item(self, key: str, item_id: UUID) -> AgentDreamDatasetItem:
        raw = await self.services.json_request(
            "Tsuchi", "GET", self.dataset_path(key, item_id)
        )
        item = AgentDreamDatasetItem.model_validate(raw)
        if item.agent_key != key or item.id != item_id:
            raise ServiceError("Tsuchi returned the wrong dream dataset item.", 502)
        return item

    async def delete_dataset_item(self, key: str, item_id: UUID) -> None:
        await self.services.json_request(
            "Tsuchi", "DELETE", self.dataset_path(key, item_id)
        )

    @staticmethod
    def adapters_path(key: str, adapter_id: UUID | None = None) -> str:
        base = f"/api/agents/{key}/dream-adapters"
        return base if adapter_id is None else f"{base}/{adapter_id}"

    @staticmethod
    def staging_path(key: str, domain: DreamDomain) -> str:
        return f"/api/agents/{key}/dream-adapters/staging/{domain}"

    async def list_adapters(
        self,
        key: str,
        *,
        domain: DreamDomain | None = None,
        active_only: bool = False,
    ) -> AgentLoraAdapterList:
        params: dict[str, Any] = {}
        if domain is not None:
            params["domain"] = domain
        if active_only:
            params["active_only"] = True
        raw = await self.services.json_request(
            "Tsuchi", "GET", self.adapters_path(key), params=params or None
        )
        return AgentLoraAdapterList.model_validate(raw)

    async def create_adapter(
        self, key: str, value: AgentLoraAdapterCreate
    ) -> AgentLoraAdapter:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.adapters_path(key),
            json=value.model_dump(mode="json", exclude_none=True),
        )
        return AgentLoraAdapter.model_validate(raw)

    async def promote_adapter(
        self,
        key: str,
        adapter_id: UUID,
        value: AgentAdapterPromoteInput | None = None,
    ) -> AgentLoraAdapter:
        payload = (
            value.model_dump(mode="json", exclude_none=True)
            if value is not None
            else {}
        )
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.adapters_path(key, adapter_id) + "/promote",
            json=payload,
        )
        return AgentLoraAdapter.model_validate(raw)

    async def rollback_adapter(
        self, key: str, domain: DreamDomain
    ) -> AgentAdapterRollbackResult:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.adapters_path(key) + "/rollback",
            json=AgentAdapterRollbackInput(domain=domain).model_dump(mode="json"),
        )
        return AgentAdapterRollbackResult.model_validate(raw)

    async def reset_adapters(
        self, key: str, scope: AdapterResetScope = "all"
    ) -> AgentAdapterResetResult:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.adapters_path(key) + "/reset",
            json=AgentAdapterResetInput(scope=scope).model_dump(mode="json"),
        )
        return AgentAdapterResetResult.model_validate(raw)

    async def get_staging(
        self, key: str, domain: DreamDomain
    ) -> AgentAdapterStaging | None:
        raw = await self.services.json_request(
            "Tsuchi", "GET", self.staging_path(key, domain)
        )
        if raw is None:
            return None
        return AgentAdapterStaging.model_validate(raw)

    async def upsert_staging(
        self, key: str, domain: DreamDomain, value: AgentAdapterStagingUpsert
    ) -> AgentAdapterStaging:
        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            self.staging_path(key, domain),
            json=value.model_dump(mode="json", exclude_none=True),
        )
        return AgentAdapterStaging.model_validate(raw)

    async def clear_staging(self, key: str, domain: DreamDomain) -> None:
        await self.services.json_request(
            "Tsuchi", "DELETE", self.staging_path(key, domain)
        )

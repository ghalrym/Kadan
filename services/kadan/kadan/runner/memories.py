"""Agent-scoped memory access through Tsuchi's existing resource contract."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING
from uuid import UUID

from ..api.config import ServiceError
from ..api.pydantic_models.resources import Resource, ResourceKind
from ..api.services import parse_resource, require_active

if TYPE_CHECKING:
    from ..api.services import LocalServices


def memory_content(resource: Resource) -> dict:
    fields = {"id", "title", "version", "deleted_at"}
    if resource.deleted_at is None:
        fields.update({"markdown", "tags"})
    data = resource.model_dump(mode="json", include=fields)
    if resource.deleted_at is None:
        if resource.memory_type != "fact":
            data["memory_type"] = resource.memory_type
        if resource.profile_slot is not None:
            data["profile_slot"] = resource.profile_slot
        if resource.entities:
            data["entities"] = list(resource.entities)
        if resource.valid_from is not None:
            data["valid_from"] = resource.valid_from.isoformat()
        if resource.valid_until is not None:
            data["valid_until"] = resource.valid_until.isoformat()
    return data


class AgentMemories:
    """The runner supplies the agent key; tool arguments cannot change it."""

    def __init__(
        self,
        services: LocalServices,
        agent_key: str,
        check_ownership: Callable[[], Awaitable[object]],
    ):
        self.services = services
        self.agent_key = agent_key
        self.check_ownership = check_ownership
        self.path = f"/api/agents/{agent_key}/resources"

    def checked(
        self,
        value: object,
        *,
        memory_id: UUID | None = None,
        include_trashed: bool = False,
    ) -> Resource:
        resource = parse_resource(value)
        if resource.agent_key != self.agent_key:
            raise ServiceError("Memory belongs to another agent.", 404, "not_found")
        if memory_id is not None and resource.id != memory_id:
            raise ServiceError(
                "Tsuchi returned the wrong memory.", 502, "invalid_response"
            )
        if resource.kind != ResourceKind.MEMORY:
            raise ServiceError(
                "This operation requires a memory.", 422, "wrong_resource_kind"
            )
        if not include_trashed:
            require_active(resource, ResourceKind.MEMORY)
        return resource

    async def list(self, query: str, limit: int, offset: int) -> dict:
        if query.strip() and offset == 0:
            try:
                recalled = await self.services.json_request(
                    "Tsuchi",
                    "POST",
                    f"/api/agents/{self.agent_key}/memories/recall",
                    json={
                        "query": query.strip()[:500],
                        "limit": min(limit, 50),
                        "touch_recalled": True,
                    },
                )
                if isinstance(recalled, dict) and isinstance(
                    recalled.get("hits"), list
                ):
                    memories_out = []
                    for hit in recalled["hits"]:
                        if isinstance(hit, dict) and "memory" in hit:
                            mem = self.checked(hit["memory"])
                            item = mem.model_dump(
                                mode="json",
                                include={
                                    "id",
                                    "title",
                                    "tags",
                                    "version",
                                    "memory_type",
                                    "profile_slot",
                                },
                            )
                            item["score"] = hit.get("score")
                            memories_out.append(item)
                    return {
                        "memories": memories_out,
                        "offset": offset,
                        "limit": limit,
                    }
            except (ServiceError, AssertionError, KeyError, TypeError):
                pass
        rows = await self.services.json_request(
            "Tsuchi",
            "GET",
            self.path,
            params={
                "kind": "memory",
                "q": query,
                "trash": "false",
                "limit": limit,
                "offset": offset,
            },
        )
        if not isinstance(rows, list):
            raise ServiceError(
                "Tsuchi returned an invalid collection.", 502, "invalid_response"
            )
        return {
            "memories": [
                self.checked(row).model_dump(
                    mode="json",
                    include={"id", "title", "tags", "version"},
                )
                for row in rows
            ],
            "offset": offset,
            "limit": limit,
        }

    async def get(self, memory_id: UUID, *, include_trashed: bool = False) -> Resource:
        value = await self.services.json_request(
            "Tsuchi", "GET", f"{self.path}/{memory_id}"
        )
        return self.checked(value, memory_id=memory_id, include_trashed=include_trashed)

    async def read(self, memory_id: UUID, include_trashed: bool = False) -> dict:
        return memory_content(
            await self.get(memory_id, include_trashed=include_trashed)
        )

    async def create(self, title: str, markdown: str, tags: list[str]) -> dict:
        await self.check_ownership()
        value = await self.services.json_request(
            "Tsuchi",
            "POST",
            self.path,
            params={"preserve_memory_snapshot": "true"},
            json={"kind": "memory", "title": title, "markdown": markdown, "tags": tags},
        )
        return memory_content(self.checked(value))

    async def update(
        self,
        memory_id: UUID,
        expected_version: int | None,
        title: str,
        markdown: str,
        tags: list[str] | None,
    ) -> dict:
        current = await self.get(memory_id)
        resolved_version = (
            current.version if expected_version is None else expected_version
        )
        require_active(current, ResourceKind.MEMORY, resolved_version)
        content = current.model_dump(
            mode="json",
            exclude={
                "id",
                "agent_key",
                "version",
                "created_at",
                "updated_at",
                "deleted_at",
                "compacted_summary",
                "compacted_through_message_id",
                "compacted_at",
                "memory_extracted_through_message_id",
                "core_memories_snapshot",
                "core_memories_refreshed_at",
                "memory_type",
                "profile_slot",
                "entities",
                "cues",
                "valid_from",
                "valid_until",
                "superseded_by_id",
                "supersedes_id",
                "confidence",
                "source_conversation_id",
                "source_message_id",
                "last_recalled_at",
                "recall_count",
            },
        )
        content.update(
            title=title, markdown=markdown, expected_version=resolved_version
        )
        if tags is not None:
            content["tags"] = tags
        await self.check_ownership()
        value = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"{self.path}/{memory_id}",
            params={"preserve_memory_snapshot": "true"},
            json=content,
        )
        return memory_content(self.checked(value, memory_id=memory_id))

    async def forget(self, memory_id: UUID, expected_version: int | None) -> dict:
        current = await self.get(memory_id)
        resolved_version = (
            current.version if expected_version is None else expected_version
        )
        require_active(current, ResourceKind.MEMORY, resolved_version)
        await self.check_ownership()
        value = await self.services.json_request(
            "Tsuchi",
            "DELETE",
            f"{self.path}/{memory_id}",
            params={
                "expected_version": resolved_version,
                "preserve_memory_snapshot": "true",
            },
        )
        forgotten = self.checked(value, memory_id=memory_id, include_trashed=True)
        if forgotten.deleted_at is None or forgotten.version != resolved_version + 1:
            raise ServiceError(
                "Tsuchi did not confirm that the memory was moved to trash. "
                "Read its trash state before retrying.",
                502,
                "invalid_response",
            )
        return memory_content(forgotten)

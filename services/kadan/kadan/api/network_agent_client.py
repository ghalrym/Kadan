"""Kadan client for Network Kadan Agents, arrival-order 1-on-1 chat sync/queue, and Group Chat wake-ups."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING
from uuid import UUID

from .config import ServiceError
from .pydantic_models.network_agents import (
    NetworkAgent,
    NetworkAgentChatSnapshot,
    NetworkAgentChatSyncRequest,
    NetworkAgentChatSyncResult,
    NetworkAgentPetRecord,
    NetworkAgentPetUpload,
    NetworkAgentPublic,
    NetworkAgentQueuedMessage,
    NetworkAgentQueuedMessageAck,
    NetworkAgentQueuedMessageInput,
    NetworkAgentUpsert,
)

if TYPE_CHECKING:
    from .services import LocalServices


def _disambiguate_agents(agents: list[NetworkAgent]) -> list[NetworkAgentPublic]:
    counts = Counter(
        item.display_name.strip().lower() for item in agents if item.agent_enabled
    )
    result: list[NetworkAgentPublic] = []
    for item in agents:
        key = item.display_name.strip().lower()
        effective = (
            f"{item.display_name} ({item.computer_name})"
            if item.agent_enabled and counts[key] > 1
            else item.display_name
        )
        pet_url = (
            f"/kadan/api/network/agents/{item.machine_id}/pet/sprite.png"
            if item.has_cached_pet
            else None
        )
        result.append(
            NetworkAgentPublic(
                **item.model_dump(),
                effective_display_name=effective,
                pet_url=pet_url,
            )
        )
    return result


class NetworkAgentClient:
    def __init__(self, services: LocalServices):
        self.services = services

    async def list_agents(
        self, *, include_disabled: bool = False
    ) -> list[NetworkAgent]:
        rows = await self.services.json_request(
            "Tsuchi",
            "GET",
            "/api/network-agents",
            params={"include_disabled": str(include_disabled).lower()},
        )
        return [NetworkAgent.model_validate(row) for row in rows]

    async def list_public_agents(
        self, *, include_disabled: bool = False
    ) -> list[NetworkAgentPublic]:
        agents = await self.list_agents(include_disabled=include_disabled)
        return _disambiguate_agents(agents)

    async def get_agent(self, machine_id: UUID) -> NetworkAgent:
        data = await self.services.json_request(
            "Tsuchi", "GET", f"/api/network-agents/{machine_id}"
        )
        return NetworkAgent.model_validate(data)

    async def get_public_agent(self, machine_id: UUID) -> NetworkAgentPublic:
        all_agents = await self.list_agents(include_disabled=True)
        public = _disambiguate_agents(all_agents)
        for item in public:
            if item.machine_id == machine_id:
                return item
        raise ServiceError("Network agent not found.", 404, "network_agent_not_found")

    async def find_host_agent(self) -> NetworkAgent | None:
        try:
            agents = await self.list_agents(include_disabled=True)
        except ServiceError:
            return None
        for agent in agents:
            if agent.role == "host":
                return agent
        return None

    async def upsert_agent(
        self, machine_id: UUID, payload: NetworkAgentUpsert
    ) -> NetworkAgent:
        data = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"/api/network-agents/{machine_id}",
            json=payload.model_dump(
                mode="json",
                exclude={
                    "llm_models",
                    "selected_model_id",
                    "recommended_parallel_slots",
                    "max_concurrent_llm_slots",
                },
            ),
        )
        return NetworkAgent.model_validate(data)

    async def mark_offline(self, machine_id: UUID) -> NetworkAgent:
        data = await self.services.json_request(
            "Tsuchi", "POST", f"/api/network-agents/{machine_id}/offline"
        )
        return NetworkAgent.model_validate(data)

    async def upload_pet(
        self, machine_id: UUID, payload: NetworkAgentPetUpload
    ) -> NetworkAgentPetRecord:
        data = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"/api/network-agents/{machine_id}/pet",
            json=payload.model_dump(mode="json"),
        )
        return NetworkAgentPetRecord.model_validate(data)

    async def get_pet(self, machine_id: UUID) -> NetworkAgentPetRecord:
        data = await self.services.json_request(
            "Tsuchi", "GET", f"/api/network-agents/{machine_id}/pet"
        )
        return NetworkAgentPetRecord.model_validate(data)

    async def get_pet_sprite(self, machine_id: UUID) -> bytes:
        return await self.services.bytes_request(
            "Tsuchi", "GET", f"/api/network-agents/{machine_id}/pet/sprite.png"
        )

    async def get_chat_snapshot(
        self, machine_id: UUID, *, after_seq: int = 0, limit: int = 200
    ) -> NetworkAgentChatSnapshot:
        data = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"/api/network-agents/{machine_id}/chat",
            params={"after_seq": after_seq, "limit": limit},
        )
        return NetworkAgentChatSnapshot.model_validate(data)

    async def sync_chat(
        self, machine_id: UUID, payload: NetworkAgentChatSyncRequest
    ) -> NetworkAgentChatSyncResult:
        data = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/network-agents/{machine_id}/chat/sync",
            json=payload.model_dump(mode="json"),
        )
        return NetworkAgentChatSyncResult.model_validate(data)

    async def enqueue_message(
        self, machine_id: UUID, payload: NetworkAgentQueuedMessageInput
    ) -> NetworkAgentQueuedMessage:
        data = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/network-agents/{machine_id}/queue",
            json=payload.model_dump(mode="json"),
        )
        queued = NetworkAgentQueuedMessage.model_validate(data)
        self.services.network_agent_broker.notify(machine_id)
        return queued

    async def list_queued_messages(
        self, machine_id: UUID, *, status: str | None = "queued"
    ) -> list[NetworkAgentQueuedMessage]:
        params = {"status": status} if status is not None else {}
        rows = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"/api/network-agents/{machine_id}/queue",
            params=params,
        )
        return [NetworkAgentQueuedMessage.model_validate(row) for row in rows]

    async def ack_queued_message(
        self,
        machine_id: UUID,
        queued_id: UUID,
        payload: NetworkAgentQueuedMessageAck,
    ) -> NetworkAgentQueuedMessage:
        data = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/network-agents/{machine_id}/queue/{queued_id}/ack",
            json=payload.model_dump(mode="json"),
        )
        return NetworkAgentQueuedMessage.model_validate(data)

    async def pending_group_chat_wakeup(
        self, machine_id: UUID
    ) -> tuple[bool, UUID | None, int]:
        """Return (wakeup_needed, participant_id, latest_seq) for this machine's Group Chat agent."""
        agent = await self.get_agent(machine_id)
        if not agent.agent_enabled or agent.group_chat_participant_id is None:
            return False, None, 0
        room = await self.services.group_chat.default_room()
        participants = await self.services.group_chat.list_participants(room.id)
        participant = next(
            (p for p in participants if p.id == agent.group_chat_participant_id),
            None,
        )
        if (
            participant is None
            or not participant.enabled
            or participant.revoked_at is not None
        ):
            return False, None, 0
        if room.consecutive_agent_turns >= room.max_consecutive_agent_turns:
            return False, participant.id, 0
        page = await self.services.group_chat.list_messages(
            room.id, after_seq=participant.cursor_seq, limit=100
        )
        addressed = any(
            participant.id in msg.handoff_to_participant_ids
            and not msg.handoff_suppressed
            and msg.participant_id != participant.id
            for msg in page.messages
        )
        return addressed, participant.id, page.latest_seq

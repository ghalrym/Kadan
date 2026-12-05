"""Outbound Network Agent Bridge running inside kadan-runner.

Keeps this computer's local Kadan agent registered with the Kadan Server hub:
- Heartbeats presence, display name, model readiness, and cached pet sprite.
- Pushes local 1-on-1 conversation messages in strict arrival order.
- Pulls queued offline/remote 1-on-1 messages and appends them in arrival order
  to this computer's local conversation so the local model answers them.
- Receives Group Chat wake-ups from the server, runs Group Chat turns locally on
  this computer's own model/memories/Space/MCP plugins, and posts replies back.
- Dispatches server-relayed HTTP requests to this computer's local loopback API
  so remote devices can browse Space, Routines, Plugins, Memories, and AI models
  while this computer is online.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import socket
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid5

import httpx

from ..api.config import ServiceError
from ..api.model_pool import extract_ready_llm_models
from ..api.network_agent_broker import validate_relay_path
from ..api.owner_auth import LOCAL_AUTH_TOKEN_HEADER, OWNER_SESSION_COOKIE
from ..api.pydantic_models.group_chat import (
    GroupChatMessageWriteResult,
    GroupChatRoomSnapshot,
)
from ..api.pydantic_models.network_agents import (
    FederatedModelEntry,
    NetworkAgentChatSyncItem,
    NetworkAgentChatSyncRequest,
    NetworkAgentGroupChatReplyRequest,
    NetworkAgentModelReadiness,
    NetworkAgentPetUpload,
    NetworkAgentPollResult,
    NetworkAgentQueuedMessage,
    NetworkAgentQueuedMessageAck,
    NetworkAgentRelayRequest,
    NetworkAgentRelayResponse,
    NetworkAgentUpsert,
)
from ..api.pydantic_models.resources import ResourceKind
from ..api.services import DEFAULT_AGENT_KEY

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_SECONDS = 10.0
POLL_TIMEOUT_SECONDS = 15.0
HOST_POLL_INTERVAL_SECONDS = 2.0


def _normalized_computer_name(services: LocalServices) -> str:
    settings = services.settings
    for candidate in (settings.computer_name, settings.machine_hostname):
        if candidate and candidate.strip():
            return candidate.strip()
    return socket.gethostname().strip() or "This computer"


class NetworkAgentBridge:
    def __init__(
        self,
        services: LocalServices,
        *,
        remote_client: httpx.AsyncClient | None = None,
        local_relay_client: httpx.AsyncClient | None = None,
    ):
        self.services = services
        self._remote_client = remote_client
        self._owns_remote_client = remote_client is None
        self._local_relay_client = local_relay_client
        self._owns_local_relay_client = local_relay_client is None
        self._tasks: list[asyncio.Task] = []
        self._stop = asyncio.Event()
        self._heartbeat_now = asyncio.Event()
        self._last_synced_seq = 0
        self._last_uploaded_pet_hash: str | None = None
        self._client_request_id_by_message_id: dict[UUID, str] = {}
        self._sent_at_by_message_id: dict[UUID, datetime] = {}

    @property
    def machine_id(self) -> UUID | None:
        raw = self.services.settings.machine_id
        return UUID(raw) if raw else None

    @property
    def enabled(self) -> bool:
        return self.machine_id is not None

    @property
    def is_remote(self) -> bool:
        return (
            self.machine_id is not None
            and self.services.settings.machine_role == "remote"
            and bool(self.services.settings.kadan_server_url)
        )

    def _remote_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.services.settings.device_token:
            headers["Authorization"] = f"Bearer {self.services.settings.device_token}"
        elif self.services.settings.session_cookie:
            headers["Cookie"] = (
                f"{OWNER_SESSION_COOKIE}={self.services.settings.session_cookie}"
            )
        return headers

    def _remote_base_url(self) -> str:
        base = (self.services.settings.kadan_server_url or "").rstrip("/")
        return f"{base}/kadan"

    def _local_api_base_url(self) -> str:
        if self.services.settings.local_api_url:
            return self.services.settings.local_api_url.rstrip("/")
        # Derive loopback combined base from tsuchi_url (e.g. http://127.0.0.1:8000/tsuchi -> http://127.0.0.1:8000)
        tsuchi = self.services.settings.tsuchi_url.rstrip("/")
        if tsuchi.endswith("/tsuchi"):
            return tsuchi[: -len("/tsuchi")]
        return tsuchi

    def _get_remote_client(self) -> httpx.AsyncClient:
        if self._remote_client is None:
            self._remote_client = httpx.AsyncClient(
                timeout=httpx.Timeout(35.0, connect=5.0),
                follow_redirects=False,
                trust_env=False,
            )
        return self._remote_client

    def _get_local_relay_client(self) -> httpx.AsyncClient:
        if self._local_relay_client is None:
            headers = (
                {LOCAL_AUTH_TOKEN_HEADER: self.services.settings.local_auth_token}
                if self.services.settings.local_auth_token
                else None
            )
            self._local_relay_client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=3.0),
                follow_redirects=False,
                trust_env=False,
                headers=headers,
            )
        return self._local_relay_client

    async def _remote_request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        client = self._get_remote_client()
        url = f"{self._remote_base_url()}{path}"
        try:
            response = await client.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=self._remote_headers(),
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise ServiceError(
                f"Could not reach Kadan Server: {exc}", 503, "server_unreachable"
            ) from exc
        if response.status_code >= 400:
            detail = f"Kadan Server returned HTTP {response.status_code}."
            code = "server_error"
            try:
                body = response.json()
                if isinstance(body, dict):
                    if isinstance(body.get("detail"), str):
                        detail = body["detail"]
                    if isinstance(body.get("code"), str):
                        code = body["code"]
            except ValueError:
                pass
            raise ServiceError(detail, response.status_code, code)
        return response

    def start(self) -> None:
        if not self.enabled:
            return
        self._stop.clear()
        self._tasks = [
            asyncio.create_task(self._heartbeat_loop(), name="network-agent-heartbeat"),
            asyncio.create_task(self._poll_loop(), name="network-agent-poll"),
        ]

    async def close(self, *, notify_offline: bool = True) -> None:
        self._stop.set()
        self._heartbeat_now.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self.enabled and notify_offline:
            try:
                await self.mark_offline()
            except Exception:
                logger.debug(
                    "Best-effort offline update failed on shutdown", exc_info=True
                )
        if self._owns_remote_client and self._remote_client is not None:
            await self._remote_client.aclose()
            self._remote_client = None
        if self._owns_local_relay_client and self._local_relay_client is not None:
            await self._local_relay_client.aclose()
            self._local_relay_client = None

    async def mark_offline(self) -> None:
        mid = self.machine_id
        if mid is None:
            return
        if self.is_remote:
            await self._remote_request(
                "POST", f"/api/network/agents/{mid}/link/offline", timeout=5.0
            )
        else:
            await self.services.network_agents.mark_offline(mid)

    async def _local_model_pool_info(
        self,
    ) -> tuple[
        NetworkAgentModelReadiness,
        list[FederatedModelEntry],
        str | None,
        int,
        int,
    ]:
        try:
            data = await self.services.json_request("Hikari", "GET", "/v1/models")
        except ServiceError:
            return "stopped", [], None, 1, 2
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return "unknown", [], None, 1, 2
        selected_id = data.get("selected_model_id") if isinstance(data, dict) else None
        llm_models = [
            m for m in models if isinstance(m, dict) and m.get("kind") == "llm"
        ]
        target = next(
            (m for m in llm_models if m.get("id") == selected_id),
            llm_models[0] if llm_models else None,
        )
        readiness: NetworkAgentModelReadiness = "unknown"
        if target is not None:
            status = str(target.get("status") or "").lower()
            if status == "complete":
                readiness = (
                    "stopped" if target.get("inference_available") is False else "ready"
                )
            elif status in {"downloading", "verifying", "queued"}:
                readiness = "downloading"
            else:
                readiness = "needs_download"
        entries, eff_selected, rec_slots, max_slots = extract_ready_llm_models(data)
        return readiness, entries, eff_selected, rec_slots, max_slots

    async def _local_model_readiness(self) -> NetworkAgentModelReadiness:
        readiness, *_ = await self._local_model_pool_info()
        return readiness

    async def _local_agent_info(
        self,
    ) -> tuple[
        str, UUID | None, str | None, str | None, dict[str, Any] | None, bytes | None
    ]:
        """Return (display_name, pet_id, pet_name, pet_hash, pet_manifest, sprite_png)."""
        agents = await self.services.list_agents()

        def _field(obj: Any, name: str, default: Any = None) -> Any:
            return (
                obj.get(name, default)
                if isinstance(obj, dict)
                else getattr(obj, name, default)
            )

        agent = next(
            (a for a in agents if _field(a, "key") == DEFAULT_AGENT_KEY),
            agents[0] if agents else None,
        )
        display_name = (
            str(_field(agent, "name") or "Kadan Agent")
            if agent is not None
            else "Kadan Agent"
        )
        raw_pet_id = _field(agent, "selected_pet_id") if agent is not None else None
        pet_id = UUID(str(raw_pet_id)) if raw_pet_id else None
        pet_name: str | None = None
        pet_hash: str | None = None
        pet_manifest: dict[str, Any] | None = None
        sprite_png: bytes | None = None
        if pet_id is not None:
            try:
                pet = await self.services.json_request(
                    "Tsuchi", "GET", f"/api/agents/{DEFAULT_AGENT_KEY}/pets/{pet_id}"
                )
                if isinstance(pet, dict) and pet.get("manifest"):
                    pet_manifest = pet["manifest"]
                    pet_name = pet.get("name") or pet_manifest.get("name")
                    asset_id = (
                        pet_manifest.get("atlas_asset_id")
                        or pet.get("atlas_asset_id")
                        or pet.get("sprite_asset_id")
                        or pet_manifest.get("sprite_asset_id")
                    )
                    if asset_id:
                        sprite_png = await self.services.bytes_request(
                            "Tsuchi",
                            "GET",
                            f"/api/agents/{DEFAULT_AGENT_KEY}/assets/{asset_id}/content",
                        )
                    digest = hashlib.sha256(
                        json.dumps(pet_manifest, sort_keys=True).encode("utf-8")
                    )
                    if sprite_png:
                        digest.update(sprite_png)
                    pet_hash = digest.hexdigest()[:32]
            except ServiceError:
                pass
        return display_name, pet_id, pet_name, pet_hash, pet_manifest, sprite_png

    async def _local_conversation_id(self) -> UUID:
        conversations = await self.services.list_resource_kinds(
            DEFAULT_AGENT_KEY, (ResourceKind.CONVERSATION,), limit=10
        )
        if conversations:
            conversations.sort(
                key=lambda item: (item.updated_at, item.created_at), reverse=True
            )
            return conversations[0].id
        created = await self.services.conversations.create(
            DEFAULT_AGENT_KEY, "New chat"
        )
        return created.id

    async def sync_heartbeat_and_chat(self) -> bool:
        mid = self.machine_id
        if mid is None:
            return False
        (
            display_name,
            pet_id,
            pet_name,
            pet_hash,
            pet_manifest,
            sprite_png,
        ) = await self._local_agent_info()
        (
            readiness,
            llm_models,
            selected_model_id,
            rec_slots,
            max_slots,
        ) = await self._local_model_pool_info()
        payload = NetworkAgentUpsert(
            computer_name=_normalized_computer_name(self.services),
            role=self.services.settings.machine_role,
            agent_enabled=True,
            display_name=display_name,
            online=True,
            model_readiness=readiness,
            pet_id=pet_id,
            pet_name=pet_name,
            pet_hash=pet_hash,
            llm_models=llm_models,
            selected_model_id=selected_model_id,
            recommended_parallel_slots=rec_slots,
            max_concurrent_llm_slots=max_slots,
        )
        if self.is_remote:
            resp = await self._remote_request(
                "PUT",
                f"/api/network/agents/{mid}/link/heartbeat",
                json_body=payload.model_dump(mode="json"),
            )
            agent_data = resp.json()
            server_seq = int(agent_data.get("last_agent_seq") or 0)
            server_pet_hash = agent_data.get("pet_hash")
            has_cached_pet = bool(agent_data.get("has_cached_pet"))
        else:
            agent = await self.services.network_agents.upsert_agent(mid, payload)
            server_seq = agent.last_agent_seq
            server_pet_hash = agent.pet_hash
            has_cached_pet = agent.has_cached_pet

        if (
            pet_hash
            and pet_manifest is not None
            and (
                not has_cached_pet
                or server_pet_hash != pet_hash
                or self._last_uploaded_pet_hash != pet_hash
            )
        ):
            upload = NetworkAgentPetUpload(
                pet_hash=pet_hash,
                manifest=pet_manifest,
                sprite_png_base64=(
                    base64.b64encode(sprite_png).decode("ascii")
                    if sprite_png is not None
                    else None
                ),
            )
            if self.is_remote:
                await self._remote_request(
                    "PUT",
                    f"/api/network/agents/{mid}/link/pet",
                    json_body=upload.model_dump(mode="json"),
                )
            else:
                await self.services.network_agents.upload_pet(mid, upload)
            self._last_uploaded_pet_hash = pet_hash

        await self.sync_local_chat_to_server(
            since_seq=min(self._last_synced_seq, server_seq)
        )
        return bool(llm_models)

    async def sync_local_chat_to_server(self, *, since_seq: int | None = None) -> int:
        mid = self.machine_id
        if mid is None:
            return 0
        conversation_id = await self._local_conversation_id()
        resource = await self.services.resource(DEFAULT_AGENT_KEY, conversation_id)
        messages = resource.messages or []
        threshold = self._last_synced_seq if since_seq is None else since_seq
        batch: list[NetworkAgentChatSyncItem] = []
        for idx, msg in enumerate(messages, start=1):
            if idx <= threshold:
                continue
            if msg.role not in {"user", "assistant"}:
                continue
            created = msg.created_at
            if created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            batch.append(
                NetworkAgentChatSyncItem(
                    message_id=msg.id,
                    agent_seq=idx,
                    role=msg.role,
                    content=msg.content,
                    client_request_id=self._client_request_id_by_message_id.get(msg.id),
                    sent_at=self._sent_at_by_message_id.get(msg.id, created),
                    received_at=created,
                    created_at=created,
                )
            )
        if not batch:
            return 0
        # Push in chunks of 200 to stay well within payload limits.
        total_synced = 0
        for start in range(0, len(batch), 200):
            req = NetworkAgentChatSyncRequest(messages=batch[start : start + 200])
            if self.is_remote:
                resp = await self._remote_request(
                    "POST",
                    f"/api/network/agents/{mid}/link/chat/sync",
                    json_body=req.model_dump(mode="json"),
                )
                data = resp.json()
                total_synced += int(data.get("synced") or 0)
                self._last_synced_seq = max(
                    self._last_synced_seq, int(data.get("last_agent_seq") or 0)
                )
            else:
                res = await self.services.network_agents.sync_chat(mid, req)
                total_synced += res.synced
                self._last_synced_seq = max(self._last_synced_seq, res.last_agent_seq)
        return total_synced

    async def ingest_queued_message(self, queued: NetworkAgentQueuedMessage) -> UUID:
        """Append one queued remote/offline user message to this machine's local chat in arrival order."""
        conversation_id = await self._local_conversation_id()
        message_id = uuid5(conversation_id, f"network-queue:{queued.client_request_id}")
        self._client_request_id_by_message_id[message_id] = queued.client_request_id
        self._sent_at_by_message_id[message_id] = queued.sent_at
        for _ in range(5):
            resource = await self.services.resource(DEFAULT_AGENT_KEY, conversation_id)
            if any(m.id == message_id for m in (resource.messages or [])):
                break
            try:
                await self.services.json_request(
                    "Tsuchi",
                    "POST",
                    f"/api/agents/{DEFAULT_AGENT_KEY}/resources/{conversation_id}/runs",
                    json={
                        "message": {
                            "id": str(message_id),
                            "role": "user",
                            "content": queued.content,
                            "attachment_ids": [],
                            "resource_ids": [],
                            "created_at": datetime.now(UTC).isoformat(),
                        },
                        "expected_version": resource.version,
                        "references": [],
                        "persona_id": None,
                    },
                )
                break
            except ServiceError as error:
                if error.status == 409:
                    continue
                raise
        # Sync immediately so server marks the queued message delivered atomically.
        await self.sync_local_chat_to_server()
        mid = self.machine_id
        if mid is not None:
            ack = NetworkAgentQueuedMessageAck(
                status="delivered",
                delivered_message_id=message_id,
                delivered_at=datetime.now(UTC),
            )
            if self.is_remote:
                await self._remote_request(
                    "POST",
                    f"/api/network/agents/{mid}/link/queue/{queued.id}/ack",
                    json_body=ack.model_dump(mode="json"),
                )
            else:
                await self.services.network_agents.ack_queued_message(
                    mid, queued.id, ack
                )
        return message_id

    async def _queue_local_remote_group_chat_run(
        self, participant_id: UUID, trigger_seq: int
    ) -> None:
        conversation_id = await self._local_conversation_id()
        # Coalesce if a queued remote group_chat run already exists.
        try:
            runs = await self.services.json_request(
                "Tsuchi",
                "GET",
                f"/api/agents/{DEFAULT_AGENT_KEY}/resources/{conversation_id}/runs",
            )
            if isinstance(runs, list):
                for run in runs:
                    if run.get("status") in {"queued", "running"}:
                        trigger = run.get("trigger_event")
                        if (
                            isinstance(trigger, dict)
                            and trigger.get("kind") == "group_chat"
                        ):
                            return
        except ServiceError:
            pass
        event_id = uuid5(
            participant_id, f"remote-group-chat-wake:{participant_id}:{trigger_seq}"
        )
        payload = {
            "source": "remote_server",
            "participant_id": str(participant_id),
            "trigger_seq": trigger_seq,
        }
        await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/agents/{DEFAULT_AGENT_KEY}/resources/{conversation_id}/event-runs",
            json={
                "id": str(event_id),
                "event": {
                    "kind": "group_chat",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            },
        )

    async def _handle_relay_request(self, req: NetworkAgentRelayRequest) -> None:
        mid = self.machine_id
        if mid is None:
            return
        try:
            safe_path = validate_relay_path(req.path)
            url = f"{self._local_api_base_url()}{safe_path}"
            if req.query:
                url = f"{url}?{req.query}"
            body = base64.b64decode(req.body_base64) if req.body_base64 else None
            client = self._get_local_relay_client()
            resp = await client.request(
                req.method,
                url,
                headers=req.headers,
                content=body,
            )
            reply = NetworkAgentRelayResponse(
                ok=True,
                status=resp.status_code,
                headers={k.lower(): v for k, v in resp.headers.items()},
                body_base64=(
                    base64.b64encode(resp.content).decode("ascii")
                    if resp.content
                    else None
                ),
            )
        except ServiceError as exc:
            reply = NetworkAgentRelayResponse(
                ok=False,
                status=exc.status,
                error=str(exc),
                error_code=exc.code,
            )
        except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
            reply = NetworkAgentRelayResponse(
                ok=False,
                status=502,
                error=f"Local agent could not complete the request: {exc}",
                error_code="local_relay_failed",
            )
        try:
            await self._remote_request(
                "POST",
                f"/api/network/agents/{mid}/link/relay/{req.id}",
                json_body=reply.model_dump(mode="json"),
                timeout=10.0,
            )
        except Exception:
            logger.warning(
                "Could not deliver relay reply for %s", req.id, exc_info=True
            )

    async def _handle_stream_relay_request(self, req: NetworkAgentRelayRequest) -> None:
        mid = self.machine_id
        if mid is None:
            return
        stream_upload_url = f"{self._remote_base_url()}/api/network/agents/{mid}/link/relay/{req.id}/stream"
        remote_client = self._get_remote_client()
        try:
            safe_path = validate_relay_path(req.path)
            url = f"{self._local_api_base_url()}{safe_path}"
            if req.query:
                url = f"{url}?{req.query}"
            body = base64.b64decode(req.body_base64) if req.body_base64 else None
            local_client = self._get_local_relay_client()
            async with local_client.stream(
                req.method,
                url,
                headers=req.headers,
                content=body,
                timeout=httpx.Timeout(None, connect=5.0),
            ) as resp:
                upload_headers = {
                    **self._remote_headers(),
                    "x-relay-status": str(resp.status_code),
                    "x-relay-content-type": resp.headers.get(
                        "content-type", "text/event-stream"
                    ),
                }

                async def _iter_upstream() -> AsyncIterator[bytes]:
                    async for chunk in resp.aiter_bytes():
                        if chunk:
                            yield chunk

                await remote_client.post(
                    stream_upload_url,
                    headers=upload_headers,
                    content=_iter_upstream(),
                    timeout=httpx.Timeout(None, connect=10.0),
                )
                return
        except ServiceError as exc:
            err_status, err_msg = exc.status, str(exc)
        except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
            err_status = 502
            err_msg = f"Local agent could not complete the request: {exc}"
        try:
            await remote_client.post(
                stream_upload_url,
                headers={
                    **self._remote_headers(),
                    "x-relay-status": str(err_status),
                    "x-relay-error": err_msg[:500]
                    .replace("\r", " ")
                    .replace("\n", " "),
                },
                timeout=10.0,
            )
        except Exception:
            logger.warning(
                "Could not deliver stream relay error for %s", req.id, exc_info=True
            )

    async def poll_once(self, *, timeout: float = POLL_TIMEOUT_SECONDS) -> None:
        mid = self.machine_id
        if mid is None:
            return
        if not self.is_remote:
            queued = await self.services.network_agents.list_queued_messages(
                mid, status="queued"
            )
            for item in queued:
                await self.ingest_queued_message(item)
            await self.sync_local_chat_to_server()
            return

        resp = await self._remote_request(
            "GET",
            f"/api/network/agents/{mid}/link/poll",
            params={"timeout": timeout},
            timeout=timeout + 10.0,
        )
        poll = NetworkAgentPollResult.model_validate(resp.json())
        for relay_req in poll.relay_requests:
            if relay_req.stream:
                asyncio.create_task(self._handle_stream_relay_request(relay_req))
            else:
                asyncio.create_task(self._handle_relay_request(relay_req))
        for queued in poll.queued_messages:
            await self.ingest_queued_message(queued)
        if poll.group_chat_wakeup and poll.group_chat_participant_id is not None:
            await self._queue_local_remote_group_chat_run(
                poll.group_chat_participant_id, poll.group_chat_latest_seq
            )
        await self.sync_local_chat_to_server()

    # ── Remote Group Chat tool bridge (used by AgentRuns/RunConversation) ─────

    async def read_remote_group_chat(
        self, *, after_seq: int | None = None, limit: int = 100
    ) -> GroupChatRoomSnapshot:
        mid = self.machine_id
        if mid is None or not self.is_remote:
            raise ServiceError("Remote Group Chat link is not active.", 503)
        params: dict[str, Any] = {"limit": limit}
        if after_seq is not None:
            params["after_seq"] = after_seq
        resp = await self._remote_request(
            "GET", f"/api/network/agents/{mid}/link/group-chat", params=params
        )
        return GroupChatRoomSnapshot.model_validate(resp.json())

    async def advance_remote_group_chat_cursor(self, cursor_seq: int) -> None:
        mid = self.machine_id
        if mid is None or not self.is_remote:
            return
        await self._remote_request(
            "POST",
            f"/api/network/agents/{mid}/link/group-chat/cursor",
            json_body={"cursor_seq": cursor_seq},
        )

    async def send_remote_group_chat_message(
        self,
        *,
        content: str,
        handoff_to: str | list[str] | None = None,
        reply_to_message_id: UUID | None = None,
        client_request_id: str | None = None,
        cursor_seq: int | None = None,
    ) -> GroupChatMessageWriteResult:
        mid = self.machine_id
        if mid is None or not self.is_remote:
            raise ServiceError("Remote Group Chat link is not active.", 503)
        target_ids: list[UUID] = []
        if handoff_to:
            raw_targets = (
                [handoff_to] if isinstance(handoff_to, str) else list(handoff_to)
            )
            snapshot = await self.read_remote_group_chat(limit=1)
            by_handle = {
                p.handle.lower(): p.id for p in snapshot.participants if p.enabled
            }
            by_id = {str(p.id): p.id for p in snapshot.participants if p.enabled}
            for raw in raw_targets:
                cleaned = raw.strip().lstrip("@").lower()
                if cleaned in by_handle:
                    target_ids.append(by_handle[cleaned])
                elif raw.strip() in by_id:
                    target_ids.append(by_id[raw.strip()])
        req = NetworkAgentGroupChatReplyRequest(
            content=content,
            handoff_to_participant_ids=target_ids,
            reply_to_message_id=reply_to_message_id,
            client_request_id=client_request_id,
            cursor_seq=cursor_seq,
        )
        resp = await self._remote_request(
            "POST",
            f"/api/network/agents/{mid}/link/group-chat/messages",
            json_body=req.model_dump(mode="json"),
        )
        return GroupChatMessageWriteResult.model_validate(resp.json())

    async def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            self._heartbeat_now.clear()
            has_ready_models = True
            try:
                has_ready_models = await self.sync_heartbeat_and_chat()
            except Exception:
                logger.warning("Network agent heartbeat failed", exc_info=True)
            interval = (
                2.0
                if (self.is_remote and not has_ready_models)
                else HEARTBEAT_INTERVAL_SECONDS
            )
            stop_wait = asyncio.create_task(self._stop.wait())
            wake_wait = asyncio.create_task(self._heartbeat_now.wait())
            try:
                _, pending = await asyncio.wait(
                    {stop_wait, wake_wait},
                    timeout=interval,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            finally:
                for task in (stop_wait, wake_wait):
                    if not task.done():
                        task.cancel()

    async def _poll_loop(self) -> None:
        had_error = False
        while not self._stop.is_set():
            try:
                await self.poll_once(
                    timeout=POLL_TIMEOUT_SECONDS if self.is_remote else 0.0
                )
                if had_error:
                    had_error = False
                    # Kadan Server just came back online: re-advertise local models right away.
                    self._heartbeat_now.set()
            except Exception:
                had_error = True
                logger.warning("Network agent poll failed", exc_info=True)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=3.0)
                except TimeoutError:
                    pass
                continue
            if not self.is_remote:
                try:
                    await asyncio.wait_for(
                        self._stop.wait(), timeout=HOST_POLL_INTERVAL_SECONDS
                    )
                except TimeoutError:
                    pass

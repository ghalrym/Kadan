"""HTTP API routes for Network Kadan Agents, offline queueing, outbound agent link, and live remote relay."""

from __future__ import annotations

import base64
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response

from ..config import ServiceError
from ..network_agent_broker import validate_relay_path
from ..owner_auth import require_owner_auth, require_work_access
from ..pydantic_models.group_chat import (
    GroupChatMessageWriteResult,
    GroupChatParticipant,
    GroupChatRoomSnapshot,
)
from ..pydantic_models.network_agents import (
    NetworkAgent,
    NetworkAgentChatSnapshot,
    NetworkAgentChatSyncRequest,
    NetworkAgentChatSyncResult,
    NetworkAgentGroupChatCursorUpdate,
    NetworkAgentGroupChatReplyRequest,
    NetworkAgentPetRecord,
    NetworkAgentPetUpload,
    NetworkAgentPollResult,
    NetworkAgentPublic,
    NetworkAgentQueuedMessage,
    NetworkAgentQueuedMessageAck,
    NetworkAgentQueuedMessageInput,
    NetworkAgentRelayResponse,
    NetworkAgentUpsert,
    RelayHttpMethod,
)

router = APIRouter(prefix="/api/network/agents", tags=["network-agents"])

SAFE_RELAY_REQUEST_HEADERS = frozenset({"content-type", "accept", "if-none-match"})
SAFE_RELAY_RESPONSE_HEADERS = frozenset(
    {"content-type", "cache-control", "etag", "content-disposition"}
)


@router.get("", response_model=list[NetworkAgentPublic])
async def list_network_agents(
    request: Request,
    include_disabled: bool = False,
) -> list[NetworkAgentPublic]:
    await require_owner_auth(request)
    return await request.app.state.services.network_agents.list_public_agents(
        include_disabled=include_disabled
    )


@router.get("/{machine_id}", response_model=NetworkAgentPublic)
async def get_network_agent(request: Request, machine_id: UUID) -> NetworkAgentPublic:
    await require_owner_auth(request)
    return await request.app.state.services.network_agents.get_public_agent(machine_id)


@router.get("/{machine_id}/pet", response_model=NetworkAgentPetRecord)
async def get_network_agent_pet(
    request: Request, machine_id: UUID
) -> NetworkAgentPetRecord:
    await require_owner_auth(request)
    return await request.app.state.services.network_agents.get_pet(machine_id)


@router.get("/{machine_id}/pet/sprite.png")
async def get_network_agent_pet_sprite(request: Request, machine_id: UUID) -> Response:
    await require_owner_auth(request)
    content = await request.app.state.services.network_agents.get_pet_sprite(machine_id)
    return Response(
        content=content,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=30"},
    )


@router.get("/{machine_id}/chat", response_model=NetworkAgentChatSnapshot)
async def get_network_agent_chat(
    request: Request,
    machine_id: UUID,
    after_seq: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> NetworkAgentChatSnapshot:
    await require_owner_auth(request)
    return await request.app.state.services.network_agents.get_chat_snapshot(
        machine_id, after_seq=after_seq, limit=limit
    )


@router.post(
    "/{machine_id}/messages",
    response_model=NetworkAgentQueuedMessage,
    status_code=201,
)
async def send_network_agent_message(
    request: Request,
    machine_id: UUID,
    body: NetworkAgentQueuedMessageInput,
) -> NetworkAgentQueuedMessage:
    """Queue a 1-on-1 message for a network Kadan agent (works online or offline)."""
    await require_owner_auth(request)
    return await request.app.state.services.network_agents.enqueue_message(
        machine_id, body
    )


@router.api_route(
    "/{machine_id}/relay/{subpath:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
)
async def relay_to_network_agent(
    request: Request,
    machine_id: UUID,
    subpath: str,
) -> Response:
    """Live authenticated HTTP relay to an online remote computer's local API."""
    await require_owner_auth(request)
    services = request.app.state.services
    agent = await services.network_agents.get_agent(machine_id)
    if not agent.agent_enabled:
        raise ServiceError(
            f"{agent.computer_name}'s Kadan agent is turned off.",
            409,
            "network_agent_disabled",
        )
    safe_path = validate_relay_path(subpath)
    method: RelayHttpMethod = request.method.upper()  # type: ignore[assignment]
    forwarded_headers = {
        k.lower(): v
        for k, v in request.headers.items()
        if k.lower() in SAFE_RELAY_REQUEST_HEADERS
    }
    body = await request.body()

    if agent.role == "host":
        # Host machine serves its own local services directly without bouncing through a remote tunnel.
        if safe_path.startswith("/hikari"):
            upstream_path = safe_path[len("/hikari") :] or "/"
            service_name = "Hikari"
        elif safe_path.startswith("/kadan"):
            upstream_path = safe_path[len("/kadan") :] or "/"
            service_name = "Kadan"
        else:
            raise ServiceError(
                "Unsupported host relay path.", 400, "invalid_relay_path"
            )
        if service_name == "Hikari":
            upstream_resp = await services.client.request(
                method,
                f"{services.settings.hikari_url.rstrip('/')}{upstream_path}",
                params=request.query_params,
                headers=services.auth_headers(forwarded_headers),
                content=body if body else None,
            )
        else:
            # Forward to this same host ASGI app over loopback or direct self call?
            # Callers targeting the host already hit /kadan/* directly; support Hikari and Kadan cleanly.
            raise ServiceError(
                "Use direct local routes for the host computer.",
                400,
                "relay_host_direct",
            )
        resp_headers = {
            k: v
            for k, v in upstream_resp.headers.items()
            if k.lower() in SAFE_RELAY_RESPONSE_HEADERS
        }
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
        )

    if not agent.online or not services.network_agent_broker.has_listener(machine_id):
        raise ServiceError(
            f"{agent.computer_name} is offline. Open Kadan there to view its Space, routines, plugins, or AI models.",
            409,
            "computer_offline",
        )

    reply = await services.network_agent_broker.dispatch_relay(
        machine_id,
        method,
        safe_path,
        query=request.url.query,
        headers=forwarded_headers,
        body=body,
    )
    raw_body = base64.b64decode(reply.body_base64) if reply.body_base64 else b""
    resp_headers = {
        k: v
        for k, v in reply.headers.items()
        if k.lower() in SAFE_RELAY_RESPONSE_HEADERS
    }
    return Response(content=raw_body, status_code=reply.status, headers=resp_headers)


# ── Outbound Agent Link routes (Device Token / Owner Auth scoped to machine_id) ──


@router.put("/{machine_id}/link/heartbeat", response_model=NetworkAgent)
async def link_heartbeat(
    request: Request,
    machine_id: UUID,
    body: NetworkAgentUpsert,
) -> NetworkAgent:
    device = await require_work_access(request, machine_id=machine_id)
    if device is not None and body.role != "remote":
        raise ServiceError(
            "Connected computers must register with remote role.",
            403,
            "machine_access_denied",
        )
    return await request.app.state.services.network_agents.upsert_agent(
        machine_id, body
    )


@router.post("/{machine_id}/link/offline", response_model=NetworkAgent)
async def link_offline(request: Request, machine_id: UUID) -> NetworkAgent:
    await require_work_access(request, machine_id=machine_id)
    services = request.app.state.services
    agent = await services.network_agents.mark_offline(machine_id)
    services.network_agent_broker.disconnect(
        machine_id,
        f"{agent.computer_name} went offline.",
    )
    return agent


@router.put("/{machine_id}/link/pet", response_model=NetworkAgentPetRecord)
async def link_upload_pet(
    request: Request,
    machine_id: UUID,
    body: NetworkAgentPetUpload,
) -> NetworkAgentPetRecord:
    await require_work_access(request, machine_id=machine_id)
    return await request.app.state.services.network_agents.upload_pet(machine_id, body)


@router.post("/{machine_id}/link/chat/sync", response_model=NetworkAgentChatSyncResult)
async def link_sync_chat(
    request: Request,
    machine_id: UUID,
    body: NetworkAgentChatSyncRequest,
) -> NetworkAgentChatSyncResult:
    await require_work_access(request, machine_id=machine_id)
    return await request.app.state.services.network_agents.sync_chat(machine_id, body)


@router.post(
    "/{machine_id}/link/queue/{queued_id}/ack",
    response_model=NetworkAgentQueuedMessage,
)
async def link_ack_queued_message(
    request: Request,
    machine_id: UUID,
    queued_id: UUID,
    body: NetworkAgentQueuedMessageAck,
) -> NetworkAgentQueuedMessage:
    await require_work_access(request, machine_id=machine_id)
    return await request.app.state.services.network_agents.ack_queued_message(
        machine_id, queued_id, body
    )


@router.get("/{machine_id}/link/poll", response_model=NetworkAgentPollResult)
async def link_poll(
    request: Request,
    machine_id: UUID,
    timeout: Annotated[float, Query(ge=0.0, le=25.0)] = 20.0,
) -> NetworkAgentPollResult:
    await require_work_access(request, machine_id=machine_id)
    services = request.app.state.services
    broker = services.network_agent_broker

    async def _collect() -> NetworkAgentPollResult:
        relays = broker.drain_pending_relays(machine_id)
        queued = await services.network_agents.list_queued_messages(
            machine_id, status="queued"
        )
        (
            gc_wake,
            gc_pid,
            gc_seq,
        ) = await services.network_agents.pending_group_chat_wakeup(machine_id)
        return NetworkAgentPollResult(
            relay_requests=relays,
            queued_messages=queued,
            group_chat_wakeup=gc_wake,
            group_chat_participant_id=gc_pid,
            group_chat_latest_seq=gc_seq,
        )

    event = broker.register_listener(machine_id, ttl=timeout + 15.0)
    result = await _collect()
    if (
        result.relay_requests
        or result.queued_messages
        or result.group_chat_wakeup
        or timeout <= 0
    ):
        return result

    signalled = await broker.wait_for_event(machine_id, event=event, timeout=timeout)
    if not signalled:
        return result
    # Re-verify device access in case computer was revoked while waiting.
    await require_work_access(request, machine_id=machine_id)
    return await _collect()


@router.post("/{machine_id}/link/relay/{request_id}", status_code=204)
async def link_complete_relay(
    request: Request,
    machine_id: UUID,
    request_id: UUID,
    body: NetworkAgentRelayResponse,
) -> Response:
    await require_work_access(request, machine_id=machine_id)
    request.app.state.services.network_agent_broker.complete_relay(
        machine_id, request_id, body
    )
    return Response(status_code=204)


@router.get("/{machine_id}/link/group-chat", response_model=GroupChatRoomSnapshot)
async def link_read_group_chat(
    request: Request,
    machine_id: UUID,
    after_seq: Annotated[int | None, Query(ge=0)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> GroupChatRoomSnapshot:
    await require_work_access(request, machine_id=machine_id)
    services = request.app.state.services
    agent = await services.network_agents.get_agent(machine_id)
    if not agent.agent_enabled or agent.group_chat_participant_id is None:
        raise ServiceError(
            "This computer's Kadan agent is not enabled in Group Chat.",
            409,
            "network_agent_disabled",
        )
    room = await services.group_chat.default_room()
    participants = await services.group_chat.list_public_participants(room.id)
    page = await services.group_chat.list_messages(
        room.id, after_seq=after_seq, limit=limit
    )
    return GroupChatRoomSnapshot(
        room=page.room,
        participants=participants,
        messages=page.messages,
        latest_seq=page.latest_seq,
        has_more=page.has_more,
        turn_cap_reached=page.room.consecutive_agent_turns
        >= page.room.max_consecutive_agent_turns,
        mcp_url="",
        public_url=None,
        plugin_readiness=None,
    )


@router.post(
    "/{machine_id}/link/group-chat/cursor", response_model=GroupChatParticipant
)
async def link_advance_group_chat_cursor(
    request: Request,
    machine_id: UUID,
    body: NetworkAgentGroupChatCursorUpdate,
) -> GroupChatParticipant:
    await require_work_access(request, machine_id=machine_id)
    services = request.app.state.services
    agent = await services.network_agents.get_agent(machine_id)
    if not agent.agent_enabled or agent.group_chat_participant_id is None:
        raise ServiceError(
            "This computer's Kadan agent is not enabled in Group Chat.",
            409,
            "network_agent_disabled",
        )
    room = await services.group_chat.default_room()
    return await services.group_chat.touch_participant(
        room.id,
        agent.group_chat_participant_id,
        cursor_seq=body.cursor_seq,
    )


@router.post(
    "/{machine_id}/link/group-chat/messages",
    response_model=GroupChatMessageWriteResult,
    status_code=201,
)
async def link_post_group_chat_reply(
    request: Request,
    machine_id: UUID,
    body: NetworkAgentGroupChatReplyRequest,
) -> GroupChatMessageWriteResult:
    await require_work_access(request, machine_id=machine_id)
    services = request.app.state.services
    agent = await services.network_agents.get_agent(machine_id)
    if not agent.agent_enabled or agent.group_chat_participant_id is None:
        raise ServiceError(
            "This computer's Kadan agent is not enabled in Group Chat.",
            409,
            "network_agent_disabled",
        )
    room = await services.group_chat.default_room()
    result = await services.group_chat.create_message(
        room.id,
        sender_kind="kadan_agent",
        sender_name=agent.display_name,
        content=body.content,
        participant_id=agent.group_chat_participant_id,
        handoff_to_participant_ids=body.handoff_to_participant_ids,
        reply_to_message_id=body.reply_to_message_id,
        client_request_id=body.client_request_id,
        trigger_kadan_wake=True,
    )
    next_cursor = max(body.cursor_seq or 0, result.message.seq)
    await services.group_chat.touch_participant(
        room.id,
        agent.group_chat_participant_id,
        cursor_seq=next_cursor,
    )
    return result

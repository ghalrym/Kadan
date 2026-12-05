"""HTTP API routes for Network Kadan Agents, offline queueing, outbound agent link, and live remote relay."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import StreamingResponse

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
    NetworkModelPoolSnapshot,
    RelayHttpMethod,
)

router = APIRouter(prefix="/api/network/agents", tags=["network-agents"])
pool_router = APIRouter(prefix="/api/network", tags=["network-models"])

SAFE_RELAY_REQUEST_HEADERS = frozenset({"content-type", "accept", "if-none-match"})
SAFE_RELAY_RESPONSE_HEADERS = frozenset(
    {"content-type", "cache-control", "etag", "content-disposition"}
)
SESSION_AFFINITY_HEADER = "x-kadan-session-affinity"
RELAY_STATUS_HEADER = "x-relay-status"
RELAY_CONTENT_TYPE_HEADER = "x-relay-content-type"
RELAY_ERROR_HEADER = "x-relay-error"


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
    services = request.app.state.services
    agent = await services.network_agents.upsert_agent(machine_id, body)
    if body.role == "remote":
        services.model_pool.upsert_remote(machine_id, body)
    return agent


@router.post("/{machine_id}/link/offline", response_model=NetworkAgent)
async def link_offline(request: Request, machine_id: UUID) -> NetworkAgent:
    await require_work_access(request, machine_id=machine_id)
    services = request.app.state.services
    agent = await services.network_agents.mark_offline(machine_id)
    services.model_pool.remove_remote(machine_id)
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


@router.post("/{machine_id}/link/relay/{request_id}/stream", status_code=204)
async def link_stream_relay(
    request: Request,
    machine_id: UUID,
    request_id: UUID,
) -> Response:
    """Receive a live streaming response body from a connected computer."""
    await require_work_access(request, machine_id=machine_id)
    broker = request.app.state.services.network_agent_broker
    raw_status = request.headers.get(RELAY_STATUS_HEADER, "200")
    try:
        status_code = max(100, min(599, int(raw_status)))
    except ValueError:
        status_code = 502
    relay_headers: dict[str, str] = {}
    ct = request.headers.get(RELAY_CONTENT_TYPE_HEADER)
    if ct:
        relay_headers["content-type"] = ct
    pending = broker.start_stream_relay(
        machine_id, request_id, status=status_code, headers=relay_headers
    )
    err_header = request.headers.get(RELAY_ERROR_HEADER)
    if err_header:
        broker.finish_stream_relay(
            pending,
            error=ServiceError(err_header, status_code, "remote_stream_error"),
        )
        return Response(status_code=204)
    try:
        async for chunk in request.stream():
            if not await broker.push_stream_chunk(pending, chunk):
                break
        broker.finish_stream_relay(pending)
    except (OSError, RuntimeError, ValueError, ServiceError, httpx.HTTPError) as exc:
        broker.finish_stream_relay(
            pending,
            error=ServiceError(
                f"Remote stream interrupted: {exc}", 502, "remote_stream_interrupted"
            ),
        )
    except BaseException:
        broker.finish_stream_relay(
            pending,
            error=ServiceError(
                "Remote stream was cancelled.", 499, "remote_stream_cancelled"
            ),
        )
        raise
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


# ── Unified Model Pool & Worker-First Federated Inference Router ──────────────


@pool_router.get("/models", response_model=NetworkModelPoolSnapshot)
async def list_network_models(request: Request) -> NetworkModelPoolSnapshot:
    """Return the unified pool of ready LLM models across the server and connected computers."""
    await require_work_access(request, allow_any_device=True)
    services = request.app.state.services
    return await services.model_pool.snapshot(
        services, broker=services.network_agent_broker
    )


@pool_router.post("/inference/chat/completions")
async def route_network_chat_completion(request: Request) -> Response:
    """Route a chat completion across subscribed workers: split by worker first, then subagent."""
    await require_work_access(request, allow_any_device=True)
    services = request.app.state.services
    raw_body = await request.body()
    try:
        payload = json.loads(raw_body) if raw_body else {}
    except ValueError as exc:
        raise ServiceError("Invalid JSON request body.", 400, "invalid_json") from exc
    if not isinstance(payload, dict):
        raise ServiceError("Request body must be a JSON object.", 400, "invalid_json")

    raw_model = payload.get("model")
    requested_model = (
        raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    )
    affinity_key = request.headers.get(SESSION_AFFINITY_HEADER) or None
    tried: set[UUID] = set()
    last_error: ServiceError | None = None

    for _attempt in range(3):
        selected = await services.model_pool.select_worker(
            services,
            requested_model,
            affinity_key=affinity_key,
            exclude_machine_ids=tried,
            broker=services.network_agent_broker,
        )
        if selected is None:
            break
        member, matched_entry = selected
        tried.add(member.machine_id)

        forward_payload = payload
        if requested_model != matched_entry.id:
            forward_payload = {**payload, "model": matched_entry.id}
        forward_bytes = json.dumps(forward_payload).encode("utf-8")
        worker_headers = {
            "X-Kadan-Worker-Machine-Id": str(member.machine_id),
            "X-Kadan-Worker-Name": member.computer_name,
            "X-Kadan-Worker-Role": member.role,
        }

        lease_cm = services.model_pool.lease(member, affinity_key=affinity_key)
        await lease_cm.__aenter__()
        try:
            if member.role == "host":
                hikari_url = (
                    f"{services.settings.hikari_url.rstrip('/')}/v1/chat/completions"
                )
                stream_cm = services.client.stream(
                    "POST",
                    hikari_url,
                    content=forward_bytes,
                    headers=services.auth_headers(
                        {
                            "Content-Type": "application/json",
                            "Accept": "text/event-stream, application/json",
                        }
                    ),
                    timeout=httpx.Timeout(None, connect=10.0),
                )
                try:
                    upstream = await stream_cm.__aenter__()
                except httpx.HTTPError as exc:
                    await lease_cm.__aexit__(None, None, None)
                    last_error = ServiceError(
                        f"Local Hikari is unavailable: {exc}",
                        503,
                        "hikari_unavailable",
                    )
                    continue

                if upstream.status_code >= 500:
                    err_body = await upstream.aread()
                    await stream_cm.__aexit__(None, None, None)
                    await lease_cm.__aexit__(None, None, None)
                    last_error = ServiceError(
                        err_body.decode("utf-8", errors="replace").strip()
                        or f"Hikari returned HTTP {upstream.status_code}.",
                        upstream.status_code,
                        "hikari_error",
                    )
                    continue

                content_type = upstream.headers.get("content-type", "text/event-stream")
                status_code = upstream.status_code

                async def _stream_host(
                    _upstream=upstream,
                    _stream_cm=stream_cm,
                    _lease_cm=lease_cm,
                ) -> AsyncIterator[bytes]:
                    try:
                        async for chunk in _upstream.aiter_bytes():
                            if chunk:
                                yield chunk
                    finally:
                        await _stream_cm.__aexit__(None, None, None)
                        await _lease_cm.__aexit__(None, None, None)

                return StreamingResponse(
                    _stream_host(),
                    status_code=status_code,
                    media_type=content_type,
                    headers={
                        **worker_headers,
                        "Cache-Control": "no-cache",
                    },
                )

            # Remote connected computer: stream via the authenticated outbound link.
            try:
                (
                    _req_id,
                    head,
                    chunk_iter,
                ) = await services.network_agent_broker.open_stream_relay(
                    member.machine_id,
                    "POST",
                    "/hikari/v1/chat/completions",
                    headers={
                        "content-type": "application/json",
                        "accept": "text/event-stream, application/json",
                    },
                    body=forward_bytes,
                )
            except ServiceError as exc:
                await lease_cm.__aexit__(None, None, None)
                last_error = exc
                if exc.code in {"computer_offline", "computer_timeout"}:
                    continue
                raise

            content_type = head.headers.get("content-type", "text/event-stream")

            async def _stream_remote(
                _chunk_iter=chunk_iter,
                _lease_cm=lease_cm,
            ) -> AsyncIterator[bytes]:
                try:
                    async for chunk in _chunk_iter:
                        yield chunk
                finally:
                    await _lease_cm.__aexit__(None, None, None)

            return StreamingResponse(
                _stream_remote(),
                status_code=head.status,
                media_type=content_type,
                headers={
                    **worker_headers,
                    "Cache-Control": "no-cache",
                },
            )
        except BaseException:
            await lease_cm.__aexit__(None, None, None)
            raise

    if last_error is not None:
        raise last_error
    detail = (
        f"No connected Kadan worker currently serves model '{requested_model}'."
        if requested_model
        else "No connected Kadan language model worker is ready right now."
    )
    raise ServiceError(detail, 503, "no_worker_for_model")

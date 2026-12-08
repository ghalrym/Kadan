"""HTTP API routes for Kadan Regular Chat threads, streaming turns, and imports."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID, uuid5

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import StreamingResponse

from ...config import ServiceError
from ...owner_auth import require_owner_auth
from ...pydantic_models.regular_chat import (
    DEFAULT_REGULAR_CHAT_TITLE,
    RegularChatMemoryCursorUpdate,
    RegularChatMessageImportRequest,
    RegularChatMessageImportResult,
    RegularChatMessageInput,
    RegularChatMessagePostResponse,
    RegularChatMessageView,
    RegularChatThread,
    RegularChatThreadCreate,
    RegularChatThreadDetail,
    RegularChatThreadPage,
    RegularChatThreadRename,
    RegularChatTurn,
    RegularChatTurnClaimRequest,
    RegularChatTurnCompleteInput,
    RegularChatTurnCompleteResponse,
    RegularChatTurnEventInput,
    RegularChatTurnFailInput,
    RegularChatUserMessageCreate,
)
from ...pydantic_models.resources import AgentKey
from ...regular_chat_broker import TERMINAL_TURN_STATUSES, format_sse_event

router = APIRouter(dependencies=[Depends(require_owner_auth)])

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-store",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _should_auto_title(thread: RegularChatThread, requested: bool) -> bool:
    return (
        requested
        and thread.title.strip() == DEFAULT_REGULAR_CHAT_TITLE
        and thread.message_count <= 2
    )


def _parse_last_event_id(request: Request, after_event_id: int) -> int:
    if after_event_id > 0:
        return after_event_id
    raw = (request.headers.get("last-event-id") or "").strip()
    if not raw:
        return 0
    try:
        parsed = int(raw)
    except ValueError:
        return 0
    return max(0, parsed)


def _validate_list_thread_params(
    *,
    external_source: str | None,
    external_id: str | None,
    offset: int,
    cursor: str | None,
) -> tuple[str | None, str | None]:
    if cursor is not None and offset > 0:
        raise ServiceError("Specify cursor or offset, not both.", 422, "invalid_query")
    source_filter: str | None = None
    if external_source is not None:
        source_filter = external_source.strip()
        if not source_filter:
            raise ServiceError("external_source cannot be blank.", 422, "invalid_query")
    ext_id_filter: str | None = None
    if external_id is not None:
        ext_id_filter = external_id.strip()
        if not ext_id_filter:
            raise ServiceError("external_id cannot be blank.", 422, "invalid_query")
    return source_filter, ext_id_filter


def _validate_message_page_params(
    *,
    after_seq: int | None,
    before_seq: int | None,
    offset: int | None,
) -> None:
    if offset is not None and (after_seq is not None or before_seq is not None):
        raise ServiceError(
            "Specify either offset or after_seq/before_seq, not both.",
            422,
            "invalid_query",
        )


async def _read_thread_detail(
    request: Request,
    key: AgentKey,
    thread_id: UUID,
    *,
    after_seq: int | None,
    before_seq: int | None,
    offset: int | None,
    limit: int,
) -> RegularChatThreadDetail:
    _validate_message_page_params(
        after_seq=after_seq, before_seq=before_seq, offset=offset
    )
    services = request.app.state.services
    page = await services.regular_chat.list_messages(
        key,
        thread_id,
        after_seq=after_seq,
        before_seq=before_seq,
        offset=offset,
        limit=limit,
    )
    hydrated = await services.regular_chat.hydrate_messages(key, page.messages)
    active_turn = services.regular_chat_turns.active_turn_for_thread(key, thread_id)
    return RegularChatThreadDetail(
        thread=page.thread,
        messages=hydrated,
        total=page.total,
        latest_seq=page.latest_seq,
        has_more=page.has_more,
        next_after_seq=page.next_after_seq,
        next_before_seq=page.next_before_seq,
        active_turn=active_turn,
    )


async def _post_user_message_and_enqueue(
    request: Request,
    key: AgentKey,
    thread_id: UUID,
    value: RegularChatUserMessageCreate,
    *,
    force_trigger_reply: bool = False,
) -> tuple[RegularChatThread, RegularChatMessageView, bool, RegularChatTurn | None]:
    services = request.app.state.services
    broker = services.regular_chat_turns
    should_trigger = force_trigger_reply or value.trigger_reply

    if should_trigger:
        active = broker.active_turn_for_thread(key, thread_id)
        if active is not None and active.user_message_id != value.message_id:
            raise ServiceError(
                "A reply is already being generated in this chat. Wait for it to finish or cancel it first.",
                409,
                "turn_in_progress",
            )

    write_result = await services.regular_chat.append_message(
        key,
        thread_id,
        RegularChatMessageInput(
            id=value.message_id,
            role="user",
            content=value.content,
            attachment_ids=value.attachment_ids,
            external_id=value.external_id,
            expected_version=value.expected_version,
        ),
    )
    hydrated = (
        await services.regular_chat.hydrate_messages(key, [write_result.message])
    )[0]

    turn: RegularChatTurn | None = None
    if should_trigger:
        if write_result.created:
            turn, _ = broker.enqueue(
                agent_key=key,
                thread=write_result.thread,
                user_message=hydrated,
                auto_title=_should_auto_title(write_result.thread, value.auto_title),
            )
        else:
            try:
                turn = broker.get_turn(key, thread_id, hydrated.id)
            except ServiceError as error:
                if error.status != 404:
                    raise
                turn = None

    return write_result.thread, hydrated, write_result.created, turn


# ── Thread Management ────────────────────────────────────────────────────────


@router.get("/api/agents/{key}/chats", response_model=RegularChatThreadPage)
async def list_chats(
    key: AgentKey,
    request: Request,
    q: Annotated[str, Query(max_length=500)] = "",
    external_source: Annotated[str | None, Query(max_length=64)] = None,
    external_id: Annotated[str | None, Query(max_length=256)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> RegularChatThreadPage:
    source_filter, ext_id_filter = _validate_list_thread_params(
        external_source=external_source,
        external_id=external_id,
        offset=offset,
        cursor=cursor,
    )
    return await request.app.state.services.regular_chat.list_threads(
        key,
        q=q,
        external_source=source_filter,
        external_id=ext_id_filter,
        limit=limit,
        offset=offset,
        cursor=cursor,
    )


@router.post(
    "/api/agents/{key}/chats",
    response_model=RegularChatThread,
    status_code=201,
)
async def create_chat(
    key: AgentKey,
    value: RegularChatThreadCreate,
    request: Request,
    response: Response,
) -> RegularChatThread:
    result = await request.app.state.services.regular_chat.create_thread(key, value)
    if not result.created:
        response.status_code = 200
    return result.thread


@router.get(
    "/api/agents/{key}/chats/{thread_id}",
    response_model=RegularChatThreadDetail,
)
async def get_chat(
    key: AgentKey,
    thread_id: UUID,
    request: Request,
    after_seq: Annotated[int | None, Query(ge=0)] = None,
    before_seq: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int | None, Query(ge=0, le=1_000_000)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> RegularChatThreadDetail:
    return await _read_thread_detail(
        request,
        key,
        thread_id,
        after_seq=after_seq,
        before_seq=before_seq,
        offset=offset,
        limit=limit,
    )


@router.get(
    "/api/agents/{key}/chats/{thread_id}/messages",
    response_model=RegularChatThreadDetail,
)
async def list_chat_messages(
    key: AgentKey,
    thread_id: UUID,
    request: Request,
    after_seq: Annotated[int | None, Query(ge=0)] = None,
    before_seq: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int | None, Query(ge=0, le=1_000_000)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> RegularChatThreadDetail:
    return await _read_thread_detail(
        request,
        key,
        thread_id,
        after_seq=after_seq,
        before_seq=before_seq,
        offset=offset,
        limit=limit,
    )


@router.patch(
    "/api/agents/{key}/chats/{thread_id}",
    response_model=RegularChatThread,
)
@router.put(
    "/api/agents/{key}/chats/{thread_id}",
    response_model=RegularChatThread,
)
async def rename_chat(
    key: AgentKey,
    thread_id: UUID,
    value: RegularChatThreadRename,
    request: Request,
) -> RegularChatThread:
    return await request.app.state.services.regular_chat.rename_thread(
        key, thread_id, value
    )


@router.delete("/api/agents/{key}/chats/{thread_id}", status_code=204)
async def delete_chat(
    key: AgentKey,
    thread_id: UUID,
    request: Request,
    expected_version: Annotated[int | None, Query(ge=1)] = None,
) -> Response:
    services = request.app.state.services
    await services.regular_chat.delete_thread(
        key, thread_id, expected_version=expected_version
    )
    services.regular_chat_turns.cancel_thread(key, thread_id)
    return Response(status_code=204)


# ── Interactive Turns, Attachments & Streaming ───────────────────────────────


@router.post(
    "/api/agents/{key}/chats/{thread_id}/messages",
    response_model=RegularChatMessagePostResponse,
    status_code=201,
)
async def post_chat_message(
    key: AgentKey,
    thread_id: UUID,
    value: RegularChatUserMessageCreate,
    request: Request,
    response: Response,
) -> RegularChatMessagePostResponse:
    thread, message, created, turn = await _post_user_message_and_enqueue(
        request, key, thread_id, value
    )
    if not created:
        response.status_code = 200
    return RegularChatMessagePostResponse(
        thread=thread,
        message=message,
        created=created,
        turn=turn,
    )


@router.post("/api/agents/{key}/chats/{thread_id}/messages/stream")
async def stream_chat_message(
    key: AgentKey,
    thread_id: UUID,
    value: RegularChatUserMessageCreate,
    request: Request,
) -> StreamingResponse:
    thread, message, _, turn = await _post_user_message_and_enqueue(
        request, key, thread_id, value, force_trigger_reply=True
    )
    broker = request.app.state.services.regular_chat_turns

    if turn is None:

        async def _single_saved() -> AsyncIterator[str]:
            yield format_sse_event(
                1,
                "message_saved",
                {
                    "turn_id": str(message.id),
                    "thread": thread.model_dump(mode="json"),
                    "message": message.model_dump(mode="json"),
                },
            )

        return StreamingResponse(
            _single_saved(),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    return StreamingResponse(
        broker.subscribe(key, thread_id, turn.id, after_event_id=0),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.get("/api/agents/{key}/chats/{thread_id}/events")
async def stream_chat_events(
    key: AgentKey,
    thread_id: UUID,
    request: Request,
    turn_id: UUID | None = None,
    after_event_id: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    services = request.app.state.services
    broker = services.regular_chat_turns
    resolved_turn_id = turn_id
    if resolved_turn_id is None:
        latest = broker.latest_turn_for_thread(key, thread_id)
        if latest is None:
            # Verify the thread exists so unknown thread IDs return a clear 404.
            await services.regular_chat.get_thread(key, thread_id)
            raise ServiceError(
                "No reply stream is active for this chat.",
                404,
                "turn_not_found",
            )
        resolved_turn_id = latest.id
    else:
        broker.get_turn(key, thread_id, resolved_turn_id)

    cursor = _parse_last_event_id(request, after_event_id)
    return StreamingResponse(
        broker.subscribe(key, thread_id, resolved_turn_id, after_event_id=cursor),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


# ── Historical Import / Idempotent Bulk Upsert ───────────────────────────────


@router.post(
    "/api/agents/{key}/chats/{thread_id}/messages/import",
    response_model=RegularChatMessageImportResult,
    status_code=201,
)
@router.post(
    "/api/agents/{key}/chats/{thread_id}/messages/batch",
    response_model=RegularChatMessageImportResult,
    status_code=201,
)
async def import_chat_messages(
    key: AgentKey,
    thread_id: UUID,
    value: RegularChatMessageImportRequest,
    request: Request,
    response: Response,
) -> RegularChatMessageImportResult:
    result = await request.app.state.services.regular_chat.import_messages(
        key, thread_id, value
    )
    if result.created_count == 0:
        response.status_code = 200
    return result


# ── Cognitive Memory v2 Cursor ───────────────────────────────────────────────


@router.put(
    "/api/agents/{key}/chats/{thread_id}/memory-cursor",
    response_model=RegularChatThread,
)
async def update_chat_memory_cursor(
    key: AgentKey,
    thread_id: UUID,
    value: RegularChatMemoryCursorUpdate,
    request: Request,
) -> RegularChatThread:
    return await request.app.state.services.regular_chat.update_memory_cursor(
        key, thread_id, value
    )


# ── Neutral Runner Handoff & Turn Lifecycle ──────────────────────────────────


@router.post(
    "/api/regular-chat/turns/claim",
    response_model=RegularChatTurn | None,
)
async def claim_regular_chat_turn(
    value: RegularChatTurnClaimRequest, request: Request
) -> RegularChatTurn | Response:
    turn = await request.app.state.services.regular_chat_turns.claim(
        worker_id=value.worker_id,
        agent_keys=value.agent_keys,
        wait_seconds=value.wait_seconds,
    )
    if turn is None:
        return Response(status_code=204)
    return turn


@router.get(
    "/api/agents/{key}/chats/{thread_id}/turns/{turn_id}",
    response_model=RegularChatTurn,
)
async def get_regular_chat_turn(
    key: AgentKey, thread_id: UUID, turn_id: UUID, request: Request
) -> RegularChatTurn:
    return request.app.state.services.regular_chat_turns.get_turn(
        key, thread_id, turn_id
    )


@router.post(
    "/api/agents/{key}/chats/{thread_id}/turns/{turn_id}/events",
    response_model=RegularChatTurn,
)
async def publish_regular_chat_turn_event(
    key: AgentKey,
    thread_id: UUID,
    turn_id: UUID,
    value: RegularChatTurnEventInput,
    request: Request,
) -> RegularChatTurn:
    services = request.app.state.services
    broker = services.regular_chat_turns
    if value.kind == "delta":
        assert value.delta is not None
        return broker.publish_delta(key, thread_id, turn_id, value.delta)
    if value.kind == "sources":
        assert value.sources is not None
        return broker.publish_sources(key, thread_id, turn_id, value.sources)
    assert value.title is not None
    # Verify turn is active before attempting to update the thread title.
    current = broker.get_turn(key, thread_id, turn_id)
    if current.status in TERMINAL_TURN_STATUSES:
        raise ServiceError(
            "This chat reply turn has already ended.", 409, "turn_not_active"
        )
    renamed: RegularChatThread | None = None
    if value.apply_title:
        renamed = await services.regular_chat.auto_title_if_default(
            key, thread_id, value.title
        )
    return broker.publish_title_updated(
        key,
        thread_id,
        turn_id,
        renamed.title if renamed is not None else value.title,
        thread=renamed,
    )


@router.post(
    "/api/agents/{key}/chats/{thread_id}/turns/{turn_id}/complete",
    response_model=RegularChatTurnCompleteResponse,
)
async def complete_regular_chat_turn(
    key: AgentKey,
    thread_id: UUID,
    turn_id: UUID,
    value: RegularChatTurnCompleteInput,
    request: Request,
) -> RegularChatTurnCompleteResponse:
    services = request.app.state.services
    broker = services.regular_chat_turns
    turn = broker.get_turn(key, thread_id, turn_id)
    if turn.status in TERMINAL_TURN_STATUSES:
        raise ServiceError(
            "This chat reply turn has already ended.", 409, "turn_not_active"
        )

    if value.already_persisted_message_id is not None:
        page = await services.regular_chat.list_messages(key, thread_id, limit=500)
        saved_message = next(
            (
                item
                for item in page.messages
                if item.id == value.already_persisted_message_id
                and item.role == "assistant"
            ),
            None,
        )
        if saved_message is None:
            raise ServiceError(
                "The saved assistant reply was not found in this chat.",
                404,
                "message_not_found",
            )
        thread = page.thread
    else:
        final_content = (
            value.content if value.content is not None else turn.assistant_content
        )
        if not final_content.strip() and not value.attachment_ids:
            raise ServiceError(
                "Assistant reply requires text or at least one attachment.",
                422,
                "empty_reply",
            )
        assistant_message_id = value.message_id or uuid5(
            turn.id, "regular-chat-assistant"
        )
        final_sources = (
            value.sources if value.sources is not None else list(turn.sources)
        )
        write_result = await services.regular_chat.append_message(
            key,
            thread_id,
            RegularChatMessageInput(
                id=assistant_message_id,
                role="assistant",
                content=final_content,
                attachment_ids=value.attachment_ids,
                sources=final_sources,
            ),
        )
        thread = write_result.thread
        saved_message = write_result.message

    # Re-check in case the turn was cancelled while persisting.
    latest_turn = broker.get_turn(key, thread_id, turn_id)
    if latest_turn.status in TERMINAL_TURN_STATUSES:
        raise ServiceError(
            "This chat reply turn has already ended.", 409, "turn_not_active"
        )

    if value.title is not None:
        renamed = await services.regular_chat.auto_title_if_default(
            key, thread_id, value.title
        )
        if renamed is not None:
            thread = renamed
            broker.publish_title_updated(
                key, thread_id, turn_id, renamed.title, thread=renamed
            )

    hydrated = (await services.regular_chat.hydrate_messages(key, [saved_message]))[0]
    completed_turn = broker.complete(
        key, thread_id, turn_id, thread=thread, message=hydrated
    )
    return RegularChatTurnCompleteResponse(
        turn=completed_turn,
        thread=thread,
        message=hydrated,
    )


@router.post(
    "/api/agents/{key}/chats/{thread_id}/turns/{turn_id}/fail",
    response_model=RegularChatTurn,
)
async def fail_regular_chat_turn(
    key: AgentKey,
    thread_id: UUID,
    turn_id: UUID,
    value: RegularChatTurnFailInput,
    request: Request,
) -> RegularChatTurn:
    return request.app.state.services.regular_chat_turns.fail(
        key,
        thread_id,
        turn_id,
        error=value.error,
        code=value.code,
    )


@router.post(
    "/api/agents/{key}/chats/{thread_id}/turns/{turn_id}/cancel",
    response_model=RegularChatTurn,
)
async def cancel_regular_chat_turn(
    key: AgentKey, thread_id: UUID, turn_id: UUID, request: Request
) -> RegularChatTurn:
    return request.app.state.services.regular_chat_turns.cancel(key, thread_id, turn_id)

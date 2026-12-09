"""Neutral, persona-free Regular Chat execution, auto-titling, and Cognitive Memory v2 learning bridge."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

import httpx
from kadan_tracing import traced
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import ValidationError
from pydantic_core import from_json

from ..api.config import ServiceError
from ..api.memory_context import (
    CORE_MEMORIES_MAX_CHARS,
    OBSERVATIONS_MAX_CHARS,
    RECALL_MAX_CHARS,
    build_core_memories_snapshot,
    format_core_memories_section,
    recall_archival_memories,
)
from ..api.owner_auth import LOCAL_AUTH_TOKEN_HEADER
from ..api.pydantic_models.regular_chat import (
    DEFAULT_REGULAR_CHAT_TITLE,
    RegularChatMemoryCursorUpdate,
    RegularChatMessage,
    RegularChatThread,
    RegularChatThreadRename,
    RegularChatTurn,
    RegularChatTurnClaimRequest,
    RegularChatTurnCompleteInput,
    RegularChatTurnCompleteResponse,
    RegularChatTurnEventInput,
    RegularChatTurnFailInput,
)
from ..api.pydantic_models.resources import Message
from ..api.regular_chat_broker import TERMINAL_TURN_STATUSES
from ..api.regular_chat_client import suggest_fallback_title
from .agent_inference import AgentInference
from .agent_runs import (
    CHAT_DRY_ALLOWED_LENGTH,
    CHAT_DRY_BASE,
    CHAT_DRY_MULTIPLIER,
    CHAT_MIN_P,
    CHAT_PRESENCE_PENALTY,
    CHAT_REASONING_EFFORT,
    CHAT_TEMPERATURE,
    CHAT_TOP_P,
    QWEN4_CHAT_MIN_P,
    QWEN4_CHAT_REASONING_EFFORT,
    QWEN4_CHAT_TEMPERATURE,
    QWEN4_CHAT_TOP_K,
    QWEN4_CHAT_TOP_P,
    _is_qwen4_model,
    context_characters,
)
from .chat_images import (
    MAX_CHAT_IMAGES_PER_CONTEXT,
    MAX_CHAT_IMAGES_PER_MESSAGE,
    _fetch_chat_image_data_url,
    user_message_content,
)
from .memory_queue import (
    MAX_EXTRACTION_SLICE_CHARS,
    MAX_SLICE_MESSAGES,
    MemoryQueue,
    select_turn_slice,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

CLAIM_WAIT_SECONDS = 5.0
IDLE_POLL_SECONDS = 0.25
ERROR_BACKOFF_SECONDS = 1.0
CANCEL_POLL_SECONDS = 1.0
MAX_CONCURRENT_REGULAR_CHAT_TURNS = 4
MAX_HISTORY_MESSAGES = 96
MAX_AUTO_TITLE_CHARS = 60
CURSOR_UPDATE_RETRIES = 3
TITLE_UPDATE_RETRIES = 3

REGULAR_CHAT_SYSTEM_PROMPT = (
    "You are a helpful, clear, and direct AI assistant. "
    "Answer the user's questions accurately, concisely, and thoughtfully using plain, natural prose "
    "and clean Markdown when helpful (such as lists, headings, or fenced code blocks). "
    "If background context about the user's profile, preferences, projects, or prior notes is provided below, "
    "use it naturally when relevant without unnecessarily announcing or reciting it. "
    "If you do not know something or are uncertain, say so plainly rather than guessing."
)

RECALLED_MEMORIES_HEADER = (
    "Relevant recalled background context for this message "
    "(use naturally if helpful; do not cite internal memory IDs):"
)

TITLE_GENERATION_SYSTEM_PROMPT = (
    "Generate a concise, plain-language chat title (3 to 6 words, maximum 60 characters) "
    "summarizing the user's request and assistant's reply. "
    "Return ONLY the title text — no quotes, no Markdown formatting, no leading labels like 'Title:', "
    "and no trailing period."
)


class _TurnCancelledError(Exception):
    """Internal signal raised when a Regular Chat turn is cancelled or deleted mid-flight."""


@dataclass(frozen=True, slots=True)
class RegularChatMemoryLearnResult:
    """Summary of Cognitive Memory v2 learning over a Regular Chat thread."""

    agent_key: str
    thread_id: UUID
    slices_processed: int
    messages_processed: int
    memories_applied: int
    episodes_recorded: int
    memory_cursor: UUID | None
    memory_cursor_seq: int
    has_more: bool


def resolve_kadan_api_url(
    services: LocalServices, explicit_url: str | None = None
) -> str | None:
    """Resolve the local Kadan HTTP API base URL (including `/kadan` prefix on combined API)."""
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    settings = getattr(services, "settings", None)
    if settings is None:
        return None
    local_api = getattr(settings, "local_api_url", None)
    if isinstance(local_api, str) and local_api.strip():
        base = local_api.strip().rstrip("/")
        return base if base.endswith("/kadan") else f"{base}/kadan"
    tsuchi_url = getattr(settings, "tsuchi_url", None)
    if isinstance(tsuchi_url, str):
        cleaned = tsuchi_url.strip().rstrip("/")
        if cleaned.endswith("/tsuchi"):
            return cleaned[: -len("/tsuchi")] + "/kadan"
    kadan_server = getattr(settings, "kadan_server_url", None)
    if isinstance(kadan_server, str) and kadan_server.strip():
        base = kadan_server.strip().rstrip("/")
        return base if base.endswith("/kadan") else f"{base}/kadan"
    return None


def _kadan_request_headers(services: LocalServices) -> dict[str, str]:
    headers = services.auth_headers() if hasattr(services, "auth_headers") else {}
    settings = getattr(services, "settings", None)
    local_host_token = getattr(settings, "local_host_auth_token", None)
    lower = {k.lower() for k in headers}
    if local_host_token and LOCAL_AUTH_TOKEN_HEADER.lower() not in lower:
        headers[LOCAL_AUTH_TOKEN_HEADER] = local_host_token
    return headers


async def _kadan_api_json(
    services: LocalServices,
    kadan_api_url: str,
    method: str,
    path: str,
    *,
    timeout: float = 15.0,
    **kwargs: Any,
) -> Any:
    """Issue an authenticated JSON request to Kadan's HTTP API."""
    client = getattr(services, "client", None)
    if client is None:
        raise ServiceError("Kadan HTTP client is unavailable.")
    from ..api.services import response_error

    headers = _kadan_request_headers(services)
    extra_headers = kwargs.pop("headers", None)
    if extra_headers:
        headers.update(extra_headers)
    try:
        response = await client.request(
            method,
            kadan_api_url.rstrip("/") + path,
            headers=headers or None,
            timeout=httpx.Timeout(timeout, connect=3.0),
            **kwargs,
        )
    except httpx.RequestError as error:
        raise ServiceError(
            "Kadan is unavailable. Check that its local service is running."
        ) from error
    if not response.is_success:
        raise response_error(response, "Kadan")
    if response.status_code == 204:
        return None
    try:
        return from_json(response.content, cache_strings="keys")
    except ValueError as error:
        raise ServiceError(
            "Kadan returned an invalid response.", 502, "invalid_response"
        ) from error


def format_recalled_memories_section(
    recalled: Sequence[Mapping[str, object]],
    *,
    max_chars: int = RECALL_MAX_CHARS,
) -> str:
    """Format recalled archival memories as a neutral background block within `max_chars`."""
    if not recalled or max_chars <= len(RECALLED_MEMORIES_HEADER) + 24:
        return ""
    lines: list[str] = []
    used = len(RECALLED_MEMORIES_HEADER) + 1
    for item in recalled:
        title = " ".join(str(item.get("title") or "").split())
        body = " ".join(str(item.get("markdown") or "").split())
        if not title and not body:
            continue
        recorded_on = item.get("recorded_on")
        date_prefix = (
            f"[{recorded_on}] " if isinstance(recorded_on, str) and recorded_on else ""
        )
        if title and body:
            entry = f"- {date_prefix}**{title}**: {body}"
        elif title:
            entry = f"- {date_prefix}**{title}**"
        else:
            entry = f"- {date_prefix}{body}"
        sep = 1 if lines else 0
        remaining = max_chars - used - sep
        if remaining < 24:
            break
        if len(entry) > remaining:
            entry = entry[: remaining - 1].rstrip() + "…"
        lines.append(entry)
        used += sep + len(entry)
    if not lines:
        return ""
    return "\n\n" + RECALLED_MEMORIES_HEADER + "\n" + "\n".join(lines)


def _message_char_cost(message: RegularChatMessage) -> int:
    # Account for role framing and attachment references in the character budget.
    attachment_overhead = (
        len(message.attachment_ids) * 64 if message.role == "user" else 0
    )
    return len(message.content) + attachment_overhead + 32


async def _load_regular_chat_images(
    services: LocalServices,
    agent_key: str,
    messages: Sequence[RegularChatMessage],
) -> dict[UUID, str]:
    """Resolve up to MAX_CHAT_IMAGES_PER_CONTEXT recent user image attachments."""
    candidates: list[UUID] = []
    seen: set[UUID] = set()
    for message in reversed(messages):
        if message.role != "user" or not message.attachment_ids:
            continue
        for asset_id in message.attachment_ids[:MAX_CHAT_IMAGES_PER_MESSAGE]:
            if asset_id not in seen:
                seen.add(asset_id)
                candidates.append(asset_id)
    if not candidates:
        return {}
    resolved: dict[UUID, str] = {}
    for asset_id in candidates:
        if len(resolved) >= MAX_CHAT_IMAGES_PER_CONTEXT:
            break
        data_url = await _fetch_chat_image_data_url(services, agent_key, asset_id)
        if data_url:
            resolved[asset_id] = data_url
    return resolved


async def build_regular_chat_prompt(
    services: LocalServices,
    agent_key: str,
    messages: Sequence[RegularChatMessage],
    *,
    trigger_message_id: UUID,
    context_limit: int | None = None,
    image_data_urls: Mapping[UUID, str] | None = None,
) -> list[BaseMessage]:
    """Assemble a neutral, persona-free prompt with Cognitive Memory v2 background context.

    Strictly never fetches or injects the agent's persona, companion name, `AGENT.md`,
    pet mood, or primary chat transcript.
    """
    ordered = sorted(
        messages, key=lambda item: (item.seq, item.created_at, str(item.id))
    )
    trigger_index = next(
        (idx for idx, item in enumerate(ordered) if item.id == trigger_message_id),
        None,
    )
    if trigger_index is None:
        raise ServiceError(
            "The message for this chat reply could not be found.",
            404,
            "message_not_found",
        )
    window = ordered[: trigger_index + 1]
    trigger_msg = window[-1]
    if trigger_msg.role != "user":
        raise ServiceError(
            "Regular Chat replies can only be generated for user messages.",
            422,
            "invalid_trigger_message",
        )

    total_budget = context_characters(context_limit)
    base_system = REGULAR_CHAT_SYSTEM_PROMPT
    trigger_cost = _message_char_cost(trigger_msg)
    if len(base_system) + trigger_cost > total_budget:
        raise ServiceError(
            "This message exceeds the model's context limit. Try shortening it and sending again.",
            422,
            "context_limit_exceeded",
        )

    budget = total_budget - len(base_system)

    # Recall Tier 1 Working Profile + Tier 2 Episodic Timeline cleanly without touching primary chat.
    core_snapshot = ""
    core_ids: set[UUID] = set()
    try:
        core_snapshot, core_ids = await build_core_memories_snapshot(
            services,
            agent_key,
            max_chars=CORE_MEMORIES_MAX_CHARS + OBSERVATIONS_MAX_CHARS,
            include_observations=True,
        )
    except (ServiceError, ValueError, TypeError) as error:
        logger.warning(
            "Regular Chat could not load working profile memories for agent=%s: %s",
            agent_key,
            error,
        )

    system_content = base_system
    core_section = format_core_memories_section(
        core_snapshot, max(0, budget - trigger_cost)
    )
    if core_section:
        system_content += core_section
        budget -= len(core_section)

    # Recall Tier 3 hybrid archival memories relevant to the triggering user message + recent context.
    prior_turns = [
        item.content.strip() for item in reversed(window[:-1]) if item.content.strip()
    ][:2]
    recent_context = "\n".join(reversed(prior_turns))[:1200]
    recalled: list[dict[str, object]] = []
    try:
        recalled = await recall_archival_memories(
            services,
            agent_key,
            trigger_msg.content,
            recent_context=recent_context,
            exclude_ids=core_ids,
        )
    except (ServiceError, ValueError, TypeError) as error:
        logger.warning(
            "Regular Chat could not recall archival memories for agent=%s: %s",
            agent_key,
            error,
        )

    recalled_section = format_recalled_memories_section(
        recalled, max_chars=min(RECALL_MAX_CHARS, max(0, budget - trigger_cost))
    )
    if recalled_section:
        system_content += recalled_section
        budget -= len(recalled_section)

    selected_reversed: list[RegularChatMessage] = []
    for item in reversed(window):
        cost = _message_char_cost(item)
        if cost > budget or len(selected_reversed) >= MAX_HISTORY_MESSAGES:
            if item.id == trigger_message_id:
                raise ServiceError(
                    "This message exceeds the model's context limit. Try shortening it and sending again.",
                    422,
                    "context_limit_exceeded",
                )
            break
        selected_reversed.append(item)
        budget -= cost

    selected = list(reversed(selected_reversed))
    resolved_images = (
        dict(image_data_urls)
        if image_data_urls is not None
        else await _load_regular_chat_images(services, agent_key, selected)
    )

    prompt_messages: list[BaseMessage] = [SystemMessage(content=system_content)]
    for item in selected:
        if item.role == "user":
            text = item.content
            content = user_message_content(text, item.attachment_ids, resolved_images)
            if isinstance(content, str) and not content.strip() and item.attachment_ids:
                content = "(Attachment)"
            prompt_messages.append(HumanMessage(content=content))
        else:
            prompt_messages.append(AIMessage(content=item.content))
    return prompt_messages


def clean_generated_title(
    raw: str,
    *,
    fallback_source: str = "",
    max_length: int = MAX_AUTO_TITLE_CHARS,
) -> str:
    """Normalize LLM-generated title text into a concise plain-language thread title."""
    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    cleaned = re.sub(r"^(?:#+\s*|[-*•]\s*)", "", first_line).strip()
    cleaned = re.sub(
        r"^(?:chat\s+)?title\s*:\s*", "", cleaned, flags=re.IGNORECASE
    ).strip()
    cleaned = cleaned.strip("\"'`“”‘’").strip()
    cleaned = " ".join(cleaned.split())
    cleaned = cleaned.rstrip(".:;").strip()
    cleaned = cleaned.strip("\"'`“”‘’").strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[: max_length - 1].rstrip() + "…"
    if not cleaned or cleaned.casefold() == DEFAULT_REGULAR_CHAT_TITLE.casefold():
        return suggest_fallback_title(fallback_source, max_length=max_length)
    return cleaned


async def generate_thread_title(
    inference: AgentInference,
    *,
    user_content: str,
    assistant_content: str,
    model_id: str | None = None,
) -> str:
    """Generate a concise plain-language first-turn title, falling back safely on error."""
    user_excerpt = " ".join(user_content.split())[:600]
    assistant_excerpt = " ".join(assistant_content.split())[:600]
    if not user_excerpt and not assistant_excerpt:
        return DEFAULT_REGULAR_CHAT_TITLE
    is_qwen4 = _is_qwen4_model(model_id)
    try:
        raw = await inference.complete_text(
            [
                SystemMessage(content=TITLE_GENERATION_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"User: {user_excerpt or '(Attachment)'}\n\n"
                        f"Assistant: {assistant_excerpt}"
                    )
                ),
            ],
            model_id,
            conversation_key=None,
            priority="interactive",
            reuse_prefix=False,
            max_tokens=128 if is_qwen4 else 64,
            reasoning_tokens=64 if is_qwen4 else 32,
            reasoning_effort="low",
        )
        return clean_generated_title(raw, fallback_source=user_content)
    except (ServiceError, ValueError, TypeError, OSError) as error:
        logger.warning(
            "Regular Chat auto-title generation failed; using fallback: %s", error
        )
        return suggest_fallback_title(user_content, max_length=MAX_AUTO_TITLE_CHARS)


async def auto_title_thread(
    services: LocalServices,
    agent_key: str,
    thread_id: UUID,
    *,
    inference: AgentInference,
    user_content: str,
    assistant_content: str,
    model_id: str | None = None,
    kadan_api_url: str | None = None,
) -> RegularChatThread | None:
    """Generate and apply a first-turn title if the thread still has the default title.

    Preserves `updated_at` and enforces optimistic concurrency so a manual user rename
    is never overwritten.
    """
    current = await services.regular_chat.get_thread(agent_key, thread_id)
    if current.title.strip() != DEFAULT_REGULAR_CHAT_TITLE:
        return None
    title = await generate_thread_title(
        inference,
        user_content=user_content,
        assistant_content=assistant_content,
        model_id=model_id,
    )
    if not title.strip() or title.strip() == DEFAULT_REGULAR_CHAT_TITLE:
        return None
    resolved_api = resolve_kadan_api_url(services, kadan_api_url)
    if resolved_api is None:
        return await services.regular_chat.auto_title_if_default(
            agent_key, thread_id, title
        )
    for _ in range(TITLE_UPDATE_RETRIES):
        latest = await services.regular_chat.get_thread(agent_key, thread_id)
        if latest.title.strip() != DEFAULT_REGULAR_CHAT_TITLE:
            return None
        payload = RegularChatThreadRename(
            title=title,
            expected_version=latest.version,
            preserve_updated_at=True,
        )
        try:
            raw = await _kadan_api_json(
                services,
                resolved_api,
                "PATCH",
                f"/api/agents/{agent_key}/chats/{thread_id}",
                json=payload.model_dump(mode="json", exclude_none=True),
            )
            return RegularChatThread.model_validate(raw)
        except ServiceError as error:
            if error.status != 409:
                raise
    return None


async def _advance_thread_memory_cursor(
    services: LocalServices,
    agent_key: str,
    thread_id: UUID,
    *,
    target_message_id: UUID,
    target_seq: int,
    expected_version: int | None,
    kadan_api_url: str | None,
) -> RegularChatThread:
    """Advance `memory_cursor` monotonically via Kadan API (or direct client fallback)."""
    resolved_api = resolve_kadan_api_url(services, kadan_api_url)
    version = expected_version
    for attempt in range(CURSOR_UPDATE_RETRIES):
        payload = RegularChatMemoryCursorUpdate(
            memory_cursor=target_message_id,
            expected_version=version,
        )
        try:
            if resolved_api is not None:
                raw = await _kadan_api_json(
                    services,
                    resolved_api,
                    "PUT",
                    f"/api/agents/{agent_key}/chats/{thread_id}/memory-cursor",
                    json=payload.model_dump(mode="json", exclude_none=True),
                )
                return RegularChatThread.model_validate(raw)
            return await services.regular_chat.update_memory_cursor(
                agent_key, thread_id, payload
            )
        except ServiceError as error:
            if error.status != 409 or attempt + 1 >= CURSOR_UPDATE_RETRIES:
                raise
            current = await services.regular_chat.get_thread(agent_key, thread_id)
            if current.memory_cursor_seq >= target_seq:
                return current
            version = current.version
    return await services.regular_chat.get_thread(agent_key, thread_id)


def to_memory_message(message: RegularChatMessage) -> Message:
    return Message(
        id=message.id,
        role=message.role,
        content=message.content,
        created_at=message.created_at,
        attachment_ids=list(message.attachment_ids),
    )


_to_memory_message = to_memory_message
advance_thread_memory_cursor = _advance_thread_memory_cursor


@traced("kadan.regular_chat.learn_from_thread")
async def learn_from_regular_chat_thread(
    services: LocalServices,
    agent_key: str,
    thread_id: UUID,
    *,
    memory_queue: MemoryQueue | None = None,
    kadan_api_url: str | None = None,
    model_id: str | None = None,
    max_slices: int | None = None,
    use_decision_gate: bool = True,
    respect_active_runs: bool = False,
    check_readiness: bool = True,
    max_slice_messages: int = MAX_SLICE_MESSAGES,
    max_slice_chars: int = MAX_EXTRACTION_SLICE_CHARS,
    allow_dense_bypass: bool = True,
    system_prompt: str | None = None,
    extract_conversation_key: str | None = None,
    reconcile_conversation_key: str | None = None,
    reuse_prefix: bool = False,
    extract_max_tokens: int | None = None,
    extract_reasoning_tokens: int | None = None,
    reconcile_max_tokens: int | None = None,
    reconcile_reasoning_tokens: int | None = None,
    filter_weak_archival_neighbors: bool = False,
) -> RegularChatMemoryLearnResult:
    """Distill messages past a Regular Chat thread's `memory_cursor` into Cognitive Memory v2.

    Reusable across both interactive Regular Chat turns and historical imports (such as
    Plan: ChatGPT Import #773):
    - Reads only messages strictly past `thread.memory_cursor_seq`.
    - Extracts durable user facts, projects, preferences, rules, and dated episodes via
      `MemoryQueue` with persona updates strictly disabled (`include_persona_gate=False`).
    - Never touches the agent's primary chat transcript, primary compaction cursor,
      primary `memory_extracted_through_message_id`, or agent persona.
    - Advances `memory_cursor` idempotently via `PUT /api/agents/{key}/chats/{thread_id}/memory-cursor`.
    """
    queue = (
        memory_queue or getattr(services, "memory_queue", None) or MemoryQueue(services)
    )
    thread = await services.regular_chat.get_thread(agent_key, thread_id)

    resolved_model_id = model_id
    if resolved_model_id is None and check_readiness:
        status = await services.inference_status()
        if status.state != "ready":
            return RegularChatMemoryLearnResult(
                agent_key=agent_key,
                thread_id=thread_id,
                slices_processed=0,
                messages_processed=0,
                memories_applied=0,
                episodes_recorded=0,
                memory_cursor=thread.memory_cursor,
                memory_cursor_seq=thread.memory_cursor_seq,
                has_more=thread.message_count > thread.memory_cursor_seq,
            )
        resolved_model_id = status.model_id

    if use_decision_gate and check_readiness:
        decisions_fn = getattr(services, "decisions_status", None)
        if callable(decisions_fn):
            decision_status = await decisions_fn()
            if decision_status.state != "ready":
                return RegularChatMemoryLearnResult(
                    agent_key=agent_key,
                    thread_id=thread_id,
                    slices_processed=0,
                    messages_processed=0,
                    memories_applied=0,
                    episodes_recorded=0,
                    memory_cursor=thread.memory_cursor,
                    memory_cursor_seq=thread.memory_cursor_seq,
                    has_more=thread.message_count > thread.memory_cursor_seq,
                )

    slices_processed = 0
    messages_processed = 0
    memories_applied = 0
    episodes_recorded = 0
    has_more = False
    cursor_id = thread.memory_cursor
    cursor_seq = thread.memory_cursor_seq

    while max_slices is None or slices_processed < max_slices:
        page = await services.regular_chat.list_messages(
            agent_key,
            thread_id,
            after_seq=cursor_seq,
            limit=100,
        )
        thread = page.thread
        cursor_id = thread.memory_cursor
        cursor_seq = thread.memory_cursor_seq
        if not page.messages:
            has_more = False
            break

        converted = [_to_memory_message(item) for item in page.messages]
        seq_by_id = {item.id: item.seq for item in page.messages}
        slice_messages = select_turn_slice(
            converted,
            max_messages=max_slice_messages,
            max_chars=max_slice_chars,
        )
        if not slice_messages:
            has_more = False
            break

        (
            applied,
            episode_saved,
            processed_count,
        ) = await queue.distill_regular_chat_slice(
            agent_key=agent_key,
            thread_id=thread_id,
            slice_messages=slice_messages,
            model_id=resolved_model_id,
            use_decision_gate=use_decision_gate,
            respect_active_runs=respect_active_runs,
            max_slice_chars=max_slice_chars,
            allow_dense_bypass=allow_dense_bypass,
            system_prompt=system_prompt,
            extract_conversation_key=extract_conversation_key,
            reconcile_conversation_key=reconcile_conversation_key,
            reuse_prefix=reuse_prefix,
            extract_max_tokens=extract_max_tokens,
            extract_reasoning_tokens=extract_reasoning_tokens,
            reconcile_max_tokens=reconcile_max_tokens,
            reconcile_reasoning_tokens=reconcile_reasoning_tokens,
            filter_weak_archival_neighbors=filter_weak_archival_neighbors,
        )
        processed_slice = slice_messages[:processed_count]
        last_msg = processed_slice[-1]
        last_seq = seq_by_id[last_msg.id]

        thread = await _advance_thread_memory_cursor(
            services,
            agent_key,
            thread_id,
            target_message_id=last_msg.id,
            target_seq=last_seq,
            expected_version=thread.version,
            kadan_api_url=kadan_api_url,
        )
        cursor_id = thread.memory_cursor
        cursor_seq = thread.memory_cursor_seq
        slices_processed += 1
        messages_processed += len(processed_slice)
        memories_applied += applied
        episodes_recorded += 1 if episode_saved else 0
        has_more = (len(page.messages) > len(processed_slice)) or page.has_more
        if not has_more:
            break

    return RegularChatMemoryLearnResult(
        agent_key=agent_key,
        thread_id=thread_id,
        slices_processed=slices_processed,
        messages_processed=messages_processed,
        memories_applied=memories_applied,
        episodes_recorded=episodes_recorded,
        memory_cursor=cursor_id,
        memory_cursor_seq=cursor_seq,
        has_more=has_more,
    )


class RegularChatRunner:
    """Claims and executes neutral Regular Chat turns alongside live Dot chat."""

    def __init__(
        self,
        services: LocalServices,
        owner: UUID,
        *,
        agent_keys: Callable[[], Sequence[str]] | None = None,
        inference: AgentInference | None = None,
        kadan_api_url: str | None = None,
        claim_wait_seconds: float = CLAIM_WAIT_SECONDS,
        cancel_poll_seconds: float = CANCEL_POLL_SECONDS,
        max_concurrent_turns: int = MAX_CONCURRENT_REGULAR_CHAT_TURNS,
    ):
        self.services = services
        self.owner = owner
        self._agent_keys = agent_keys
        self.inference = inference or AgentInference(
            services.client, services.settings.hikari_url
        )
        self._explicit_kadan_api_url = kadan_api_url
        self.claim_wait_seconds = claim_wait_seconds
        self.cancel_poll_seconds = cancel_poll_seconds
        self.max_concurrent_turns = max(1, max_concurrent_turns)
        self.runner: asyncio.Task[None] | None = None
        self._active_tasks: dict[UUID, asyncio.Task[None]] = {}
        self._active_agents: dict[UUID, str] = {}

    def set_agent_keys_provider(self, provider: Callable[[], Sequence[str]]) -> None:
        self._agent_keys = provider

    def kadan_api_url(self) -> str | None:
        return resolve_kadan_api_url(self.services, self._explicit_kadan_api_url)

    def has_active_turns(self) -> bool:
        return any(not task.done() for task in self._active_tasks.values())

    def active_agent_keys(self) -> set[str]:
        return {
            agent_key
            for turn_id, agent_key in self._active_agents.items()
            if turn_id in self._active_tasks and not self._active_tasks[turn_id].done()
        }

    def start(self) -> None:
        self.runner = asyncio.create_task(self.run(), name="regular-chat-runner")

    async def close(self) -> None:
        if self.runner is not None:
            self.runner.cancel()
            await asyncio.gather(self.runner, return_exceptions=True)
            self.runner = None
        active = list(self._active_tasks.values())
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        self._active_tasks.clear()
        self._active_agents.clear()

    def _preempt_background_work(self) -> None:
        for attr in ("memory_queue", "memory_dreamer", "heartbeat", "chatgpt_importer"):
            worker = getattr(self.services, attr, None)
            if worker is not None and hasattr(worker, "preempt"):
                worker.preempt()

    def _prune_finished_tasks(self) -> None:
        for turn_id, task in list(self._active_tasks.items()):
            if task.done():
                self._active_tasks.pop(turn_id, None)
                self._active_agents.pop(turn_id, None)

    async def claim_next(
        self,
        *,
        wait_seconds: float | None = None,
        agent_keys: Sequence[str] | None = None,
    ) -> RegularChatTurn | None:
        api_url = self.kadan_api_url()
        if api_url is None:
            return None
        resolved_keys: list[str]
        if agent_keys is not None:
            resolved_keys = list(agent_keys)
        elif self._agent_keys is not None:
            resolved_keys = list(self._agent_keys())
            if not resolved_keys:
                # Never send an empty filter when an assignment provider is configured,
                # because an empty filter claims turns for any agent.
                return None
        else:
            resolved_keys = []

        wait = self.claim_wait_seconds if wait_seconds is None else wait_seconds
        payload = RegularChatTurnClaimRequest(
            worker_id=self.owner,
            agent_keys=resolved_keys,
            wait_seconds=max(0.0, min(25.0, wait)),
        )
        raw = await _kadan_api_json(
            self.services,
            api_url,
            "POST",
            "/api/regular-chat/turns/claim",
            timeout=max(15.0, wait + 10.0),
            json=payload.model_dump(mode="json"),
        )
        if raw is None:
            return None
        try:
            return RegularChatTurn.model_validate(raw)
        except ValidationError as error:
            raise ServiceError(
                "Kadan returned an invalid Regular Chat turn.",
                502,
                "invalid_response",
            ) from error

    async def poll_once(self, *, wait_seconds: float = 0.0) -> RegularChatTurn | None:
        self._prune_finished_tasks()
        if len(self._active_tasks) >= self.max_concurrent_turns:
            return None
        turn = await self.claim_next(wait_seconds=wait_seconds)
        if turn is None:
            return None
        self._spawn_turn(turn)
        return turn

    def _spawn_turn(self, turn: RegularChatTurn) -> asyncio.Task[None]:
        task = asyncio.create_task(
            self._run_turn_guarded(turn),
            name=f"regular-chat-turn-{turn.id}",
        )
        self._active_tasks[turn.id] = task
        self._active_agents[turn.id] = turn.agent_key

        def _cleanup(_: asyncio.Task[None]) -> None:
            if self._active_tasks.get(turn.id) is task:
                self._active_tasks.pop(turn.id, None)
                self._active_agents.pop(turn.id, None)

        task.add_done_callback(_cleanup)
        return task

    async def _run_turn_guarded(self, turn: RegularChatTurn) -> None:
        try:
            await self.run_turn(turn)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Unhandled error in Regular Chat turn %s", turn.id)

    async def run(self) -> None:
        while True:
            self._prune_finished_tasks()
            api_url = self.kadan_api_url()
            if api_url is None:
                await asyncio.sleep(ERROR_BACKOFF_SECONDS)
                continue
            if len(self._active_tasks) >= self.max_concurrent_turns:
                await asyncio.sleep(IDLE_POLL_SECONDS)
                continue
            if self._agent_keys is not None and not list(self._agent_keys()):
                await asyncio.sleep(IDLE_POLL_SECONDS)
                continue
            try:
                turn = await self.claim_next(wait_seconds=self.claim_wait_seconds)
                if turn is not None:
                    self._spawn_turn(turn)
            except asyncio.CancelledError:
                raise
            except ServiceError as error:
                logger.warning("Regular Chat turn claim failed: %s", error)
                await asyncio.sleep(ERROR_BACKOFF_SECONDS)
            except Exception:
                logger.exception("Unexpected error in Regular Chat claim loop")
                await asyncio.sleep(ERROR_BACKOFF_SECONDS)

    async def _publish_delta(
        self, api_url: str, turn: RegularChatTurn, delta: str
    ) -> None:
        if not delta:
            return
        payload = RegularChatTurnEventInput(kind="delta", delta=delta)
        try:
            await _kadan_api_json(
                self.services,
                api_url,
                "POST",
                f"/api/agents/{turn.agent_key}/chats/{turn.thread_id}/turns/{turn.id}/events",
                json=payload.model_dump(mode="json", exclude_none=True),
            )
        except ServiceError as error:
            if error.status in {404, 409}:
                raise _TurnCancelledError() from error
            raise

    async def _complete_turn(
        self,
        api_url: str,
        turn: RegularChatTurn,
        *,
        content: str,
        title: str | None = None,
    ) -> RegularChatTurnCompleteResponse:
        payload = RegularChatTurnCompleteInput(content=content, title=title)
        try:
            raw = await _kadan_api_json(
                self.services,
                api_url,
                "POST",
                f"/api/agents/{turn.agent_key}/chats/{turn.thread_id}/turns/{turn.id}/complete",
                json=payload.model_dump(mode="json", exclude_none=True),
            )
            return RegularChatTurnCompleteResponse.model_validate(raw)
        except ServiceError as error:
            if error.status in {404, 409}:
                raise _TurnCancelledError() from error
            raise

    async def _fail_turn(
        self,
        api_url: str,
        turn: RegularChatTurn,
        *,
        error_message: str,
        code: str = "turn_failed",
    ) -> None:
        cleaned = " ".join(error_message.split()).strip()[:4000]
        if not cleaned:
            cleaned = (
                "Regular Chat could not finish generating a reply. "
                "Try sending your message again."
            )
        payload = RegularChatTurnFailInput(
            error=cleaned, code=code[:120] or "turn_failed"
        )
        try:
            await _kadan_api_json(
                self.services,
                api_url,
                "POST",
                f"/api/agents/{turn.agent_key}/chats/{turn.thread_id}/turns/{turn.id}/fail",
                json=payload.model_dump(mode="json"),
            )
        except ServiceError as error:
            if error.status not in {404, 409}:
                logger.warning(
                    "Could not report Regular Chat turn failure for %s: %s",
                    turn.id,
                    error,
                )

    async def _watch_turn_cancellation(
        self, api_url: str, turn: RegularChatTurn
    ) -> None:
        """Poll turn status while inference is in flight so prefill/reasoning cancels promptly."""
        if self.cancel_poll_seconds <= 0:
            await asyncio.Future()
        path = f"/api/agents/{turn.agent_key}/chats/{turn.thread_id}/turns/{turn.id}"
        while True:
            await asyncio.sleep(self.cancel_poll_seconds)
            try:
                raw = await _kadan_api_json(self.services, api_url, "GET", path)
                current = RegularChatTurn.model_validate(raw)
                if current.status in TERMINAL_TURN_STATUSES:
                    raise _TurnCancelledError()
            except _TurnCancelledError:
                raise
            except ServiceError as error:
                if error.status == 404:
                    raise _TurnCancelledError() from error
            except ValidationError:
                pass

    def _trigger_post_turn_memory_learning(
        self, agent_key: str, thread_id: UUID
    ) -> None:
        """Notify Cognitive Memory v2 (`MemoryQueue`) that a Regular Chat thread has new messages."""
        memory_queue = getattr(self.services, "memory_queue", None)
        if memory_queue is None:
            return
        schedule_fn = getattr(memory_queue, "schedule_regular_chat_thread", None)
        if callable(schedule_fn):
            schedule_fn(agent_key, thread_id)
        elif hasattr(memory_queue, "wakeup"):
            memory_queue.wakeup.set()

    async def learn_thread_memories(
        self,
        agent_key: str,
        thread_id: UUID,
        *,
        max_slices: int | None = None,
        use_decision_gate: bool = True,
    ) -> RegularChatMemoryLearnResult:
        """Invoke the reusable Cognitive Memory v2 learning bridge on a Regular Chat thread."""
        return await learn_from_regular_chat_thread(
            self.services,
            agent_key,
            thread_id,
            memory_queue=getattr(self.services, "memory_queue", None),
            kadan_api_url=self.kadan_api_url(),
            max_slices=max_slices,
            use_decision_gate=use_decision_gate,
        )

    @staticmethod
    def _sampling_kwargs(model_id: str | None) -> dict[str, Any]:
        if _is_qwen4_model(model_id):
            return {
                "priority": "interactive",
                "reasoning_effort": QWEN4_CHAT_REASONING_EFFORT,
                "temperature": QWEN4_CHAT_TEMPERATURE,
                "top_p": QWEN4_CHAT_TOP_P,
                "top_k": QWEN4_CHAT_TOP_K,
                "min_p": QWEN4_CHAT_MIN_P,
            }
        return {
            "priority": "interactive",
            "reasoning_effort": CHAT_REASONING_EFFORT,
            "temperature": CHAT_TEMPERATURE,
            "top_p": CHAT_TOP_P,
            "min_p": CHAT_MIN_P,
            "presence_penalty": CHAT_PRESENCE_PENALTY,
            "dry_multiplier": CHAT_DRY_MULTIPLIER,
            "dry_base": CHAT_DRY_BASE,
            "dry_allowed_length": CHAT_DRY_ALLOWED_LENGTH,
        }

    @traced("kadan.regular_chat.run_turn")
    async def run_turn(
        self, turn: RegularChatTurn
    ) -> RegularChatTurnCompleteResponse | None:
        """Execute one claimed neutral Regular Chat turn from prompt assembly to completion."""
        api_url = self.kadan_api_url()
        if api_url is None:
            raise ServiceError("Kadan API URL is not configured for Regular Chat.")

        self._preempt_background_work()

        try:
            status = await self.services.inference_status()
            if status.state != "ready":
                code = (
                    "model_required"
                    if status.state == "model_required"
                    else "inference_unavailable"
                )
                await self._fail_turn(
                    api_url,
                    turn,
                    error_message=status.message,
                    code=code,
                )
                return None

            page = await self.services.regular_chat.list_messages(
                turn.agent_key,
                turn.thread_id,
                limit=500,
            )
            prompt_messages = await build_regular_chat_prompt(
                self.services,
                turn.agent_key,
                page.messages,
                trigger_message_id=turn.user_message_id,
                context_limit=getattr(status, "context_limit", None),
            )
            trigger_msg = next(
                (item for item in page.messages if item.id == turn.user_message_id),
                None,
            )

            streamed_parts: list[str] = []

            async def _on_delta(text: str) -> None:
                if not text:
                    return
                streamed_parts.append(text)
                await self._publish_delta(api_url, turn, text)

            sampling = self._sampling_kwargs(status.model_id)
            infer_task = asyncio.create_task(
                self.inference.complete_text(
                    prompt_messages,
                    status.model_id,
                    conversation_key=f"kadan:regular-chat:{turn.agent_key}:{turn.thread_id}",
                    reuse_prefix=True,
                    on_text_delta=_on_delta,
                    **sampling,
                ),
                name=f"regular-chat-infer-{turn.id}",
            )
            cancel_watcher = asyncio.create_task(
                self._watch_turn_cancellation(api_url, turn),
                name=f"regular-chat-cancel-watch-{turn.id}",
            )
            try:
                done, pending = await asyncio.wait(
                    {infer_task, cancel_watcher},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                if cancel_watcher in done:
                    cancel_watcher.result()
                final_text = infer_task.result()
            finally:
                for task in (infer_task, cancel_watcher):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(infer_task, cancel_watcher, return_exceptions=True)

            if not final_text.strip():
                final_text = "".join(streamed_parts).strip()
            if not final_text:
                raise ServiceError(
                    "Regular Chat received an empty reply. Try sending your message again.",
                    502,
                    "empty_reply",
                )

            generated_title: str | None = None
            if (
                turn.auto_title
                and page.thread.title.strip() == DEFAULT_REGULAR_CHAT_TITLE
            ):
                candidate_title = await generate_thread_title(
                    self.inference,
                    user_content=trigger_msg.content if trigger_msg is not None else "",
                    assistant_content=final_text,
                    model_id=status.model_id,
                )
                if (
                    candidate_title.strip()
                    and candidate_title.strip() != DEFAULT_REGULAR_CHAT_TITLE
                ):
                    generated_title = candidate_title.strip()

            completed = await self._complete_turn(
                api_url,
                turn,
                content=final_text,
                title=generated_title,
            )
            self._trigger_post_turn_memory_learning(turn.agent_key, turn.thread_id)
            return completed

        except _TurnCancelledError:
            logger.info("Regular Chat turn %s was cancelled", turn.id)
            return None
        except asyncio.CancelledError:
            raise
        except ServiceError as error:
            await self._fail_turn(
                api_url,
                turn,
                error_message=str(error),
                code=error.code or "turn_failed",
            )
            return None
        except (ValidationError, OSError, ValueError) as error:
            logger.warning("Regular Chat turn %s failed: %s", turn.id, error)
            await self._fail_turn(
                api_url,
                turn,
                error_message=(
                    "Regular Chat could not finish generating a reply. "
                    "Try sending your message again."
                ),
                code="turn_failed",
            )
            return None

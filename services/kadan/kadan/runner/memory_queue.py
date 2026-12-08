"""Decision-gated v2 cognitive memory extraction, retrieve-then-reconcile, episodic logging, and persona updates."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from ..api.config import ServiceError
from ..api.memory_context import (
    extract_recall_terms,
    is_active_memory,
    persist_memory_state,
)
from ..api.pydantic_models.agent_runs import AgentRun
from ..api.pydantic_models.resources import (
    MemoryRecallResponse,
    MemoryType,
    Message,
    ProfileSlot,
    Resource,
    ResourceKind,
)
from ..api.services import parse_resource
from .agent_inference import AgentInference
from .image_jobs import has_active_image_jobs

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

MEMORY_QUEUE_POLL_SECONDS = 25.0
MEMORY_QUEUE_IDLE_DELAY = timedelta(seconds=25)
DECISION_THRESHOLD = 0.42
PERSONA_ONBOARDING_THRESHOLD = 0.45
PERSONA_STEADY_THRESHOLD = 0.72
MAX_DECISION_STATE_CHARS = 6500
MAX_EXTRACTION_SLICE_CHARS = 6500
MAX_SLICE_MESSAGES = 12
MAX_EXTRACTED_MEMORIES_PER_BATCH = 6
RECONCILE_TOP_K = 5
RECONCILE_MAX_NEIGHBORS = 9
# Safety bypass: dense multi-turn user slices run extraction even if a single Noul score is borderline.
DENSE_SLICE_USER_MESSAGES = 4
DENSE_SLICE_USER_CHARS = 550

_TYPE_TO_PROFILE_SLOT: dict[str, ProfileSlot] = {
    "identity": "identity",
    "person": "identity",
    "preference": "preferences",
    "correction": "corrections",
    "project": "projects",
}

_GENERIC_SINGLE_WORD_CUES: frozenset[str] = frozenset(
    {
        "work",
        "chat",
        "chats",
        "project",
        "projects",
        "thing",
        "things",
        "stuff",
        "help",
        "info",
        "information",
        "general",
        "update",
        "updates",
        "note",
        "notes",
        "memory",
        "memories",
        "fact",
        "facts",
        "detail",
        "details",
        "topic",
        "topics",
        "question",
        "questions",
        "task",
        "tasks",
        "item",
        "items",
        "user",
        "assistant",
        "conversation",
        "message",
        "messages",
        "change",
        "changes",
        "plan",
        "plans",
        "status",
        "current",
        "recent",
        "new",
        "old",
        "good",
        "bad",
        "code",
        "coding",
        "misc",
    }
)

CONVERSATION_ONLY_FIELDS = {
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
}

EXTRACTION_SYSTEM_PROMPT = (
    "You extract atomic durable memories, state changes/resolutions, and an optional "
    "dated episodic observation from a recent conversation slice between a user and "
    "their personal AI assistant.\n"
    "Output ONLY a valid JSON object matching this exact schema (no markdown fences, "
    "no preamble, no extra text):\n"
    "{\n"
    '  "episode": "<1 concise sentence with explicit YYYY-MM-DD date summarizing any notable decision, state change, or milestone from this slice, or null>",\n'
    '  "episode_entities": ["<proper nouns/topics in the episode>"],\n'
    '  "episode_importance": 0.6,\n'
    '  "candidates": [\n'
    "    {\n"
    '      "kind": "fact" | "state_change" | "resolution",\n'
    '      "memory_type": "identity" | "preference" | "project" | "correction" | "event" | "person" | "fact",\n'
    '      "profile_slot": "identity" | "preferences" | "projects" | "corrections" | null,\n'
    '      "title": "<concise specific title>",\n'
    '      "markdown": "<self-contained factual summary with resolved names & absolute dates>",\n'
    '      "entities": ["<people, machines, tools, games, projects, places>"],\n'
    '      "cues": ["<4-8 specific query synonyms & 2-3 word situation triggers a user might ask later>"],\n'
    '      "tags": ["<lowercase tags>"],\n'
    '      "replaces_hint": "<short phrase describing an earlier fact/plan this changes or finishes, or null>",\n'
    '      "confidence": 0.85\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "Strict rules:\n"
    "- Extract ONLY facts, preferences, plans, relationships, rules, or state changes "
    "explicitly stated or confirmed in the slice. Never invent facts or save greetings/small talk.\n"
    "- Explicitly scan for short reusable standing rules, coding conventions, style preferences, "
    "and corrections (e.g. 'don't add docstrings in Kadan PRs', 'use voice calls for complex discussions') "
    "even when tucked inside a long technical discussion — never let big project updates crowd out "
    "a short standing rule. Do NOT save one-off task requests (e.g. 'rename this variable' or 'fix line 42').\n"
    "- Keep each candidate's 'markdown' concise: 1-2 crisp factual sentences (under 220 characters) "
    "and at most 8 'cues'. Never write multi-paragraph summaries.\n"
    "- Extract at most 6 candidates per slice (prioritize standing rules, preferences, state changes, "
    "and durable facts over minor details).\n"
    "- Resolve pronouns and floating dates ('he', 'that server', 'tomorrow', 'next Tuesday') into "
    "explicit names and absolute YYYY-MM-DD calendar dates using the message timestamps.\n"
    "- Use kind='state_change' when the user switches tools/machines/plans/preferences/appearance (e.g. moved "
    "from AWS to MacBook Air, approved a new 3D avatar baseline), and kind='resolution' when an earlier plan, "
    "todo, or temporary issue is completed, cancelled, or shut down (e.g. terminated both AWS servers).\n"
    "- Be VERY selective with profile_slot (always-loaded working memory). Set profile_slot ONLY for:\n"
    "    * 'identity': user's name, the assistant's own name (e.g. 'Ai'), family/key people, "
    "location/timezone, core personal identity (NEVER OAuth/tool accounts like Google Calendar access)\n"
    "    * 'preferences': standing communication/schedule/diet/lifestyle preferences\n"
    "    * 'corrections': explicit standing rules, coding conventions, machine boundaries "
    "('don't run tasks on Omarchy'), or permissions ('full freedom on MacBook Air; ping for logins')\n"
    "    * 'projects': ONLY major multi-week active builds or the primary active workstation "
    "(NEVER one-off cleanups, deadlines, service notices, or minor meta-goals)\n"
    "  Everything else — tool/OAuth accounts, one-off errands (groceries), single birthdays/dates, "
    "deadlines, cleanups, minor facts, or resolutions — MUST use profile_slot: null (archival memory).\n"
    "- For 'cues', include 2-4 specific 2-3 word situation/intent trigger phrases describing WHEN "
    "a user would ask about this without repeating the exact wording (for example, for a voice-first "
    "workflow include ['complex discussions', 'deep brainstorming', 'communication style', 'voice calls']; "
    "for dietary restrictions include ['diet', 'dinner plans', 'restaurant food', 'meal prep']). "
    "NEVER use vague generic single words like 'work', 'chat', 'project', 'code', 'thing', or 'help'. "
    "Always keep parent service, device, or person names (like 'AWS', 'MacBook Air', 'Google Calendar', 'Kadan') "
    "in 'entities' and 'cues' even on follow-up or post-cleanup memories.\n"
    '- If nothing warrants saving, return {"episode": null, "episode_entities": [], "candidates": []}.'
)

RECONCILE_SYSTEM_PROMPT = (
    "You reconcile newly extracted memory candidates against a small set of existing "
    "active memories retrieved from storage.\n"
    "Output ONLY a valid JSON object matching this exact schema (no markdown fences, no extra text):\n"
    "{\n"
    '  "decisions": [\n'
    "    {\n"
    '      "candidate_index": 0,\n'
    '      "operation": "add" | "update" | "supersede" | "resolve" | "noop",\n'
    '      "target_id": "<exact UUID of the existing memory when operation is update/supersede/resolve/noop, else null>",\n'
    '      "title": "<merged/final title for add/update/supersede, or null for resolve/noop>",\n'
    '      "markdown": "<concise 1-2 sentence (<=220 chars) merged/final Markdown for add/update/supersede, or null>",\n'
    '      "profile_slot": "identity" | "preferences" | "projects" | "corrections" | null,\n'
    '      "entities": ["<merged entities>"],\n'
    '      "cues": ["<at most 8 specific merged cues>"],\n'
    '      "tags": ["<merged tags>"]\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "Decision rules:\n"
    "- 'noop': The candidate fact is already accurately covered by an existing memory.\n"
    "- 'update': The candidate refines, expands, or corrects minor details of an existing memory "
    "about the SAME ongoing topic (rewrite concisely into 1-2 sentences <=220 chars; do not append paragraphs).\n"
    "- 'supersede': ONLY when the old memory is NO LONGER TRUE because the newer candidate directly "
    "replaces or contradicts it on the SAME specific aspect (e.g. switched from AWS server to MacBook Air, "
    "approved a new 3D avatar baseline replacing an older avatar design, moved cities, changed schedule). "
    "Retires target_id into history and saves the new replacement. If two memories cover DIFFERENT aspects, "
    "tools, hobbies, or projects of the same person/system, DO NOT supersede — use 'add' to keep both.\n"
    "- 'resolve': An existing plan, todo, or temporary situation is now finished, cancelled, or terminated "
    "(retires target_id with no new active memory needed).\n"
    "- 'add': Distinct new memory not covered by any retrieved existing memory.\n"
    "- Preserve strict profile_slot discipline: never promote errands, cleanups, deadlines, OAuth accounts, "
    "or single-date events into a profile_slot."
)

PERSONA_UPDATE_SYSTEM_PROMPT = (
    "You update an AI assistant's saved persona Markdown based on a recent conversation slice.\n"
    'Output ONLY a valid JSON object: {"persona_markdown": "<full updated Markdown or null>"}.\n'
    "Rules:\n"
    "- Only return non-null persona_markdown when the user answered an unfilled onboarding TODO "
    "(agent name, user's name, tone/vibe, communication style, role, or appearance) OR "
    "explicitly asked to change how the agent acts, speaks, is named, or looks.\n"
    "- Rewrite answered TODO bullets cleanly as finished statements (for example: "
    "'- **Communication Style:** Warm, direct, prefers voice calls for complex topics'). "
    "NEVER leave 'TODO' or append '— answered:' onto a TODO line.\n"
    "- NEVER create a '# Context', '# Background', '# Projects', '# Schedule', or '# Facts' section, "
    "and NEVER copy schedules, errands, birthdays, hardware specs, server plans, or general facts into "
    "the persona — all of those belong strictly in Memories.\n"
    "- Keep the entire persona compact (~280 words max), covering ONLY Identity (agent name, user's name), "
    "Vibe & Tone, Role, Communication Style, and Appearance.\n"
    "- Once every TODO is filled in, remove the '# Onboarding' heading/section cleanly.\n"
    '- If no persona change is warranted, return {"persona_markdown": null}.'
)

_VALID_MEMORY_TYPES = {
    "identity",
    "preference",
    "project",
    "correction",
    "event",
    "person",
    "fact",
}
_VALID_PROFILE_SLOTS = {"identity", "preferences", "projects", "corrections"}
MAX_ENTITIES = 64
MAX_CUES = 64
MAX_TAGS = 50


def sanitize_cues(raw_cues: Sequence[str], *, max_len: int = MAX_CUES) -> list[str]:
    """Keep specific single-word cues and multi-word situation phrases; drop generic single-word filler."""
    ordered: dict[str, str] = {}
    for raw in raw_cues:
        cleaned = " ".join(str(raw).split()).strip()[:120]
        if not cleaned:
            continue
        words = cleaned.split()
        if len(words) == 1:
            token = words[0].strip(".,!?;:\"'()[]{}").casefold()
            if len(token) < 2 or token in _GENERIC_SINGLE_WORD_CUES:
                continue
        key = cleaned.casefold()
        ordered.pop(key, None)
        ordered[key] = cleaned
    values = list(ordered.values())
    return values[-max_len:] if len(values) > max_len else values


def merge_capped_strings(
    existing: Sequence[str],
    incoming: Sequence[str],
    *,
    max_len: int,
    lowercase: bool = False,
) -> list[str]:
    """Deduplicate case-insensitively and keep the newest max_len items."""
    ordered: dict[str, str] = {}
    for raw in (*existing, *incoming):
        cleaned = " ".join(str(raw).split()).strip()[:120]
        if not cleaned:
            continue
        if lowercase:
            cleaned = cleaned.lower()
        key = cleaned.casefold()
        # Re-insert so newer items move to the end and survive capping.
        ordered.pop(key, None)
        ordered[key] = cleaned
    values = list(ordered.values())
    return values[-max_len:] if len(values) > max_len else values


class MemoryCandidate(BaseModel):
    kind: Literal["fact", "state_change", "resolution"] = "fact"
    memory_type: MemoryType = "fact"
    profile_slot: ProfileSlot | None = None
    title: str = Field(min_length=1, max_length=500)
    markdown: str = Field(default="", max_length=16000)
    entities: list[str] = Field(default_factory=list, max_length=64)
    cues: list[str] = Field(default_factory=list, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=50)
    replaces_hint: str | None = None
    confidence: float = Field(default=0.82, ge=0.0, le=1.0)
    # Legacy compatibility fields when tests/callers emit {"memories": [{"action": "update", "memory_id": ...}]}
    legacy_action: str | None = None
    legacy_memory_id: UUID | None = None

    @property
    def action(self) -> str:
        return self.legacy_action or "create"

    @property
    def memory_id(self) -> UUID | None:
        return self.legacy_memory_id


class ExtractionPayload(BaseModel):
    episode: str | None = None
    episode_entities: list[str] = Field(default_factory=list, max_length=32)
    episode_importance: float = Field(default=0.65, ge=0.0, le=1.0)
    candidates: list[MemoryCandidate] = Field(default_factory=list)
    persona_markdown: str | None = None

    @property
    def memories(self) -> list[MemoryCandidate]:
        return self.candidates


class ReconcileDecision(BaseModel):
    candidate_index: int = Field(ge=0)
    operation: Literal["add", "update", "supersede", "resolve", "noop"] = "add"
    target_id: UUID | None = None
    title: str | None = Field(default=None, max_length=500)
    markdown: str | None = Field(default=None, max_length=16000)
    profile_slot: ProfileSlot | None = None
    entities: list[str] | None = None
    cues: list[str] | None = None
    tags: list[str] | None = None


class ReconcilePayload(BaseModel):
    decisions: list[ReconcileDecision] = Field(default_factory=list)


def unextracted_messages(
    messages: Sequence[Message],
    extracted_through_message_id: UUID | None,
) -> list[Message]:
    """Return user/assistant messages strictly after the durable memory cursor."""
    if extracted_through_message_id is not None:
        anchor_index = next(
            (
                index
                for index, message in enumerate(messages)
                if message.id == extracted_through_message_id
            ),
            None,
        )
        if anchor_index is not None:
            return [
                message
                for message in messages[anchor_index + 1 :]
                if message.role in {"user", "assistant"}
            ]
    return [message for message in messages if message.role in {"user", "assistant"}]


def _format_single_message(message: Message) -> str:
    stamp = message.created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    speaker = "User" if message.role == "user" else "Assistant"
    content = message.content.strip()
    if len(content) > 1200:
        content = content[:1199].rstrip() + "…"
    return f"[{stamp}] {speaker}: {content}"


def select_turn_slice(
    messages: Sequence[Message],
    *,
    max_messages: int = MAX_SLICE_MESSAGES,
    max_chars: int = MAX_EXTRACTION_SLICE_CHARS,
) -> list[Message]:
    """Select the longest chronological prefix whose formatted text fits within max_chars.

    Guarantees no message is ever truncated past the durable extraction cursor.
    """
    selected: list[Message] = []
    total_chars = 0
    for message in messages[:max_messages]:
        formatted = _format_single_message(message)
        sep = 2 if selected else 0
        if selected and (total_chars + sep + len(formatted)) > max_chars:
            break
        selected.append(message)
        total_chars += sep + len(formatted)
    return selected


_OVERLAP_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "have",
        "has",
        "had",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "not",
        "but",
        "all",
        "any",
        "can",
        "use",
        "using",
        "used",
        "when",
        "only",
        "about",
        "after",
        "before",
        "over",
        "under",
        "just",
        "more",
        "also",
        "they",
        "them",
        "their",
        "his",
        "her",
        "its",
        "our",
        "your",
        "user",
        "assistant",
        "still",
        "new",
        "keep",
        "wants",
        "want",
        "prefers",
        "prefer",
    }
)
_OVERLAP_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


def _content_overlap_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _OVERLAP_TOKEN_RE.findall(text.casefold())
        if tok not in _OVERLAP_STOP_WORDS
    }


def neighbor_has_substantive_overlap(
    candidate: MemoryCandidate, neighbor: Resource
) -> bool:
    """Return True when a recalled memory shares meaningful content overlap with an archival fact."""
    cand_text = f"{candidate.title} {candidate.markdown} {' '.join(candidate.entities)}"
    mem_text = f"{neighbor.title} {neighbor.markdown} {' '.join(neighbor.entities)}"
    ta = _content_overlap_tokens(cand_text)
    tb = _content_overlap_tokens(mem_text)
    if not ta or not tb:
        return False
    inter = ta & tb
    if len(inter) < 2:
        return False
    jacc = len(inter) / len(ta | tb)
    containment = len(inter) / min(len(ta), len(tb))
    return jacc >= 0.14 or containment >= 0.28


def format_decision_excerpt(
    messages: Sequence[Message],
    *,
    max_chars: int = MAX_DECISION_STATE_CHARS,
) -> str:
    """Format an arbitrary-length chronological slice into a compact excerpt fitting /v1/decisions."""
    if not messages:
        return ""
    # Reserve per-message budget so every turn in a 40-60 msg session stays visible under legacy 8k caps.
    per_msg_budget = max(140, min(1200, (max_chars // max(1, len(messages))) - 36))
    lines: list[str] = []
    for message in messages:
        stamp = message.created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
        speaker = "User" if message.role == "user" else "Assistant"
        content = " ".join(message.content.split()).strip()
        if len(content) > per_msg_budget:
            content = content[: per_msg_budget - 1].rstrip() + "…"
        lines.append(f"[{stamp}] {speaker}: {content}")
    joined = "\n\n".join(lines)
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 1].rstrip() + "…"


def format_turn_slice(
    messages: Sequence[Message],
    *,
    max_chars: int = MAX_DECISION_STATE_CHARS,
    max_messages: int | None = MAX_SLICE_MESSAGES,
) -> str:
    """Format the chronological conversation slice concisely with absolute UTC dates."""
    selected = list(messages) if max_messages is None else list(messages[:max_messages])
    lines = [_format_single_message(message) for message in selected]
    joined = "\n\n".join(lines)
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 1].rstrip() + "…"


def build_decision_questions(*, include_persona_gate: bool) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = [
        {
            "key": "should_save_memory",
            "type": "Noul",
            "instructions": (
                "Did the conversation include any durable personal fact, preference, goal, "
                "project detail, relationship, rule/permission, correction, OR any state change, "
                "hardware/tool switch, completion, or cancellation that updates or resolves "
                "earlier plans or facts?"
            ),
            "trueWhen": (
                "The user or assistant confirmed a personal fact, name, preference, schedule, "
                "ongoing project, relationship, guardrail/permission, correction, switched "
                "devices/tools/plans, or finished/cancelled/terminated an earlier setup or task."
            ),
            "falseWhen": (
                "Pure greetings, brief acknowledgments, one-off trivia questions, or small talk "
                "with no durable facts, preferences, decisions, or state changes."
            ),
        },
        {
            "key": "should_record_episode",
            "type": "Noul",
            "instructions": (
                "Did a concrete decision, milestone, life/work event, setup change, or "
                "memorable multi-turn discussion happen that should be noted on the agent's "
                "dated episodic timeline?"
            ),
            "trueWhen": (
                "A concrete decision was made, a device/service/routine was configured or "
                "retired, an event occurred, or a meaningful topic was discussed that the user "
                "might reference later ('remember when we...')."
            ),
            "falseWhen": (
                "Trivial chitchat, greetings, or isolated Q&A with no personal milestone or continuity."
            ),
        },
    ]
    if include_persona_gate:
        questions.append(
            {
                "key": "should_update_persona",
                "type": "Noul",
                "instructions": (
                    "Did the user answer an onboarding TODO, describe how they prefer to "
                    "communicate (voice, tone, routines, directness), or ask to change how the "
                    "agent acts, speaks, is named, or looks?"
                ),
                "trueWhen": (
                    "The user gave their name, named the agent, explained preferred tone, "
                    "communication channel (e.g. voice calls), morning/daily routine interaction "
                    "style, avatar/appearance, or asked to change the agent's personality or role."
                ),
                "falseWhen": (
                    "The user did not answer an onboarding TODO and did not mention preferences "
                    "about how the agent communicates, behaves, is named, or looks."
                ),
            }
        )
    return questions


def _strip_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise TypeError("Expected JSON object")
    return parsed


def _clean_nullable_uuid(raw_id: Any) -> str | None:
    if raw_id is None:
        return None
    if isinstance(raw_id, str):
        stripped = raw_id.strip()
        if stripped.lower() in {"", "null", "none"}:
            return None
        return stripped
    return str(raw_id)


def _clean_profile_slot(raw_slot: Any) -> ProfileSlot | None:
    if not isinstance(raw_slot, str):
        return None
    norm = raw_slot.strip().lower()
    if norm in _VALID_PROFILE_SLOTS:
        return norm  # type: ignore[return-value]
    return None


def _clean_memory_type(raw_type: Any) -> MemoryType:
    if isinstance(raw_type, str):
        norm = raw_type.strip().lower()
        if norm in _VALID_MEMORY_TYPES:
            return norm  # type: ignore[return-value]
    return "fact"


def parse_extraction_json(raw: str) -> ExtractionPayload:
    """Parse either v2 candidate/episode JSON or legacy {'memories': [...]} JSON."""
    parsed = _strip_json_object(raw)
    candidates: list[dict[str, Any]] = []

    raw_candidates = parsed.get("candidates")
    if isinstance(raw_candidates, list):
        for entry in raw_candidates:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            raw_kind = str(entry.get("kind") or "fact").strip().lower()
            kind = (
                raw_kind
                if raw_kind in {"fact", "state_change", "resolution"}
                else "fact"
            )
            slot = _clean_profile_slot(entry.get("profile_slot"))
            if kind == "resolution":
                slot = None
            candidates.append(
                {
                    "kind": kind,
                    "memory_type": _clean_memory_type(entry.get("memory_type")),
                    "profile_slot": slot,
                    "title": title,
                    "markdown": str(entry.get("markdown") or "").strip(),
                    "entities": [
                        str(x).strip()
                        for x in (entry.get("entities") or [])
                        if str(x).strip()
                    ],
                    "cues": sanitize_cues(
                        [
                            str(x).strip()
                            for x in (entry.get("cues") or [])
                            if str(x).strip()
                        ],
                        max_len=12,
                    ),
                    "tags": [
                        str(x).strip().lower()
                        for x in (entry.get("tags") or [])
                        if str(x).strip()
                    ],
                    "replaces_hint": (
                        str(entry.get("replaces_hint")).strip()
                        if entry.get("replaces_hint")
                        else None
                    ),
                    "confidence": float(entry.get("confidence", 0.82) or 0.82),
                }
            )
    elif isinstance(parsed.get("memories"), list):
        # Legacy schema compatibility.
        for entry in parsed["memories"]:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            tags = [
                str(x).strip().lower()
                for x in (entry.get("tags") or [])
                if str(x).strip()
            ]
            slot = _clean_profile_slot(entry.get("profile_slot"))
            candidates.append(
                {
                    "kind": "fact",
                    "memory_type": _clean_memory_type(entry.get("memory_type")),
                    "profile_slot": slot,
                    "title": title,
                    "markdown": str(entry.get("markdown") or "").strip(),
                    "entities": [
                        str(x).strip()
                        for x in (entry.get("entities") or [])
                        if str(x).strip()
                    ],
                    "cues": sanitize_cues(
                        [
                            str(x).strip()
                            for x in (entry.get("cues") or [])
                            if str(x).strip()
                        ],
                        max_len=12,
                    ),
                    "tags": tags,
                    "legacy_action": str(entry.get("action") or "create")
                    .strip()
                    .lower(),
                    "legacy_memory_id": _clean_nullable_uuid(entry.get("memory_id")),
                }
            )

    raw_episode = parsed.get("episode")
    episode = (
        str(raw_episode).strip()
        if isinstance(raw_episode, str) and raw_episode.strip()
        else None
    )
    episode_entities = [
        str(x).strip() for x in (parsed.get("episode_entities") or []) if str(x).strip()
    ]
    raw_imp = parsed.get("episode_importance", 0.65)
    try:
        episode_importance = max(0.0, min(1.0, float(raw_imp)))
    except (TypeError, ValueError):
        episode_importance = 0.65

    raw_persona = parsed.get("persona_markdown")
    persona_markdown = (
        str(raw_persona).strip()
        if isinstance(raw_persona, str) and raw_persona.strip()
        else None
    )

    return ExtractionPayload.model_validate(
        {
            "episode": episode,
            "episode_entities": episode_entities,
            "episode_importance": episode_importance,
            "candidates": candidates,
            "persona_markdown": persona_markdown,
        }
    )


def parse_reconcile_json(raw: str) -> ReconcilePayload:
    parsed = _strip_json_object(raw)
    raw_decisions = parsed.get("decisions")
    if not isinstance(raw_decisions, list):
        return ReconcilePayload(decisions=[])
    normalized: list[dict[str, Any]] = []
    for entry in raw_decisions:
        if not isinstance(entry, dict):
            continue
        op = str(entry.get("operation") or "add").strip().lower()
        if op not in {"add", "update", "supersede", "resolve", "noop"}:
            op = "add"
        item: dict[str, Any] = {
            "candidate_index": int(entry.get("candidate_index", 0)),
            "operation": op,
            "target_id": _clean_nullable_uuid(entry.get("target_id")),
            "title": (
                str(entry["title"]).strip()
                if isinstance(entry.get("title"), str) and entry["title"].strip()
                else None
            ),
            "markdown": (
                str(entry["markdown"]).strip()
                if isinstance(entry.get("markdown"), str) and entry["markdown"].strip()
                else None
            ),
            "profile_slot": _clean_profile_slot(entry.get("profile_slot")),
        }
        for list_field in ("entities", "cues", "tags"):
            if isinstance(entry.get(list_field), list):
                cleaned_items = [
                    str(x).strip() for x in entry[list_field] if str(x).strip()
                ]
                item[list_field] = (
                    sanitize_cues(cleaned_items, max_len=12)
                    if list_field == "cues"
                    else cleaned_items
                )
        normalized.append(item)
    return ReconcilePayload.model_validate({"decisions": normalized})


def parse_persona_json(raw: str) -> str | None:
    parsed = _strip_json_object(raw)
    value = parsed.get("persona_markdown")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


class MemoryQueue:
    """Decision-gated background worker for 3-tier memory extraction, reconciliation, and persona updates."""

    def __init__(
        self,
        services: LocalServices,
        *,
        agent_keys: Callable[[], Sequence[str]] | None = None,
        inference: AgentInference | None = None,
        poll_seconds: float = MEMORY_QUEUE_POLL_SECONDS,
        idle_delay: timedelta = MEMORY_QUEUE_IDLE_DELAY,
        decision_threshold: float = DECISION_THRESHOLD,
    ):
        self.services = services
        self._agent_keys = agent_keys
        self.inference = inference or AgentInference(
            services.client, services.settings.hikari_url
        )
        self.poll_seconds = poll_seconds
        self.idle_delay = idle_delay
        self.decision_threshold = decision_threshold
        self.wakeup = asyncio.Event()
        self.runner: asyncio.Task | None = None
        self._active_work: asyncio.Task | None = None
        self._next_idle_wait: float | None = None
        # Per-conversation backoff after repeated extraction failures on the same cursor.
        self._failure_backoff: dict[UUID, tuple[UUID, int, datetime]] = {}
        # Pending Regular Chat threads flagged post-turn for background learning.
        self._pending_regular_chat_threads: dict[tuple[str, UUID], None] = {}
        self._regular_chat_backoff: dict[UUID, tuple[int, int, datetime]] = {}

    def set_agent_keys_provider(self, provider: Callable[[], Sequence[str]]) -> None:
        self._agent_keys = provider

    def schedule_regular_chat_thread(self, agent_key: str, thread_id: UUID) -> None:
        """Mark a Regular Chat thread for background Cognitive Memory v2 learning."""
        self._pending_regular_chat_threads[(agent_key, thread_id)] = None
        self.wakeup.set()

    def preempt(self) -> bool:
        """Cancel any in-flight background work so higher-priority work gets the GPU."""
        task = self._active_work
        if task is not None and not task.done():
            logger.info("Preempting in-flight memory queue work")
            task.cancel()
            return True
        return False

    def start(self) -> None:
        self.runner = asyncio.create_task(self.run(), name="memory-queue")

    async def close(self) -> None:
        self.preempt()
        if self.runner:
            self.runner.cancel()
            await asyncio.gather(self.runner, return_exceptions=True)

    async def run(self) -> None:
        await asyncio.sleep(min(2.0, self.poll_seconds))
        while True:
            self.wakeup.clear()
            self._next_idle_wait = None
            try:
                await self.poll_once()
            except ServiceError as error:
                logger.warning("Memory queue poll failed: %s", error)
            except Exception:
                logger.exception("Unexpected error in memory queue loop")
            timeout = self.poll_seconds
            if self._next_idle_wait is not None:
                timeout = min(timeout, max(0.05, self._next_idle_wait))
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=timeout)
            except TimeoutError:
                pass

    async def _resolve_agent_keys(self) -> list[str]:
        if self._agent_keys is not None:
            return list(self._agent_keys())
        raw_agents = await self.services.json_request("Tsuchi", "GET", "/api/agents")
        if not isinstance(raw_agents, list):
            return []
        return [
            item["key"]
            for item in raw_agents
            if isinstance(item, dict) and isinstance(item.get("key"), str)
        ]

    async def _active_run_sets(self) -> tuple[set[str], set[UUID]]:
        raw_runs = await self.services.json_request("Tsuchi", "GET", "/api/agent-runs")
        active_runs = (
            [AgentRun.model_validate(item) for item in raw_runs]
            if isinstance(raw_runs, list)
            else []
        )
        active_agents = {run.agent_key for run in active_runs}
        regular_chat_runner = getattr(self.services, "regular_chat_runner", None)
        if regular_chat_runner is not None and hasattr(
            regular_chat_runner, "active_agent_keys"
        ):
            active_agents.update(regular_chat_runner.active_agent_keys())
        chatgpt_importer = getattr(self.services, "chatgpt_importer", None)
        if chatgpt_importer is not None and hasattr(
            chatgpt_importer, "active_agent_keys"
        ):
            active_agents.update(chatgpt_importer.active_agent_keys())
        return (
            active_agents,
            {run.conversation_id for run in active_runs},
        )

    async def _has_active_image_jobs(self) -> bool:
        return await has_active_image_jobs(self.services)

    async def poll_once(self, now: datetime | None = None) -> int:
        current_time = now or datetime.now(UTC)
        self._next_idle_wait = None
        status = await self.services.inference_status()
        if status.state != "ready":
            return 0
        decisions_fn = getattr(self.services, "decisions_status", None)
        if callable(decisions_fn):
            decision_status = await decisions_fn()
            if decision_status.state != "ready":
                return 0

        agent_keys = await self._resolve_agent_keys()
        if not agent_keys:
            return 0

        if await self._has_active_image_jobs():
            return 0

        active_agent_keys, active_conversation_ids = await self._active_run_sets()
        processed_count = 0
        soonest_wait: float | None = None

        for agent_key in agent_keys:
            if agent_key in active_agent_keys:
                continue
            try:
                conversations = await self.services.conversations.all(
                    agent_key, ResourceKind.CONVERSATION
                )
            except ServiceError as error:
                logger.warning(
                    "Memory queue could not list conversations for %s: %s",
                    agent_key,
                    error,
                )
                conversations = []
            for conversation in conversations:
                if (
                    conversation.id in active_conversation_ids
                    or not conversation.messages
                ):
                    continue
                new_messages = unextracted_messages(
                    conversation.messages,
                    conversation.memory_extracted_through_message_id,
                )
                if not new_messages:
                    continue
                latest_message_at = conversation.messages[-1].created_at
                age = current_time - latest_message_at
                if age < self.idle_delay:
                    remaining = (self.idle_delay - age).total_seconds()
                    soonest_wait = (
                        remaining
                        if soonest_wait is None
                        else min(soonest_wait, remaining)
                    )
                    continue
                last_msg_id = new_messages[-1].id
                backoff_entry = self._failure_backoff.get(conversation.id)
                if backoff_entry is not None:
                    failed_msg_id, _, retry_at = backoff_entry
                    if failed_msg_id != last_msg_id:
                        self._failure_backoff.pop(conversation.id, None)
                    elif current_time < retry_at:
                        remaining = (retry_at - current_time).total_seconds()
                        soonest_wait = (
                            remaining
                            if soonest_wait is None
                            else min(soonest_wait, remaining)
                        )
                        continue
                if await self._has_active_image_jobs():
                    self._next_idle_wait = soonest_wait
                    return processed_count
                work = asyncio.create_task(
                    self._process_conversation(
                        agent_key=agent_key,
                        conversation=conversation,
                        new_messages=new_messages,
                        model_id=status.model_id,
                    ),
                    name=f"memory-queue-work-{agent_key}",
                )
                self._active_work = work
                try:
                    did_process = await work
                    if did_process:
                        processed_count += 1
                        if len(new_messages) > len(select_turn_slice(new_messages)):
                            soonest_wait = (
                                0.25
                                if soonest_wait is None
                                else min(soonest_wait, 0.25)
                            )
                    self._failure_backoff.pop(conversation.id, None)
                except asyncio.CancelledError:
                    current_task = asyncio.current_task()
                    if current_task is not None and current_task.cancelling():
                        if not work.done():
                            work.cancel()
                            await asyncio.gather(work, return_exceptions=True)
                        raise
                    logger.info(
                        "Memory extraction preempted for agent=%s conversation=%s; will retry when idle",
                        agent_key,
                        conversation.id,
                    )
                    self._next_idle_wait = soonest_wait
                    return processed_count
                except ServiceError as error:
                    if error.status == 409:
                        logger.info(
                            "Skipped memory extraction for agent=%s conversation=%s due to active run or conflict",
                            agent_key,
                            conversation.id,
                        )
                    else:
                        self._record_failure_backoff(
                            conversation.id, last_msg_id, current_time
                        )
                        logger.warning(
                            "Memory extraction failed for agent=%s conversation=%s: %s",
                            agent_key,
                            conversation.id,
                            error,
                        )
                except (ValidationError, ValueError, OSError) as error:
                    self._record_failure_backoff(
                        conversation.id, last_msg_id, current_time
                    )
                    logger.warning(
                        "Memory extraction failed for agent=%s conversation=%s: %s",
                        agent_key,
                        conversation.id,
                        error,
                    )
                finally:
                    if self._active_work is work:
                        self._active_work = None

            rc_processed, rc_wait, rc_preempted = await self._poll_regular_chat_agent(
                agent_key=agent_key,
                current_time=current_time,
                model_id=status.model_id,
            )
            processed_count += rc_processed
            if rc_wait is not None:
                soonest_wait = (
                    rc_wait if soonest_wait is None else min(soonest_wait, rc_wait)
                )
            if rc_preempted:
                self._next_idle_wait = soonest_wait
                return processed_count
        self._next_idle_wait = soonest_wait
        return processed_count

    async def _poll_regular_chat_agent(
        self,
        *,
        agent_key: str,
        current_time: datetime,
        model_id: str | None,
    ) -> tuple[int, float | None, bool]:
        """Sweep idle Regular Chat threads past their `memory_cursor` for Cognitive Memory v2 learning."""
        regular_chat = getattr(self.services, "regular_chat", None)
        if regular_chat is None or not hasattr(regular_chat, "list_threads"):
            return 0, None, False

        from .regular_chat import learn_from_regular_chat_thread

        candidates = []
        seen_ids: set[UUID] = set()
        pending_for_agent = [
            tid
            for (key, tid) in list(self._pending_regular_chat_threads)
            if key == agent_key
        ]
        for tid in pending_for_agent:
            try:
                thread = await regular_chat.get_thread(agent_key, tid)
            except ServiceError as error:
                if error.status == 404:
                    self._pending_regular_chat_threads.pop((agent_key, tid), None)
                continue
            seen_ids.add(thread.id)
            candidates.append(thread)

        try:
            page = await regular_chat.list_threads(agent_key, limit=50)
        except ServiceError as error:
            logger.debug(
                "Memory queue could not list Regular Chat threads for %s: %s",
                agent_key,
                error,
            )
            page = None
        if page is not None:
            for thread in page.items:
                if thread.id not in seen_ids:
                    seen_ids.add(thread.id)
                    candidates.append(thread)

        processed_count = 0
        soonest_wait: float | None = None
        regular_chat_runner = getattr(self.services, "regular_chat_runner", None)
        kadan_api_url = (
            regular_chat_runner.kadan_api_url()
            if regular_chat_runner is not None
            and hasattr(regular_chat_runner, "kadan_api_url")
            else None
        )

        for thread in candidates:
            if thread.message_count <= thread.memory_cursor_seq:
                self._pending_regular_chat_threads.pop((agent_key, thread.id), None)
                self._regular_chat_backoff.pop(thread.id, None)
                continue
            latest_at = thread.last_message_at or thread.updated_at
            age = current_time - latest_at
            if age < self.idle_delay:
                remaining = (self.idle_delay - age).total_seconds()
                soonest_wait = (
                    remaining if soonest_wait is None else min(soonest_wait, remaining)
                )
                continue
            backoff_entry = self._regular_chat_backoff.get(thread.id)
            if backoff_entry is not None:
                failed_count, _, retry_at = backoff_entry
                if failed_count != thread.message_count:
                    self._regular_chat_backoff.pop(thread.id, None)
                elif current_time < retry_at:
                    remaining = (retry_at - current_time).total_seconds()
                    soonest_wait = (
                        remaining
                        if soonest_wait is None
                        else min(soonest_wait, remaining)
                    )
                    continue
            if await self._has_active_image_jobs():
                return processed_count, soonest_wait, True

            work = asyncio.create_task(
                learn_from_regular_chat_thread(
                    self.services,
                    agent_key,
                    thread.id,
                    memory_queue=self,
                    kadan_api_url=kadan_api_url,
                    model_id=model_id,
                    max_slices=1,
                    use_decision_gate=True,
                    respect_active_runs=True,
                    check_readiness=False,
                ),
                name=f"memory-queue-regular-chat-{agent_key}",
            )
            self._active_work = work
            try:
                result = await work
                if result.slices_processed > 0:
                    processed_count += 1
                    if result.has_more:
                        soonest_wait = (
                            0.25 if soonest_wait is None else min(soonest_wait, 0.25)
                        )
                    else:
                        self._pending_regular_chat_threads.pop(
                            (agent_key, thread.id), None
                        )
                self._regular_chat_backoff.pop(thread.id, None)
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    if not work.done():
                        work.cancel()
                        await asyncio.gather(work, return_exceptions=True)
                    raise
                logger.info(
                    "Regular Chat memory extraction preempted for agent=%s thread=%s; will retry when idle",
                    agent_key,
                    thread.id,
                )
                return processed_count, soonest_wait, True
            except ServiceError as error:
                if error.status == 409:
                    logger.info(
                        "Skipped Regular Chat memory extraction for agent=%s thread=%s due to active run or conflict",
                        agent_key,
                        thread.id,
                    )
                else:
                    self._record_regular_chat_failure_backoff(
                        thread.id, thread.message_count, current_time
                    )
                    logger.warning(
                        "Regular Chat memory extraction failed for agent=%s thread=%s: %s",
                        agent_key,
                        thread.id,
                        error,
                    )
            except (ValidationError, ValueError, OSError) as error:
                self._record_regular_chat_failure_backoff(
                    thread.id, thread.message_count, current_time
                )
                logger.warning(
                    "Regular Chat memory extraction failed for agent=%s thread=%s: %s",
                    agent_key,
                    thread.id,
                    error,
                )
            finally:
                if self._active_work is work:
                    self._active_work = None
        return processed_count, soonest_wait, False

    async def distill_regular_chat_slice(
        self,
        *,
        agent_key: str,
        thread_id: UUID,
        slice_messages: list[Message],
        model_id: str | None,
        use_decision_gate: bool = True,
        respect_active_runs: bool = False,
        max_slice_chars: int = MAX_DECISION_STATE_CHARS,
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
    ) -> tuple[int, bool, int]:
        """Distill a Regular Chat slice into Cognitive Memory v2 without touching persona or primary chat.

        Returns `(applied_memories_count, episode_recorded, processed_message_count)`.
        """
        if not slice_messages:
            return 0, False, 0

        last_message = slice_messages[-1]
        user_messages = [m for m in slice_messages if m.role == "user"]
        if not user_messages:
            return 0, False, len(slice_messages)

        slice_text = format_turn_slice(
            slice_messages,
            max_chars=max_slice_chars,
            max_messages=len(slice_messages),
        )
        save_memory = True
        if use_decision_gate:
            questions = build_decision_questions(include_persona_gate=False)
            decision_state = (
                format_decision_excerpt(
                    slice_messages, max_chars=MAX_DECISION_STATE_CHARS
                )
                if len(slice_text) > MAX_DECISION_STATE_CHARS
                else slice_text
            )
            scores = await self.inference.evaluate_decisions(decision_state, questions)
            user_chars = sum(len(m.content.strip()) for m in user_messages)
            dense_slice = allow_dense_bypass and (
                len(user_messages) >= DENSE_SLICE_USER_MESSAGES
                or user_chars >= DENSE_SLICE_USER_CHARS
            )
            save_memory = (
                scores.get("should_save_memory", 0.0) >= self.decision_threshold
                or scores.get("should_record_episode", 0.0) >= self.decision_threshold
                or dense_slice
            )
            if not save_memory:
                logger.info(
                    "Regular Chat memory gate NO agent=%s thread=%s scores=%s",
                    agent_key,
                    thread_id,
                    {k: round(v, 3) for k, v in scores.items()},
                )
                return 0, False, len(slice_messages)

        try:
            extraction = await self._extract_candidates(
                slice_text=slice_text,
                model_id=model_id,
                system_prompt=system_prompt,
                conversation_key=extract_conversation_key,
                reuse_prefix=reuse_prefix,
                max_tokens=extract_max_tokens,
                reasoning_tokens=extract_reasoning_tokens,
            )
        except (ServiceError, ValidationError, ValueError, TypeError) as error:
            if (isinstance(error, ServiceError) and error.status in {409, 503}) or len(
                slice_messages
            ) <= 2:
                raise
            mid = max(2, len(slice_messages) // 2)
            logger.info(
                "Halving Regular Chat memory slice (%d -> %d msgs) for agent=%s thread=%s after extraction error: %s",
                len(slice_messages),
                mid,
                agent_key,
                thread_id,
                error,
            )
            return await self.distill_regular_chat_slice(
                agent_key=agent_key,
                thread_id=thread_id,
                slice_messages=slice_messages[:mid],
                model_id=model_id,
                use_decision_gate=False,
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

        if respect_active_runs:
            active_agents, _ = await self._active_run_sets()
            if agent_key in active_agents:
                raise ServiceError(
                    "Agent became active during Regular Chat memory extraction.",
                    409,
                    "active_run",
                )

        applied_count = 0
        if extraction.candidates:
            applied_count = await self._reconcile_and_apply(
                agent_key=agent_key,
                conversation_id=thread_id,
                source_message_id=last_message.id,
                observed_at=last_message.created_at,
                candidates=extraction.candidates[:MAX_EXTRACTED_MEMORIES_PER_BATCH],
                model_id=model_id,
                conversation_key=reconcile_conversation_key,
                reuse_prefix=reuse_prefix,
                max_tokens=reconcile_max_tokens,
                reasoning_tokens=reconcile_reasoning_tokens,
                filter_weak_archival_neighbors=filter_weak_archival_neighbors,
            )

        episode_recorded = False
        if extraction.episode:
            await self._record_episode(
                agent_key=agent_key,
                conversation_id=thread_id,
                source_message_id=last_message.id,
                observed_date=last_message.created_at.astimezone(UTC).strftime(
                    "%Y-%m-%d"
                ),
                content=extraction.episode,
                entities=extraction.episode_entities,
                importance=extraction.episode_importance,
            )
            episode_recorded = True

        logger.info(
            "Regular Chat memory extraction completed agent=%s thread=%s applied=%d episode=%s messages=%d",
            agent_key,
            thread_id,
            applied_count,
            episode_recorded,
            len(slice_messages),
        )
        return applied_count, episode_recorded, len(slice_messages)

    async def _process_conversation(
        self,
        *,
        agent_key: str,
        conversation: Resource,
        new_messages: list[Message],
        model_id: str | None,
    ) -> bool:
        # Process the longest chronological prefix that fits within MAX_EXTRACTION_SLICE_CHARS
        # so dense technical bursts never silently clip messages past the durable cursor.
        slice_messages = select_turn_slice(new_messages)
        return await self._process_slice(
            agent_key=agent_key,
            conversation=conversation,
            slice_messages=slice_messages,
            model_id=model_id,
        )

    async def _process_slice(
        self,
        *,
        agent_key: str,
        conversation: Resource,
        slice_messages: list[Message],
        model_id: str | None,
    ) -> bool:
        last_message = slice_messages[-1]
        last_message_id = last_message.id
        user_messages = [m for m in slice_messages if m.role == "user"]
        if not user_messages:
            await persist_memory_state(
                self.services,
                agent_key=agent_key,
                conversation_id=conversation.id,
                memory_extracted_through_message_id=last_message_id,
                set_cursor=True,
                require_idle=True,
            )
            return True

        persona = await self.services.agent_persona(agent_key)
        persona_has_todos = persona is not None and "TODO" in persona.markdown
        slice_text = format_turn_slice(slice_messages)

        decision_state = slice_text
        if persona_has_todos:
            todo_lines = [
                line.strip() for line in persona.markdown.splitlines() if "TODO" in line
            ][:8]
            if todo_lines:
                decision_state = (
                    "Unfilled persona onboarding TODOs:\n"
                    + "\n".join(todo_lines)
                    + "\n\nRecent conversation:\n"
                    + slice_text
                )[:MAX_DECISION_STATE_CHARS]

        include_persona_gate = persona_has_todos or persona is not None
        questions = build_decision_questions(include_persona_gate=include_persona_gate)
        scores = await self.inference.evaluate_decisions(
            decision_state,
            questions,
        )
        user_chars = sum(len(m.content.strip()) for m in user_messages)
        dense_slice = (
            len(user_messages) >= DENSE_SLICE_USER_MESSAGES
            or user_chars >= DENSE_SLICE_USER_CHARS
        )
        save_memory = (
            scores.get("should_save_memory", 0.0) >= self.decision_threshold
            or scores.get("should_record_episode", 0.0) >= self.decision_threshold
            or dense_slice
        )
        persona_threshold = (
            PERSONA_ONBOARDING_THRESHOLD
            if persona_has_todos
            else PERSONA_STEADY_THRESHOLD
        )
        update_persona = (
            include_persona_gate
            and scores.get("should_update_persona", 0.0) >= persona_threshold
        )

        if not save_memory and not update_persona:
            logger.info(
                "Memory gate NO agent=%s conversation=%s scores=%s; advancing cursor",
                agent_key,
                conversation.id,
                {k: round(v, 3) for k, v in scores.items()},
            )
            await persist_memory_state(
                self.services,
                agent_key=agent_key,
                conversation_id=conversation.id,
                memory_extracted_through_message_id=last_message_id,
                set_cursor=True,
                require_idle=True,
            )
            return True

        extraction = ExtractionPayload()
        if save_memory:
            try:
                extraction = await self._extract_candidates(
                    slice_text=slice_text,
                    model_id=model_id,
                )
            except (ServiceError, ValidationError, ValueError, TypeError) as error:
                if (
                    isinstance(error, ServiceError) and error.status in {409, 503}
                ) or len(slice_messages) <= 2:
                    raise
                # Auto-halve dense slices on output_limit / JSON truncation so a big episode never deadlocks.
                mid = max(2, len(slice_messages) // 2)
                logger.info(
                    "Halving memory slice (%d -> %d msgs) for agent=%s after extraction error: %s",
                    len(slice_messages),
                    mid,
                    agent_key,
                    error,
                )
                return await self._process_slice(
                    agent_key=agent_key,
                    conversation=conversation,
                    slice_messages=slice_messages[:mid],
                    model_id=model_id,
                )

        persona_markdown = extraction.persona_markdown
        if update_persona and not persona_markdown and persona is not None:
            persona_markdown = await self._extract_persona_update(
                slice_text=slice_text,
                persona=persona,
                model_id=model_id,
            )

        # Recheck idle state before mutating memories/persona so we never race an active run.
        active_agents, active_convs = await self._active_run_sets()
        if agent_key in active_agents or conversation.id in active_convs:
            raise ServiceError(
                "Conversation became active during memory extraction.",
                409,
                "active_run",
            )

        applied_count = 0
        if save_memory and extraction.candidates:
            applied_count = await self._reconcile_and_apply(
                agent_key=agent_key,
                conversation_id=conversation.id,
                source_message_id=last_message_id,
                observed_at=last_message.created_at,
                candidates=extraction.candidates[:MAX_EXTRACTED_MEMORIES_PER_BATCH],
                model_id=model_id,
            )

        if save_memory and extraction.episode:
            await self._record_episode(
                agent_key=agent_key,
                conversation_id=conversation.id,
                source_message_id=last_message_id,
                observed_date=last_message.created_at.astimezone(UTC).strftime(
                    "%Y-%m-%d"
                ),
                content=extraction.episode,
                entities=extraction.episode_entities,
                importance=extraction.episode_importance,
            )

        if update_persona and persona_markdown and persona_markdown.strip():
            new_markdown = persona_markdown.strip()
            if persona is None or new_markdown != persona.markdown.strip():
                try:
                    await self.services.save_agent_persona(
                        agent_key,
                        markdown=new_markdown,
                        expected_version=persona.version if persona else None,
                    )
                except ServiceError as error:
                    if error.status == 409:
                        logger.info(
                            "Skipped concurrent persona update during memory extraction agent=%s",
                            agent_key,
                        )
                    else:
                        raise

        # Advance cursor durably without mutating an already-set core_memories_snapshot.
        await persist_memory_state(
            self.services,
            agent_key=agent_key,
            conversation_id=conversation.id,
            memory_extracted_through_message_id=last_message_id,
            set_cursor=True,
            require_idle=True,
        )
        logger.info(
            "Memory extraction completed agent=%s conversation=%s applied=%d episode=%s persona_updated=%s",
            agent_key,
            conversation.id,
            applied_count,
            bool(extraction.episode),
            bool(update_persona and persona_markdown),
        )
        return True

    async def _extract_candidates(
        self,
        *,
        slice_text: str,
        model_id: str | None,
        system_prompt: str | None = None,
        conversation_key: str | None = None,
        reuse_prefix: bool = False,
        max_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> ExtractionPayload:
        is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
        resolved_max_tokens = (
            max_tokens if max_tokens is not None else (4096 if is_qwen4 else 1536)
        )
        resolved_reasoning = (
            reasoning_tokens
            if reasoning_tokens is not None
            else (512 if is_qwen4 else 256)
        )
        raw = await self.inference.complete_text(
            [
                SystemMessage(content=system_prompt or EXTRACTION_SYSTEM_PROMPT),
                HumanMessage(content=f"New conversation messages:\n{slice_text}"),
            ],
            model_id,
            conversation_key=conversation_key if reuse_prefix else None,
            priority="background",
            reuse_prefix=reuse_prefix,
            max_tokens=resolved_max_tokens,
            reasoning_tokens=resolved_reasoning,
            reasoning_effort="low",
        )
        return parse_extraction_json(raw)

    async def _extract_persona_update(
        self,
        *,
        slice_text: str,
        persona: Resource,
        model_id: str | None,
    ) -> str | None:
        is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
        prompt = (
            f"Current persona Markdown:\n{persona.markdown}\n\n"
            f"New conversation messages:\n{slice_text}"
        )
        raw = await self.inference.complete_text(
            [
                SystemMessage(content=PERSONA_UPDATE_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
            model_id,
            conversation_key=None,
            priority="background",
            reuse_prefix=False,
            max_tokens=1536 if is_qwen4 else 1024,
            reasoning_tokens=256,
            reasoning_effort="low",
        )
        return parse_persona_json(raw)

    async def _fetch_slot_memories(
        self, agent_key: str, slot: ProfileSlot
    ) -> list[Resource]:
        """Fetch active Tier 1 memories for a profile slot so Stage 2 catches low-overlap replacements."""
        try:
            raw = await self.services.json_request(
                "Tsuchi",
                "GET",
                f"/api/agents/{agent_key}/resources",
                params={
                    "kind": "memory",
                    "profile_slot": slot,
                    "limit": "12",
                },
            )
        except (ServiceError, AssertionError, KeyError, TypeError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        result: list[Resource] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                res = parse_resource(item)
            except (ValidationError, ValueError, TypeError):
                continue
            if is_active_memory(res):
                result.append(res)
        return result

    async def _retrieve_neighbors(
        self,
        agent_key: str,
        candidate: MemoryCandidate,
        *,
        slot_memories: Sequence[Resource] = (),
    ) -> list[Resource]:
        """Retrieve top-K semantically/lexically matching active memories plus same-slot/entity peers."""
        query_parts = [
            candidate.title,
            candidate.markdown,
            " ".join(candidate.entities),
            candidate.replaces_hint or "",
        ]
        query = " ".join(p for p in query_parts if p).strip()[:1200]
        neighbors: list[Resource] = []
        if query:
            try:
                raw = await self.services.json_request(
                    "Tsuchi",
                    "POST",
                    f"/api/agents/{agent_key}/memories/recall",
                    json={
                        "query": query,
                        "limit": RECONCILE_TOP_K,
                        "touch_recalled": False,
                    },
                )
                parsed = MemoryRecallResponse.model_validate(raw)
                neighbors = [
                    hit.memory for hit in parsed.hits if is_active_memory(hit.memory)
                ]
            except (ServiceError, AssertionError, KeyError, TypeError, ValueError):
                # Lightweight test stub fallback: search via list_resource_kinds.
                terms = extract_recall_terms(query, max_terms=4)
                seen: dict[UUID, Resource] = {}
                for term in terms:
                    try:
                        rows = await self.services.list_resource_kinds(
                            agent_key,
                            (ResourceKind.MEMORY,),
                            q=term,
                            limit=RECONCILE_TOP_K,
                        )
                    except ServiceError:
                        continue
                    for row in rows:
                        if is_active_memory(row):
                            seen[row.id] = row
                neighbors = list(seen.values())[:RECONCILE_TOP_K]

        if not slot_memories:
            return neighbors

        seen_ids = {m.id for m in neighbors}
        cand_entities = {
            e.strip().casefold() for e in candidate.entities if len(e.strip()) >= 2
        }
        include_all_slot = candidate.profile_slot is not None or candidate.kind in {
            "state_change",
            "resolution",
        }
        for mem in slot_memories:
            if len(neighbors) >= RECONCILE_MAX_NEIGHBORS:
                break
            if mem.id in seen_ids or not is_active_memory(mem):
                continue
            if include_all_slot:
                neighbors.append(mem)
                seen_ids.add(mem.id)
                continue
            mem_entities = {
                e.strip().casefold() for e in mem.entities if len(e.strip()) >= 2
            }
            if cand_entities and (cand_entities & mem_entities):
                neighbors.append(mem)
                seen_ids.add(mem.id)
        return neighbors

    async def _reconcile_batch(
        self,
        *,
        batch: Sequence[tuple[int, MemoryCandidate, list[Resource]]],
        model_id: str | None,
        conversation_key: str | None = None,
        reuse_prefix: bool = False,
        max_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> list[ReconcileDecision]:
        lines: list[str] = []
        for idx, cand, neighbors in batch:
            lines.append(
                f"Candidate #{idx} [kind={cand.kind}, type={cand.memory_type}, slot={cand.profile_slot}]:\n"
                f"  title: {cand.title}\n"
                f"  markdown: {cand.markdown}\n"
                f"  entities: {cand.entities}\n"
                f"  cues: {cand.cues}\n"
                f"  replaces_hint: {cand.replaces_hint}"
            )
            if neighbors:
                lines.append("  Retrieved existing active memories:")
                for mem in neighbors:
                    lines.append(
                        f"    - id={mem.id} | type={mem.memory_type} | slot={mem.profile_slot} | "
                        f"title={mem.title!r} | {' '.join(mem.markdown.split())[:220]}"
                    )
            else:
                lines.append("  Retrieved existing active memories: (none)")
        is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
        resolved_max_tokens = (
            max_tokens if max_tokens is not None else (2560 if is_qwen4 else 1536)
        )
        resolved_reasoning = (
            reasoning_tokens
            if reasoning_tokens is not None
            else (512 if is_qwen4 else 256)
        )
        raw = await self.inference.complete_text(
            [
                SystemMessage(content=RECONCILE_SYSTEM_PROMPT),
                HumanMessage(content="\n\n".join(lines)),
            ],
            model_id,
            conversation_key=conversation_key if reuse_prefix else None,
            priority="background",
            reuse_prefix=reuse_prefix,
            max_tokens=resolved_max_tokens,
            reasoning_tokens=resolved_reasoning,
            reasoning_effort="low",
        )
        return parse_reconcile_json(raw).decisions

    async def _reconcile_and_apply(
        self,
        *,
        agent_key: str,
        conversation_id: UUID,
        source_message_id: UUID,
        observed_at: datetime,
        candidates: Sequence[MemoryCandidate],
        model_id: str | None,
        conversation_key: str | None = None,
        reuse_prefix: bool = False,
        max_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        filter_weak_archival_neighbors: bool = False,
    ) -> int:
        base_path = f"/api/agents/{agent_key}/resources"
        valid_from_iso = observed_at.astimezone(UTC).isoformat()
        applied = 0

        # Separate legacy pre-targeted items from v2 retrieve-then-reconcile candidates.
        to_reconcile: list[tuple[int, MemoryCandidate, list[Resource]]] = []
        neighbor_by_id: dict[UUID, Resource] = {}
        slot_cache: dict[ProfileSlot, list[Resource]] = {}

        for idx, cand in enumerate(candidates):
            if cand.legacy_action is not None:
                # Direct legacy test/payload application path.
                if cand.legacy_action == "update" and cand.legacy_memory_id is not None:
                    existing = await self.services.list_resource_kinds(
                        agent_key, (ResourceKind.MEMORY,), limit=100
                    )
                    target = next(
                        (m for m in existing if m.id == cand.legacy_memory_id), None
                    )
                    if target is not None:
                        await self._update_memory_record(
                            base_path, target, cand.title, cand.markdown, cand.tags
                        )
                        applied += 1
                        continue
                await self._create_memory_record(
                    base_path,
                    cand,
                    conversation_id=conversation_id,
                    source_message_id=source_message_id,
                    valid_from_iso=valid_from_iso,
                )
                applied += 1
                continue

            target_slot = cand.profile_slot or _TYPE_TO_PROFILE_SLOT.get(
                cand.memory_type
            )
            slot_mems: list[Resource] = []
            if target_slot is not None:
                if target_slot not in slot_cache:
                    slot_cache[target_slot] = await self._fetch_slot_memories(
                        agent_key, target_slot
                    )
                slot_mems = slot_cache[target_slot]

            neighbors = await self._retrieve_neighbors(
                agent_key, cand, slot_memories=slot_mems
            )
            if (
                filter_weak_archival_neighbors
                and cand.kind == "fact"
                and cand.profile_slot is None
                and neighbors
            ):
                neighbors = [
                    mem
                    for mem in neighbors
                    if neighbor_has_substantive_overlap(cand, mem)
                ]
            for mem in neighbors:
                neighbor_by_id[mem.id] = mem
            if not neighbors and cand.kind == "fact":
                # Brand-new distinct fact with zero close matches: save directly without an extra LLM call.
                await self._create_memory_record(
                    base_path,
                    cand,
                    conversation_id=conversation_id,
                    source_message_id=source_message_id,
                    valid_from_iso=valid_from_iso,
                )
                applied += 1
            elif neighbors or cand.kind in {"state_change", "resolution"}:
                to_reconcile.append((idx, cand, neighbors))

        if not to_reconcile:
            return applied

        decisions = await self._reconcile_batch(
            batch=to_reconcile,
            model_id=model_id,
            conversation_key=conversation_key,
            reuse_prefix=reuse_prefix,
            max_tokens=max_tokens,
            reasoning_tokens=reasoning_tokens,
        )
        decision_by_idx = {d.candidate_index: d for d in decisions}

        for idx, cand, neighbors in to_reconcile:
            dec = decision_by_idx.get(idx)
            if dec is None:
                if cand.kind == "resolution":
                    continue
                await self._create_memory_record(
                    base_path,
                    cand,
                    conversation_id=conversation_id,
                    source_message_id=source_message_id,
                    valid_from_iso=valid_from_iso,
                )
                applied += 1
                continue

            if dec.operation == "noop":
                # Even when a fact is already saved, enrich the existing record with any new
                # multi-word situation cues so future abstract phrasings recall it cleanly.
                target = neighbor_by_id.get(dec.target_id) if dec.target_id else None
                if target is None and len(neighbors) == 1:
                    target = neighbors[0]
                if target is not None and cand.cues:
                    existing_keys = {c.strip().casefold() for c in target.cues}
                    novel_phrases = [
                        c
                        for c in sanitize_cues(cand.cues, max_len=12)
                        if len(c.split()) >= 2 and c.casefold() not in existing_keys
                    ]
                    if novel_phrases:
                        enriched_cues = sanitize_cues(
                            merge_capped_strings(
                                target.cues, novel_phrases, max_len=MAX_CUES
                            ),
                            max_len=MAX_CUES,
                        )
                        if enriched_cues != list(target.cues):
                            await self._update_memory_record(
                                base_path,
                                target,
                                target.title,
                                target.markdown,
                                list(target.tags),
                                cues=enriched_cues,
                            )
                            applied += 1
                continue

            target = neighbor_by_id.get(dec.target_id) if dec.target_id else None
            if target is None and dec.operation in {"update", "supersede", "resolve"}:
                if dec.operation == "resolve":
                    continue
                # Fallback to add if target UUID wasn't valid.
                dec_op = "add"
            else:
                dec_op = dec.operation

            final_title = (dec.title or cand.title).strip()
            final_md = (dec.markdown or cand.markdown).strip()
            final_entities = merge_capped_strings(
                cand.entities, dec.entities or (), max_len=MAX_ENTITIES
            )
            final_cues = sanitize_cues(
                merge_capped_strings(cand.cues, dec.cues or (), max_len=MAX_CUES),
                max_len=MAX_CUES,
            )
            final_tags = merge_capped_strings(
                cand.tags, dec.tags or (), max_len=MAX_TAGS, lowercase=True
            )
            final_slot = (
                dec.profile_slot if dec.profile_slot is not None else cand.profile_slot
            )

            if dec_op == "add":
                merged_cand = cand.model_copy(
                    update={
                        "title": final_title,
                        "markdown": final_md,
                        "profile_slot": final_slot,
                        "entities": final_entities,
                        "cues": final_cues,
                        "tags": final_tags,
                    }
                )
                await self._create_memory_record(
                    base_path,
                    merged_cand,
                    conversation_id=conversation_id,
                    source_message_id=source_message_id,
                    valid_from_iso=valid_from_iso,
                )
                applied += 1
            elif dec_op == "update" and target is not None:
                merged_tags = merge_capped_strings(
                    target.tags, final_tags, max_len=MAX_TAGS, lowercase=True
                )
                merged_entities = merge_capped_strings(
                    target.entities, final_entities, max_len=MAX_ENTITIES
                )
                merged_cues = merge_capped_strings(
                    target.cues, final_cues, max_len=MAX_CUES
                )
                await self._update_memory_record(
                    base_path,
                    target,
                    final_title,
                    final_md,
                    merged_tags,
                    memory_type=cand.memory_type,
                    profile_slot=final_slot
                    if final_slot is not None
                    else target.profile_slot,
                    entities=merged_entities,
                    cues=merged_cues,
                )
                applied += 1
            elif dec_op == "supersede" and target is not None:
                await self._supersede_memory_record(
                    agent_key,
                    target,
                    replacement={
                        "title": final_title,
                        "markdown": final_md,
                        "tags": final_tags,
                        "memory_type": cand.memory_type,
                        "profile_slot": (
                            final_slot
                            if final_slot is not None
                            else target.profile_slot
                        ),
                        "entities": final_entities,
                        "cues": final_cues,
                        "valid_from": valid_from_iso,
                        "confidence": cand.confidence,
                        "pinned": target.pinned,
                        "source_conversation_id": str(conversation_id),
                        "source_message_id": str(source_message_id),
                    },
                    valid_until_iso=valid_from_iso,
                )
                applied += 1
            elif dec_op == "resolve" and target is not None:
                await self._supersede_memory_record(
                    agent_key,
                    target,
                    replacement=None,
                    valid_until_iso=valid_from_iso,
                )
                applied += 1

        return applied

    async def _create_memory_record(
        self,
        base_path: str,
        cand: MemoryCandidate,
        *,
        conversation_id: UUID,
        source_message_id: UUID,
        valid_from_iso: str,
    ) -> Resource | None:
        if not cand.title.strip() or not cand.markdown.strip():
            return None
        body: dict[str, Any] = {
            "kind": "memory",
            "title": cand.title.strip(),
            "markdown": cand.markdown.strip(),
            "tags": cand.tags,
            "memory_type": cand.memory_type,
            "profile_slot": cand.profile_slot,
            "entities": cand.entities,
            "cues": cand.cues,
            "valid_from": valid_from_iso,
            "confidence": cand.confidence,
            "source_conversation_id": str(conversation_id),
            "source_message_id": str(source_message_id),
        }
        return parse_resource(
            await self.services.json_request(
                "Tsuchi",
                "POST",
                base_path,
                params={"preserve_memory_snapshot": "true"},
                json=body,
            )
        )

    async def _update_memory_record(
        self,
        base_path: str,
        target: Resource,
        title: str,
        markdown: str,
        tags: list[str],
        *,
        memory_type: MemoryType | None = None,
        profile_slot: ProfileSlot | None = None,
        entities: list[str] | None = None,
        cues: list[str] | None = None,
    ) -> Resource | None:
        content = target.model_dump(mode="json", exclude=CONVERSATION_ONLY_FIELDS)
        content.update(
            title=title,
            markdown=markdown,
            tags=tags,
            expected_version=target.version,
        )
        if memory_type is not None:
            content["memory_type"] = memory_type
        if profile_slot is not None:
            content["profile_slot"] = profile_slot
        if entities is not None:
            content["entities"] = entities
        if cues is not None:
            content["cues"] = cues
        try:
            return parse_resource(
                await self.services.json_request(
                    "Tsuchi",
                    "PUT",
                    f"{base_path}/{target.id}",
                    params={"preserve_memory_snapshot": "true"},
                    json=content,
                )
            )
        except ServiceError as error:
            if error.status != 409:
                raise
            return None

    async def _supersede_memory_record(
        self,
        agent_key: str,
        target: Resource,
        *,
        replacement: dict[str, Any] | None,
        valid_until_iso: str,
    ) -> None:
        try:
            await self.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{agent_key}/memories/{target.id}/supersede",
                json={
                    "expected_version": target.version,
                    "valid_until": valid_until_iso,
                    "replacement": replacement,
                    "preserve_memory_snapshot": True,
                },
            )
        except ServiceError as error:
            if error.status != 409:
                raise

    async def _record_episode(
        self,
        *,
        agent_key: str,
        conversation_id: UUID,
        source_message_id: UUID,
        observed_date: str,
        content: str,
        entities: list[str],
        importance: float,
    ) -> None:
        try:
            await self.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{agent_key}/memory-observations",
                json={
                    "observed_date": observed_date,
                    "content": content[:2000],
                    "entities": entities[:24],
                    "importance": importance,
                    "conversation_id": str(conversation_id),
                    "source_through_message_id": str(source_message_id),
                },
            )
        except (ServiceError, AssertionError, KeyError, TypeError):
            logger.debug("Skipped episodic observation write for agent=%s", agent_key)

    def _record_failure_backoff(
        self, conversation_id: UUID, last_message_id: UUID, now: datetime
    ) -> None:
        prev = self._failure_backoff.get(conversation_id)
        failures = prev[1] + 1 if prev is not None and prev[0] == last_message_id else 1
        delay_seconds = min(600.0, 60.0 * (3 ** (failures - 1)))
        self._failure_backoff[conversation_id] = (
            last_message_id,
            failures,
            now + timedelta(seconds=delay_seconds),
        )

    def _record_regular_chat_failure_backoff(
        self, thread_id: UUID, message_count: int, now: datetime
    ) -> None:
        prev = self._regular_chat_backoff.get(thread_id)
        failures = prev[1] + 1 if prev is not None and prev[0] == message_count else 1
        delay_seconds = min(600.0, 60.0 * (3 ** (failures - 1)))
        self._regular_chat_backoff[thread_id] = (
            message_count,
            failures,
            now + timedelta(seconds=delay_seconds),
        )

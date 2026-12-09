"""Background ChatGPT Import runner: LLM folder naming, Dot Chat attribution/replay, persona evolution, and full-corpus Memory v2 learning."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
import posixpath
import re
import zipfile
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from kadan_tracing import traced
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from ..api.chatgpt_import import (
    MAX_MESSAGE_CONTENT_LENGTH,
    MAX_SUMMARY_WARNINGS,
    MAX_UNRESOLVED_ASSETS,
    ChatGptArchiveIndex,
    ChatGptDeterministicImporter,
    FolderNamer,
    _append_capped,
    _AssetLookup,
    _extract_group_message_text,
    _parse_timestamp,
    default_library_folder_namer,
    extract_conversation_branch,
    parse_library_file_id,
)
from ..api.config import ServiceError
from ..api.conversation_client import (
    DEFAULT_CONVERSATION_TITLE,
    WRITE_ATTEMPTS,
)
from ..api.conversation_client import (
    content as conversation_content,
)
from ..api.conversation_client import (
    parse as parse_conversation_resource,
)
from ..api.memory_context import persist_memory_state
from ..api.pydantic_models.agent_runs import AgentRun
from ..api.pydantic_models.chatgpt_import import (
    CHATGPT_IMPORT_CATEGORY_ORDER,
    ChatGptImportCategory,
    ChatGptImportCategoryProgress,
    ChatGptImportCategorySummary,
    ChatGptImportJob,
    ChatGptImportJobUpdate,
    ChatGptImportLedgerEntryInput,
    ChatGptImportProgress,
    ChatGptImportSummary,
)
from ..api.pydantic_models.resources import Message, Resource, ResourceKind
from ..api.pydantic_models.sites import Site, SiteFileEntry
from ..api.services import DEFAULT_AGENT_NAME, STARTER_PERSONA_MARKDOWN
from .agent_inference import AgentInference
from .image_jobs import has_active_image_jobs
from .memory_dreamer import MemoryDreamer
from .memory_queue import (
    DENSE_SLICE_USER_CHARS,
    DENSE_SLICE_USER_MESSAGES,
    MAX_EXTRACTED_MEMORIES_PER_BATCH,
    PERSONA_ONBOARDING_THRESHOLD,
    PERSONA_STEADY_THRESHOLD,
    ExtractionPayload,
    MemoryCandidate,
    MemoryQueue,
    _format_single_message,
    _strip_json_object,
    build_decision_questions,
    format_decision_excerpt,
    format_turn_slice,
    parse_extraction_json,
    select_turn_slice,
)
from .regular_chat import (
    advance_thread_memory_cursor,
    resolve_kadan_api_url,
    to_memory_message,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

LEDGER_DOT_MESSAGE = "dot_message"

IMPORT_POLL_SECONDS = 3.0
INTERACTIVE_YIELD_SECONDS = 0.5
ERROR_BACKOFF_SECONDS = 2.0
MAX_FOLDER_SAMPLE_FILENAMES = 25
MAX_FOLDER_NAME_CHARS = 60

ATTRIBUTION_WINDOW_BEFORE = 3
ATTRIBUTION_WINDOW_AFTER = 2
ATTRIBUTION_MSG_MAX_CHARS = 900
ATTRIBUTION_CHECKPOINT_INTERVAL = 10
ATTRIBUTION_BATCH_SIZE = 24
ATTRIBUTION_BATCH_MAX_STATE_CHARS = 5_200
ATTRIBUTION_BATCH_CONTEXT_BEFORE = 3
ATTRIBUTION_BATCH_CONTEXT_AFTER = 2
ATTRIBUTION_BATCH_MSG_MAX_CHARS = 450
ATTRIBUTION_BATCH_CONTEXT_MAX_CHARS = 300
ATTRIBUTION_SYMMETRIC_CONF_THRESHOLD = 0.97
DOT_AUDIT_CHUNK_SIZE = 24
DOT_AUDIT_CONTEXT_OVERLAP = 2
DOT_AUDIT_EXCERPT_CHARS = 420
DOT_AUDIT_LOW_CONF_THRESHOLD = 0.85
DOT_AUDIT_PAIR_CONF_THRESHOLD = 0.95

DOT_PERSONA_EVOLUTION_THRESHOLD = PERSONA_STEADY_THRESHOLD
DREAM_EVERY_DOT_SLICES = 8
DREAM_EVERY_DOT_MESSAGES = 1_800

DOT_REPLAY_MAX_MESSAGES = 48
DOT_REPLAY_MAX_CHARS = 18_000
DOT_REPLAY_SESSION_GAP_SECONDS = 1_800
DOT_REPLAY_SESSION_MIN_MESSAGES = 12
DOT_REPLAY_SESSION_MIN_CHARS = 4_500
DOT_REPLAY_DECISION_MAX_CHARS = 6_500
DOT_REPLAY_WAVE_SIZE = 6
DOT_REPLAY_BORDERLINE_BYPASS_MIN_SCORE = 0.30

REGULAR_CHAT_IMPORT_MAX_MESSAGES = 48
REGULAR_CHAT_IMPORT_MAX_CHARS = 18_000
REGULAR_CHAT_WAVE_SIZE = 10

SPACE_WAVE_SIZE = 12
SPACE_DECISION_THRESHOLD = 0.45
SPACE_DECISION_EXCERPT_CHARS = 3_000
SPACE_PACK_MAX_CHARS = 10_000
SPACE_PACK_MAX_DOCS = 4
SITE_WAVE_SIZE = 8

BULK_EXTRACT_REASONING_TOKENS = 96
BULK_EXTRACT_MAX_TOKENS_QWEN4 = 2_048
BULK_EXTRACT_MAX_TOKENS_DEFAULT = 1_280
BULK_RECONCILE_REASONING_TOKENS = 96
BULK_RECONCILE_MAX_TOKENS_QWEN4 = 1_536
BULK_RECONCILE_MAX_TOKENS_DEFAULT = 1_024
BULK_DREAM_REASONING_TOKENS = 128
BULK_DOC_REASONING_TOKENS = 96
BULK_DOC_MAX_TOKENS_QWEN4 = 1_792
BULK_DOC_MAX_TOKENS_DEFAULT = 1_280
BULK_EXTRACT_CONVERSATION_KEY = "chatgpt-import-memory-extract"
BULK_RECONCILE_CONVERSATION_KEY = "chatgpt-import-memory-reconcile"
BULK_DOC_CONVERSATION_KEY = "chatgpt-import-doc-extract"
BULK_SITE_CONVERSATION_KEY = "chatgpt-import-site-extract"

_DEFAULT_SELECT_TURN_SLICE = select_turn_slice

DOCUMENT_CHUNK_CHARS = 6000
MAX_DOCUMENT_CHUNKS = 4
MIN_DOCUMENT_LEARN_CHARS = 20
MAX_SITE_PREVIEW_FILES = 3
MAX_SITE_FILE_PREVIEW_CHARS = 2000

_PRIVATE_USE_MARKER_RE = re.compile(r"\ue200[^\ue201]*\ue201|\ue202")
_FORBIDDEN_FOLDER_CHARS_RE = re.compile(r'[<>:"|?*\x00-\x1f]')
_RAW_ID_RE = re.compile(r"^[0-9a-f]{8,}(?:[-_][0-9a-f]{4,})*$", re.IGNORECASE)
_GENERIC_FOLDER_NAMES = frozenset(
    {
        "folder",
        "untitled",
        "unknown",
        "none",
        "null",
        "n/a",
        "misc",
        "miscellaneous",
        "files",
        "items",
        "directory",
        "bucket",
        "default",
        "other",
    }
)
_SCRIPT_STYLE_RE = re.compile(
    r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SITE_READABLE_EXTS = frozenset(
    {".html", ".htm", ".md", ".txt", ".json", ".js", ".ts", ".jsx", ".tsx", ".css"}
)

# Ordered core persona fields checked during post-replay onboarding gap inspection.
KEY_PERSONA_FIELDS: tuple[str, ...] = (
    "Name",
    "User's Name",
    "Vibe & Tone",
    "Role",
    "Communication Style",
    "Appearance",
)
_INCOMPLETE_VALUE_PREFIXES = (
    "todo",
    "tbd",
    "unknown",
    "n/a",
    "none",
    "not yet",
    "pending",
    "?",
)
_ONBOARDING_SECTION_RE = re.compile(
    r"\n*#\s+Onboarding[^\n]*\n[\s\S]*?(?=\n#\s+\S|\Z)",
    re.IGNORECASE,
)

# ── Prompts ───────────────────────────────────────────────────────────────────

FOLDER_NAMER_SYSTEM_PROMPT = (
    "You name folders for a user's imported file library based on a sample of filenames.\n"
    "Generate a concise, clean, plain-language human folder name (2 to 4 words, Title Case, "
    "maximum 60 characters), such as 'Design Assets', 'Album Artwork', 'Library Images', or 'Work Receipts'.\n"
    "Return ONLY the folder name — no quotes, no Markdown, no path slashes, no 'Folder:' label, "
    "and no explanation."
)

# Zero user/AI identity hints (no names, persona, or product names) in attribution prompts.
ATTRIBUTION_QUESTION_INSTRUCTIONS = (
    "In this chronological conversation excerpt, who wrote the message marked [TARGET]?"
)

DOT_AUDIT_SYSTEM_PROMPT = (
    "You audit tentative speaker role labels ('user' vs 'assistant') across a chronological chunk "
    "of a 1-on-1 conversation.\n"
    "Review the conversational flow (questions, answers, follow-ups, tone shifts, and multi-message bursts) "
    "and identify ONLY clear attribution mistakes where a message was flipped to the wrong speaker.\n"
    "Output ONLY a valid JSON object matching this exact schema (no markdown fences, no extra text):\n"
    '{"flips": [{"index": 0, "role": "user" | "assistant", "reason": "<brief reason>"}]}\n'
    "Rules:\n"
    "- Only flip messages whose tentative role clearly contradicts conversational flow.\n"
    "- Consecutive messages from the same speaker are allowed when natural (e.g. double texts).\n"
    '- If every label looks reasonable, return {"flips": []}.'
)

PROGRESSIVE_PERSONA_EVOLUTION_PROMPT = (
    "You progressively evolve an AI companion's saved persona Markdown as historical chronological "
    "chat episodes unfold.\n"
    "Output ONLY a valid JSON object (no markdown fences, no extra text):\n"
    '{"persona_markdown": "<full updated Markdown or null>", "agent_name": "<discovered name or null>"}\n'
    "Rules:\n"
    "- Update the persona naturally based ONLY on what this chronological episode reveals about:\n"
    "  * **Name:** what the user calls the assistant (only set agent_name if clearly stated)\n"
    "  * **User's Name:** the user's name\n"
    "  * **Vibe & Tone:** personality, warmth, humor, energy, dynamic\n"
    "  * **Role:** how they interact or collaborate\n"
    "  * **Communication Style:** message length, cadence, directness, formatting/emoji habits\n"
    "  * **Appearance:** any avatar/visual traits mentioned\n"
    "- Let existing filled traits evolve and mature organically if this later episode shows a new "
    "preference or refined style; do not erase still-accurate traits.\n"
    "- Keep any genuinely unknown fields marked as `TODO` — NEVER invent or guess details not "
    "supported by the conversation.\n"
    "- NEVER put schedules, errands, project lists, hardware specs, or general memories into the "
    "persona — those belong strictly in Memories.\n"
    "- Keep the persona compact (~280 words max) using clean `# Identity` bullet lines "
    "(`- **Name:** ...`, `- **User's Name:** ...`, `- **Vibe & Tone:** ...`, `- **Role:** ...`, "
    "`- **Communication Style:** ...`, `- **Appearance:** ...`).\n"
    '- If this episode reveals no new persona signal, return {"persona_markdown": null, "agent_name": null}.'
)

BULK_IMPORT_EXTRACTION_SYSTEM_PROMPT = (
    "You distill ONLY durable, long-term memories, major state changes/resolutions, and an optional "
    "dated episodic milestone from a historical conversation session between a user and their AI assistant.\n"
    "Output ONLY a valid JSON object matching this exact schema (no markdown fences, "
    "no preamble, no extra text):\n"
    "{\n"
    '  "episode": "<1 concise sentence with explicit YYYY-MM-DD date summarizing any notable decision, state change, or milestone from this session, or null>",\n'
    '  "episode_entities": ["<proper nouns/topics in the episode>"],\n'
    '  "episode_importance": 0.65,\n'
    '  "candidates": [\n'
    "    {\n"
    '      "kind": "fact" | "state_change" | "resolution",\n'
    '      "memory_type": "identity" | "preference" | "project" | "correction" | "event" | "person" | "fact",\n'
    '      "profile_slot": "identity" | "preferences" | "projects" | "corrections" | null,\n'
    '      "title": "<concise specific title>",\n'
    '      "markdown": "<1 crisp factual sentence under 180 chars with resolved names & absolute dates>",\n'
    '      "entities": ["<people, machines, tools, games, projects, places>"],\n'
    '      "cues": ["<2-4 specific query synonyms & 2-3 word situation triggers>"],\n'
    '      "tags": ["<lowercase tags>"],\n'
    '      "replaces_hint": "<short phrase describing an earlier fact/plan this changes or finishes, or null>",\n'
    '      "confidence": 0.85\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "Strict historical-import rules:\n"
    "- Extract AT MOST 4 high-signal durable candidates per session (or [] if pure debugging/chatter). "
    "Synthesize the net outcome of the whole session instead of saving intermediate steps.\n"
    "- DO NOT save ephemeral task/coding status chatter: skip individual PR or issue numbers/approvals/merges, "
    "CI/build/lint runs, temporary bug reports, or one-off commands unless they establish a lasting rule or major architecture pivot.\n"
    "- ALWAYS capture durable personal facts, relationships, standing preferences, explicit reusable rules/corrections, "
    "machines/tools/accounts, major project goals/pivots, and lasting state changes or resolutions.\n"
    "- Resolve pronouns and floating dates into explicit names and absolute YYYY-MM-DD calendar dates.\n"
    "- Be VERY selective with profile_slot: use 'identity', 'preferences', 'corrections', or 'projects' ONLY for "
    "core ongoing profile items; everything else MUST use profile_slot: null.\n"
    "- Keep each candidate compact: 1 sentence <=180 chars, 2-4 specific cues (no generic single words like 'work', 'chat', 'project', 'code').\n"
    '- If nothing durable warrants saving, return {"episode": null, "episode_entities": [], "candidates": []}.'
)

DOCUMENT_MEMORY_EXTRACTION_PROMPT = (
    "You distill durable personal knowledge, active projects, preferences, plans, relationships, "
    "and key reference pointers from an imported user document (Space page or slide deck, or a compact bundle of documents) into atomic memories.\n"
    "Output ONLY a valid JSON object matching this exact schema (no markdown fences, no extra text):\n"
    "{\n"
    '  "episode": "<optional 1 concise sentence summarizing the document(s), or null>",\n'
    '  "episode_entities": ["<proper nouns/topics>"],\n'
    '  "episode_importance": 0.55,\n'
    '  "candidates": [\n'
    "    {\n"
    '      "kind": "fact",\n'
    '      "memory_type": "identity" | "preference" | "project" | "correction" | "event" | "person" | "fact",\n'
    '      "profile_slot": "identity" | "preferences" | "projects" | "corrections" | null,\n'
    '      "title": "<concise specific title>",\n'
    '      "markdown": "<concise 1 sentence factual summary <=180 chars>",\n'
    '      "entities": ["<people, projects, tools, places>"],\n'
    '      "cues": ["<2-4 specific multi-word recall phrases>"],\n'
    '      "tags": ["space-import", "<lowercase tags>"],\n'
    '      "replaces_hint": null,\n'
    '      "confidence": 0.8\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "Rules:\n"
    "- Space already stores the full searchable document; do NOT duplicate verbose details. Extract ONLY "
    "high-signal durable personal facts, goals, preferences, or concise pointers to important project/reference docs.\n"
    "- Skip boilerplate, raw code/log dumps, and ephemeral PR or task scratchpads.\n"
    "- Keep almost all document facts archival (`profile_slot: null`); only set a `profile_slot` for major "
    "ongoing identity, standing preference, standing rule, or primary active project facts.\n"
    "- Keep each candidate compact (1 sentence <=180 chars, 2-4 specific cues) and extract at most 3 candidates "
    "for a single document (or at most 5 total when multiple short documents are bundled together).\n"
    '- If nothing durable warrants saving, return {"episode": null, "episode_entities": [], "candidates": []}.'
)

SITE_MEMORY_EXTRACTION_PROMPT = (
    "You summarize an imported interactive web Site so the user's AI assistant knows what Site exists, "
    "its slug, its purpose, and its structure.\n"
    "Output ONLY a valid JSON object matching this exact schema (no markdown fences, no extra text):\n"
    "{\n"
    '  "episode": "<1 concise sentence noting this imported site and what it does, or null>",\n'
    '  "episode_entities": ["<site title>", "<site slug>", "<key topics>"],\n'
    '  "episode_importance": 0.55,\n'
    '  "candidates": [\n'
    "    {\n"
    '      "kind": "fact",\n'
    '      "memory_type": "project",\n'
    '      "profile_slot": null,\n'
    '      "title": "Site: <site title>",\n'
    '      "markdown": "<1-2 concise sentences stating the site title, slug, purpose, and structure (<=220 chars)>",\n'
    '      "entities": ["<site title>", "<site slug>", "<key topics>"],\n'
    '      "cues": ["<3-6 phrases the user might use when asking about this site>"],\n'
    '      "tags": ["site", "chatgpt-import"],\n'
    '      "replaces_hint": null,\n'
    '      "confidence": 0.85\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "Rules:\n"
    "- Always mention the exact Site title and slug in the memory markdown.\n"
    "- Always set `profile_slot: null` (archival memory).\n"
    "- Produce 1 crisp memory summarizing the site's title, slug, purpose, and structure."
)


# ── Data Structures ───────────────────────────────────────────────────────────


@dataclass
class RawDotMessage:
    """One chronological message extracted from the selected Dot room in `group_chats.json`."""

    source_id: str
    room_id: str
    content: str
    created_at: datetime
    index: int
    asset_refs: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AttributionResult:
    """Symmetric-debiased speaker attribution result for a single Dot Chat message."""

    source_id: str
    role: Literal["user", "assistant"]
    log_odds: float
    p_user: float
    confidence: float


@dataclass(frozen=True)
class AuditFlip:
    """A single speaker role correction proposed by the chunked post-pass audit."""

    index: int
    role: Literal["user", "assistant"]
    reason: str = ""


class _FatalImportError(ServiceError):
    """Unrecoverable import error that transitions the job to `failed` and cleans up staged zip."""


# ── 1. LLM Folder Namer Helpers ───────────────────────────────────────────────


def sanitize_folder_name(
    raw: str,
    directory_id: str,
    filenames: Sequence[str],
    *,
    max_length: int = MAX_FOLDER_NAME_CHARS,
) -> str:
    """Deterministically sanitize an LLM-proposed folder name, falling back cleanly if unusable."""
    fallback = default_library_folder_namer(directory_id, list(filenames))
    if not isinstance(raw, str) or not raw.strip():
        return fallback

    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    if not first_line:
        return fallback

    cleaned = re.sub(r"^(?:#+\s*|[-*•]\s*)", "", first_line).strip()
    cleaned = re.sub(
        r"^(?:folder\s+name|folder|directory\s+name|directory|name)\s*:\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = cleaned.strip("\"'`“”‘’()[]{}").strip()
    cleaned = cleaned.replace("/", " ").replace("\\", " ")
    cleaned = _FORBIDDEN_FOLDER_CHARS_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    cleaned = cleaned.rstrip(".:;!?").strip()
    cleaned = cleaned.strip("\"'`“”‘’").strip()

    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(" -_.")

    lowered = cleaned.casefold()
    if (
        len(cleaned) < 2
        or lowered in _GENERIC_FOLDER_NAMES
        or lowered == directory_id.strip().casefold()
        or _RAW_ID_RE.fullmatch(cleaned)
    ):
        return fallback
    return cleaned


def _sample_folder_filenames(filenames: Sequence[str]) -> list[str]:
    sampled: list[str] = []
    seen: set[str] = set()
    for raw in filenames:
        base = posixpath.basename(str(raw).replace("\\", "/")).strip()
        if not base:
            continue
        key = base.casefold()
        if key in seen:
            continue
        seen.add(key)
        sampled.append(base[:120])
        if len(sampled) >= MAX_FOLDER_SAMPLE_FILENAMES:
            break
    return sampled


async def name_library_folder(
    inference: AgentInference,
    directory_id: str,
    filenames: Sequence[str],
    *,
    model_id: str | None = None,
) -> str:
    """Infer a concise human folder name for an unnamed `library_files.json` directory bucket."""
    sampled = _sample_folder_filenames(filenames)
    if not sampled:
        return default_library_folder_namer(directory_id, list(filenames))

    is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
    listing = "\n".join(f"- {name}" for name in sampled)
    try:
        raw = await inference.complete_text(
            [
                SystemMessage(content=FOLDER_NAMER_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Total files in folder: {len(filenames)}\n"
                        f"Sample filenames:\n{listing}\n\n"
                        "Folder name:"
                    )
                ),
            ],
            model_id,
            conversation_key=None,
            priority="background",
            reuse_prefix=False,
            max_tokens=96 if is_qwen4 else 48,
            reasoning_tokens=48 if is_qwen4 else 24,
            reasoning_effort="low",
        )
    except (ServiceError, ValueError, TypeError, OSError) as error:
        logger.warning(
            "LLM folder naming failed for directory %s; using fallback: %s",
            directory_id,
            error,
        )
        return default_library_folder_namer(directory_id, list(filenames))
    return sanitize_folder_name(raw, directory_id, filenames)


def make_llm_folder_namer(
    inference: AgentInference,
    *,
    model_id: str | None = None,
    on_before_call: Callable[[], Awaitable[None]] | None = None,
) -> FolderNamer:
    """Create an async `FolderNamer` callback suitable for `ChatGptDeterministicImporter`."""

    async def _namer(directory_id: str, filenames: list[str]) -> str:
        if on_before_call is not None:
            await on_before_call()
        return await name_library_folder(
            inference, directory_id, filenames, model_id=model_id
        )

    return _namer


# ── 2. Dot Chat Room Extraction & Symmetric-Debiased Attribution ──────────────


def _extract_group_rooms_raw(raw_data: Any) -> list[tuple[str, dict[str, Any]]]:
    """Return `(room_id, room_dict)` pairs matching `parse_group_chats_rooms` IDs."""
    room_items: list[Any] = []
    if isinstance(raw_data, list):
        room_items = raw_data
    elif isinstance(raw_data, dict):
        for key in ("group_chats", "chats", "rooms", "conversations", "items", "data"):
            candidate = raw_data.get(key)
            if isinstance(candidate, list):
                room_items = candidate
                break
        else:
            if raw_data and all(isinstance(v, dict) for v in raw_data.values()):
                for room_key, val in raw_data.items():
                    merged = dict(val)
                    merged.setdefault("id", room_key)
                    room_items.append(merged)

    rooms: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(room_items, start=1):
        if not isinstance(item, dict):
            continue
        raw_id = (
            item.get("gizmo_id")
            or item.get("room_id")
            or item.get("conversation_id")
            or item.get("id")
            or f"room-{idx}"
        )
        room_id = str(raw_id).strip()[:256]
        if not room_id or room_id in seen_ids:
            continue
        seen_ids.add(room_id)
        rooms.append((room_id, item))
    return rooms


def _extract_group_message_asset_refs(msg: Any) -> list[str]:
    if not isinstance(msg, dict):
        return []
    refs: list[str] = []
    content = msg.get("content")
    if isinstance(content, dict) and isinstance(content.get("parts"), list):
        for part in content["parts"]:
            if isinstance(part, dict):
                pointer = part.get("asset_pointer")
                if isinstance(pointer, str) and pointer.strip():
                    refs.append(pointer.strip())
    for container in (msg, msg.get("metadata")):
        if isinstance(container, dict) and isinstance(
            container.get("attachments"), list
        ):
            for att in container["attachments"]:
                if isinstance(att, dict):
                    fid = parse_library_file_id(
                        att.get("id") or att.get("file_id") or att.get("asset_id")
                    )
                    if fid and fid not in refs:
                        refs.append(fid)
    return list(dict.fromkeys(refs))


def extract_dot_room_messages(
    raw_data: Any,
    *,
    selected_dot_room_id: str | None = None,
) -> tuple[str | None, list[RawDotMessage]]:
    """Parse ONLY the selected Dot room from `group_chats.json` in chronological order.

    Auto-selects when exactly 1 room exists; requires `selected_dot_room_id` when >1 room exists;
    strictly ignores all non-Dot multi-person rooms.
    """
    rooms = _extract_group_rooms_raw(raw_data)
    if not rooms:
        return None, []

    chosen_room_id: str
    chosen_room: dict[str, Any]
    if selected_dot_room_id is not None:
        match = next(
            ((rid, r) for rid, r in rooms if rid == selected_dot_room_id), None
        )
        if match is None:
            raise _FatalImportError(
                "The selected Dot chat room was not found in this export.",
                422,
                "invalid_dot_room",
            )
        chosen_room_id, chosen_room = match
    elif len(rooms) == 1:
        chosen_room_id, chosen_room = rooms[0]
    else:
        raise _FatalImportError(
            "Choose which room is your Dot chat before starting the import.",
            422,
            "dot_room_required",
        )

    room_base_ts = _parse_timestamp(
        chosen_room.get("create_time")
        or chosen_room.get("created_at")
        or chosen_room.get("update_time")
        or chosen_room.get("updated_at")
    ) or datetime.now(UTC)

    extracted: list[RawDotMessage] = []
    seen_source_ids: set[str] = set()
    last_ts = room_base_ts

    if isinstance(chosen_room.get("messages"), list):
        for idx, raw_msg in enumerate(chosen_room["messages"]):
            if not isinstance(raw_msg, dict):
                continue
            text = _extract_group_message_text(raw_msg)
            asset_refs = _extract_group_message_asset_refs(raw_msg)
            if not text and not asset_refs:
                continue
            ts = _parse_timestamp(
                raw_msg.get("create_time")
                or raw_msg.get("created_at")
                or raw_msg.get("timestamp")
                or raw_msg.get("sent_at")
            )
            if ts is None:
                ts = last_ts + timedelta(milliseconds=1)
            last_ts = ts
            raw_mid = (
                raw_msg.get("id") or raw_msg.get("message_id") or raw_msg.get("node_id")
            )
            if isinstance(raw_mid, str) and raw_mid.strip():
                source_id = f"{chosen_room_id}:{raw_mid.strip()}"[:512]
            else:
                digest = hashlib.sha256(
                    f"{ts.isoformat()}|{idx}|{text}".encode()
                ).hexdigest()[:24]
                source_id = f"{chosen_room_id}:h-{digest}"[:512]
            if source_id in seen_source_ids:
                continue
            seen_source_ids.add(source_id)
            extracted.append(
                RawDotMessage(
                    source_id=source_id,
                    room_id=chosen_room_id,
                    content=text[:MAX_MESSAGE_CONTENT_LENGTH],
                    created_at=ts,
                    index=idx,
                    asset_refs=asset_refs,
                )
            )
    elif isinstance(chosen_room.get("mapping"), dict):
        branch = extract_conversation_branch(chosen_room)
        for idx, msg in enumerate(branch.messages):
            text = _PRIVATE_USE_MARKER_RE.sub("", msg.content).strip()
            if not text and not msg.asset_refs:
                continue
            ts = msg.created_at or (last_ts + timedelta(milliseconds=1))
            last_ts = ts
            source_id = f"{chosen_room_id}:{msg.node_id}"[:512]
            if source_id in seen_source_ids:
                continue
            seen_source_ids.add(source_id)
            extracted.append(
                RawDotMessage(
                    source_id=source_id,
                    room_id=chosen_room_id,
                    content=text[:MAX_MESSAGE_CONTENT_LENGTH],
                    created_at=ts,
                    index=idx,
                    asset_refs=list(msg.asset_refs),
                )
            )

    extracted.sort(key=lambda item: (item.created_at, item.index))
    return chosen_room_id, extracted


def dot_message_uuid(agent_key: str, source_id: str) -> UUID:
    """Deterministic UUID for an imported Dot Chat message so retries/re-imports never duplicate."""
    return uuid5(
        NAMESPACE_URL,
        f"kadan:chatgpt-import:{agent_key}:dot-message:{source_id}",
    )


def _format_attribution_excerpt(content: str, max_chars: int) -> str:
    text = " ".join(content.split()).strip()
    if not text:
        return "(Attachment)"
    if len(text) > max_chars:
        if max_chars <= 1:
            return text[: max(0, max_chars)]
        return text[: max_chars - 1].rstrip() + "…"
    return text


def build_attribution_window(
    messages: Sequence[RawDotMessage],
    target_index: int,
    *,
    before: int = ATTRIBUTION_WINDOW_BEFORE,
    after: int = ATTRIBUTION_WINDOW_AFTER,
    max_msg_chars: int = ATTRIBUTION_MSG_MAX_CHARS,
) -> str:
    """Format a strictly neutral turn window with ZERO user/AI identity hints."""
    start = max(0, target_index - before)
    end = min(len(messages), target_index + after + 1)
    lines = ["Chronological conversation excerpt (speaker labels omitted):"]
    for idx in range(start, end):
        rel = idx - target_index
        label = "[TARGET]" if rel == 0 else f"[Turn {rel:+d}]"
        text = _format_attribution_excerpt(messages[idx].content, max_msg_chars)
        lines.append(f"{label}: {text}")
    return "\n".join(lines)


def build_attribution_batch_window(
    messages: Sequence[RawDotMessage],
    target_indices: Sequence[int],
    *,
    before: int = ATTRIBUTION_BATCH_CONTEXT_BEFORE,
    after: int = ATTRIBUTION_BATCH_CONTEXT_AFTER,
    max_msg_chars: int = ATTRIBUTION_BATCH_MSG_MAX_CHARS,
    max_context_chars: int = ATTRIBUTION_BATCH_CONTEXT_MAX_CHARS,
) -> str:
    """Format a neutral batched turn window (`[Context -k]`, `[M0..M{k-1}]`, `[Context +k]`)."""
    if not target_indices:
        return ""
    first_idx = target_indices[0]
    last_idx = target_indices[-1]
    lines = ["Chronological conversation excerpt (speaker labels omitted):"]
    ctx_before_start = max(0, first_idx - before)
    for idx in range(ctx_before_start, first_idx):
        rel = idx - first_idx
        text = _format_attribution_excerpt(messages[idx].content, max_context_chars)
        lines.append(f"[Context {rel:+d}]: {text}")
    for local_i, msg_idx in enumerate(target_indices):
        text = _format_attribution_excerpt(messages[msg_idx].content, max_msg_chars)
        lines.append(f"[M{local_i}]: {text}")
    ctx_after_end = min(len(messages), last_idx + 1 + after)
    for offset, idx in enumerate(range(last_idx + 1, ctx_after_end), start=1):
        text = _format_attribution_excerpt(messages[idx].content, max_context_chars)
        lines.append(f"[Context +{offset}]: {text}")
    return "\n".join(lines)


def plan_attribution_batches(
    messages: Sequence[RawDotMessage],
    target_indices: Sequence[int],
    *,
    max_batch_size: int | None = None,
    max_state_chars: int | None = None,
    before: int = ATTRIBUTION_BATCH_CONTEXT_BEFORE,
    after: int = ATTRIBUTION_BATCH_CONTEXT_AFTER,
    max_msg_chars: int = ATTRIBUTION_BATCH_MSG_MAX_CHARS,
    max_context_chars: int = ATTRIBUTION_BATCH_CONTEXT_MAX_CHARS,
) -> list[list[int]]:
    """Pack consecutive unattributed indices into batches bounded by turn count and state length."""
    if not target_indices:
        return []
    batch_limit = max(
        1, ATTRIBUTION_BATCH_SIZE if max_batch_size is None else max_batch_size
    )
    char_limit = max(
        1,
        ATTRIBUTION_BATCH_MAX_STATE_CHARS
        if max_state_chars is None
        else max_state_chars,
    )

    runs: list[list[int]] = []
    for idx in target_indices:
        if not runs or idx != runs[-1][-1] + 1:
            runs.append([idx])
        else:
            runs[-1].append(idx)

    batches: list[list[int]] = []
    for run in runs:
        pos = 0
        run_len = len(run)
        while pos < run_len:
            end = pos + 1
            max_end = min(run_len, pos + batch_limit)
            while end < max_end:
                candidate = run[pos : end + 1]
                state = build_attribution_batch_window(
                    messages,
                    candidate,
                    before=before,
                    after=after,
                    max_msg_chars=max_msg_chars,
                    max_context_chars=max_context_chars,
                )
                if len(state) > char_limit:
                    break
                end += 1
            batches.append(run[pos:end])
            pos = end
    return batches


def build_batch_attribution_questions(
    local_indices: Sequence[int],
    *,
    reverse: bool = False,
) -> list[dict[str, Any]]:
    """Build batched `[M{i}]` Choice questions with alternating `[user, assistant]` orderings."""
    user_opt = {"key": "user", "description": "Message sent by the user"}
    assistant_opt = {"key": "assistant", "description": "Message sent by the assistant"}
    questions: list[dict[str, Any]] = []
    for local_i in local_indices:
        user_first = (local_i % 2 == 0) != reverse
        questions.append(
            {
                "key": f"target_{local_i}",
                "type": "Choice",
                "instructions": (
                    f"In this chronological conversation excerpt, who wrote the message marked [M{local_i}]?"
                ),
                "options": (
                    [user_opt, assistant_opt]
                    if user_first
                    else [assistant_opt, user_opt]
                ),
            }
        )
    return questions


def build_symmetric_attribution_questions() -> list[dict[str, Any]]:
    """Build both `[user, assistant]` and `[assistant, user]` Choice orderings for debiasing."""
    user_opt = {"key": "user", "description": "Message sent by the user"}
    assistant_opt = {"key": "assistant", "description": "Message sent by the assistant"}
    return [
        {
            "key": "speaker_user_first",
            "type": "Choice",
            "instructions": ATTRIBUTION_QUESTION_INSTRUCTIONS,
            "options": [user_opt, assistant_opt],
        },
        {
            "key": "speaker_assistant_first",
            "type": "Choice",
            "instructions": ATTRIBUTION_QUESTION_INSTRUCTIONS,
            "options": [assistant_opt, user_opt],
        },
    ]


def _extract_choice_probs(answer: Mapping[str, Any]) -> dict[str, float]:
    raw_probs = answer.get("probabilities")
    if isinstance(raw_probs, Mapping) and (
        "user" in raw_probs or "assistant" in raw_probs
    ):
        p_u = raw_probs.get("user")
        p_a = raw_probs.get("assistant")
        if p_u is not None and p_a is not None:
            fu = max(0.0, float(p_u))
            fa = max(0.0, float(p_a))
            total = fu + fa
            if total > 0:
                return {"user": fu / total, "assistant": fa / total}
        elif p_u is not None:
            fu = min(1.0, max(0.0, float(p_u)))
            return {"user": fu, "assistant": 1.0 - fu}
        elif p_a is not None:
            fa = min(1.0, max(0.0, float(p_a)))
            return {"user": 1.0 - fa, "assistant": fa}

    value = str(answer.get("value") or "").strip().lower()
    raw_conf = answer.get("confidence")
    conf = (
        min(0.999999, max(0.5, float(raw_conf)))
        if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool)
        else 0.75
    )
    if value == "user":
        return {"user": conf, "assistant": 1.0 - conf}
    if value == "assistant":
        return {"user": 1.0 - conf, "assistant": conf}
    return {"user": 0.5, "assistant": 0.5}


def symmetric_debiased_log_odds(
    forward_probs: Mapping[str, float],
    reverse_probs: Mapping[str, float],
    *,
    eps: float = 1e-6,
) -> tuple[Literal["user", "assistant"], float, float]:
    """Average `log(p_user / p_assistant)` across both option orderings to cancel label-order bias.

    If a model has additive first-option logit bias `delta` on top of true log-odds `L`:
      forward  ([user, assistant]): log(p_u / p_a) = L + delta
      reverse  ([assistant, user]): log(p_u / p_a) = L - delta
      average:                      0.5 * ((L + delta) + (L - delta)) = L
    Returns `(role, debiased_log_odds, debiased_p_user)`.
    """
    p_u_fwd = min(1.0 - eps, max(eps, float(forward_probs.get("user", 0.5))))
    p_a_fwd = min(
        1.0 - eps, max(eps, float(forward_probs.get("assistant", 1.0 - p_u_fwd)))
    )
    p_u_rev = min(1.0 - eps, max(eps, float(reverse_probs.get("user", 0.5))))
    p_a_rev = min(
        1.0 - eps, max(eps, float(reverse_probs.get("assistant", 1.0 - p_u_rev)))
    )

    ll_fwd = math.log(p_u_fwd / p_a_fwd)
    ll_rev = math.log(p_u_rev / p_a_rev)
    avg_ll = 0.5 * (ll_fwd + ll_rev)
    clamped = max(-50.0, min(50.0, avg_ll))
    p_user = 1.0 / (1.0 + math.exp(-clamped))
    role: Literal["user", "assistant"] = "user" if avg_ll >= 0.0 else "assistant"
    return role, avg_ll, p_user


async def attribute_dot_message(
    inference: AgentInference,
    messages: Sequence[RawDotMessage],
    target_index: int,
) -> AttributionResult:
    """Attribute a single Dot Chat turn using symmetric-debiased `/hikari/v1/decisions`."""
    state = build_attribution_window(messages, target_index)
    questions = build_symmetric_attribution_questions()
    answers = await inference.decision_answers(state, questions)
    by_key = {
        str(ans.get("key")): ans
        for ans in answers
        if isinstance(ans, Mapping) and ans.get("key")
    }
    fwd_ans = by_key.get("speaker_user_first")
    rev_ans = by_key.get("speaker_assistant_first")
    if fwd_ans is None or rev_ans is None:
        raise ServiceError(
            "Hikari decisions did not return both symmetric speaker orderings.",
            502,
            "invalid_response",
        )
    fwd_probs = _extract_choice_probs(fwd_ans)
    rev_probs = _extract_choice_probs(rev_ans)
    role, avg_ll, p_user = symmetric_debiased_log_odds(fwd_probs, rev_probs)
    confidence = p_user if role == "user" else (1.0 - p_user)
    return AttributionResult(
        source_id=messages[target_index].source_id,
        role=role,
        log_odds=avg_ll,
        p_user=p_user,
        confidence=confidence,
    )


_LEGACY_DECISION_MAX_QUESTIONS = 8


def _decision_batch_limit_cap(err: ServiceError) -> int | None:
    """Return a reduced batch size cap when Hikari/worker rejects a batched decision size.

    Older native workers enforce a 1..8 question limit and return HTTP 503 with
    ``"Decisions require one to eight questions."`` rather than 422. Returns:
      - ``8`` when the server explicitly reports the 8-question worker cap,
      - ``0`` when the request hit another batch/payload/context size limit (halve),
      - ``None`` when the error is unrelated and should propagate normally.
    """
    msg = str(err).lower()
    if err.status in {400, 413, 422, 502, 503} and (
        "one to eight questions" in msg or "decision_question_count" in msg
    ):
        return _LEGACY_DECISION_MAX_QUESTIONS
    if err.status == 422:
        return 0
    if err.status in {400, 413, 502, 503} and any(
        needle in msg
        for needle in (
            "must fit 8000",
            "must fit 16000",
            "exceeds 65,536",
            "context limit",
        )
    ):
        return 0
    return None


async def _attribute_packed_dot_batch(
    inference: AgentInference,
    messages: Sequence[RawDotMessage],
    batch_indices: Sequence[int],
    *,
    symmetric_conf_threshold: float,
    before: int,
    after: int,
    max_msg_chars: int,
    max_context_chars: int,
    batch_cap_out: list[int] | None = None,
) -> list[AttributionResult]:
    if not batch_indices:
        return []
    state = build_attribution_batch_window(
        messages,
        batch_indices,
        before=before,
        after=after,
        max_msg_chars=max_msg_chars,
        max_context_chars=max_context_chars,
    )
    local_indices = list(range(len(batch_indices)))
    pass1_questions = build_batch_attribution_questions(local_indices, reverse=False)
    try:
        pass1_answers = await inference.decision_answers(state, pass1_questions)
        by_key1 = {
            str(ans.get("key")): ans
            for ans in pass1_answers
            if isinstance(ans, Mapping) and ans.get("key")
        }
        pass1_probs: list[dict[str, float]] = []
        borderline: list[int] = []
        for local_i in local_indices:
            key = f"target_{local_i}"
            ans1 = by_key1.get(key)
            if ans1 is None:
                raise ServiceError(
                    f"Hikari decisions did not return speaker answer for {key}.",
                    502,
                    "invalid_response",
                )
            probs1 = _extract_choice_probs(ans1)
            pass1_probs.append(probs1)
            if max(probs1["user"], probs1["assistant"]) < symmetric_conf_threshold:
                borderline.append(local_i)

        pass2_by_key: dict[str, Mapping[str, Any]] = {}
        if borderline:
            pass2_questions = build_batch_attribution_questions(
                borderline, reverse=True
            )
            pass2_answers = await inference.decision_answers(state, pass2_questions)
            pass2_by_key = {
                str(ans.get("key")): ans
                for ans in pass2_answers
                if isinstance(ans, Mapping) and ans.get("key")
            }
    except ServiceError as err:
        limit_cap = _decision_batch_limit_cap(err)
        if limit_cap is None:
            raise
        if len(batch_indices) == 1:
            return [await attribute_dot_message(inference, messages, batch_indices[0])]
        if limit_cap > 0 and len(batch_indices) > limit_cap:
            if batch_cap_out is not None:
                batch_cap_out[0] = min(batch_cap_out[0], limit_cap)
            sub_results: list[AttributionResult] = []
            for start in range(0, len(batch_indices), limit_cap):
                sub_results.extend(
                    await _attribute_packed_dot_batch(
                        inference,
                        messages,
                        batch_indices[start : start + limit_cap],
                        symmetric_conf_threshold=symmetric_conf_threshold,
                        before=before,
                        after=after,
                        max_msg_chars=max_msg_chars,
                        max_context_chars=max_context_chars,
                        batch_cap_out=batch_cap_out,
                    )
                )
            return sub_results
        mid = len(batch_indices) // 2
        if batch_cap_out is not None and mid > 0:
            batch_cap_out[0] = min(batch_cap_out[0], mid)
        left = await _attribute_packed_dot_batch(
            inference,
            messages,
            batch_indices[:mid],
            symmetric_conf_threshold=symmetric_conf_threshold,
            before=before,
            after=after,
            max_msg_chars=max_msg_chars,
            max_context_chars=max_context_chars,
            batch_cap_out=batch_cap_out,
        )
        right = await _attribute_packed_dot_batch(
            inference,
            messages,
            batch_indices[mid:],
            symmetric_conf_threshold=symmetric_conf_threshold,
            before=before,
            after=after,
            max_msg_chars=max_msg_chars,
            max_context_chars=max_context_chars,
            batch_cap_out=batch_cap_out,
        )
        return [*left, *right]

    borderline_set = set(borderline)
    results: list[AttributionResult] = []
    eps = 1e-6
    for local_i, msg_idx in enumerate(batch_indices):
        probs1 = pass1_probs[local_i]
        if local_i in borderline_set:
            key = f"target_{local_i}"
            ans2 = pass2_by_key.get(key)
            if ans2 is None:
                raise ServiceError(
                    f"Hikari decisions did not return reverse speaker answer for {key}.",
                    502,
                    "invalid_response",
                )
            probs2 = _extract_choice_probs(ans2)
            if local_i % 2 == 0:
                fwd_probs, rev_probs = probs1, probs2
            else:
                fwd_probs, rev_probs = probs2, probs1
            role, avg_ll, p_user = symmetric_debiased_log_odds(fwd_probs, rev_probs)
            confidence = p_user if role == "user" else (1.0 - p_user)
            results.append(
                AttributionResult(
                    source_id=messages[msg_idx].source_id,
                    role=role,
                    log_odds=avg_ll,
                    p_user=p_user,
                    confidence=confidence,
                )
            )
        else:
            p_u = min(1.0 - eps, max(eps, float(probs1.get("user", 0.5))))
            p_a = min(1.0 - eps, max(eps, float(probs1.get("assistant", 1.0 - p_u))))
            ll = math.log(p_u / p_a)
            clamped = max(-50.0, min(50.0, ll))
            p_user = 1.0 / (1.0 + math.exp(-clamped))
            role = "user" if ll >= 0.0 else "assistant"
            confidence = p_user if role == "user" else (1.0 - p_user)
            results.append(
                AttributionResult(
                    source_id=messages[msg_idx].source_id,
                    role=role,
                    log_odds=ll,
                    p_user=p_user,
                    confidence=confidence,
                )
            )
    return results


async def attribute_dot_batch(
    inference: AgentInference,
    messages: Sequence[RawDotMessage],
    target_indices: Sequence[int],
    *,
    max_batch_size: int | None = None,
    max_state_chars: int | None = None,
    symmetric_conf_threshold: float | None = None,
    before: int = ATTRIBUTION_BATCH_CONTEXT_BEFORE,
    after: int = ATTRIBUTION_BATCH_CONTEXT_AFTER,
    max_msg_chars: int = ATTRIBUTION_BATCH_MSG_MAX_CHARS,
    max_context_chars: int = ATTRIBUTION_BATCH_CONTEXT_MAX_CHARS,
    batch_cap_out: list[int] | None = None,
) -> list[AttributionResult]:
    """Attribute a sequence of Dot Chat turns using KV-cached batched `/hikari/v1/decisions`."""
    if not target_indices:
        return []
    conf_threshold = (
        ATTRIBUTION_SYMMETRIC_CONF_THRESHOLD
        if symmetric_conf_threshold is None
        else symmetric_conf_threshold
    )
    effective_cap = (
        max_batch_size
        if max_batch_size is not None
        else (batch_cap_out[0] if batch_cap_out else ATTRIBUTION_BATCH_SIZE)
    )
    planned = plan_attribution_batches(
        messages,
        target_indices,
        max_batch_size=effective_cap,
        max_state_chars=max_state_chars,
        before=before,
        after=after,
        max_msg_chars=max_msg_chars,
        max_context_chars=max_context_chars,
    )
    results: list[AttributionResult] = []
    for batch_indices in planned:
        results.extend(
            await _attribute_packed_dot_batch(
                inference,
                messages,
                batch_indices,
                symmetric_conf_threshold=conf_threshold,
                before=before,
                after=after,
                max_msg_chars=max_msg_chars,
                max_context_chars=max_context_chars,
                batch_cap_out=batch_cap_out,
            )
        )
    return results


def chunk_needs_audit(
    chunk_roles: Sequence[Literal["user", "assistant"]],
    chunk_confidences: Sequence[float],
    *,
    prev_role: Literal["user", "assistant"] | None = None,
    low_conf_threshold: float = DOT_AUDIT_LOW_CONF_THRESHOLD,
    pair_conf_threshold: float = DOT_AUDIT_PAIR_CONF_THRESHOLD,
) -> bool:
    """Return True only when a chunk has low confidence, >=3 identical roles, or an unsure pair."""
    if not chunk_roles:
        return False
    if len(chunk_roles) != len(chunk_confidences):
        raise ValueError("chunk_roles and chunk_confidences must have equal length")

    if any(conf < low_conf_threshold for conf in chunk_confidences):
        return True

    run_role: Literal["user", "assistant"] | None = prev_role
    run_len = 1 if prev_role is not None else 0
    for role in chunk_roles:
        if role == run_role:
            run_len += 1
            if run_len >= 3:
                return True
        else:
            run_role = role
            run_len = 1

    if (
        prev_role is not None
        and chunk_roles[0] == prev_role
        and chunk_confidences[0] < pair_conf_threshold
    ):
        return True

    for idx in range(1, len(chunk_roles)):
        if chunk_roles[idx] == chunk_roles[idx - 1] and (
            chunk_confidences[idx - 1] < pair_conf_threshold
            or chunk_confidences[idx] < pair_conf_threshold
        ):
            return True

    return False


def parse_audit_flips_json(raw: str, *, chunk_len: int) -> list[AuditFlip]:
    """Parse chunked post-pass audit JSON defensively, keeping only valid in-range flips."""
    parsed = _strip_json_object(raw)
    raw_flips = parsed.get("flips")
    if not isinstance(raw_flips, list):
        return []
    out: list[AuditFlip] = []
    seen_indices: set[int] = set()
    for entry in raw_flips:
        if not isinstance(entry, dict):
            continue
        raw_idx = entry.get("index")
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
            continue
        if raw_idx < 0 or raw_idx >= chunk_len or raw_idx in seen_indices:
            continue
        role_raw = str(entry.get("role") or "").strip().lower()
        if role_raw not in {"user", "assistant"}:
            continue
        seen_indices.add(raw_idx)
        out.append(
            AuditFlip(
                index=raw_idx,
                role=role_raw,  # type: ignore[arg-type]
                reason=str(entry.get("reason") or "").strip()[:200],
            )
        )
    return out


async def audit_dot_attributions_chunk(
    inference: AgentInference,
    chunk_messages: Sequence[RawDotMessage],
    chunk_roles: Sequence[Literal["user", "assistant"]],
    chunk_confidences: Sequence[float],
    *,
    context_before: Sequence[tuple[Literal["user", "assistant"], RawDotMessage]] = (),
    model_id: str | None = None,
) -> list[AuditFlip]:
    """Run an LLM post-pass audit over a consecutive turn chunk to catch out-of-pattern flips."""
    if not chunk_messages:
        return []
    lines: list[str] = []
    if context_before:
        lines.append("Preceding context (read-only, do not emit indices for these):")
        for prev_role, prev_msg in context_before:
            excerpt = " ".join(prev_msg.content.split()).strip()[
                :DOT_AUDIT_EXCERPT_CHARS
            ]
            lines.append(f"  [Context] ({prev_role}): {excerpt or '(Attachment)'}")
        lines.append("")
    lines.append("Turns to audit (0-indexed):")
    for idx, (msg, role, conf) in enumerate(
        zip(chunk_messages, chunk_roles, chunk_confidences, strict=True)
    ):
        excerpt = " ".join(msg.content.split()).strip()[:DOT_AUDIT_EXCERPT_CHARS]
        lines.append(
            f"[{idx}] (role={role}, conf={conf:.2f}): {excerpt or '(Attachment)'}"
        )

    is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
    raw = await inference.complete_text(
        [
            SystemMessage(content=DOT_AUDIT_SYSTEM_PROMPT),
            HumanMessage(content="\n".join(lines)),
        ],
        model_id,
        conversation_key=None,
        priority="background",
        reuse_prefix=False,
        max_tokens=1536 if is_qwen4 else 768,
        reasoning_tokens=256,
        reasoning_effort="low",
    )
    return parse_audit_flips_json(raw, chunk_len=len(chunk_messages))


# ── 3. Idempotent Chronological Merge & Progressive Persona Helpers ───────────


def merge_messages_chronologically(
    existing: Sequence[Message],
    incoming: Sequence[Message],
) -> tuple[list[Message], list[Message]]:
    """Interleave `incoming` messages chronologically into `existing` without duplicating IDs.

    Returns `(merged_messages, newly_added_messages)`.
    """
    existing_ids = {msg.id for msg in existing}
    added: list[Message] = []
    seen_incoming: set[UUID] = set()
    for msg in incoming:
        if msg.id in existing_ids or msg.id in seen_incoming:
            continue
        seen_incoming.add(msg.id)
        added.append(msg)

    if not added:
        return list(existing), []

    tagged: list[tuple[datetime, int, int, Message]] = []
    for idx, msg in enumerate(existing):
        tagged.append((msg.created_at.astimezone(UTC), 0, idx, msg))
    for idx, msg in enumerate(added):
        tagged.append((msg.created_at.astimezone(UTC), 1, idx, msg))
    tagged.sort(key=lambda item: (item[0], item[1], item[2]))
    merged = [item[3] for item in tagged]
    added.sort(key=lambda msg: msg.created_at.astimezone(UTC))
    return merged, added


def inspect_persona_gaps(persona_markdown: str | None) -> list[str]:
    """Inspect a persona Markdown document and return key fields that remain missing or TODO."""
    if not persona_markdown or not persona_markdown.strip():
        return list(KEY_PERSONA_FIELDS)

    # Ignore anything inside the `# Onboarding` instruction block when checking field presence.
    body = _ONBOARDING_SECTION_RE.sub("", persona_markdown)
    missing: list[str] = []
    for field_name in KEY_PERSONA_FIELDS:
        pattern = re.compile(
            rf"^\s*[-*]\s+\*\*{re.escape(field_name)}:?\*\*:?\s*(?P<val>.*)$",
            re.IGNORECASE | re.MULTILINE,
        )
        match = pattern.search(body)
        if match is None:
            missing.append(field_name)
            continue
        raw_val = match.group("val").strip()
        # Strip inline markdown emphasis/parentheticals when inspecting placeholder values.
        clean_val = raw_val.strip("*_` ").strip()
        lowered = clean_val.casefold()
        if (
            not clean_val
            or any(lowered.startswith(prefix) for prefix in _INCOMPLETE_VALUE_PREFIXES)
            or "todo" in lowered.split()
        ):
            missing.append(field_name)
    return missing


def seed_persona_gap_onboarding(persona_markdown: str | None) -> tuple[str, list[str]]:
    """Seed a gentle organic onboarding note when persona fields remain incomplete, or remove it if complete.

    Never forces a rigid form or questionnaire; lists only the genuinely remaining fields
    so the agent discovers them naturally in normal conversation.
    """
    base = (persona_markdown or "").strip()
    if not base:
        base = STARTER_PERSONA_MARKDOWN.strip()

    missing = inspect_persona_gaps(base)
    cleaned_body = _ONBOARDING_SECTION_RE.sub("", base).strip()

    if not missing:
        return cleaned_body, []

    missing_summary = ", ".join(missing)
    gentle_section = (
        "# Onboarding (remove this section once the remaining details below come up naturally)\n"
        f"You already share history from imported chats, and a few details are still open: {missing_summary}.\n"
        "- Discover these remaining details organically through normal conversation — never run a survey, checklist, or rigid form.\n"
        "- Always respond to what the user wants to talk about or do first; weave in at most one casual, natural question only when it genuinely fits the moment.\n"
        "- When a remaining detail comes up naturally, let your persona evolve quietly via background updates (or one clean `update_persona` call once everything is known) and remove this `# Onboarding` section."
    )
    updated = f"{cleaned_body}\n\n{gentle_section}" if cleaned_body else gentle_section
    return updated, missing


def parse_progressive_persona_json(raw: str) -> tuple[str | None, str | None]:
    """Parse `{"persona_markdown": ..., "agent_name": ...}` from progressive persona evolution."""
    parsed = _strip_json_object(raw)
    raw_md = parsed.get("persona_markdown")
    persona_md = (
        str(raw_md).strip() if isinstance(raw_md, str) and raw_md.strip() else None
    )
    raw_name = parsed.get("agent_name")
    agent_name: str | None = None
    if isinstance(raw_name, str):
        cleaned = " ".join(raw_name.split()).strip().strip("\"'`")
        if 1 <= len(cleaned) <= 40 and cleaned.casefold() not in {
            "todo",
            "unknown",
            "none",
            "null",
            "assistant",
            "ai",
            DEFAULT_AGENT_NAME.casefold(),
        }:
            agent_name = cleaned
    return persona_md, agent_name


def select_dot_replay_slice(
    messages: Sequence[Message],
    *,
    max_messages: int = DOT_REPLAY_MAX_MESSAGES,
    max_chars: int = DOT_REPLAY_MAX_CHARS,
    session_gap_seconds: float = DOT_REPLAY_SESSION_GAP_SECONDS,
    min_session_messages: int = DOT_REPLAY_SESSION_MIN_MESSAGES,
    min_session_chars: int = DOT_REPLAY_SESSION_MIN_CHARS,
) -> list[Message]:
    """Select a chronological session-aware window for bulk Dot Chat memory replay.

    Packs up to `max_messages` / `max_chars` and snaps cleanly at natural conversation
    pauses (`>= session_gap_seconds`) once the window has reached minimum session size.
    """
    if not messages:
        return []
    if select_turn_slice is not _DEFAULT_SELECT_TURN_SLICE:
        return select_turn_slice(messages)

    selected: list[Message] = []
    total_chars = 0
    for message in messages[:max_messages]:
        formatted = _format_single_message(message)
        sep = 2 if selected else 0
        if selected:
            if (total_chars + sep + len(formatted)) > max_chars:
                break
            gap_seconds = (
                message.created_at.astimezone(UTC)
                - selected[-1].created_at.astimezone(UTC)
            ).total_seconds()
            if gap_seconds >= session_gap_seconds and (
                len(selected) >= min_session_messages
                or total_chars >= min_session_chars
            ):
                break
        selected.append(message)
        total_chars += sep + len(formatted)
    return selected


async def evolve_persona_from_slice(
    inference: AgentInference,
    *,
    current_persona_markdown: str,
    slice_text: str,
    model_id: str | None = None,
) -> tuple[str | None, str | None]:
    """Progressively evolve persona Markdown from one chronological Dot Chat episode slice."""
    is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
    raw = await inference.complete_text(
        [
            SystemMessage(content=PROGRESSIVE_PERSONA_EVOLUTION_PROMPT),
            HumanMessage(
                content=(
                    f"Current persona Markdown:\n{current_persona_markdown}\n\n"
                    f"Chronological chat episode:\n{slice_text}"
                )
            ),
        ],
        model_id,
        conversation_key=None,
        priority="background",
        reuse_prefix=False,
        max_tokens=1536 if is_qwen4 else 1024,
        reasoning_tokens=BULK_EXTRACT_REASONING_TOKENS,
        reasoning_effort="low",
    )
    return parse_progressive_persona_json(raw)


# ── 4. Space & Sites Memory Distillation Helpers ──────────────────────────────


def format_space_resource_for_memory(resource: Resource) -> str:
    """Format a Kadan Space page or decoded slide deck into plain text for Memory v2 extraction."""
    if resource.kind == ResourceKind.DECK:
        lines = [f"Imported Space slide deck: {resource.title}"]
        slides = resource.deck.slides if resource.deck is not None else []
        for idx, slide in enumerate(slides, start=1):
            parts = [f"Slide {idx}"]
            if slide.title.strip():
                parts.append(slide.title.strip())
            header = ": ".join(parts)
            body_chunks = [
                c.strip() for c in (slide.body, slide.notes) if c and c.strip()
            ]
            if body_chunks:
                lines.append(f"## {header}\n" + "\n".join(body_chunks))
            elif slide.title.strip():
                lines.append(f"## {header}")
        return "\n\n".join(lines).strip()

    body = (resource.markdown or "").strip()
    if not body:
        return ""
    return f"Imported Space page: {resource.title}\n\n{body}".strip()


def chunk_document_text(
    text: str,
    *,
    max_chars: int = DOCUMENT_CHUNK_CHARS,
    max_chunks: int = MAX_DOCUMENT_CHUNKS,
) -> list[str]:
    """Split a long document along paragraph boundaries into bounded chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
                if len(chunks) >= max_chunks:
                    return chunks
            start = 0
            while start < len(para) and len(chunks) < max_chunks:
                chunks.append(para[start : start + max_chars].strip())
                start += max_chars
            if len(chunks) >= max_chunks:
                return chunks
            continue
        sep = 2 if current else 0
        if current and current_len + sep + len(para) > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
            if len(chunks) >= max_chunks:
                return chunks
        else:
            current.append(para)
            current_len += sep + len(para)

    if current and len(chunks) < max_chunks:
        chunks.append("\n\n".join(current))
    return chunks


def format_document_decision_excerpt(
    text: str,
    *,
    max_chars: int = SPACE_DECISION_EXCERPT_CHARS,
) -> str:
    """Build a bounded head+tail excerpt of a Space document for fast Decisions gating."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 200:
        return cleaned[:max_chars]
    marker = "\n\n[…]\n\n"
    available = max_chars - len(marker)
    head_len = int(available * 0.78)
    tail_len = available - head_len
    return cleaned[:head_len].rstrip() + marker + cleaned[-tail_len:].lstrip()


def pack_space_document_chunks(
    items: Sequence[tuple[UUID, str, datetime, str]],
    *,
    max_chars: int = SPACE_PACK_MAX_CHARS,
    max_docs: int = SPACE_PACK_MAX_DOCS,
) -> list[list[tuple[UUID, str, datetime, str]]]:
    """Pack short Space document chunks into bounded multi-doc extraction batches.

    Each item is `(resource_id, title, observed_at, chunk_text)`. Long chunks stay solo;
    shorter chunks pack greedily up to `max_chars` and `max_docs` so we make far fewer
    LLM extraction calls while preserving exact per-document attribution boundaries.
    """
    bundles: list[list[tuple[UUID, str, datetime, str]]] = []
    current: list[tuple[UUID, str, datetime, str]] = []
    current_chars = 0
    overhead_per_doc = 48

    for item in items:
        chunk_len = len(item[3]) + overhead_per_doc
        if current and (
            len(current) >= max_docs or current_chars + chunk_len > max_chars
        ):
            bundles.append(current)
            current = []
            current_chars = 0
        current.append(item)
        current_chars += chunk_len
        if chunk_len >= max_chars or len(current) >= max_docs:
            bundles.append(current)
            current = []
            current_chars = 0

    if current:
        bundles.append(current)
    return bundles


def format_packed_space_documents(
    bundle: Sequence[tuple[UUID, str, datetime, str]],
) -> str:
    """Format one single-doc or multi-doc Space extraction bundle."""
    if len(bundle) == 1:
        return bundle[0][3]
    parts = [
        f"=== Document {idx} of {len(bundle)}: {title} ===\n{chunk_text}"
        for idx, (_rid, title, _obs_at, chunk_text) in enumerate(bundle, start=1)
    ]
    return "\n\n".join(parts)


def _strip_html_for_summary(raw_html: str) -> str:
    without_scripts = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    without_tags = _HTML_TAG_RE.sub(" ", without_scripts)
    return " ".join(without_tags.split()).strip()


def _site_entry_file(site: Site) -> str:
    if site.current_version is not None and site.current_version.entry_file:
        return site.current_version.entry_file
    return "index.html"


def format_site_for_memory(
    site: Site,
    files: Sequence[SiteFileEntry],
    file_previews: Mapping[str, str],
) -> str:
    """Format an imported Kadan Site's metadata, file tree, and text previews for Memory v2."""
    entry_file = _site_entry_file(site)
    lines = [
        f"Imported Kadan Site: {site.title}",
        f"Slug: {site.slug}",
        f"Entry file: {entry_file}",
    ]
    if site.description.strip():
        lines.append(f"Description: {site.description.strip()}")
    if files:
        file_list = ", ".join(entry.path for entry in files[:30])
        if len(files) > 30:
            file_list += f" (+{len(files) - 30} more)"
        lines.append(f"Files ({len(files)}): {file_list}")
    for path, snippet in file_previews.items():
        cleaned = snippet.strip()
        if cleaned:
            lines.append(f"\nExcerpt from {path}:\n{cleaned}")
    return "\n".join(lines).strip()


# ── 5. Background ChatGPT Import Worker ───────────────────────────────────────


def _default_category_stats() -> dict[str, int]:
    return {
        "imported": 0,
        "skipped": 0,
        "failed": 0,
        "total": 0,
        "memories_learned": 0,
    }


def _build_headline(summary: ChatGptImportSummary) -> str:
    parts: list[str] = []
    if summary.imported_count > 0:
        word = "item" if summary.imported_count == 1 else "items"
        parts.append(f"Imported {summary.imported_count:,} {word}")
    if summary.memories_learned > 0:
        word = "memory" if summary.memories_learned == 1 else "memories"
        parts.append(f"learned {summary.memories_learned:,} {word}")
    if summary.skipped_count > 0 and not parts:
        word = "item" if summary.skipped_count == 1 else "items"
        parts.append(f"All {summary.skipped_count:,} {word} were already imported")
    if not parts:
        return "Import complete."
    sentence = ", ".join(parts)
    if summary.failed_count > 0:
        word = "item" if summary.failed_count == 1 else "items"
        sentence += f" ({summary.failed_count:,} {word} could not be imported)"
    return sentence[0].upper() + sentence[1:] + "."


class ChatGptImportWorker:
    """Crash-resumable, interactive-yielding background worker for ChatGPT import jobs."""

    def __init__(
        self,
        services: LocalServices,
        *,
        agent_keys: Callable[[], Sequence[str]] | None = None,
        inference: AgentInference | None = None,
        memory_queue: MemoryQueue | None = None,
        memory_dreamer: MemoryDreamer | None = None,
        poll_seconds: float = IMPORT_POLL_SECONDS,
        yield_seconds: float = INTERACTIVE_YIELD_SECONDS,
        dream_every_dot_slices: int | None = None,
        dream_every_dot_messages: int = DREAM_EVERY_DOT_MESSAGES,
        dot_replay_wave_size: int = DOT_REPLAY_WAVE_SIZE,
        space_wave_size: int = SPACE_WAVE_SIZE,
    ) -> None:
        self.services = services
        self._agent_keys = agent_keys
        self.inference = inference or AgentInference(
            services.client, services.settings.hikari_url
        )
        self._memory_queue = memory_queue
        self._memory_dreamer = memory_dreamer
        self.poll_seconds = poll_seconds
        self.yield_seconds = yield_seconds
        self.dream_every_dot_slices = (
            max(1, dream_every_dot_slices)
            if dream_every_dot_slices is not None
            else None
        )
        self.dream_every_dot_messages = max(1, dream_every_dot_messages)
        self.dot_replay_wave_size = max(1, dot_replay_wave_size)
        self.space_wave_size = max(1, space_wave_size)
        self.wakeup = asyncio.Event()
        self.runner: asyncio.Task[None] | None = None
        self._active_work: asyncio.Task[Any] | None = None
        self._active_agent_key: str | None = None
        self._preempt_requested = False
        self.yield_count = 0

    def set_agent_keys_provider(self, provider: Callable[[], Sequence[str]]) -> None:
        self._agent_keys = provider

    def has_active_jobs(self) -> bool:
        return self._active_work is not None and not self._active_work.done()

    def active_agent_keys(self) -> set[str]:
        if self._active_agent_key is not None and self.has_active_jobs():
            return {self._active_agent_key}
        return set()

    def preempt(self) -> bool:
        """Yield immediately when live interactive chat starts, preserving durable checkpoints."""
        self._preempt_requested = True
        task = self._active_work
        if task is not None and not task.done():
            logger.info("Preempting in-flight ChatGPT import work for live chat")
            task.cancel()
            return True
        return False

    def start(self) -> None:
        if self.runner is None:
            self.runner = asyncio.create_task(self.run(), name="chatgpt-import-worker")

    async def close(self) -> None:
        self.preempt()
        if self.runner is not None:
            self.runner.cancel()
            await asyncio.gather(self.runner, return_exceptions=True)
            self.runner = None

    def _resolve_memory_queue(self) -> MemoryQueue:
        if self._memory_queue is not None:
            return self._memory_queue
        existing = getattr(self.services, "memory_queue", None)
        if existing is not None:
            return existing
        self._memory_queue = MemoryQueue(self.services, inference=self.inference)
        return self._memory_queue

    def _resolve_memory_dreamer(self) -> MemoryDreamer:
        if self._memory_dreamer is not None:
            return self._memory_dreamer
        existing = getattr(self.services, "memory_dreamer", None)
        if existing is not None:
            return existing
        self._memory_dreamer = MemoryDreamer(self.services, inference=self.inference)
        return self._memory_dreamer

    async def _run_bulk_dream(
        self,
        memory_dreamer: MemoryDreamer,
        agent_key: str,
        *,
        model_id: str | None,
    ) -> bool:
        """Run MemoryDreamer with tight bulk-import budgets when supported by the dreamer."""
        params = inspect.signature(memory_dreamer.dream_agent).parameters
        kwargs: dict[str, Any] = {"model_id": model_id}
        if "reasoning_tokens" in params:
            kwargs["reasoning_tokens"] = BULK_DREAM_REASONING_TOKENS
        if "max_reflect_passes" in params:
            kwargs["max_reflect_passes"] = 2
        return await memory_dreamer.dream_agent(agent_key, **kwargs)

    async def _has_interactive_work(self) -> bool:
        """Return True if live Dot chat, Regular Chat, or image generation needs the GPU."""
        regular_chat_runner = getattr(self.services, "regular_chat_runner", None)
        if (
            regular_chat_runner is not None
            and hasattr(regular_chat_runner, "has_active_turns")
            and regular_chat_runner.has_active_turns()
        ):
            return True
        try:
            raw_runs = await self.services.json_request(
                "Tsuchi", "GET", "/api/agent-runs"
            )
            if isinstance(raw_runs, list):
                for item in raw_runs:
                    try:
                        run = AgentRun.model_validate(item)
                    except ValidationError:
                        continue
                    if run.status in {"queued", "running"}:
                        return True
        except (ServiceError, AssertionError, KeyError, TypeError):
            pass
        try:
            if await has_active_image_jobs(self.services):
                return True
        except (ServiceError, AssertionError, KeyError, TypeError):
            pass
        return False

    async def _yield_to_interactive(self) -> None:
        """Cooperatively pause between chunks while interactive live chat is active."""
        while self._preempt_requested or await self._has_interactive_work():
            self._preempt_requested = False
            self.yield_count += 1
            await asyncio.sleep(self.yield_seconds)

    async def _check_inference_ready(
        self, job: ChatGptImportJob
    ) -> tuple[bool, str | None, str]:
        """Check whether Hikari chat & decisions (if needed) are ready."""
        status = await self.services.inference_status()
        if status.state != "ready":
            return False, None, status.message
        selected = set(job.selected_categories)
        if selected & {"dot_chat", "regular_chat"}:
            decisions_fn = getattr(self.services, "decisions_status", None)
            if callable(decisions_fn):
                dec_status = await decisions_fn()
                if dec_status.state != "ready":
                    return False, status.model_id, dec_status.message
        return True, status.model_id, ""

    async def run(self) -> None:
        await asyncio.sleep(min(1.0, self.poll_seconds))
        while True:
            self.wakeup.clear()
            try:
                processed = await self.poll_once()
                if processed > 0:
                    continue
            except asyncio.CancelledError:
                raise
            except ServiceError as error:
                logger.warning("ChatGPT import poll failed: %s", error)
                await asyncio.sleep(ERROR_BACKOFF_SECONDS)
            except Exception:
                logger.exception("Unexpected error in ChatGPT import worker loop")
                await asyncio.sleep(ERROR_BACKOFF_SECONDS)
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=self.poll_seconds)
            except TimeoutError:
                pass

    async def poll_once(self) -> int:
        """Poll Tsuchi for queued/running ChatGPT import jobs and process one if idle."""
        self._preempt_requested = False
        if await self._has_interactive_work():
            return 0

        active_jobs = await self.services.chatgpt_imports.list_active_jobs()
        if not active_jobs:
            return 0

        if self._agent_keys is not None:
            assigned = set(self._agent_keys())
            if not assigned:
                return 0
            active_jobs = [job for job in active_jobs if job.agent_key in assigned]
            if not active_jobs:
                return 0

        # Resume already-running jobs first, then oldest queued jobs.
        active_jobs.sort(
            key=lambda j: (0 if j.status == "running" else 1, j.created_at, str(j.id))
        )

        for job in active_jobs:
            ready, model_id, wait_msg = await self._check_inference_ready(job)
            if not ready:
                logger.debug(
                    "ChatGPT import job %s waiting for inference readiness: %s",
                    job.id,
                    wait_msg,
                )
                continue

            work = asyncio.create_task(
                self.process_job(job, model_id=model_id, check_readiness=False),
                name=f"chatgpt-import-job-{job.id}",
            )
            self._active_work = work
            self._active_agent_key = job.agent_key
            try:
                await work
                return 1
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    if not work.done():
                        work.cancel()
                        await asyncio.gather(work, return_exceptions=True)
                    raise
                logger.info(
                    "ChatGPT import job %s yielded to interactive chat; will resume from checkpoint",
                    job.id,
                )
                return 0
            finally:
                if self._active_work is work:
                    self._active_work = None
                    self._active_agent_key = None
        return 0

    @traced("kadan.chatgpt_import.process_job")
    async def process_job(
        self,
        job: ChatGptImportJob,
        *,
        model_id: str | None = None,
        check_readiness: bool = True,
    ) -> ChatGptImportJob:
        """Execute or resume a ChatGPT import job straight through to completion."""
        if job.status in {"completed", "failed"}:
            return job

        resolved_model_id = model_id
        if check_readiness:
            ready, detected_model, wait_msg = await self._check_inference_ready(job)
            if not ready:
                raise ServiceError(
                    wait_msg or "AI model is not ready for ChatGPT import.",
                    503,
                    "inference_unavailable",
                )
            if resolved_model_id is None:
                resolved_model_id = detected_model

        staged_zip_path = job.staged_zip_path
        state = self._init_checkpoint_state(job)
        progress = self._init_progress(job, state)
        current_job = job

        async def persist(
            *,
            status: Literal["running", "completed", "failed"] = "running",
            summary: ChatGptImportSummary | None = None,
            error_text: str | None = None,
            completed_at: datetime | None = None,
        ) -> ChatGptImportJob:
            nonlocal current_job
            self._sync_progress_totals(progress, state)
            update = ChatGptImportJobUpdate(
                status=status,
                progress=progress,
                checkpoint=state,
                summary=summary,
                error=error_text,
                completed_at=completed_at,
                clear_staged_zip_path=(status in {"completed", "failed"}),
                expected_version=current_job.version,
            )
            try:
                current_job = await self.services.chatgpt_imports.update_job(
                    current_job.agent_key,
                    current_job.id,
                    update,
                    staged_zip_path_to_cleanup=staged_zip_path,
                )
            except ServiceError as err:
                if err.status != 409:
                    raise
                latest = await self.services.chatgpt_imports.get_job(
                    current_job.agent_key, current_job.id
                )
                current_job = latest
                retry_update = update.model_copy(
                    update={"expected_version": latest.version}
                )
                current_job = await self.services.chatgpt_imports.update_job(
                    current_job.agent_key,
                    current_job.id,
                    retry_update,
                    staged_zip_path_to_cleanup=staged_zip_path,
                )
            return current_job

        try:
            if not staged_zip_path:
                raise _FatalImportError(
                    "This import no longer has its uploaded .zip file. Please upload your ChatGPT export again.",
                    404,
                    "staged_upload_not_found",
                )
            archive_path = Path(staged_zip_path)
            if not archive_path.is_file():
                raise _FatalImportError(
                    "The uploaded ChatGPT export .zip file is missing. Please upload it again.",
                    404,
                    "staged_upload_not_found",
                )

            progress.phase = "importing"
            progress.message = "Importing your ChatGPT export…"
            await persist(status="running")

            selected = set(current_job.selected_categories)
            memory_queue = self._resolve_memory_queue()
            memory_dreamer = self._resolve_memory_dreamer()

            # ── Phase 1: Deterministic categories (with LLM folder naming) ───
            await self._run_deterministic_categories(
                job=current_job,
                archive_path=archive_path,
                selected=selected,
                state=state,
                progress=progress,
                model_id=resolved_model_id,
                persist=persist,
            )

            # ── Phase 2: Dot Chat attribution, audit, merge, replay, persona ─
            if "dot_chat" in selected:
                await self._run_dot_chat_pipeline(
                    job=current_job,
                    archive_path=archive_path,
                    state=state,
                    progress=progress,
                    memory_queue=memory_queue,
                    memory_dreamer=memory_dreamer,
                    model_id=resolved_model_id,
                    persist=persist,
                )

            # ── Phase 3: Full-corpus Memory v2 learning (Chats, Space, Sites) ─
            if "regular_chat" in selected:
                await self._learn_regular_chats(
                    agent_key=current_job.agent_key,
                    state=state,
                    progress=progress,
                    memory_queue=memory_queue,
                    model_id=resolved_model_id,
                    persist=persist,
                )

            if "spaces_pages" in selected:
                await self._learn_space_items(
                    agent_key=current_job.agent_key,
                    state=state,
                    progress=progress,
                    memory_queue=memory_queue,
                    model_id=resolved_model_id,
                    persist=persist,
                )

            if "sites" in selected:
                await self._learn_sites(
                    agent_key=current_job.agent_key,
                    state=state,
                    progress=progress,
                    memory_queue=memory_queue,
                    model_id=resolved_model_id,
                    persist=persist,
                )

            # ── Phase 4: Final MemoryDreamer consolidation & completion ──────
            total_learned = sum(
                int(stats.get("memories_learned", 0))
                for stats in state["category_stats"].values()
                if isinstance(stats, dict)
            )
            if total_learned > 0 and not state.get("final_dream_done"):
                await self._yield_to_interactive()
                progress.phase = "consolidating"
                progress.current_category = None
                progress.message = "Organizing imported memories…"
                await persist(status="running")
                try:
                    await self._run_bulk_dream(
                        memory_dreamer,
                        current_job.agent_key,
                        model_id=resolved_model_id,
                    )
                except asyncio.CancelledError:
                    raise
                except (ServiceError, ValueError, TypeError, OSError) as err:
                    logger.warning(
                        "Final memory consolidation skipped for import %s: %s",
                        current_job.id,
                        err,
                    )
                state["final_dream_done"] = True
                await persist(status="running")

            if total_learned > 0:
                await self._clear_conversation_memory_snapshots(current_job.agent_key)

            final_summary = self._build_final_summary(current_job, state)
            progress.phase = "completed"
            progress.current_category = None
            progress.message = final_summary.headline or "Import complete."
            for cat in current_job.selected_categories:
                cat_prog = progress.categories.get(cat)
                if cat_prog is not None and cat_prog.status not in {
                    "completed",
                    "failed",
                    "skipped",
                }:
                    cat_prog.status = "completed"

            return await persist(
                status="completed",
                summary=final_summary,
                completed_at=datetime.now(UTC),
            )

        except asyncio.CancelledError:
            raise
        except (_FatalImportError, zipfile.BadZipFile, zipfile.LargeZipFile) as err:
            error_msg = (
                "Kadan couldn't open the uploaded ChatGPT .zip archive. Please upload it again."
                if isinstance(err, (zipfile.BadZipFile, zipfile.LargeZipFile))
                else str(err)
            )
            logger.warning(
                "ChatGPT import job %s failed: %s", current_job.id, error_msg
            )
            progress.phase = "failed"
            progress.message = error_msg[:1000]
            final_summary = self._build_final_summary(current_job, state)
            _append_capped(final_summary.errors, error_msg, MAX_SUMMARY_WARNINGS)
            return await persist(
                status="failed",
                summary=final_summary,
                error_text=error_msg[:4000],
                completed_at=datetime.now(UTC),
            )
        except ServiceError as err:
            # Transient inference / upstream unavailability keeps the job resumable.
            if err.status in {409, 502, 503, 504}:
                logger.warning(
                    "ChatGPT import job %s paused on transient error (%s): %s",
                    current_job.id,
                    err.status,
                    err,
                )
                raise
            error_msg = str(err)
            logger.warning(
                "ChatGPT import job %s failed: %s", current_job.id, error_msg
            )
            progress.phase = "failed"
            progress.message = error_msg[:1000]
            final_summary = self._build_final_summary(current_job, state)
            _append_capped(final_summary.errors, error_msg, MAX_SUMMARY_WARNINGS)
            return await persist(
                status="failed",
                summary=final_summary,
                error_text=error_msg[:4000],
                completed_at=datetime.now(UTC),
            )

    # ── Checkpoint & Progress Initialization ──────────────────────────────────

    @staticmethod
    def _init_checkpoint_state(job: ChatGptImportJob) -> dict[str, Any]:
        raw = dict(job.checkpoint) if isinstance(job.checkpoint, dict) else {}
        raw.setdefault("completed_deterministic", [])
        raw.setdefault("pending_memory_regular_chat", [])
        raw.setdefault("learned_regular_chat_ids", [])
        raw.setdefault("pending_memory_space_ids", [])
        raw.setdefault("learned_space_ids", [])
        raw.setdefault("pending_memory_site_ids", [])
        raw.setdefault("learned_site_ids", [])
        raw.setdefault("warnings", [])
        raw.setdefault("errors", [])
        raw.setdefault("unresolved_assets", [])
        raw.setdefault("final_dream_done", False)

        stats_map = raw.get("category_stats")
        if not isinstance(stats_map, dict):
            stats_map = {}
            raw["category_stats"] = stats_map
        for cat in job.selected_categories:
            if not isinstance(stats_map.get(cat), dict):
                stats_map[cat] = _default_category_stats()
            else:
                for k, default_v in _default_category_stats().items():
                    stats_map[cat].setdefault(k, default_v)

        dot_state = raw.get("dot_chat")
        if not isinstance(dot_state, dict):
            dot_state = {}
            raw["dot_chat"] = dot_state
        dot_state.setdefault("room_id", job.selected_dot_room_id)
        dot_state.setdefault("attributed_roles", {})
        dot_state.setdefault("attributed_confidences", {})
        dot_state.setdefault("audit_completed_through", 0)
        dot_state.setdefault("merged", False)
        dot_state.setdefault("merged_message_ids", [])
        dot_state.setdefault("replay_index", 0)
        dot_state.setdefault("replay_slices_since_dream", 0)
        dot_state.setdefault("replay_messages_since_dream", 0)
        dot_state.setdefault("onboarding_seeded", False)
        return raw

    @staticmethod
    def _init_progress(
        job: ChatGptImportJob, state: Mapping[str, Any]
    ) -> ChatGptImportProgress:
        categories: dict[ChatGptImportCategory, ChatGptImportCategoryProgress] = {}
        for cat in job.selected_categories:
            existing = job.progress.categories.get(cat)
            if existing is not None:
                categories[cat] = existing.model_copy(deep=True)
            else:
                categories[cat] = ChatGptImportCategoryProgress(status="pending")
        return ChatGptImportProgress(
            phase=job.progress.phase or "running",
            current_category=job.progress.current_category,
            categories=categories,
            memory_total=job.progress.memory_total,
            memory_processed=job.progress.memory_processed,
            message=job.progress.message,
        )

    @staticmethod
    def _sync_progress_totals(
        progress: ChatGptImportProgress, state: Mapping[str, Any]
    ) -> None:
        progress.memory_total = sum(
            cat.memory_total for cat in progress.categories.values()
        )
        progress.memory_processed = sum(
            cat.memory_processed for cat in progress.categories.values()
        )
        # Ensure category stats stay synced if present.
        stats_map = state.get("category_stats")
        if isinstance(stats_map, dict):
            for cat, prog in progress.categories.items():
                stats = stats_map.get(cat)
                if isinstance(stats, dict):
                    prog.imported_items = int(
                        stats.get("imported", prog.imported_items)
                    )
                    prog.skipped_items = int(stats.get("skipped", prog.skipped_items))
                    prog.failed_items = int(stats.get("failed", prog.failed_items))
                    if int(stats.get("total", 0)) > prog.total_items:
                        prog.total_items = int(stats["total"])
                    prog.processed_items = max(
                        prog.processed_items,
                        prog.imported_items + prog.skipped_items + prog.failed_items,
                    )

    @staticmethod
    def _build_final_summary(
        job: ChatGptImportJob, state: Mapping[str, Any]
    ) -> ChatGptImportSummary:
        stats_map = state.get("category_stats") or {}
        per_cat: dict[ChatGptImportCategory, ChatGptImportCategorySummary] = {}
        imported_total = 0
        skipped_total = 0
        failed_total = 0
        memories_total = 0

        for cat in CHATGPT_IMPORT_CATEGORY_ORDER:
            if cat not in job.selected_categories:
                continue
            stats = stats_map.get(cat) if isinstance(stats_map, dict) else None
            if not isinstance(stats, dict):
                stats = _default_category_stats()
            imp = int(stats.get("imported", 0))
            skp = int(stats.get("skipped", 0))
            fld = int(stats.get("failed", 0))
            mem = int(stats.get("memories_learned", 0))
            per_cat[cat] = ChatGptImportCategorySummary(
                imported=imp,
                skipped=skp,
                failed=fld,
                memories_learned=mem,
            )
            imported_total += imp
            skipped_total += skp
            failed_total += fld
            memories_total += mem

        summary = ChatGptImportSummary(
            imported_count=imported_total,
            skipped_count=skipped_total,
            failed_count=failed_total,
            memories_learned=memories_total,
            categories=per_cat,
            warnings=list(state.get("warnings") or [])[:MAX_SUMMARY_WARNINGS],
            errors=list(state.get("errors") or [])[:MAX_SUMMARY_WARNINGS],
            unresolved_assets=list(state.get("unresolved_assets") or [])[
                :MAX_UNRESOLVED_ASSETS
            ],
        )
        summary.headline = _build_headline(summary)
        return summary

    # ── Phase 1: Deterministic Categories ─────────────────────────────────────

    async def _run_deterministic_categories(
        self,
        *,
        job: ChatGptImportJob,
        archive_path: Path,
        selected: set[ChatGptImportCategory],
        state: dict[str, Any],
        progress: ChatGptImportProgress,
        model_id: str | None,
        persist: Callable[..., Awaitable[ChatGptImportJob]],
    ) -> None:
        ordered_deterministic: tuple[ChatGptImportCategory, ...] = (
            "images_library",
            "spaces_pages",
            "regular_chat",
            "sites",
        )
        completed_det: list[str] = list(state.get("completed_deterministic") or [])
        if not any(
            cat in selected and cat not in completed_det
            for cat in ordered_deterministic
        ):
            return

        importer = ChatGptDeterministicImporter(self.services)
        asset_lookup = await importer._load_existing_asset_lookup(job.agent_key)
        folder_namer = make_llm_folder_namer(
            self.inference,
            model_id=model_id,
            on_before_call=self._yield_to_interactive,
        )

        async def _on_category_progress(
            cat: ChatGptImportCategory, cat_progress: ChatGptImportCategoryProgress
        ) -> None:
            existing = progress.categories.get(cat)
            if existing is not None:
                cat_progress.memory_total = existing.memory_total
                cat_progress.memory_processed = existing.memory_processed
            progress.categories[cat] = cat_progress
            progress.current_category = cat
            await persist(status="running")

        for category in ordered_deterministic:
            if category not in selected or category in completed_det:
                continue
            await self._yield_to_interactive()
            progress.phase = f"importing_{category}"
            progress.current_category = category
            progress.categories[category].status = "running"
            progress.message = f"Importing {category.replace('_', ' ')}…"
            await persist(status="running")

            if category == "images_library":
                outcome = await importer.import_images_library(
                    job.agent_key,
                    archive_path,
                    folder_namer=folder_namer,
                    asset_lookup=asset_lookup,
                    on_progress=_on_category_progress,
                )
            elif category == "spaces_pages":
                outcome = await importer.import_spaces_pages(
                    job.agent_key,
                    archive_path,
                    asset_lookup=asset_lookup,
                    on_progress=_on_category_progress,
                )
            elif category == "regular_chat":
                outcome = await importer.import_regular_chat(
                    job.agent_key,
                    archive_path,
                    asset_lookup=asset_lookup,
                    on_progress=_on_category_progress,
                )
            else:
                outcome = await importer.import_sites(
                    job.agent_key,
                    archive_path,
                    on_progress=_on_category_progress,
                )

            stats = state["category_stats"][category]
            stats["imported"] = int(stats.get("imported", 0)) + outcome.imported
            stats["skipped"] = int(stats.get("skipped", 0)) + outcome.skipped
            stats["failed"] = int(stats.get("failed", 0)) + outcome.failed
            stats["total"] = max(int(stats.get("total", 0)), outcome.total)

            for w in outcome.warnings:
                _append_capped(state["warnings"], w, MAX_SUMMARY_WARNINGS)
            for e in outcome.errors:
                _append_capped(state["errors"], e, MAX_SUMMARY_WARNINGS)
            for u in outcome.unresolved_assets:
                _append_capped(state["unresolved_assets"], u, MAX_UNRESOLVED_ASSETS)

            if category == "regular_chat":
                pending = list(state.get("pending_memory_regular_chat") or [])
                for tid in outcome.imported_kadan_ids:
                    if tid not in pending:
                        pending.append(tid)
                # Also recover any partially-imported threads from a prior crash whose cursor lags.
                for tid in outcome.skipped_kadan_ids:
                    if tid in pending:
                        continue
                    try:
                        thread = await self.services.regular_chat.get_thread(
                            job.agent_key, UUID(tid)
                        )
                        if thread.message_count > thread.memory_cursor_seq:
                            pending.append(tid)
                    except (ServiceError, ValueError):
                        pass
                state["pending_memory_regular_chat"] = pending
                progress.categories[category].memory_total = len(pending)
            elif category == "spaces_pages":
                pending = list(state.get("pending_memory_space_ids") or [])
                for sid in outcome.imported_kadan_ids:
                    if sid not in pending:
                        pending.append(sid)
                state["pending_memory_space_ids"] = pending
                progress.categories[category].memory_total = len(pending)
            elif category == "sites":
                pending = list(state.get("pending_memory_site_ids") or [])
                for site_id in outcome.imported_kadan_ids:
                    if site_id not in pending:
                        pending.append(site_id)
                state["pending_memory_site_ids"] = pending
                progress.categories[category].memory_total = len(pending)

            completed_det.append(category)
            state["completed_deterministic"] = completed_det
            cat_prog = progress.categories[category]
            cat_prog.total_items = max(cat_prog.total_items, outcome.total)
            cat_prog.imported_items = stats["imported"]
            cat_prog.skipped_items = stats["skipped"]
            cat_prog.failed_items = stats["failed"]
            cat_prog.processed_items = (
                stats["imported"] + stats["skipped"] + stats["failed"]
            )
            cat_prog.status = "completed" if category == "images_library" else "running"
            await persist(status="running")

    # ── Phase 2: Dot Chat Attribution, Audit, Merge, Replay & Persona ─────────

    async def _run_dot_chat_pipeline(
        self,
        *,
        job: ChatGptImportJob,
        archive_path: Path,
        state: dict[str, Any],
        progress: ChatGptImportProgress,
        memory_queue: MemoryQueue,
        memory_dreamer: MemoryDreamer,
        model_id: str | None,
        persist: Callable[..., Awaitable[ChatGptImportJob]],
    ) -> None:
        dot_state: dict[str, Any] = state["dot_chat"]
        dot_stats: dict[str, Any] = state["category_stats"]["dot_chat"]
        dot_prog = progress.categories["dot_chat"]
        dot_prog.status = "running"
        progress.current_category = "dot_chat"

        # 2A. If not yet merged into primary chat: parse, filter via ledger, attribute, audit, merge.
        if not dot_state.get("merged"):
            raw_groups = await asyncio.to_thread(
                self._read_group_chats_json, archive_path
            )
            if raw_groups is None:
                dot_prog.status = "skipped"
                dot_prog.detail = "No group_chats.json found in this export."
                dot_state["merged"] = True
                dot_state["onboarding_seeded"] = True
                await persist(status="running")
                return

            room_id, all_messages = extract_dot_room_messages(
                raw_groups,
                selected_dot_room_id=dot_state.get("room_id")
                or job.selected_dot_room_id,
            )
            dot_state["room_id"] = room_id
            dot_stats["total"] = len(all_messages)
            dot_prog.total_items = len(all_messages)

            if not all_messages:
                dot_prog.status = "completed"
                dot_state["merged"] = True
                dot_state["onboarding_seeded"] = True
                await persist(status="running")
                return

            existing_ledger = await self.services.chatgpt_imports.lookup_ledger_map(
                job.agent_key,
                LEDGER_DOT_MESSAGE,
                [msg.source_id for msg in all_messages],
            )
            new_indices = [
                idx
                for idx, msg in enumerate(all_messages)
                if msg.source_id not in existing_ledger
            ]
            skipped_count = len(all_messages) - len(new_indices)
            dot_stats["skipped"] = skipped_count
            dot_prog.skipped_items = skipped_count
            dot_prog.processed_items = skipped_count

            if not new_indices:
                dot_prog.status = "completed"
                dot_prog.detail = "All Dot chat messages were already imported."
                dot_state["merged"] = True
                dot_state["onboarding_seeded"] = True
                await persist(status="running")
                return

            # 2A.1 Batched KV-cached speaker attribution for newly added messages only.
            progress.phase = "dot_attribution"
            progress.message = "Identifying speakers in your Dot chat…"
            attributed_roles: dict[str, str] = dict(
                dot_state.get("attributed_roles") or {}
            )
            attributed_confs: dict[str, float] = {
                str(k): float(v)
                for k, v in (dot_state.get("attributed_confidences") or {}).items()
            }
            unattributed_indices = [
                idx
                for idx in new_indices
                if all_messages[idx].source_id not in attributed_roles
            ]
            batch_cap = [ATTRIBUTION_BATCH_SIZE]
            pos = 0
            ran_any_batch = False
            while pos < len(unattributed_indices):
                remaining_batches = plan_attribution_batches(
                    all_messages,
                    unattributed_indices[pos:],
                    max_batch_size=batch_cap[0],
                )
                if not remaining_batches:
                    break
                batch_indices = remaining_batches[0]
                await self._yield_to_interactive()
                results = await attribute_dot_batch(
                    self.inference,
                    all_messages,
                    batch_indices,
                    max_batch_size=batch_cap[0],
                    batch_cap_out=batch_cap,
                )
                for result in results:
                    attributed_roles[result.source_id] = result.role
                    attributed_confs[result.source_id] = round(result.confidence, 6)
                pos += len(batch_indices)
                ran_any_batch = True
                dot_state["attributed_roles"] = attributed_roles
                dot_state["attributed_confidences"] = attributed_confs
                dot_prog.detail = f"Attributed {len(attributed_roles):,} of {len(new_indices):,} new messages"
                await persist(status="running")

            dot_state["attributed_roles"] = attributed_roles
            dot_state["attributed_confidences"] = attributed_confs
            if not ran_any_batch:
                dot_prog.detail = f"Attributed {len(attributed_roles):,} of {len(new_indices):,} new messages"
                await persist(status="running")

            # 2A.2 Selective chunked post-pass audit over consecutive new turns.
            progress.phase = "dot_audit"
            progress.message = "Auditing speaker labels in your Dot chat…"
            new_messages = [all_messages[idx] for idx in new_indices]
            audit_pos = int(dot_state.get("audit_completed_through", 0))
            while audit_pos < len(new_messages):
                await self._yield_to_interactive()
                chunk_end = min(len(new_messages), audit_pos + DOT_AUDIT_CHUNK_SIZE)
                chunk_msgs = new_messages[audit_pos:chunk_end]
                chunk_roles: list[Literal["user", "assistant"]] = [
                    (
                        "assistant"
                        if attributed_roles.get(m.source_id) == "assistant"
                        else "user"
                    )
                    for m in chunk_msgs
                ]
                chunk_confs = [
                    float(attributed_confs.get(m.source_id, 0.75)) for m in chunk_msgs
                ]
                ctx_start = max(0, audit_pos - DOT_AUDIT_CONTEXT_OVERLAP)
                context_before: list[
                    tuple[Literal["user", "assistant"], RawDotMessage]
                ] = [
                    (
                        (
                            "assistant"
                            if attributed_roles.get(m.source_id) == "assistant"
                            else "user"
                        ),
                        m,
                    )
                    for m in new_messages[ctx_start:audit_pos]
                ]
                prev_role: Literal["user", "assistant"] | None = (
                    context_before[-1][0] if context_before else None
                )
                if chunk_needs_audit(chunk_roles, chunk_confs, prev_role=prev_role):
                    try:
                        flips = await audit_dot_attributions_chunk(
                            self.inference,
                            chunk_msgs,
                            chunk_roles,
                            chunk_confs,
                            context_before=context_before,
                            model_id=model_id,
                        )
                        for flip in flips:
                            target_msg = chunk_msgs[flip.index]
                            if attributed_roles.get(target_msg.source_id) != flip.role:
                                attributed_roles[target_msg.source_id] = flip.role
                    except asyncio.CancelledError:
                        raise
                    except ServiceError as err:
                        if err.status in {409, 502, 503, 504}:
                            raise
                        _append_capped(
                            state["warnings"],
                            f"Dot chat audit chunk {audit_pos}-{chunk_end} skipped: {err}",
                            MAX_SUMMARY_WARNINGS,
                        )
                    except (ValueError, TypeError, ValidationError) as err:
                        _append_capped(
                            state["warnings"],
                            f"Dot chat audit chunk {audit_pos}-{chunk_end} returned invalid JSON: {err}",
                            MAX_SUMMARY_WARNINGS,
                        )

                audit_pos = chunk_end
                dot_state["attributed_roles"] = attributed_roles
                dot_state["audit_completed_through"] = audit_pos
                dot_prog.detail = (
                    f"Audited {audit_pos:,} of {len(new_messages):,} new messages"
                )
                await persist(status="running")

            # 2A.3 Idempotent chronological merge/interleave into primary chat + ledger upsert.
            progress.phase = "dot_merge"
            progress.message = "Merging Dot chat messages chronologically…"
            await self._yield_to_interactive()

            importer = ChatGptDeterministicImporter(self.services)
            asset_lookup = await importer._load_existing_asset_lookup(job.agent_key)
            incoming_messages: list[Message] = []
            ledger_entries: list[ChatGptImportLedgerEntryInput] = []

            for raw_msg in new_messages:
                role: Literal["user", "assistant"] = (
                    "assistant"
                    if attributed_roles.get(raw_msg.source_id) == "assistant"
                    else "user"
                )
                msg_uuid = dot_message_uuid(job.agent_key, raw_msg.source_id)
                att_ids = self._resolve_dot_attachments(
                    raw_msg.asset_refs, asset_lookup, state["unresolved_assets"]
                )
                msg_content = raw_msg.content
                if not msg_content and not att_ids:
                    msg_content = "[Attachment not included in ChatGPT export]"
                incoming_messages.append(
                    Message(
                        id=msg_uuid,
                        role=role,
                        content=msg_content,
                        created_at=raw_msg.created_at,
                        attachment_ids=att_ids,
                    )
                )
                ledger_entries.append(
                    ChatGptImportLedgerEntryInput(
                        source_type=LEDGER_DOT_MESSAGE,
                        source_id=raw_msg.source_id,
                        kadan_id=str(msg_uuid),
                        source_updated_at=raw_msg.created_at,
                        metadata={
                            "room_id": room_id or "",
                            "role": role,
                        },
                    )
                )

            conversation, actually_added = await self._merge_into_primary_conversation(
                job.agent_key, incoming_messages
            )
            for entry in ledger_entries:
                entry.metadata["conversation_id"] = str(conversation.id)
            if ledger_entries:
                await self.services.chatgpt_imports.upsert_ledger(
                    job.agent_key, ledger_entries
                )

            dot_stats["imported"] = len(actually_added)
            dot_prog.imported_items = len(actually_added)
            dot_prog.processed_items = dot_stats["imported"] + dot_stats["skipped"]
            dot_state["merged"] = True
            dot_state["conversation_id"] = str(conversation.id)
            dot_state["merged_message_ids"] = [str(m.id) for m in actually_added]
            dot_state["replay_index"] = 0
            dot_state["replay_slices_since_dream"] = 0
            dot_state["replay_messages_since_dream"] = 0
            # Compact away per-message attribution maps once durably merged & recorded in ledger.
            dot_state["attributed_roles"] = {}
            dot_state["attributed_confidences"] = {}
            dot_prog.memory_total = len(actually_added)
            dot_prog.memory_processed = 0
            await persist(status="running")

        # 2B. Replay ONLY newly added chronological Dot messages through Memory v2 + progressive persona evolution.
        merged_ids_raw: list[str] = list(dot_state.get("merged_message_ids") or [])
        replay_index = int(dot_state.get("replay_index", 0))
        dot_prog.memory_total = len(merged_ids_raw)
        dot_prog.memory_processed = min(replay_index, len(merged_ids_raw))

        if merged_ids_raw and replay_index < len(merged_ids_raw):
            progress.phase = "dot_replay"
            progress.message = "Learning memories and persona from your Dot chat…"
            conversation = await self._load_primary_conversation(
                job.agent_key,
                preferred_id=(
                    UUID(dot_state["conversation_id"])
                    if dot_state.get("conversation_id")
                    else None
                ),
            )
            by_id = {m.id: m for m in conversation.messages}
            ordered_new: list[Message] = []
            for raw_uid in merged_ids_raw:
                try:
                    uid = UUID(raw_uid)
                except ValueError:
                    continue
                found = by_id.get(uid)
                if found is not None:
                    ordered_new.append(found)

            slices_since_dream = int(dot_state.get("replay_slices_since_dream", 0))
            messages_since_dream = int(dot_state.get("replay_messages_since_dream", 0))
            while replay_index < len(ordered_new):
                await self._yield_to_interactive()
                persona = await self.services.agent_persona(job.agent_key)
                current_persona_md = (
                    persona.markdown
                    if persona is not None and persona.markdown.strip()
                    else STARTER_PERSONA_MARKDOWN
                )
                missing_fields = inspect_persona_gaps(current_persona_md)
                # Keep single-slice cadence while onboarding fields are still filling so
                # each slice sees freshly populated persona gaps; switch to wave-batched
                # KV-cached extract -> strict-order reconcile once persona is populated.
                wave_limit = 1 if missing_fields else self.dot_replay_wave_size
                planned_slices: list[list[Message]] = []
                cursor = replay_index
                while cursor < len(ordered_new) and len(planned_slices) < wave_limit:
                    next_slice = select_dot_replay_slice(ordered_new[cursor:])
                    if not next_slice:
                        break
                    planned_slices.append(next_slice)
                    cursor += len(next_slice)
                if not planned_slices:
                    break

                # Phase A: Decisions gate sweep across the chronological wave.
                gated_wave: list[tuple[list[Message], bool, bool]] = []
                for slice_msgs in planned_slices:
                    await self._yield_to_interactive()
                    save_memory, evolve_persona = await self._evaluate_dot_slice_gate(
                        slice_messages=slice_msgs,
                        missing_fields=missing_fields,
                        memory_queue=memory_queue,
                    )
                    gated_wave.append((slice_msgs, save_memory, evolve_persona))

                # Phase B: KV-cached Stage 1 extraction sweep (pure function of transcript).
                extracted_wave: list[
                    tuple[list[Message], ExtractionPayload | None, bool]
                ] = []
                for slice_msgs, save_memory, evolve_persona in gated_wave:
                    if not save_memory:
                        extracted_wave.append((slice_msgs, None, evolve_persona))
                        continue
                    await self._yield_to_interactive()
                    (
                        extraction,
                        effective_msgs,
                    ) = await self._extract_dot_slice_resilient(
                        agent_key=job.agent_key,
                        slice_messages=slice_msgs,
                        memory_queue=memory_queue,
                        model_id=model_id,
                        warnings=state["warnings"],
                    )
                    extracted_wave.append((effective_msgs, extraction, evolve_persona))
                    if len(effective_msgs) < len(slice_msgs):
                        # Halving occurred: stop this wave cleanly so the remainder runs next in order.
                        break

                # Phase C: Strict chronological reconcile, episode write, persona update, & checkpoint.
                for slice_msgs, extraction, evolve_persona in extracted_wave:
                    await self._yield_to_interactive()
                    applied, episode_saved = await self._commit_dot_slice_result(
                        agent_key=job.agent_key,
                        conversation_id=conversation.id,
                        slice_messages=slice_msgs,
                        extraction=extraction,
                        evolve_persona=evolve_persona,
                        memory_queue=memory_queue,
                        model_id=model_id,
                        warnings=state["warnings"],
                    )
                    consumed = len(slice_msgs)
                    replay_index += consumed
                    slices_since_dream += 1
                    messages_since_dream += consumed
                    dot_stats["memories_learned"] = (
                        int(dot_stats.get("memories_learned", 0))
                        + applied
                        + (1 if episode_saved else 0)
                    )
                    dot_state["replay_index"] = replay_index
                    dot_state["replay_slices_since_dream"] = slices_since_dream
                    dot_state["replay_messages_since_dream"] = messages_since_dream
                    dot_prog.memory_processed = min(replay_index, len(ordered_new))
                    dot_prog.detail = f"Replayed {dot_prog.memory_processed:,} of {len(ordered_new):,} messages"
                    await persist(status="running")

                    should_dream = (
                        messages_since_dream >= self.dream_every_dot_messages
                        or (
                            self.dream_every_dot_slices is not None
                            and slices_since_dream >= self.dream_every_dot_slices
                        )
                    )
                    if should_dream:
                        await self._yield_to_interactive()
                        try:
                            await self._run_bulk_dream(
                                memory_dreamer,
                                job.agent_key,
                                model_id=model_id,
                            )
                        except asyncio.CancelledError:
                            raise
                        except (ServiceError, ValueError, TypeError, OSError) as err:
                            logger.warning(
                                "Periodic Dot replay consolidation failed for agent=%s: %s",
                                job.agent_key,
                                err,
                            )
                        slices_since_dream = 0
                        messages_since_dream = 0
                        dot_state["replay_slices_since_dream"] = 0
                        dot_state["replay_messages_since_dream"] = 0
                        await persist(status="running")

            # Advance conversation's memory cursor cleanly when fresh so MemoryQueue doesn't double-replay.
            if ordered_new:
                await self._advance_primary_memory_cursor_if_safe(
                    job.agent_key, conversation.id, ordered_new[-1].id
                )

            # Consolidate remaining Dot replay slices if any ran since the last dream.
            if slices_since_dream > 0 or messages_since_dream > 0:
                await self._yield_to_interactive()
                try:
                    await self._run_bulk_dream(
                        memory_dreamer,
                        job.agent_key,
                        model_id=model_id,
                    )
                except asyncio.CancelledError:
                    raise
                except (ServiceError, ValueError, TypeError, OSError) as err:
                    logger.warning(
                        "Post-Dot replay consolidation failed for agent=%s: %s",
                        job.agent_key,
                        err,
                    )
                dot_state["replay_slices_since_dream"] = 0
                dot_state["replay_messages_since_dream"] = 0
                await persist(status="running")

        # 2C. Natural onboarding gap-filling after replay completes.
        if not dot_state.get("onboarding_seeded"):
            await self._yield_to_interactive()
            await self._apply_post_replay_onboarding_gaps(job.agent_key)
            dot_state["onboarding_seeded"] = True

        dot_prog.status = "completed"
        dot_prog.memory_processed = dot_prog.memory_total
        if (
            int(state["category_stats"].get("dot_chat", {}).get("memories_learned", 0))
            > 0
        ):
            await self._clear_conversation_memory_snapshots(job.agent_key)
        await persist(status="running")

    @staticmethod
    def _read_group_chats_json(archive_path: Path) -> Any | None:
        with zipfile.ZipFile(archive_path, "r") as zf:
            index = ChatGptArchiveIndex.from_zipfile(zf)
            if index.group_chats_entry is None:
                return None
            return index.read_json(zf, index.group_chats_entry)

    @staticmethod
    def _resolve_dot_attachments(
        asset_refs: Sequence[str],
        asset_lookup: _AssetLookup,
        unresolved: list[str],
    ) -> list[UUID]:
        att_ids: list[UUID] = []
        for ref in asset_refs:
            resolved = asset_lookup.resolve(ref)
            if resolved is not None:
                if resolved.asset_id not in att_ids and len(att_ids) < 100:
                    att_ids.append(resolved.asset_id)
            else:
                _append_capped(unresolved, ref, MAX_UNRESOLVED_ASSETS)
        return att_ids

    async def _load_primary_conversation(
        self, agent_key: str, *, preferred_id: UUID | None = None
    ) -> Resource:
        if preferred_id is not None:
            try:
                conv, _ = await self.services.conversations.conversation(
                    agent_key, preferred_id
                )
                return conv
            except ServiceError as err:
                if err.status != 404:
                    raise
        existing = await self.services.conversations.all(
            agent_key, ResourceKind.CONVERSATION
        )
        if existing:
            return existing[0]
        return await self.services.conversations.create(
            agent_key, DEFAULT_CONVERSATION_TITLE
        )

    async def _merge_into_primary_conversation(
        self, agent_key: str, incoming: Sequence[Message]
    ) -> tuple[Resource, list[Message]]:
        """Chronologically interleave `incoming` into the agent's primary chat with optimistic retries."""
        primary = await self._load_primary_conversation(agent_key)
        for attempt in range(WRITE_ATTEMPTS):
            current, raw = await self.services.conversations.conversation(
                agent_key, primary.id
            )
            merged, added = merge_messages_chronologically(current.messages, incoming)
            if not added:
                return current, []
            payload = conversation_content(
                raw,
                messages=[m.model_dump(mode="json") for m in merged],
                expected_version=current.version,
            )
            try:
                updated_raw = await self.services.json_request(
                    "Tsuchi",
                    "PUT",
                    self.services.conversations.path(agent_key, primary.id),
                    json=payload,
                )
                return parse_conversation_resource(updated_raw), added
            except ServiceError as err:
                if err.status != 409 or attempt == WRITE_ATTEMPTS - 1:
                    raise
        return primary, []

    async def _advance_primary_memory_cursor_if_safe(
        self, agent_key: str, conversation_id: UUID, last_replayed_id: UUID
    ) -> None:
        """Advance primary chat memory cursor only if it was unset and ends at `last_replayed_id`."""
        try:
            current, _ = await self.services.conversations.conversation(
                agent_key, conversation_id
            )
            if (
                current.memory_extracted_through_message_id is None
                and current.messages
                and current.messages[-1].id == last_replayed_id
            ):
                await persist_memory_state(
                    self.services,
                    agent_key=agent_key,
                    conversation_id=conversation_id,
                    memory_extracted_through_message_id=last_replayed_id,
                    set_cursor=True,
                    require_idle=False,
                )
        except (ServiceError, AssertionError, KeyError, TypeError):
            logger.debug(
                "Skipped advancing primary memory cursor after Dot replay for agent=%s",
                agent_key,
            )

    async def _clear_conversation_memory_snapshots(self, agent_key: str) -> None:
        """Clear frozen core-memory snapshots so newly imported memories load on the next turn."""
        try:
            conversations = await self.services.conversations.all(
                agent_key, ResourceKind.CONVERSATION
            )
        except (ServiceError, AttributeError, KeyError, TypeError):
            logger.debug(
                "Skipped clearing conversation memory snapshots after import for agent=%s",
                agent_key,
            )
            return
        for conversation in conversations:
            if conversation.core_memories_snapshot is None:
                continue
            try:
                await persist_memory_state(
                    self.services,
                    agent_key=agent_key,
                    conversation_id=conversation.id,
                    core_memories_snapshot=None,
                    only_if_snapshot_unset=False,
                    set_snapshot=True,
                    require_idle=False,
                )
            except (ServiceError, AssertionError, KeyError, TypeError):
                logger.debug(
                    "Could not clear core memories snapshot for agent=%s conversation=%s",
                    agent_key,
                    conversation.id,
                )

    async def _evaluate_dot_slice_gate(
        self,
        *,
        slice_messages: Sequence[Message],
        missing_fields: Sequence[str],
        memory_queue: MemoryQueue,
    ) -> tuple[bool, bool]:
        """Evaluate fast Decisions memory & persona gates for one chronological Dot slice."""
        if not slice_messages:
            return False, False
        user_messages = [m for m in slice_messages if m.role == "user"]
        if not user_messages:
            return False, False

        excerpt = format_decision_excerpt(
            slice_messages, max_chars=DOT_REPLAY_DECISION_MAX_CHARS
        )
        decision_state = excerpt
        if missing_fields:
            prefix = f"Unfilled persona fields: {', '.join(missing_fields)}\n\nChronological conversation:\n"
            budget = max(500, DOT_REPLAY_DECISION_MAX_CHARS - len(prefix))
            decision_state = prefix + format_decision_excerpt(
                slice_messages, max_chars=budget
            )

        questions = build_decision_questions(include_persona_gate=True)
        scores = await self.inference.evaluate_decisions(decision_state, questions)

        user_chars = sum(len(m.content.strip()) for m in user_messages)
        dense_slice = (
            len(user_messages) >= DENSE_SLICE_USER_MESSAGES
            or user_chars >= DENSE_SLICE_USER_CHARS
        )
        max_mem_score = max(
            scores.get("should_save_memory", 0.0),
            scores.get("should_record_episode", 0.0),
        )
        save_memory = max_mem_score >= memory_queue.decision_threshold or (
            dense_slice and max_mem_score >= DOT_REPLAY_BORDERLINE_BYPASS_MIN_SCORE
        )
        persona_threshold = (
            PERSONA_ONBOARDING_THRESHOLD
            if missing_fields
            else DOT_PERSONA_EVOLUTION_THRESHOLD
        )
        evolve_persona = scores.get("should_update_persona", 0.0) >= persona_threshold
        return save_memory, evolve_persona

    async def _extract_dot_slice_resilient(
        self,
        *,
        agent_key: str,
        slice_messages: list[Message],
        memory_queue: MemoryQueue,
        model_id: str | None,
        warnings: list[str] | None = None,
        max_chars: int = DOT_REPLAY_MAX_CHARS,
        source_label: str = "Dot",
    ) -> tuple[ExtractionPayload, list[Message]]:
        """Run KV-cached Stage 1 extraction with non-deadlocking halving & fallback."""
        is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
        max_tokens = (
            BULK_EXTRACT_MAX_TOKENS_QWEN4
            if is_qwen4
            else BULK_EXTRACT_MAX_TOKENS_DEFAULT
        )
        current_msgs = list(slice_messages)
        reuse_prefix = True

        while True:
            slice_text = format_turn_slice(
                current_msgs,
                max_chars=max_chars,
                max_messages=len(current_msgs),
            )
            try:
                extraction = await memory_queue._extract_candidates(
                    slice_text=slice_text,
                    model_id=model_id,
                    system_prompt=BULK_IMPORT_EXTRACTION_SYSTEM_PROMPT,
                    conversation_key=BULK_EXTRACT_CONVERSATION_KEY,
                    reuse_prefix=reuse_prefix,
                    max_tokens=max_tokens,
                    reasoning_tokens=BULK_EXTRACT_REASONING_TOKENS,
                )
                return extraction, current_msgs
            except asyncio.CancelledError:
                raise
            except (ServiceError, ValidationError, ValueError, TypeError) as err:
                if isinstance(err, ServiceError) and err.status in {409, 503, 504}:
                    raise
                if len(current_msgs) > 2:
                    mid = max(2, len(current_msgs) // 2)
                    logger.info(
                        "Halving %s replay slice (%d -> %d msgs) for agent=%s after error: %s",
                        source_label,
                        len(current_msgs),
                        mid,
                        agent_key,
                        err,
                    )
                    current_msgs = current_msgs[:mid]
                    reuse_prefix = False
                    continue
                if reuse_prefix:
                    reuse_prefix = False
                    continue
                logger.warning(
                    "Skipping unparseable/failing %s replay micro-slice (%d msgs) for agent=%s: %s",
                    source_label,
                    len(current_msgs),
                    agent_key,
                    err,
                )
                if warnings is not None:
                    _append_capped(
                        warnings,
                        f"Skipped memory extraction for {len(current_msgs)} {source_label} message(s): {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                return ExtractionPayload(), current_msgs

    async def _reconcile_dot_candidates_resilient(
        self,
        *,
        agent_key: str,
        conversation_id: UUID,
        source_message_id: UUID,
        observed_at: datetime,
        candidates: Sequence[MemoryCandidate],
        memory_queue: MemoryQueue,
        model_id: str | None,
        warnings: list[str] | None = None,
    ) -> int:
        """Run KV-cached Stage 2 reconciliation with bounded retry & direct-fact fallback on 502/parse error."""
        is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
        max_tokens = (
            BULK_RECONCILE_MAX_TOKENS_QWEN4
            if is_qwen4
            else BULK_RECONCILE_MAX_TOKENS_DEFAULT
        )
        bounded = list(candidates[:MAX_EXTRACTED_MEMORIES_PER_BATCH])
        if not bounded:
            return 0
        for attempt, use_prefix in enumerate((True, False)):
            try:
                return await memory_queue._reconcile_and_apply(
                    agent_key=agent_key,
                    conversation_id=conversation_id,
                    source_message_id=source_message_id,
                    observed_at=observed_at,
                    candidates=bounded,
                    model_id=model_id,
                    conversation_key=BULK_RECONCILE_CONVERSATION_KEY,
                    reuse_prefix=use_prefix,
                    max_tokens=max_tokens,
                    reasoning_tokens=BULK_RECONCILE_REASONING_TOKENS,
                    filter_weak_archival_neighbors=True,
                )
            except asyncio.CancelledError:
                raise
            except (ServiceError, ValidationError, ValueError, TypeError) as err:
                if isinstance(err, ServiceError) and err.status in {409, 503, 504}:
                    raise
                if attempt == 0:
                    logger.info(
                        "Retrying Dot memory reconciliation without prefix cache for agent=%s after error: %s",
                        agent_key,
                        err,
                    )
                    continue
                logger.warning(
                    "Dot memory reconciliation failed for agent=%s; saving direct facts and continuing: %s",
                    agent_key,
                    err,
                )
                if warnings is not None:
                    _append_capped(
                        warnings,
                        f"Reconciliation fallback used during Dot import: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                base_path = f"/api/agents/{agent_key}/resources"
                valid_from_iso = observed_at.astimezone(UTC).isoformat()
                saved = 0
                for cand in bounded:
                    if cand.kind == "resolution":
                        continue
                    try:
                        created = await memory_queue._create_memory_record(
                            base_path,
                            cand,
                            conversation_id=conversation_id,
                            source_message_id=source_message_id,
                            valid_from_iso=valid_from_iso,
                        )
                        if created is not None:
                            saved += 1
                    except ServiceError as create_err:
                        if create_err.status in {409, 503, 504}:
                            raise
                return saved
        return 0

    async def _commit_dot_slice_result(
        self,
        *,
        agent_key: str,
        conversation_id: UUID,
        slice_messages: list[Message],
        extraction: ExtractionPayload | None,
        evolve_persona: bool,
        memory_queue: MemoryQueue,
        model_id: str | None,
        warnings: list[str] | None = None,
    ) -> tuple[int, bool]:
        """Commit one chronological Dot slice's memories, episode, and optional persona evolution."""
        if not slice_messages:
            return 0, False

        last_msg = slice_messages[-1]
        applied_count = 0
        episode_recorded = False

        if extraction is not None:
            if extraction.candidates:
                applied_count = await self._reconcile_dot_candidates_resilient(
                    agent_key=agent_key,
                    conversation_id=conversation_id,
                    source_message_id=last_msg.id,
                    observed_at=last_msg.created_at,
                    candidates=extraction.candidates,
                    memory_queue=memory_queue,
                    model_id=model_id,
                    warnings=warnings,
                )
            if extraction.episode:
                await memory_queue._record_episode(
                    agent_key=agent_key,
                    conversation_id=conversation_id,
                    source_message_id=last_msg.id,
                    observed_date=last_msg.created_at.astimezone(UTC).strftime(
                        "%Y-%m-%d"
                    ),
                    content=extraction.episode,
                    entities=extraction.episode_entities,
                    importance=extraction.episode_importance,
                )
                episode_recorded = True

        if evolve_persona:
            persona = await self.services.agent_persona(agent_key)
            current_persona_md = (
                persona.markdown
                if persona is not None and persona.markdown.strip()
                else STARTER_PERSONA_MARKDOWN
            )
            slice_text = format_turn_slice(
                slice_messages,
                max_chars=DOT_REPLAY_MAX_CHARS,
                max_messages=len(slice_messages),
            )
            try:
                new_persona_md, discovered_name = await evolve_persona_from_slice(
                    self.inference,
                    current_persona_markdown=current_persona_md,
                    slice_text=slice_text,
                    model_id=model_id,
                )
            except asyncio.CancelledError:
                raise
            except ServiceError as err:
                if err.status in {409, 503, 504}:
                    raise
                new_persona_md, discovered_name = None, None
            except (ValueError, TypeError, ValidationError):
                new_persona_md, discovered_name = None, None

            if new_persona_md and (
                persona is None or new_persona_md.strip() != persona.markdown.strip()
            ):
                await self._save_persona_with_retry(
                    agent_key, new_persona_md.strip(), current_persona=persona
                )
            if discovered_name:
                await self._maybe_rename_default_agent(agent_key, discovered_name)

        return applied_count, episode_recorded

    async def _replay_dot_slice(
        self,
        *,
        agent_key: str,
        conversation_id: UUID,
        slice_messages: list[Message],
        memory_queue: MemoryQueue,
        model_id: str | None,
    ) -> tuple[int, bool, int]:
        """Replay one chronological Dot Chat slice through Memory v2 and progressive persona evolution."""
        if not slice_messages:
            return 0, False, 0

        persona = await self.services.agent_persona(agent_key)
        current_persona_md = (
            persona.markdown
            if persona is not None and persona.markdown.strip()
            else STARTER_PERSONA_MARKDOWN
        )
        missing_fields = inspect_persona_gaps(current_persona_md)
        save_memory, evolve_persona = await self._evaluate_dot_slice_gate(
            slice_messages=slice_messages,
            missing_fields=missing_fields,
            memory_queue=memory_queue,
        )
        extraction: ExtractionPayload | None = None
        effective_msgs = slice_messages
        if save_memory:
            extraction, effective_msgs = await self._extract_dot_slice_resilient(
                agent_key=agent_key,
                slice_messages=slice_messages,
                memory_queue=memory_queue,
                model_id=model_id,
            )
        applied_count, episode_recorded = await self._commit_dot_slice_result(
            agent_key=agent_key,
            conversation_id=conversation_id,
            slice_messages=effective_msgs,
            extraction=extraction,
            evolve_persona=evolve_persona,
            memory_queue=memory_queue,
            model_id=model_id,
        )
        return applied_count, episode_recorded, len(effective_msgs)

    async def _save_persona_with_retry(
        self,
        agent_key: str,
        markdown: str,
        *,
        current_persona: Resource | None = None,
    ) -> None:
        persona = current_persona
        for attempt in range(3):
            if attempt > 0 or persona is None:
                persona = await self.services.agent_persona(agent_key)
            if persona is not None and persona.markdown.strip() == markdown.strip():
                return
            try:
                await self.services.save_agent_persona(
                    agent_key,
                    markdown=markdown,
                    expected_version=persona.version if persona is not None else None,
                )
                return
            except ServiceError as err:
                if err.status != 409 or attempt == 2:
                    raise

    async def _maybe_rename_default_agent(
        self, agent_key: str, discovered_name: str
    ) -> None:
        if not hasattr(self.services, "agent") or not hasattr(
            self.services, "rename_agent"
        ):
            return
        try:
            agent = await self.services.agent(agent_key)
            if agent.name.strip() == DEFAULT_AGENT_NAME:
                await self.services.rename_agent(
                    agent_key, name=discovered_name, expected_name=agent.name
                )
        except (ServiceError, AttributeError, ValueError):
            pass

    async def _apply_post_replay_onboarding_gaps(self, agent_key: str) -> list[str]:
        """Inspect persona after Dot replay and seed gentle gap-filling onboarding if needed."""
        persona = await self.services.agent_persona(agent_key)
        current_md = persona.markdown if persona is not None else None
        updated_md, missing = seed_persona_gap_onboarding(current_md)
        if persona is None or updated_md.strip() != persona.markdown.strip():
            await self._save_persona_with_retry(
                agent_key, updated_md, current_persona=persona
            )
        return missing

    # ── Phase 3: Full-Corpus Memory v2 Learning (Regular Chat, Space, Sites) ─

    async def _evaluate_regular_chat_slice_gate(
        self,
        *,
        slice_messages: Sequence[Message],
        memory_queue: MemoryQueue,
    ) -> bool:
        """Evaluate fast Decisions gate for a Regular Chat slice (never touches persona)."""
        if not slice_messages:
            return False
        if not any(m.role == "user" for m in slice_messages):
            return False
        excerpt = format_decision_excerpt(
            slice_messages, max_chars=DOT_REPLAY_DECISION_MAX_CHARS
        )
        questions = build_decision_questions(include_persona_gate=False)
        scores = await self.inference.evaluate_decisions(excerpt, questions)
        max_mem_score = max(
            scores.get("should_save_memory", 0.0),
            scores.get("should_record_episode", 0.0),
        )
        return max_mem_score >= memory_queue.decision_threshold

    async def _should_learn_space_document(self, doc_text: str) -> bool:
        """Run a fast single-question Decisions gate before extracting from a Space page."""
        excerpt = format_document_decision_excerpt(
            doc_text, max_chars=SPACE_DECISION_EXCERPT_CHARS
        )
        questions = [
            {
                "key": "should_save_memory",
                "type": "Noul",
                "prompt": (
                    "Does this saved document contain durable personal facts, preferences, "
                    "relationships, active project goals, or reference knowledge worth saving "
                    "to long-term memory (not just ephemeral drafts, raw logs, or boilerplate)?"
                ),
            }
        ]
        try:
            scores = await self.inference.evaluate_decisions(excerpt, questions)
        except asyncio.CancelledError:
            raise
        except ServiceError as err:
            if err.status in {409, 503, 504}:
                raise
            logger.debug(
                "Space Decisions gate unavailable (%s); falling back to extraction.",
                err,
            )
            return True
        except (ValueError, TypeError, KeyError):
            return True
        return scores.get("should_save_memory", 0.0) >= SPACE_DECISION_THRESHOLD

    async def _extract_space_bundle_resilient(
        self,
        *,
        bundle: Sequence[tuple[UUID, str, datetime, str]],
        model_id: str | None,
        warnings: list[str],
    ) -> list[tuple[UUID, datetime, ExtractionPayload]]:
        """Extract memories from a packed 1..4 Space doc bundle, falling back per-doc on error."""
        if not bundle:
            return []
        doc_text = format_packed_space_documents(bundle)
        try:
            extraction = await self._extract_document_payload(
                system_prompt=DOCUMENT_MEMORY_EXTRACTION_PROMPT,
                document_text=doc_text,
                model_id=model_id,
                conversation_key=BULK_DOC_CONVERSATION_KEY,
                reuse_prefix=True,
            )
            latest_obs = max(item[2] for item in bundle)
            return [(bundle[0][0], latest_obs, extraction)]
        except asyncio.CancelledError:
            raise
        except (ServiceError, ValidationError, ValueError, TypeError) as err:
            if isinstance(err, ServiceError) and err.status in {409, 503, 504}:
                raise
            if len(bundle) == 1:
                try:
                    extraction = await self._extract_document_payload(
                        system_prompt=DOCUMENT_MEMORY_EXTRACTION_PROMPT,
                        document_text=doc_text,
                        model_id=model_id,
                        conversation_key=BULK_DOC_CONVERSATION_KEY,
                        reuse_prefix=False,
                    )
                    return [(bundle[0][0], bundle[0][2], extraction)]
                except asyncio.CancelledError:
                    raise
                except (ServiceError, ValidationError, ValueError, TypeError) as err2:
                    if isinstance(err2, ServiceError) and err2.status in {
                        409,
                        503,
                        504,
                    }:
                        raise
                    _append_capped(
                        warnings,
                        f"Skipped memory learning for Space item {bundle[0][0]}: {err2}",
                        MAX_SUMMARY_WARNINGS,
                    )
                    return []

            logger.info(
                "Packed Space extraction (%d docs) failed (%s); falling back to single-doc extraction",
                len(bundle),
                err,
            )
            results: list[tuple[UUID, datetime, ExtractionPayload]] = []
            for item in bundle:
                await self._yield_to_interactive()
                results.extend(
                    await self._extract_space_bundle_resilient(
                        bundle=[item],
                        model_id=model_id,
                        warnings=warnings,
                    )
                )
            return results

    async def _learn_regular_chats(
        self,
        *,
        agent_key: str,
        state: dict[str, Any],
        progress: ChatGptImportProgress,
        memory_queue: MemoryQueue,
        model_id: str | None,
        persist: Callable[..., Awaitable[ChatGptImportJob]],
    ) -> None:
        pending_ids: list[str] = list(state.get("pending_memory_regular_chat") or [])
        learned_ids: list[str] = list(state.get("learned_regular_chat_ids") or [])
        learned_set = set(learned_ids)
        rc_prog = progress.categories["regular_chat"]
        rc_stats = state["category_stats"]["regular_chat"]
        rc_prog.memory_total = len(pending_ids)
        rc_prog.memory_processed = len(learned_set & set(pending_ids))

        if not pending_ids:
            rc_prog.status = "completed"
            await persist(status="running")
            return

        progress.phase = "learning_regular_chat"
        progress.current_category = "regular_chat"
        progress.message = "Learning memories from your imported chats…"
        kadan_api_url = resolve_kadan_api_url(self.services)

        while True:
            # Collect up to REGULAR_CHAT_WAVE_SIZE slices across upcoming threads so
            # Decisions, KV-cached Extracts, and KV-cached Reconciles run in grouped phases.
            wave_slices: list[dict[str, Any]] = []
            completed_without_slices = False

            for raw_tid in pending_ids:
                if raw_tid in learned_set:
                    continue
                if len(wave_slices) >= REGULAR_CHAT_WAVE_SIZE:
                    break
                try:
                    thread_id = UUID(raw_tid)
                except ValueError:
                    learned_set.add(raw_tid)
                    learned_ids.append(raw_tid)
                    completed_without_slices = True
                    continue

                try:
                    thread = await self.services.regular_chat.get_thread(
                        agent_key, thread_id
                    )
                    page = await self.services.regular_chat.list_messages(
                        agent_key,
                        thread_id,
                        after_seq=thread.memory_cursor_seq,
                        limit=500,
                    )
                except asyncio.CancelledError:
                    raise
                except ServiceError as err:
                    if err.status in {409, 503, 504}:
                        raise
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory learning for chat {raw_tid}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                    learned_set.add(raw_tid)
                    learned_ids.append(raw_tid)
                    completed_without_slices = True
                    continue

                thread = page.thread
                if not page.messages:
                    learned_set.add(raw_tid)
                    learned_ids.append(raw_tid)
                    completed_without_slices = True
                    continue

                converted = [to_memory_message(item) for item in page.messages]
                seq_by_id = {item.id: item.seq for item in page.messages}
                offset = 0
                while (
                    offset < len(converted)
                    and len(wave_slices) < REGULAR_CHAT_WAVE_SIZE
                ):
                    slice_msgs = select_turn_slice(
                        converted[offset:],
                        max_messages=REGULAR_CHAT_IMPORT_MAX_MESSAGES,
                        max_chars=REGULAR_CHAT_IMPORT_MAX_CHARS,
                    )
                    if not slice_msgs:
                        break
                    offset += len(slice_msgs)
                    completes_thread = offset >= len(converted) and not page.has_more
                    wave_slices.append(
                        {
                            "raw_tid": raw_tid,
                            "thread_id": thread_id,
                            "thread_version": thread.version,
                            "slice_messages": slice_msgs,
                            "seq_by_id": seq_by_id,
                            "completes_thread": completes_thread,
                            "save_memory": False,
                            "extraction": None,
                            "effective_msgs": slice_msgs,
                            "dropped": False,
                        }
                    )

            if not wave_slices:
                if completed_without_slices:
                    state["learned_regular_chat_ids"] = learned_ids
                    rc_prog.memory_processed = len(learned_set & set(pending_ids))
                    rc_prog.detail = f"Learned from {rc_prog.memory_processed:,} of {rc_prog.memory_total:,} chats"
                    await persist(status="running")
                break

            # Phase A: Decisions gate sweep across the wave (never touches persona).
            for entry in wave_slices:
                await self._yield_to_interactive()
                try:
                    entry["save_memory"] = await self._evaluate_regular_chat_slice_gate(
                        slice_messages=entry["slice_messages"],
                        memory_queue=memory_queue,
                    )
                except asyncio.CancelledError:
                    raise
                except ServiceError as err:
                    if err.status in {409, 503, 504}:
                        raise
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory learning for chat {entry['raw_tid']}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                    entry["dropped"] = True
                    if entry["raw_tid"] not in learned_set:
                        learned_set.add(entry["raw_tid"])
                        learned_ids.append(entry["raw_tid"])

            # Phase B: Back-to-back KV-cached Stage 1 extractions (hot BULK_EXTRACT prefix).
            halved_threads: set[UUID] = set()
            for entry in wave_slices:
                if entry["dropped"]:
                    continue
                if entry["thread_id"] in halved_threads:
                    entry["dropped"] = True
                    continue
                if not entry["save_memory"]:
                    continue
                await self._yield_to_interactive()
                extraction, effective_msgs = await self._extract_dot_slice_resilient(
                    agent_key=agent_key,
                    slice_messages=entry["slice_messages"],
                    memory_queue=memory_queue,
                    model_id=model_id,
                    warnings=state["warnings"],
                    max_chars=REGULAR_CHAT_IMPORT_MAX_CHARS,
                    source_label=f"Regular Chat {entry['raw_tid']}",
                )
                entry["extraction"] = extraction
                entry["effective_msgs"] = effective_msgs
                if len(effective_msgs) < len(entry["slice_messages"]):
                    halved_threads.add(entry["thread_id"])
                    entry["completes_thread"] = False

            # Phase C: Back-to-back KV-cached Stage 2 reconciliations + monotonic cursor commits.
            thread_versions: dict[UUID, int] = {}
            failed_threads: set[UUID] = set()
            for entry in wave_slices:
                if entry["dropped"] or entry["thread_id"] in failed_threads:
                    continue
                await self._yield_to_interactive()
                tid = entry["thread_id"]
                raw_tid = entry["raw_tid"]
                effective_msgs: list[Message] = entry["effective_msgs"]
                extraction: ExtractionPayload | None = entry["extraction"]
                try:
                    applied = 0
                    episode_added = 0
                    if extraction is not None and effective_msgs:
                        last_msg = effective_msgs[-1]
                        if extraction.candidates:
                            applied = await self._reconcile_dot_candidates_resilient(
                                agent_key=agent_key,
                                conversation_id=tid,
                                source_message_id=last_msg.id,
                                observed_at=last_msg.created_at,
                                candidates=extraction.candidates,
                                memory_queue=memory_queue,
                                model_id=model_id,
                                warnings=state["warnings"],
                            )
                        if extraction.episode:
                            await memory_queue._record_episode(
                                agent_key=agent_key,
                                conversation_id=tid,
                                source_message_id=last_msg.id,
                                observed_date=last_msg.created_at.astimezone(
                                    UTC
                                ).strftime("%Y-%m-%d"),
                                content=extraction.episode,
                                entities=extraction.episode_entities,
                                importance=extraction.episode_importance,
                            )
                            episode_added = 1

                    if effective_msgs:
                        last_msg = effective_msgs[-1]
                        expected_ver = thread_versions.get(tid, entry["thread_version"])
                        updated_thread = await advance_thread_memory_cursor(
                            self.services,
                            agent_key,
                            tid,
                            target_message_id=last_msg.id,
                            target_seq=entry["seq_by_id"][last_msg.id],
                            expected_version=expected_ver,
                            kadan_api_url=kadan_api_url,
                        )
                        thread_versions[tid] = updated_thread.version

                    rc_stats["memories_learned"] = (
                        int(rc_stats.get("memories_learned", 0))
                        + applied
                        + episode_added
                    )
                    if entry["completes_thread"] and raw_tid not in learned_set:
                        learned_set.add(raw_tid)
                        learned_ids.append(raw_tid)
                except asyncio.CancelledError:
                    raise
                except ServiceError as err:
                    if err.status in {409, 503, 504}:
                        raise
                    failed_threads.add(tid)
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory learning for chat {raw_tid}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                    if raw_tid not in learned_set:
                        learned_set.add(raw_tid)
                        learned_ids.append(raw_tid)
                except (ValidationError, ValueError, TypeError) as err:
                    failed_threads.add(tid)
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory learning for chat {raw_tid}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                    if raw_tid not in learned_set:
                        learned_set.add(raw_tid)
                        learned_ids.append(raw_tid)

            state["learned_regular_chat_ids"] = learned_ids
            rc_prog.memory_processed = len(learned_set & set(pending_ids))
            rc_prog.detail = f"Learned from {rc_prog.memory_processed:,} of {rc_prog.memory_total:,} chats"
            await persist(status="running")

        rc_prog.status = "completed"
        await persist(status="running")

    async def _extract_document_payload(
        self,
        *,
        system_prompt: str,
        document_text: str,
        model_id: str | None,
        conversation_key: str | None = BULK_DOC_CONVERSATION_KEY,
        reuse_prefix: bool = True,
    ) -> ExtractionPayload:
        is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
        raw = await self.inference.complete_text(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=document_text),
            ],
            model_id,
            conversation_key=conversation_key if reuse_prefix else None,
            priority="background",
            reuse_prefix=reuse_prefix,
            max_tokens=(
                BULK_DOC_MAX_TOKENS_QWEN4 if is_qwen4 else BULK_DOC_MAX_TOKENS_DEFAULT
            ),
            reasoning_tokens=BULK_DOC_REASONING_TOKENS,
            reasoning_effort="low",
        )
        return parse_extraction_json(raw)

    async def _learn_space_items(
        self,
        *,
        agent_key: str,
        state: dict[str, Any],
        progress: ChatGptImportProgress,
        memory_queue: MemoryQueue,
        model_id: str | None,
        persist: Callable[..., Awaitable[ChatGptImportJob]],
    ) -> None:
        pending_ids: list[str] = list(state.get("pending_memory_space_ids") or [])
        learned_ids: list[str] = list(state.get("learned_space_ids") or [])
        learned_set = set(learned_ids)
        sp_prog = progress.categories["spaces_pages"]
        sp_stats = state["category_stats"]["spaces_pages"]
        sp_prog.memory_total = len(pending_ids)
        sp_prog.memory_processed = len(learned_set & set(pending_ids))

        if not pending_ids:
            sp_prog.status = "completed"
            await persist(status="running")
            return

        progress.phase = "learning_spaces_pages"
        progress.current_category = "spaces_pages"
        progress.message = "Learning from your imported Space pages and slides…"

        remaining_ids = [sid for sid in pending_ids if sid not in learned_set]
        for wave_start in range(0, len(remaining_ids), self.space_wave_size):
            wave_ids = remaining_ids[wave_start : wave_start + self.space_wave_size]

            # Phase A: Load Space items and run fast Decisions gate across the wave.
            passing_chunks: list[tuple[UUID, str, datetime, str]] = []
            for raw_sid in wave_ids:
                try:
                    item_id = UUID(raw_sid)
                except ValueError:
                    continue
                await self._yield_to_interactive()
                try:
                    found = await self.services.space.find(agent_key, item_id)
                    resource = found[0] if isinstance(found, tuple) else None
                    if resource is None or resource.kind not in {
                        ResourceKind.SPACE,
                        ResourceKind.DECK,
                    }:
                        continue
                    doc_text = format_space_resource_for_memory(resource)
                    if len(doc_text) < MIN_DOCUMENT_LEARN_CHARS:
                        continue
                    if not await self._should_learn_space_document(doc_text):
                        continue
                    observed_at = resource.updated_at or datetime.now(UTC)
                    for chunk in chunk_document_text(doc_text):
                        passing_chunks.append(
                            (resource.id, resource.title, observed_at, chunk)
                        )
                except asyncio.CancelledError:
                    raise
                except ServiceError as err:
                    if err.status in {409, 503, 504}:
                        raise
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory learning for Space item {raw_sid}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                except (ValidationError, ValueError, TypeError) as err:
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory learning for Space item {raw_sid}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )

            # Phase B: Pack short chunks and run back-to-back KV-cached Stage 1 extractions.
            bundles = pack_space_document_chunks(
                passing_chunks,
                max_chars=SPACE_PACK_MAX_CHARS,
                max_docs=SPACE_PACK_MAX_DOCS,
            )
            extracted_results: list[tuple[UUID, datetime, ExtractionPayload]] = []
            for bundle in bundles:
                await self._yield_to_interactive()
                extracted_results.extend(
                    await self._extract_space_bundle_resilient(
                        bundle=bundle,
                        model_id=model_id,
                        warnings=state["warnings"],
                    )
                )

            # Phase C: Back-to-back KV-cached Stage 2 reconciliations & episode logging.
            for resource_id, observed_at, extraction in extracted_results:
                await self._yield_to_interactive()
                try:
                    applied = 0
                    if extraction.candidates:
                        applied = await self._reconcile_dot_candidates_resilient(
                            agent_key=agent_key,
                            conversation_id=resource_id,
                            source_message_id=resource_id,
                            observed_at=observed_at,
                            candidates=extraction.candidates,
                            memory_queue=memory_queue,
                            model_id=model_id,
                            warnings=state["warnings"],
                        )
                    episode_added = 0
                    if extraction.episode:
                        await memory_queue._record_episode(
                            agent_key=agent_key,
                            conversation_id=resource_id,
                            source_message_id=resource_id,
                            observed_date=observed_at.astimezone(UTC).strftime(
                                "%Y-%m-%d"
                            ),
                            content=extraction.episode,
                            entities=extraction.episode_entities,
                            importance=extraction.episode_importance,
                        )
                        episode_added = 1
                    sp_stats["memories_learned"] = (
                        int(sp_stats.get("memories_learned", 0))
                        + applied
                        + episode_added
                    )
                except asyncio.CancelledError:
                    raise
                except ServiceError as err:
                    if err.status in {409, 503, 504}:
                        raise
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory reconciliation for Space item {resource_id}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                except (ValidationError, ValueError, TypeError) as err:
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory reconciliation for Space item {resource_id}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )

            for raw_sid in wave_ids:
                if raw_sid not in learned_set:
                    learned_set.add(raw_sid)
                    learned_ids.append(raw_sid)
            state["learned_space_ids"] = learned_ids
            sp_prog.memory_processed = len(learned_set & set(pending_ids))
            sp_prog.detail = f"Learned from {sp_prog.memory_processed:,} of {sp_prog.memory_total:,} Space items"
            await persist(status="running")

        sp_prog.status = "completed"
        await persist(status="running")

    async def _learn_sites(
        self,
        *,
        agent_key: str,
        state: dict[str, Any],
        progress: ChatGptImportProgress,
        memory_queue: MemoryQueue,
        model_id: str | None,
        persist: Callable[..., Awaitable[ChatGptImportJob]],
    ) -> None:
        pending_ids: list[str] = list(state.get("pending_memory_site_ids") or [])
        learned_ids: list[str] = list(state.get("learned_site_ids") or [])
        learned_set = set(learned_ids)
        site_prog = progress.categories["sites"]
        site_stats = state["category_stats"]["sites"]
        site_prog.memory_total = len(pending_ids)
        site_prog.memory_processed = len(learned_set & set(pending_ids))

        if not pending_ids:
            site_prog.status = "completed"
            await persist(status="running")
            return

        progress.phase = "learning_sites"
        progress.current_category = "sites"
        progress.message = "Summarizing your imported Sites…"

        remaining_ids = [sid for sid in pending_ids if sid not in learned_set]
        for wave_start in range(0, len(remaining_ids), SITE_WAVE_SIZE):
            wave_ids = remaining_ids[wave_start : wave_start + SITE_WAVE_SIZE]

            # Phase B: Extract all site summaries back-to-back with warm site prompt KV cache.
            extracted_sites: list[
                tuple[UUID, datetime, list[MemoryCandidate], ExtractionPayload]
            ] = []
            for raw_site_id in wave_ids:
                try:
                    site_id = UUID(raw_site_id)
                except ValueError:
                    continue
                await self._yield_to_interactive()
                try:
                    site = await self.services.sites.get_site(
                        site_id, agent_key=agent_key
                    )
                    try:
                        files = await self.services.sites.list_current_files(
                            site_id, agent_key=agent_key
                        )
                    except ServiceError:
                        files = []

                    previews = await self._read_site_previews(agent_key, site, files)
                    dossier = format_site_for_memory(site, files, previews)
                    extraction = await self._extract_document_payload(
                        system_prompt=SITE_MEMORY_EXTRACTION_PROMPT,
                        document_text=dossier[:DOCUMENT_CHUNK_CHARS],
                        model_id=model_id,
                        conversation_key=BULK_SITE_CONVERSATION_KEY,
                        reuse_prefix=True,
                    )
                    observed_at = site.updated_at or datetime.now(UTC)
                    entry_file = _site_entry_file(site)
                    candidates = list(extraction.candidates[:2])
                    if not candidates:
                        desc_bit = (
                            f" {site.description.strip()[:120]}"
                            if site.description.strip()
                            else ""
                        )
                        file_bit = (
                            f" Contains {len(files)} file(s), entry `{entry_file}`."
                            if files
                            else f" Entry `{entry_file}`."
                        )
                        candidates = [
                            MemoryCandidate(
                                kind="fact",
                                memory_type="project",
                                profile_slot=None,
                                title=f"Site: {site.title}",
                                markdown=(
                                    f"Imported Site '{site.title}' (slug `{site.slug}`).{desc_bit}{file_bit}"
                                )[:220],
                                entities=[site.title, site.slug],
                                cues=[
                                    f"{site.title} site",
                                    f"{site.slug} website",
                                    "imported site",
                                ],
                                tags=["site", "chatgpt-import"],
                                confidence=0.82,
                            )
                        ]
                    extracted_sites.append(
                        (site.id, observed_at, candidates, extraction)
                    )
                except asyncio.CancelledError:
                    raise
                except ServiceError as err:
                    if err.status in {409, 503, 504}:
                        raise
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory summary for Site {raw_site_id}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                except (ValidationError, ValueError, TypeError) as err:
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory summary for Site {raw_site_id}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )

            # Phase C: Reconcile all site memories back-to-back under warm reconcile KV cache.
            for site_id, observed_at, candidates, extraction in extracted_sites:
                await self._yield_to_interactive()
                try:
                    applied = await self._reconcile_dot_candidates_resilient(
                        agent_key=agent_key,
                        conversation_id=site_id,
                        source_message_id=site_id,
                        observed_at=observed_at,
                        candidates=candidates,
                        memory_queue=memory_queue,
                        model_id=model_id,
                        warnings=state["warnings"],
                    )
                    episode_added = 0
                    if extraction.episode:
                        await memory_queue._record_episode(
                            agent_key=agent_key,
                            conversation_id=site_id,
                            source_message_id=site_id,
                            observed_date=observed_at.astimezone(UTC).strftime(
                                "%Y-%m-%d"
                            ),
                            content=extraction.episode,
                            entities=extraction.episode_entities,
                            importance=extraction.episode_importance,
                        )
                        episode_added = 1
                    site_stats["memories_learned"] = (
                        int(site_stats.get("memories_learned", 0))
                        + applied
                        + episode_added
                    )
                except asyncio.CancelledError:
                    raise
                except ServiceError as err:
                    if err.status in {409, 503, 504}:
                        raise
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory summary for Site {site_id}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )
                except (ValidationError, ValueError, TypeError) as err:
                    _append_capped(
                        state["warnings"],
                        f"Skipped memory summary for Site {site_id}: {err}",
                        MAX_SUMMARY_WARNINGS,
                    )

            for raw_site_id in wave_ids:
                if raw_site_id not in learned_set:
                    learned_set.add(raw_site_id)
                    learned_ids.append(raw_site_id)
            state["learned_site_ids"] = learned_ids
            site_prog.memory_processed = len(learned_set & set(pending_ids))
            site_prog.detail = f"Summarized {site_prog.memory_processed:,} of {site_prog.memory_total:,} Sites"
            await persist(status="running")

        site_prog.status = "completed"
        await persist(status="running")

    async def _read_site_previews(
        self,
        agent_key: str,
        site: Site,
        files: Sequence[SiteFileEntry],
    ) -> dict[str, str]:
        """Best-effort read of the entry file and up to 2 small readable files for Site summarization."""
        ordered_paths: list[str] = []
        entry_file = _site_entry_file(site)
        if entry_file:
            ordered_paths.append(entry_file)
        for entry in files:
            if entry.path in ordered_paths:
                continue
            _, ext = posixpath.splitext(entry.path.lower())
            if ext in _SITE_READABLE_EXTS:
                ordered_paths.append(entry.path)
            if len(ordered_paths) >= MAX_SITE_PREVIEW_FILES:
                break

        previews: dict[str, str] = {}
        for rel_path in ordered_paths[:MAX_SITE_PREVIEW_FILES]:
            try:
                raw_bytes, _ = await self.services.sites.read_file(
                    site.id, rel_path, agent_key=agent_key
                )
            except (ServiceError, ValueError, OSError):
                continue
            text = raw_bytes.decode("utf-8", errors="replace")
            _, ext = posixpath.splitext(rel_path.lower())
            if ext in {".html", ".htm"}:
                text = _strip_html_for_summary(text)
            else:
                text = " ".join(text.split()).strip()
            if text:
                previews[rel_path] = text[:MAX_SITE_FILE_PREVIEW_CHARS]
        return previews

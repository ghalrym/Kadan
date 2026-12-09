"""3-tier KV-cache-safe memory context: Working Profile, Episodic Timeline, and Hybrid Tail Recall."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID

from .config import ServiceError
from .pydantic_models.resources import (
    MemoryObservation,
    MemoryRecallResponse,
    ProfileSlot,
    Resource,
    ResourceKind,
)

if TYPE_CHECKING:
    from .services import LocalServices

CORE_MEMORIES_TAG = "core"
CORE_MEMORIES_FALLBACK_LIMIT = 5
CORE_MEMORIES_MAX_ENTRIES = 18
CORE_MEMORIES_MAX_CHARS = 3600
OBSERVATIONS_MAX_ENTRIES = 12
OBSERVATIONS_MAX_CHARS = 1800
RECALL_MIN_LEXICAL_OR_ENTITY_SCORE = 0.032
RECALL_MIN_SEMANTIC_ONLY_SCORE = 0.055

PROFILE_SLOT_ORDER: tuple[ProfileSlot, ...] = (
    "identity",
    "preferences",
    "corrections",
    "projects",
)
PROFILE_SLOT_LABELS: dict[ProfileSlot, str] = {
    "identity": "Identity & People",
    "preferences": "Standing Preferences",
    "corrections": "Rules & Guardrails",
    "projects": "Active Projects & Setup",
}
PROFILE_SLOT_CAPS: dict[ProfileSlot, int] = {
    "identity": 4,
    "preferences": 5,
    "corrections": 4,
    "projects": 5,
}
PROFILE_SLOT_CHAR_BUDGETS: dict[ProfileSlot, int] = {
    "identity": 800,
    "preferences": 1000,
    "corrections": 800,
    "projects": 1000,
}

CORE_MEMORIES_HEADER = (
    "Core memories (automatically loaded for this conversation; "
    "stay aware of these facts naturally without repeating them mechanically):\n"
)
OBSERVATIONS_HEADER = (
    "Recent episodic timeline (dated events across recent sessions):\n"
)

RECALL_MAX_ENTRIES = 6
RECALL_MAX_CHARS = 2200
RECALL_MAX_SEARCH_TERMS = 8
RECALL_PER_TERM_LIMIT = 10

_STOP_WORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "also",
        "always",
        "and",
        "another",
        "any",
        "anything",
        "are",
        "around",
        "back",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "can",
        "cannot",
        "come",
        "could",
        "did",
        "didn",
        "does",
        "doesn",
        "doing",
        "done",
        "don",
        "dont",
        "down",
        "each",
        "else",
        "even",
        "ever",
        "every",
        "few",
        "for",
        "from",
        "get",
        "give",
        "going",
        "good",
        "got",
        "great",
        "had",
        "has",
        "have",
        "hello",
        "help",
        "her",
        "here",
        "hers",
        "hey",
        "him",
        "his",
        "how",
        "into",
        "its",
        "just",
        "keep",
        "know",
        "last",
        "let",
        "like",
        "little",
        "look",
        "make",
        "many",
        "may",
        "maybe",
        "more",
        "most",
        "much",
        "must",
        "need",
        "never",
        "new",
        "next",
        "nice",
        "not",
        "now",
        "off",
        "okay",
        "one",
        "only",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "please",
        "really",
        "right",
        "said",
        "same",
        "say",
        "see",
        "she",
        "should",
        "some",
        "something",
        "still",
        "such",
        "sure",
        "take",
        "tell",
        "than",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "through",
        "time",
        "today",
        "too",
        "try",
        "two",
        "under",
        "until",
        "use",
        "using",
        "very",
        "want",
        "was",
        "way",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "without",
        "work",
        "would",
        "yeah",
        "yep",
        "yes",
        "yesterday",
        "yet",
        "yo",
        "you",
        "youd",
        "youll",
        "your",
        "youre",
        "yours",
        "yourself",
        "youve",
        "allright",
        "alright",
        "afternoon",
        "although",
        "aren",
        "arent",
        "awesome",
        "bye",
        "cant",
        "cool",
        "couldn",
        "couldnt",
        "day",
        "days",
        "didnt",
        "doesnt",
        "early",
        "evening",
        "feel",
        "feeling",
        "feels",
        "fine",
        "glad",
        "goodbye",
        "hadn",
        "hadnt",
        "haha",
        "hahaha",
        "hasn",
        "hasnt",
        "haven",
        "havent",
        "hehe",
        "heres",
        "hmm",
        "hope",
        "isn",
        "isnt",
        "ive",
        "late",
        "lmao",
        "lol",
        "long",
        "morning",
        "nah",
        "night",
        "nope",
        "nothing",
        "pretty",
        "shouldn",
        "shouldnt",
        "sorry",
        "sound",
        "sounds",
        "sup",
        "thats",
        "theres",
        "though",
        "tomorrow",
        "tonight",
        "used",
        "wasn",
        "wasnt",
        "welcome",
        "weren",
        "werent",
        "whats",
        "whos",
        "won",
        "wont",
        "wouldn",
        "wouldnt",
    }
)

_CONTRACTION_SUFFIX_RE = re.compile(
    r"(?:n't|'(?:re|ve|ll|d|m|s))$", flags=re.IGNORECASE
)


def is_active_memory(resource: Resource) -> bool:
    return (
        resource.kind == ResourceKind.MEMORY
        and resource.deleted_at is None
        and resource.valid_until is None
    )


def has_core_tag(resource: Resource) -> bool:
    return any(tag.strip().lower() == CORE_MEMORIES_TAG for tag in resource.tags)


def is_core_memory(resource: Resource) -> bool:
    return resource.profile_slot is not None or has_core_tag(resource)


def resolve_profile_slot(resource: Resource) -> ProfileSlot | None:
    """Resolve the Tier 1 Working Profile slot for a core/profile memory."""
    if resource.profile_slot is not None:
        return resource.profile_slot
    if not has_core_tag(resource):
        return None
    mapping: dict[str, ProfileSlot] = {
        "identity": "identity",
        "person": "identity",
        "preference": "preferences",
        "correction": "corrections",
        "project": "projects",
    }
    if resource.memory_type in mapping:
        return mapping[resource.memory_type]
    # Infer slot from tags/title for legacy untyped 'core' memories.
    hay = " ".join([resource.title, *resource.tags]).casefold()
    if any(w in hay for w in ("rule", "guardrail", "never", "correction", "don't")):
        return "corrections"
    if any(w in hay for w in ("project", "server", "setup", "workstation", "plan")):
        return "projects"
    if any(
        w in hay for w in ("prefer", "style", "routine", "schedule", "coffee", "diet")
    ):
        return "preferences"
    return "identity"


def _memory_sort_key(resource: Resource) -> tuple:
    return (
        0 if resource.pinned else 1,
        -round(resource.confidence, 2),
        -resource.recall_count,
        -resource.updated_at.timestamp(),
        resource.title.casefold(),
        str(resource.id),
    )


def select_core_memories(
    memories: Sequence[Resource],
    *,
    max_entries: int = CORE_MEMORIES_MAX_ENTRIES,
) -> list[Resource]:
    """Select active Tier 1 Working Profile memories using per-slot budgets (or <=5 fallback)."""
    active = [item for item in memories if is_active_memory(item)]
    if not active:
        return []
    slotted: dict[ProfileSlot, list[Resource]] = {
        slot: [] for slot in PROFILE_SLOT_ORDER
    }
    any_profile = False
    for item in active:
        slot = resolve_profile_slot(item)
        if slot is not None:
            slotted[slot].append(item)
            any_profile = True
    if any_profile:
        chosen: list[Resource] = []
        for slot in PROFILE_SLOT_ORDER:
            items = sorted(slotted[slot], key=_memory_sort_key)
            chosen.extend(items[: PROFILE_SLOT_CAPS[slot]])
        return chosen[:max_entries]
    if len(active) <= CORE_MEMORIES_FALLBACK_LIMIT:
        chosen = sorted(active, key=_memory_sort_key)
        return chosen[: min(max_entries, CORE_MEMORIES_FALLBACK_LIMIT)]
    return []


def _collapse_body(text: str, max_len: int = 320) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max(1, max_len - 1)].rstrip() + "…"


def format_core_memories(
    memories: Sequence[Resource],
    *,
    max_chars: int = CORE_MEMORIES_MAX_CHARS,
    max_entries: int = CORE_MEMORIES_MAX_ENTRIES,
) -> str:
    """Format Tier 1 Working Profile memories grouped cleanly by slot within max_chars."""
    selected = select_core_memories(memories, max_entries=max_entries)
    if not selected or max_chars <= len(CORE_MEMORIES_HEADER) + 16:
        return ""

    # Group by slot when any memory has explicit profile/core metadata; flat list for small untagged fallback.
    use_groups = any(resolve_profile_slot(item) is not None for item in selected)
    lines: list[str] = []
    used = len(CORE_MEMORIES_HEADER)

    def append_entry(memory: Resource, slot_remaining: int) -> bool:
        nonlocal used
        title = " ".join(memory.title.split())
        body = _collapse_body(memory.markdown, max_len=210)
        entry = f"- **{title}**: {body}" if body else f"- **{title}**"
        sep = 1 if lines else 0
        remaining = min(max_chars - used - sep, slot_remaining)
        if remaining < len(f"- **{title}**"):
            return False
        if len(entry) > remaining:
            entry = entry[: remaining - 1].rstrip() + "…"
        lines.append(entry)
        used += sep + len(entry)
        return True

    if not use_groups:
        for memory in selected:
            if not append_entry(memory, max_chars - used):
                break
    else:
        grouped: dict[ProfileSlot, list[Resource]] = {
            slot: [] for slot in PROFILE_SLOT_ORDER
        }
        for memory in selected:
            slot = resolve_profile_slot(memory) or "identity"
            grouped[slot].append(memory)
        non_empty_slots = [slot for slot in PROFILE_SLOT_ORDER if grouped[slot]]
        # Scale per-slot budgets cleanly if caller passed a tight max_chars (e.g. voice calls).
        scale = min(1.0, max_chars / float(CORE_MEMORIES_MAX_CHARS))
        for slot in non_empty_slots:
            slot_budget = max(180, int(PROFILE_SLOT_CHAR_BUDGETS[slot] * scale))
            slot_used = 0
            if len(non_empty_slots) > 1:
                heading = f"### {PROFILE_SLOT_LABELS[slot]}"
                sep = 1 if lines else 0
                if max_chars - used - sep < len(heading) + 24:
                    break
                lines.append(heading)
                used += sep + len(heading)
                slot_used += len(heading)
            for memory in grouped[slot]:
                rem = slot_budget - slot_used
                before = used
                if not append_entry(memory, rem):
                    break
                slot_used += used - before

    if not lines:
        return ""
    return CORE_MEMORIES_HEADER + "\n".join(lines)


def format_episodic_observations(
    observations: Sequence[MemoryObservation],
    *,
    max_entries: int = OBSERVATIONS_MAX_ENTRIES,
    max_chars: int = OBSERVATIONS_MAX_CHARS,
) -> str:
    """Format Tier 2 dated episodic observations: budget newest-first, render chronologically."""
    active = [obs for obs in observations if not obs.compacted and obs.content.strip()]
    if not active or max_chars <= len(OBSERVATIONS_HEADER) + 20:
        return ""
    # Select from newest to oldest against the char budget so the latest events are NEVER dropped.
    newest_first = sorted(
        active,
        key=lambda obs: (obs.observed_date, obs.created_at.timestamp(), str(obs.id)),
        reverse=True,
    )[:max_entries]
    kept_newest_first: list[str] = []
    used = len(OBSERVATIONS_HEADER)
    for obs in newest_first:
        body = _collapse_body(obs.content, max_len=210)
        entry = f"- [{obs.observed_date}] {body}"
        sep = 1 if kept_newest_first else 0
        remaining = max_chars - used - sep
        if remaining < 32:
            break
        if len(entry) > remaining:
            entry = entry[: remaining - 1].rstrip() + "…"
        kept_newest_first.append(entry)
        used += sep + len(entry)
    if not kept_newest_first:
        return ""
    return OBSERVATIONS_HEADER + "\n".join(reversed(kept_newest_first))


def format_core_memories_section(
    snapshot: str | None, max_chars: int | None = None
) -> str:
    """Return the system-prompt Core Memories block, preserving snapshot verbatim when it fits."""
    if not snapshot or not snapshot.strip():
        return ""
    section = "\n\n" + snapshot.strip()
    if max_chars is None or len(section) <= max_chars:
        return section
    if max_chars <= 3:
        return ""
    return section[: max_chars - 1].rstrip() + "…"


async def fetch_active_memories(
    services: LocalServices,
    agent_key: str,
    *,
    limit: int = 200,
    max_total: int = 2000,
) -> list[Resource]:
    if (
        not hasattr(services, "list_resource_kinds")
        or getattr(services, "client", object()) is None
    ):
        return []
    page_size = max(1, min(limit, 200))
    collected: list[Resource] = []
    seen_ids: set[UUID] = set()
    offset = 0
    try:
        while len(collected) < max_total:
            if offset == 0:
                batch = await services.list_resource_kinds(
                    agent_key, (ResourceKind.MEMORY,), limit=page_size
                )
            else:
                batch = await services.list_resource_kinds(
                    agent_key,
                    (ResourceKind.MEMORY,),
                    limit=page_size,
                    offset=offset,
                )
            if not batch:
                break
            added = 0
            for item in batch:
                if item.id not in seen_ids:
                    seen_ids.add(item.id)
                    collected.append(item)
                    added += 1
            if len(batch) < page_size or added == 0:
                break
            offset += len(batch)
        return collected[:max_total]
    except ServiceError:
        return collected


async def fetch_core_memories(
    services: LocalServices,
    agent_key: str,
    *,
    limit: int = 200,
) -> list[Resource]:
    """Fetch only Tier 1 core/profile/pinned candidate memories in one fast query.

    Falls back to a tiny 6-row check for small untagged agents (<= 5 total memories),
    or to `fetch_active_memories()` when running against test stubs that do not accept `core_only`.
    """
    if (
        not hasattr(services, "list_resource_kinds")
        or getattr(services, "client", object()) is None
    ):
        return []
    page_size = max(1, min(limit, 200))
    try:
        core_batch = await services.list_resource_kinds(
            agent_key, (ResourceKind.MEMORY,), limit=page_size, core_only=True
        )
    except TypeError:
        return await fetch_active_memories(services, agent_key, limit=limit)
    except ServiceError:
        return []
    if core_batch:
        return core_batch
    # No explicit profile/pinned/core memories: check whether this is a small untagged agent (<=5 total).
    try:
        sample = await services.list_resource_kinds(
            agent_key,
            (ResourceKind.MEMORY,),
            limit=CORE_MEMORIES_FALLBACK_LIMIT + 1,
        )
    except ServiceError:
        return []
    if len(sample) <= CORE_MEMORIES_FALLBACK_LIMIT:
        return sample
    return []


async def fetch_memory_observations(
    services: LocalServices, agent_key: str, *, limit: int = OBSERVATIONS_MAX_ENTRIES
) -> list[MemoryObservation]:
    if (
        not hasattr(services, "json_request")
        or getattr(services, "client", object()) is None
    ):
        return []
    try:
        rows = await services.json_request(
            "Tsuchi",
            "GET",
            f"/api/agents/{agent_key}/memory-observations",
            params={"limit": limit},
        )
    except (ServiceError, AssertionError, KeyError, TypeError):
        # Gracefully skip when an isolated test stub doesn't implement observations.
        return []
    if not isinstance(rows, list):
        return []
    parsed: list[MemoryObservation] = []
    for row in rows:
        try:
            parsed.append(MemoryObservation.model_validate(row))
        except (ValueError, TypeError):
            pass
    return parsed


async def build_core_memories_snapshot(
    services: LocalServices,
    agent_key: str,
    *,
    max_chars: int = CORE_MEMORIES_MAX_CHARS + OBSERVATIONS_MAX_CHARS,
    include_observations: bool = True,
) -> tuple[str, set[UUID]]:
    """Build epoch-frozen Tier 1 Working Profile + Tier 2 Episodic Timeline snapshot."""
    memories = await fetch_core_memories(services, agent_key)
    selected = select_core_memories(memories)
    core_budget = min(CORE_MEMORIES_MAX_CHARS, max_chars)
    core_text = format_core_memories(memories, max_chars=core_budget)

    obs_text = ""
    if include_observations:
        remaining = max_chars - len(core_text) - (2 if core_text else 0)
        if remaining >= 120:
            observations = await fetch_memory_observations(services, agent_key)
            obs_text = format_episodic_observations(
                observations,
                max_chars=min(OBSERVATIONS_MAX_CHARS, remaining),
            )

    parts = [part for part in (core_text, obs_text) if part]
    snapshot = "\n\n".join(parts)
    return snapshot, {item.id for item in selected}


async def persist_memory_state(
    services: LocalServices,
    *,
    agent_key: str,
    conversation_id: UUID,
    expected_version: int | None = None,
    memory_extracted_through_message_id: UUID | None = None,
    core_memories_snapshot: str | None = None,
    core_memories_refreshed_at: datetime | None = None,
    only_if_snapshot_unset: bool = False,
    require_idle: bool = False,
    set_cursor: bool = False,
    set_snapshot: bool = False,
) -> Resource | None:
    """Persist memory cursor and/or epoch-frozen Core Memories snapshot to Tsuchi."""
    from .services import parse_resource

    body: dict[str, object] = {
        "only_if_snapshot_unset": only_if_snapshot_unset,
        "require_idle": require_idle,
    }
    if expected_version is not None:
        body["expected_version"] = expected_version
    if set_cursor and memory_extracted_through_message_id is not None:
        body["memory_extracted_through_message_id"] = str(
            memory_extracted_through_message_id
        )
    if set_snapshot:
        body["core_memories_snapshot"] = core_memories_snapshot
        if core_memories_snapshot is not None:
            refreshed = core_memories_refreshed_at or datetime.now(UTC)
            body["core_memories_refreshed_at"] = refreshed.astimezone(UTC).isoformat()
    value = await services.json_request(
        "Tsuchi",
        "PUT",
        f"/api/agents/{agent_key}/resources/{conversation_id}/memory-state",
        json=body,
    )
    return parse_resource(value)


def extract_recall_terms(
    text: str, *, max_terms: int = RECALL_MAX_SEARCH_TERMS
) -> list[str]:
    """Extract distinctive query terms (>=2 chars) without dropping short nouns/acronyms."""
    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'_-]*", text)
    candidates: list[str] = []
    seen: set[str] = set()
    for raw in raw_tokens:
        cleaned = raw.strip("'_-")
        if not cleaned or cleaned.isdigit():
            continue
        if "'" in cleaned:
            stripped = _CONTRACTION_SUFFIX_RE.sub("", cleaned)
            if stripped:
                cleaned = stripped
        if not cleaned or cleaned.isdigit():
            continue
        lower = cleaned.casefold()
        if lower in _STOP_WORDS or len(lower) < 2:
            continue
        if len(lower) == 2 and not (
            cleaned[0].isupper() or any(ch.isdigit() for ch in cleaned)
        ):
            continue
        if lower not in seen:
            seen.add(lower)
            candidates.append(lower)
            if len(candidates) >= max_terms:
                break
    return candidates


def _score_candidate(memory: Resource, terms: Sequence[str]) -> float:
    title_ent = " ".join([memory.title, *memory.entities]).casefold()
    cues_tags = " ".join([*memory.cues, *memory.tags]).casefold()
    body = memory.markdown.casefold()
    score = 0.0
    for term in terms:
        if term in title_ent:
            score += 4.0
        elif term in cues_tags:
            score += 2.5
        elif term in body:
            score += 1.0
    return score


def _format_recalled_items(
    items: Sequence[Resource],
    *,
    max_entries: int,
    max_chars: int,
) -> list[dict[str, object]]:
    recalled: list[dict[str, object]] = []
    used_chars = 0
    for item in items[:max_entries]:
        remaining = max_chars - used_chars
        if remaining < 60:
            break
        title = " ".join(item.title.split())
        per_entry_budget = max(80, min(480, remaining - len(title) - 64))
        excerpt = _collapse_body(item.markdown, max_len=per_entry_budget)
        entry: dict[str, object] = {
            "id": str(item.id),
            "title": title,
            "markdown": excerpt,
            "memory_type": item.memory_type,
        }
        if item.valid_from is not None:
            entry["recorded_on"] = item.valid_from.astimezone(UTC).strftime("%Y-%m-%d")
        if item.tags:
            entry["tags"] = list(item.tags)
        if item.entities:
            entry["entities"] = list(item.entities)
        used_chars += len(title) + len(excerpt) + 64
        recalled.append(entry)
    return recalled


def _passes_recall_threshold(score: float, match_reasons: Sequence[str]) -> bool:
    if any(r in {"lexical", "entity"} for r in match_reasons):
        return score >= RECALL_MIN_LEXICAL_OR_ENTITY_SCORE
    return score >= RECALL_MIN_SEMANTIC_ONLY_SCORE


async def recall_archival_memories(
    services: LocalServices,
    agent_key: str,
    user_text: str,
    *,
    recent_context: str = "",
    exclude_ids: set[UUID] | None = None,
    max_entries: int = RECALL_MAX_ENTRIES,
    max_chars: int = RECALL_MAX_CHARS,
) -> list[dict[str, object]]:
    """Recall active non-profile memories via Tsuchi hybrid index (with lexical fallback)."""
    if getattr(services, "client", object()) is None:
        return []
    terms = extract_recall_terms(user_text)
    if not terms and not recent_context.strip():
        return []
    excluded = set(exclude_ids or ())

    # Preferred path: Tsuchi hybrid recall (Porter BM25 + SQLite vectors + 1-hop entity graph).
    if hasattr(services, "json_request"):
        try:
            raw = await services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{agent_key}/memories/recall",
                json={
                    "query": user_text[:2000],
                    "recent_context": recent_context[:2000],
                    "exclude_ids": [str(item) for item in excluded],
                    "limit": max_entries + 6,
                    "touch_recalled": True,
                },
            )
            response = MemoryRecallResponse.model_validate(raw)
            # When exclude_ids is provided (exact snapshot IDs already loaded in Tier 1),
            # do NOT also drop overflow profile-slotted memories that didn't fit in the snapshot.
            skip_all_core = exclude_ids is None
            filtered = [
                hit.memory
                for hit in response.hits
                if _passes_recall_threshold(hit.score, hit.match_reasons)
                and is_active_memory(hit.memory)
                and hit.memory.id not in excluded
                and (not skip_all_core or not is_core_memory(hit.memory))
            ]
            if filtered:
                return _format_recalled_items(
                    filtered, max_entries=max_entries, max_chars=max_chars
                )
            return []
        except (ServiceError, AssertionError, KeyError, TypeError, ValueError):
            # Fall back to multi-term list search when running against lightweight stubs.
            pass

    if not hasattr(services, "list_resource_kinds") or not terms:
        return []
    results = await asyncio.gather(
        *(
            services.list_resource_kinds(
                agent_key,
                (ResourceKind.MEMORY,),
                q=term,
                limit=RECALL_PER_TERM_LIMIT,
            )
            for term in terms[:5]
        ),
        return_exceptions=True,
    )
    candidates: dict[UUID, Resource] = {}
    skip_all_core = exclude_ids is None
    for batch in results:
        if isinstance(batch, BaseException):
            continue
        for item in batch:
            if (
                not is_active_memory(item)
                or item.id in excluded
                or (skip_all_core and is_core_memory(item))
            ):
                continue
            candidates[item.id] = item
    if not candidates:
        return []
    scored = [(_score_candidate(item, terms), item) for item in candidates.values()]
    scored = [(score, item) for score, item in scored if score > 0]
    scored.sort(
        key=lambda pair: (
            -pair[0],
            -pair[1].updated_at.timestamp(),
            pair[1].title.casefold(),
            str(pair[1].id),
        )
    )
    return _format_recalled_items(
        [item for _, item in scored],
        max_entries=max_entries,
        max_chars=max_chars,
    )

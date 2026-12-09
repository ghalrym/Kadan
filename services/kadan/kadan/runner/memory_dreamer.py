"""Preemptible idle dreaming worker: episodic reflection, duplicate consolidation, and profile hygiene."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from ..api.config import ServiceError
from ..api.memory_context import (
    PROFILE_SLOT_CAPS,
    PROFILE_SLOT_ORDER,
    fetch_active_memories,
    is_active_memory,
    resolve_profile_slot,
)
from ..api.pydantic_models.agent_runs import AgentRun
from ..api.pydantic_models.resources import (
    MemoryObservation,
    ProfileSlot,
    Resource,
    ResourceKind,
)
from ..api.services import parse_resource
from .agent_inference import AgentInference
from .image_jobs import has_active_image_jobs
from .memory_queue import (
    CONVERSATION_ONLY_FIELDS,
    MAX_CUES,
    MAX_ENTITIES,
    MAX_TAGS,
    _strip_json_object,
    merge_capped_strings,
    sanitize_cues,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

DREAM_POLL_SECONDS = 300.0
DREAM_IDLE_DELAY = timedelta(minutes=15)
DREAM_MIN_INTERVAL = timedelta(minutes=20)
OBSERVATION_REFLECT_THRESHOLD = 24
OBSERVATION_KEEP_RECENT = 8
MAX_REFLECT_BATCH = 20
MAX_REFLECT_PASSES = 3
DUPLICATE_SIMILARITY_THRESHOLD = 0.68
DUPLICATE_BATCH_LIMIT = 6
CONTRADICTION_PAIR_LIMIT = 4
MAX_KEPT_PAIR_CACHE = 5000
PROMOTE_RECALL_THRESHOLD = 5
PROMOTE_CONFIDENCE_THRESHOLD = 0.85


def _versioned_pair_key(
    first: Resource, second: Resource
) -> tuple[UUID, int, UUID, int]:
    """Canonical versioned identity for an unordered memory pair."""
    if str(first.id) <= str(second.id):
        return (first.id, first.version, second.id, second.version)
    return (second.id, second.version, first.id, first.version)


_TYPE_TO_SLOT: dict[str, ProfileSlot] = {
    "identity": "identity",
    "person": "identity",
    "preference": "preferences",
    "correction": "corrections",
    "project": "projects",
}

REFLECT_OBSERVATIONS_PROMPT = (
    "You are an AI assistant's background memory reflector (inspired by episodic sleep consolidation).\n"
    "Condense the provided older dated observations into 2 to 5 crisp, high-signal milestone "
    "observations preserving key decisions, state changes, relationships, and explicit YYYY-MM-DD dates.\n"
    "Drop redundant chatter or superseded intermediate steps.\n"
    "Output ONLY valid JSON (no markdown fences, no extra text):\n"
    "{\n"
    '  "summaries": [\n'
    "    {\n"
    '      "observed_date": "YYYY-MM-DD",\n'
    '      "content": "<1-2 concise sentences capturing the consolidated milestone>",\n'
    '      "entities": ["<key entities>"],\n'
    '      "importance": 0.75\n'
    "    }\n"
    "  ]\n"
    "}"
)

CONSOLIDATE_DUPLICATES_PROMPT = (
    "You review pairs of active memories that are either near-duplicates or share a profile slot "
    "and entity, and decide whether they are duplicates, mutually incompatible replacements, or distinct facts.\n"
    "Output ONLY valid JSON (no markdown fences, no extra text):\n"
    "{\n"
    '  "actions": [\n'
    "    {\n"
    '      "pair_index": 0,\n'
    '      "action": "merge" | "supersede_first" | "supersede_second" | "keep",\n'
    '      "title": "<merged title when action=merge, else null>",\n'
    '      "markdown": "<merged self-contained Markdown when action=merge, else null>",\n'
    '      "entities": ["<merged entities>"],\n'
    '      "cues": ["<merged cues>"]\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "Strict rules (DEFAULT TO 'keep' WHEN IN DOUBT):\n"
    "- 'merge': Both memories describe the EXACT same ongoing fact, schedule, or preference; combine all "
    "valid details into the newer record and retire the older duplicate.\n"
    "- 'supersede_first': Memory #2 directly contradicts or replaces Memory #1 on the SAME specific aspect "
    "(for example, Memory #2 is a newer approved avatar/3D look replacing Memory #1's older avatar, "
    "or a newer primary workstation replacing an older one). Retires Memory #1 and keeps Memory #2.\n"
    "- 'supersede_second': Memory #1 directly contradicts or replaces Memory #2 on the SAME specific aspect. "
    "Retires Memory #2 and keeps Memory #1.\n"
    "- 'keep': They describe DIFFERENT aspects, tools, projects, hobbies, or people (for example, someone's "
    "name/identity vs. their avatar, or voice style vs. appearance, or two different projects). "
    "NEVER supersede two complementary or unrelated facts just because they share a person or slot."
)


def _memory_event_time(mem: Resource) -> datetime:
    """Prefer semantic event time (`valid_from`) over DB write time (`updated_at`) for chronological order."""
    return mem.valid_from or mem.updated_at


def _find_slot_contradiction_pairs(
    active_memories: Sequence[Resource],
    *,
    seen_pairs: set[frozenset[UUID]],
    limit: int = CONTRADICTION_PAIR_LIMIT,
) -> list[tuple[Resource, Resource, str]]:
    """Find candidate same-domain, shared-entity pairs involving Tier 1 memories that cosine dedup misses."""
    if limit <= 0 or len(active_memories) < 2:
        return []

    entity_freq: dict[str, int] = {}
    mem_entities: dict[UUID, set[str]] = {}
    mem_tokens: dict[UUID, set[str]] = {}
    for mem in active_memories:
        ents = {e.strip().casefold() for e in mem.entities if len(e.strip()) >= 2}
        mem_entities[mem.id] = ents
        for ent in ents:
            entity_freq[ent] = entity_freq.get(ent, 0) + 1
        words = {
            w.strip(".,!?;:\"'()[]{}").casefold()
            for w in f"{mem.title} {mem.markdown}".split()
            if len(w.strip(".,!?;:\"'()[]{}")) >= 4
        }
        mem_tokens[mem.id] = words

    slotted: list[tuple[Resource, ProfileSlot]] = []
    by_domain: dict[ProfileSlot, list[Resource]] = {
        slot: [] for slot in PROFILE_SLOT_ORDER
    }
    for mem in active_memories:
        slot = resolve_profile_slot(mem)
        inferred = _TYPE_TO_SLOT.get(mem.memory_type)
        domains: set[ProfileSlot] = set()
        if slot is not None:
            slotted.append((mem, slot))
            domains.add(slot)
        if inferred is not None:
            domains.add(inferred)
        for domain in domains:
            by_domain[domain].append(mem)

    scored_candidates: list[tuple[float, Resource, Resource, str]] = []
    local_seen: set[frozenset[UUID]] = set(seen_pairs)
    total_mems = max(1, len(active_memories))

    for slotted_mem, slot in slotted:
        ents_a = mem_entities.get(slotted_mem.id, set())
        if not ents_a:
            continue
        toks_a = mem_tokens.get(slotted_mem.id, set())
        slotted_ts = _memory_event_time(slotted_mem)
        candidate_domains: set[ProfileSlot] = {slot}
        inferred_slot = _TYPE_TO_SLOT.get(slotted_mem.memory_type)
        if inferred_slot is not None:
            candidate_domains.add(inferred_slot)

        peers: dict[UUID, Resource] = {}
        for domain in candidate_domains:
            for peer in by_domain[domain]:
                if peer.id != slotted_mem.id:
                    peers[peer.id] = peer

        for peer in peers.values():
            pair_key = frozenset((slotted_mem.id, peer.id))
            if pair_key in local_seen:
                continue
            ents_b = mem_entities.get(peer.id, set())
            shared = ents_a & ents_b
            if not shared:
                continue
            peer_slot = resolve_profile_slot(peer)
            peer_ts = _memory_event_time(peer)
            is_newer_peer = peer_ts > slotted_ts
            # For Tier 1 <-> Tier 3 archival pairs, only pair when the archival peer is strictly newer
            # (an older archival record shouldn't displace a newer Tier 1 memory).
            if peer_slot is None and not is_newer_peer:
                continue

            rarest_ent = min(shared, key=lambda e: entity_freq.get(e, total_mems))
            rarity_score = 1.0 / (1.0 + (entity_freq.get(rarest_ent, 1) / 8.0))
            toks_b = mem_tokens.get(peer.id, set())
            union = toks_a | toks_b
            jaccard = (len(toks_a & toks_b) / len(union)) if union else 0.0
            # Prioritize newer archival candidates with lexical overlap against older Tier 1 memories.
            recency_bonus = (
                0.35
                if (peer_slot is None and is_newer_peer)
                else 0.15
                if is_newer_peer
                else 0.0
            )
            score = rarity_score + (jaccard * 2.0) + recency_bonus
            local_seen.add(pair_key)

            older, newer = (
                (slotted_mem, peer) if slotted_ts <= peer_ts else (peer, slotted_mem)
            )
            reason = f"slot-contradiction check: {slot}, shared entity {rarest_ent!r}"
            scored_candidates.append((score, older, newer, reason))

    scored_candidates.sort(key=lambda item: -item[0])
    return [
        (first, second, reason)
        for _, first, second, reason in scored_candidates[:limit]
    ]


class ReflectedSummaryItem(BaseModel):
    observed_date: str = Field(min_length=4, max_length=32)
    content: str = Field(min_length=1, max_length=2000)
    entities: list[str] = Field(default_factory=list, max_length=32)
    importance: float = Field(default=0.75, ge=0.0, le=1.0)


class DuplicateActionItem(BaseModel):
    pair_index: int = Field(ge=0)
    action: str = "keep"
    title: str | None = None
    markdown: str | None = None
    entities: list[str] | None = None
    cues: list[str] | None = None


def parse_reflection_json(raw: str) -> list[ReflectedSummaryItem]:
    parsed = _strip_json_object(raw)
    items = parsed.get("summaries")
    if not isinstance(items, list):
        return []
    out: list[ReflectedSummaryItem] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        try:
            out.append(ReflectedSummaryItem.model_validate(entry))
        except ValidationError:
            continue
    return out[:6]


def parse_duplicate_actions_json(raw: str) -> list[DuplicateActionItem]:
    parsed = _strip_json_object(raw)
    items = parsed.get("actions")
    if not isinstance(items, list):
        return []
    out: list[DuplicateActionItem] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        try:
            out.append(DuplicateActionItem.model_validate(entry))
        except ValidationError:
            continue
    return out


class MemoryDreamer:
    """Preemptible background consolidation pass for episodic reflection, dedup, and profile hygiene."""

    def __init__(
        self,
        services: LocalServices,
        *,
        agent_keys: Callable[[], Sequence[str]] | None = None,
        inference: AgentInference | None = None,
        poll_seconds: float = DREAM_POLL_SECONDS,
        idle_delay: timedelta = DREAM_IDLE_DELAY,
        min_interval: timedelta = DREAM_MIN_INTERVAL,
    ):
        self.services = services
        self._agent_keys = agent_keys
        self.inference = inference or AgentInference(
            services.client, services.settings.hikari_url
        )
        self.poll_seconds = poll_seconds
        self.idle_delay = idle_delay
        self.min_interval = min_interval
        self.wakeup = asyncio.Event()
        self.runner: asyncio.Task | None = None
        self._active_work: asyncio.Task | None = None
        self._active_agent_key: str | None = None
        self._last_dream_at: dict[str, datetime] = {}
        self._kept_pairs: dict[str, set[tuple[UUID, int, UUID, int]]] = {}

    def active_agent_keys(self) -> set[str]:
        """Return agent keys currently running a dreaming pass (so heartbeat defers cleanly)."""
        task = self._active_work
        key = self._active_agent_key
        if task is not None and not task.done() and key:
            return {key}
        return set()

    def set_agent_keys_provider(self, provider: Callable[[], Sequence[str]]) -> None:
        self._agent_keys = provider

    def preempt(self) -> bool:
        """Cancel any in-flight dreaming work immediately so interactive chat gets the GPU."""
        task = self._active_work
        if task is not None and not task.done():
            logger.info("Preempting in-flight memory dreaming work")
            task.cancel()
            return True
        return False

    def start(self) -> None:
        self.runner = asyncio.create_task(self.run(), name="memory-dreamer")

    async def close(self) -> None:
        self.preempt()
        if self.runner:
            self.runner.cancel()
            await asyncio.gather(self.runner, return_exceptions=True)

    async def run(self) -> None:
        await asyncio.sleep(min(15.0, self.poll_seconds))
        while True:
            self.wakeup.clear()
            try:
                await self.poll_once()
            except ServiceError as error:
                logger.warning("Memory dreamer poll failed: %s", error)
            except Exception:
                logger.exception("Unexpected error in memory dreamer loop")
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=self.poll_seconds)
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

    async def _active_agent_keys(self) -> set[str]:
        raw_runs = await self.services.json_request("Tsuchi", "GET", "/api/agent-runs")
        active = (
            {AgentRun.model_validate(item).agent_key for item in raw_runs}
            if isinstance(raw_runs, list)
            else set()
        )
        regular_chat_runner = getattr(self.services, "regular_chat_runner", None)
        if regular_chat_runner is not None and hasattr(
            regular_chat_runner, "active_agent_keys"
        ):
            active.update(regular_chat_runner.active_agent_keys())
        chatgpt_importer = getattr(self.services, "chatgpt_importer", None)
        if chatgpt_importer is not None and hasattr(
            chatgpt_importer, "active_agent_keys"
        ):
            active.update(chatgpt_importer.active_agent_keys())
        return active

    async def poll_once(self, now: datetime | None = None) -> int:
        current_time = now or datetime.now(UTC)
        status = await self.services.inference_status()
        if status.state != "ready":
            return 0
        if await has_active_image_jobs(self.services):
            return 0

        agent_keys = await self._resolve_agent_keys()
        if not agent_keys:
            return 0
        active_agents = await self._active_agent_keys()

        dreamed = 0
        for agent_key in agent_keys:
            if agent_key in active_agents:
                continue
            last_run = self._last_dream_at.get(agent_key)
            if last_run is not None and (current_time - last_run) < self.min_interval:
                continue
            # Ensure agent's conversations have been quiet for idle_delay.
            try:
                conversations = await self.services.conversations.all(
                    agent_key, ResourceKind.CONVERSATION
                )
            except ServiceError:
                continue
            latest_activity = max(
                (
                    conv.messages[-1].created_at
                    for conv in conversations
                    if conv.messages
                ),
                default=None,
            )
            regular_chat = getattr(self.services, "regular_chat", None)
            if regular_chat is not None and hasattr(regular_chat, "list_threads"):
                try:
                    rc_page = await regular_chat.list_threads(agent_key, limit=1)
                except ServiceError:
                    rc_page = None
                if rc_page is not None and rc_page.items:
                    rc_latest = rc_page.items[0].last_message_at
                    if rc_latest is not None and (
                        latest_activity is None or rc_latest > latest_activity
                    ):
                        latest_activity = rc_latest
            if (
                latest_activity is not None
                and (current_time - latest_activity) < self.idle_delay
            ):
                continue

            work = asyncio.create_task(
                self.dream_agent(agent_key, model_id=status.model_id, now=current_time),
                name=f"memory-dream-{agent_key}",
            )
            self._active_work = work
            self._active_agent_key = agent_key
            try:
                did_work = await work
                self._last_dream_at[agent_key] = current_time
                if did_work:
                    dreamed += 1
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    if not work.done():
                        work.cancel()
                        await asyncio.gather(work, return_exceptions=True)
                    raise
                logger.info("Memory dreaming preempted for agent=%s", agent_key)
                return dreamed
            except (ServiceError, ValidationError, ValueError, OSError) as error:
                logger.warning(
                    "Memory dreaming failed for agent=%s: %s", agent_key, error
                )
            finally:
                if self._active_work is work:
                    self._active_work = None
                    self._active_agent_key = None
        return dreamed

    async def dream_agent(
        self,
        agent_key: str,
        *,
        model_id: str | None = None,
        now: datetime | None = None,
        reasoning_tokens: int | None = None,
        max_reflect_passes: int | None = None,
    ) -> bool:
        """Run one complete dreaming cycle with per-phase error isolation."""
        current_time = now or datetime.now(UTC)
        changed = False
        for phase_name, coro in (
            (
                "reflect_observations",
                self._reflect_observations(
                    agent_key,
                    model_id=model_id,
                    reasoning_tokens=reasoning_tokens,
                    max_passes=max_reflect_passes,
                ),
            ),
            (
                "consolidate_duplicates",
                self._consolidate_duplicates(
                    agent_key,
                    model_id=model_id,
                    now=current_time,
                    reasoning_tokens=reasoning_tokens,
                ),
            ),
            ("rebalance_working_profile", self._rebalance_working_profile(agent_key)),
        ):
            try:
                if await coro:
                    changed = True
            except asyncio.CancelledError:
                raise
            except (
                ServiceError,
                ValidationError,
                ValueError,
                TypeError,
                OSError,
            ) as error:
                logger.warning(
                    "Memory dreaming phase %s failed for agent=%s: %s",
                    phase_name,
                    agent_key,
                    error,
                )
        return changed

    async def _reflect_observations(
        self,
        agent_key: str,
        *,
        model_id: str | None,
        reasoning_tokens: int | None = None,
        max_passes: int | None = None,
    ) -> bool:
        changed = False
        is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
        passes = max(1, max_passes if max_passes is not None else MAX_REFLECT_PASSES)
        resolved_reasoning = (
            reasoning_tokens
            if reasoning_tokens is not None
            else (128 if is_qwen4 else 256)
        )
        for _ in range(passes):
            try:
                raw = await self.services.json_request(
                    "Tsuchi",
                    "GET",
                    f"/api/agents/{agent_key}/memory-observations",
                    params={"limit": 100},
                )
            except (ServiceError, AssertionError, KeyError, TypeError):
                return changed
            if not isinstance(raw, list) or len(raw) < OBSERVATION_REFLECT_THRESHOLD:
                return changed
            observations = [MemoryObservation.model_validate(item) for item in raw]
            # Observations come back newest-first; keep newest OBSERVATION_KEEP_RECENT verbatim,
            # and compact oldest entries in bounded batches of MAX_REFLECT_BATCH so backlogs drain cleanly.
            chronological = list(reversed(observations))
            eligible = chronological[:-OBSERVATION_KEEP_RECENT]
            to_compact = eligible[:MAX_REFLECT_BATCH]
            if len(to_compact) < 6:
                return changed

            lines = [
                f"- [{obs.observed_date}] {obs.content}"
                + (f" (entities: {', '.join(obs.entities)})" if obs.entities else "")
                for obs in to_compact
            ]
            raw_text = await self.inference.complete_text(
                [
                    SystemMessage(content=REFLECT_OBSERVATIONS_PROMPT),
                    HumanMessage(
                        content="Older observations to condense:\n" + "\n".join(lines)
                    ),
                ],
                model_id,
                conversation_key=None,
                priority="background",
                reuse_prefix=False,
                max_tokens=1536 if is_qwen4 else 1024,
                reasoning_tokens=resolved_reasoning,
                reasoning_effort="low",
            )
            summaries = parse_reflection_json(raw_text)
            if not summaries:
                return changed
            await self.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{agent_key}/memory-observations/reflect",
                json={
                    "compacted_ids": [str(obs.id) for obs in to_compact],
                    "summary_observations": [
                        s.model_dump(mode="json") for s in summaries
                    ],
                },
            )
            logger.info(
                "Reflected %d observations into %d milestones for agent=%s",
                len(to_compact),
                len(summaries),
                agent_key,
            )
            changed = True
        return changed

    async def _consolidate_duplicates(
        self,
        agent_key: str,
        *,
        model_id: str | None,
        now: datetime,
        reasoning_tokens: int | None = None,
    ) -> bool:
        pairs: list[tuple[Resource, Resource, str]] = []
        seen_pair_ids: set[frozenset[UUID]] = set()
        kept_cache = self._kept_pairs.setdefault(agent_key, set())
        try:
            raw_pairs = await self.services.json_request(
                "Tsuchi",
                "GET",
                f"/api/agents/{agent_key}/memories/duplicates",
                params={
                    "min_similarity": str(DUPLICATE_SIMILARITY_THRESHOLD),
                    "limit": str(DUPLICATE_BATCH_LIMIT),
                },
            )
        except (ServiceError, AssertionError, KeyError, TypeError):
            raw_pairs = []

        if isinstance(raw_pairs, list):
            for item in raw_pairs:
                if not isinstance(item, dict):
                    continue
                first = parse_resource(item["first"])
                second = parse_resource(item["second"])
                sim = float(item.get("similarity", 0.0))
                pair_key = frozenset((first.id, second.id))
                if pair_key in seen_pair_ids:
                    continue
                seen_pair_ids.add(pair_key)
                if _versioned_pair_key(first, second) in kept_cache:
                    continue
                pairs.append((first, second, f"similarity={sim:.2f}"))

        # Also check low-lexical same-slot / shared-entity contradiction pairs involving Tier 1 memories.
        try:
            active_memories = [
                m
                for m in await fetch_active_memories(self.services, agent_key)
                if is_active_memory(m)
            ]
        except (ServiceError, AssertionError, KeyError, TypeError):
            active_memories = []
        for first, second, reason in _find_slot_contradiction_pairs(
            active_memories,
            seen_pairs=seen_pair_ids,
            limit=CONTRADICTION_PAIR_LIMIT,
        ):
            seen_pair_ids.add(frozenset((first.id, second.id)))
            if _versioned_pair_key(first, second) in kept_cache:
                continue
            pairs.append((first, second, reason))

        if not pairs:
            return False

        lines: list[str] = []
        for idx, (first, second, reason) in enumerate(pairs):
            lines.append(
                f"Pair #{idx} ({reason}):\n"
                f"  #1 id={first.id} updated={first.updated_at.date()} slot={first.profile_slot} "
                f"title={first.title!r}: {' '.join(first.markdown.split())[:260]}\n"
                f"  #2 id={second.id} updated={second.updated_at.date()} slot={second.profile_slot} "
                f"title={second.title!r}: {' '.join(second.markdown.split())[:260]}"
            )

        is_qwen4 = isinstance(model_id, str) and model_id.startswith("qwen4-")
        resolved_reasoning = (
            reasoning_tokens
            if reasoning_tokens is not None
            else (128 if is_qwen4 else 256)
        )
        raw_text = await self.inference.complete_text(
            [
                SystemMessage(content=CONSOLIDATE_DUPLICATES_PROMPT),
                HumanMessage(content="\n\n".join(lines)),
            ],
            model_id,
            conversation_key=None,
            priority="background",
            reuse_prefix=False,
            max_tokens=1536 if is_qwen4 else 1024,
            reasoning_tokens=resolved_reasoning,
            reasoning_effort="low",
        )
        actions = parse_duplicate_actions_json(raw_text)
        if not actions:
            return False

        retired_ids: set[UUID] = set()
        applied = False
        now_iso = now.astimezone(UTC).isoformat()
        base_path = f"/api/agents/{agent_key}/resources"

        for act in actions:
            if act.pair_index < 0 or act.pair_index >= len(pairs):
                continue
            first, second, _ = pairs[act.pair_index]
            if first.id in retired_ids or second.id in retired_ids:
                continue
            op = act.action.strip().lower()
            if op == "keep":
                if len(kept_cache) >= MAX_KEPT_PAIR_CACHE:
                    kept_cache.clear()
                kept_cache.add(_versioned_pair_key(first, second))
                continue
            if op == "supersede_first":
                await self._retire_memory(agent_key, first, now_iso)
                await self._inherit_slot_if_needed(
                    base_path, retired=first, survivor=second
                )
                retired_ids.add(first.id)
                applied = True
            elif op == "supersede_second":
                await self._retire_memory(agent_key, second, now_iso)
                await self._inherit_slot_if_needed(
                    base_path, retired=second, survivor=first
                )
                retired_ids.add(second.id)
                applied = True
            elif op == "merge":
                # Keep the newer (or pinned) record as survivor and retire the duplicate.
                keeper, loser = (
                    (first, second)
                    if (first.pinned and not second.pinned)
                    or (
                        first.pinned == second.pinned
                        and first.updated_at >= second.updated_at
                    )
                    else (second, first)
                )
                merged_title = (act.title or keeper.title).strip()
                merged_md = (act.markdown or keeper.markdown).strip()
                merged_entities = merge_capped_strings(
                    [*keeper.entities, *loser.entities],
                    act.entities or (),
                    max_len=MAX_ENTITIES,
                )
                merged_cues = sanitize_cues(
                    merge_capped_strings(
                        [*keeper.cues, *loser.cues],
                        act.cues or (),
                        max_len=MAX_CUES,
                    ),
                    max_len=MAX_CUES,
                )
                merged_tags = merge_capped_strings(
                    keeper.tags,
                    loser.tags,
                    max_len=MAX_TAGS,
                    lowercase=True,
                )
                content = keeper.model_dump(
                    mode="json", exclude=CONVERSATION_ONLY_FIELDS
                )
                content.update(
                    title=merged_title,
                    markdown=merged_md,
                    entities=merged_entities,
                    cues=merged_cues,
                    tags=merged_tags,
                    profile_slot=keeper.profile_slot or loser.profile_slot,
                    pinned=keeper.pinned or loser.pinned,
                    expected_version=keeper.version,
                )
                try:
                    await self.services.json_request(
                        "Tsuchi",
                        "PUT",
                        f"{base_path}/{keeper.id}",
                        params={"preserve_memory_snapshot": "true"},
                        json=content,
                    )
                    await self._retire_memory(agent_key, loser, now_iso)
                    retired_ids.add(loser.id)
                    applied = True
                except ServiceError as error:
                    if error.status != 409:
                        raise
        return applied

    async def _inherit_slot_if_needed(
        self, base_path: str, *, retired: Resource, survivor: Resource
    ) -> None:
        """Promote a newer archival replacement into the retired Tier 1 memory's profile_slot."""
        retired_slot = resolve_profile_slot(retired)
        needs_slot = retired_slot is not None and survivor.profile_slot is None
        needs_pin = retired.pinned and not survivor.pinned
        if not needs_slot and not needs_pin:
            return
        content = survivor.model_dump(mode="json", exclude=CONVERSATION_ONLY_FIELDS)
        content.update(
            profile_slot=retired_slot if needs_slot else survivor.profile_slot,
            pinned=survivor.pinned or retired.pinned,
            expected_version=survivor.version,
        )
        try:
            await self.services.json_request(
                "Tsuchi",
                "PUT",
                f"{base_path}/{survivor.id}",
                params={"preserve_memory_snapshot": "true"},
                json=content,
            )
        except ServiceError as error:
            if error.status != 409:
                raise

    async def _retire_memory(
        self, agent_key: str, target: Resource, valid_until_iso: str
    ) -> None:
        try:
            await self.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{agent_key}/memories/{target.id}/supersede",
                json={
                    "expected_version": target.version,
                    "valid_until": valid_until_iso,
                    "replacement": None,
                    "preserve_memory_snapshot": True,
                },
            )
        except ServiceError as error:
            if error.status != 409:
                raise

    async def _rebalance_working_profile(self, agent_key: str) -> bool:
        """Enforce per-slot Tier 1 caps across ALL active memories (paginated past 200)."""
        memories = await fetch_active_memories(self.services, agent_key)
        active = [m for m in memories if is_active_memory(m)]
        if not active:
            return False

        slotted: dict[ProfileSlot, list[Resource]] = {
            slot: [] for slot in PROFILE_SLOT_ORDER
        }
        archival: list[Resource] = []
        for mem in active:
            slot = resolve_profile_slot(mem)
            if slot is not None:
                slotted[slot].append(mem)
            else:
                archival.append(mem)

        base_path = f"/api/agents/{agent_key}/resources"
        changed = False

        # 1. Demote non-pinned overflow items beyond each slot's cap so Tier 1 stays razor-sharp.
        for slot in PROFILE_SLOT_ORDER:
            items = slotted[slot]
            cap = PROFILE_SLOT_CAPS[slot]
            if len(items) <= cap:
                continue
            ranked = sorted(
                items,
                key=lambda m: (
                    0 if m.pinned else 1,
                    -m.recall_count,
                    -round(m.confidence, 2),
                    -m.updated_at.timestamp(),
                    str(m.id),
                ),
            )
            for overflow in ranked[cap:]:
                if overflow.pinned:
                    continue
                new_tags = [t for t in overflow.tags if t.strip().lower() != "core"]
                content = overflow.model_dump(
                    mode="json", exclude=CONVERSATION_ONLY_FIELDS
                )
                content.update(
                    profile_slot=None,
                    tags=new_tags,
                    expected_version=overflow.version,
                )
                try:
                    await self.services.json_request(
                        "Tsuchi",
                        "PUT",
                        f"{base_path}/{overflow.id}",
                        params={"preserve_memory_snapshot": "true"},
                        json=content,
                    )
                    changed = True
                except ServiceError as error:
                    if error.status != 409:
                        raise

        # 2. Promote heavily recalled high-confidence archival memories if their target slot has room.
        type_to_slot: dict[str, ProfileSlot] = {
            "identity": "identity",
            "person": "identity",
            "preference": "preferences",
            "correction": "corrections",
            "project": "projects",
        }
        for mem in sorted(archival, key=lambda m: -m.recall_count):
            if (
                mem.recall_count < PROMOTE_RECALL_THRESHOLD
                or mem.confidence < PROMOTE_CONFIDENCE_THRESHOLD
            ):
                break
            target_slot = type_to_slot.get(mem.memory_type)
            if target_slot is None:
                continue
            if len(slotted[target_slot]) >= PROFILE_SLOT_CAPS[target_slot]:
                continue
            content = mem.model_dump(mode="json", exclude=CONVERSATION_ONLY_FIELDS)
            content.update(profile_slot=target_slot, expected_version=mem.version)
            try:
                await self.services.json_request(
                    "Tsuchi",
                    "PUT",
                    f"{base_path}/{mem.id}",
                    params={"preserve_memory_snapshot": "true"},
                    json=content,
                )
                slotted[target_slot].append(mem)
                changed = True
            except ServiceError as error:
                if error.status != 409:
                    raise

        return changed

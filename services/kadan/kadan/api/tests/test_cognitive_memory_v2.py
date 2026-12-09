"""Unit tests for Kadan v2 3-tier cognitive memory, retrieve-then-reconcile, and idle dreaming."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

from kadan.api.memory_context import (
    build_core_memories_snapshot,
    extract_recall_terms,
    fetch_core_memories,
    format_core_memories,
    format_episodic_observations,
    select_core_memories,
)
from kadan.api.pydantic_models.resources import (
    MemoryObservation,
    Message,
    Resource,
    ResourceKind,
)
from kadan.runner.memory_dreamer import MemoryDreamer
from kadan.runner.memory_queue import MemoryQueue


def _mem(
    title: str,
    markdown: str,
    *,
    memory_type: str = "fact",
    profile_slot: str | None = None,
    entities: list[str] | None = None,
    cues: list[str] | None = None,
    tags: list[str] | None = None,
    pinned: bool = False,
    recall_count: int = 0,
    confidence: float = 0.85,
    valid_until: datetime | None = None,
    updated_at: datetime | None = None,
    memory_id: UUID | None = None,
) -> Resource:
    ts = updated_at or datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    return Resource(
        id=memory_id or uuid4(),
        agent_key="alpha",
        kind=ResourceKind.MEMORY,
        title=title,
        markdown=markdown,
        memory_type=memory_type,  # type: ignore[arg-type]
        profile_slot=profile_slot,  # type: ignore[arg-type]
        entities=entities or [],
        cues=cues or [],
        tags=tags or [],
        pinned=pinned,
        recall_count=recall_count,
        confidence=confidence,
        valid_from=ts,
        valid_until=valid_until,
        version=1,
        created_at=ts,
        updated_at=ts,
    )


def test_typed_working_profile_prevents_projects_from_evicting_identity():
    base = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    identity = _mem(
        "User Name",
        "Andrew",
        memory_type="identity",
        profile_slot="identity",
        updated_at=base - timedelta(days=30),
    )
    pref = _mem(
        "Communication Style",
        "Prefers voice calls for complex topics.",
        memory_type="preference",
        profile_slot="preferences",
        updated_at=base - timedelta(days=20),
    )
    retired = _mem(
        "Old AWS Server",
        "Used AWS before switching.",
        memory_type="project",
        profile_slot="projects",
        valid_until=base,
    )
    projects = [
        _mem(
            f"Project {i}",
            f"Active build {i}",
            memory_type="project",
            profile_slot="projects",
            updated_at=base + timedelta(minutes=i),
        )
        for i in range(10)
    ]

    selected = select_core_memories([identity, pref, retired, *projects])
    ids = {m.id for m in selected}
    # Day-1 identity and preferences are never pushed out by 10 newer projects.
    assert identity.id in ids
    assert pref.id in ids
    assert retired.id not in ids
    # Projects slot capped at 5 entries.
    assert sum(1 for m in selected if m.profile_slot == "projects") == 5

    formatted = format_core_memories([identity, pref, retired, *projects])
    assert "### Identity & People" in formatted
    assert "### Standing Preferences" in formatted
    assert "### Active Projects & Setup" in formatted
    assert "**User Name**: Andrew" in formatted
    assert "Old AWS Server" not in formatted


def test_extract_recall_terms_keeps_short_nouns_and_acronyms():
    terms = extract_recall_terms(
        "What did I decide about my dad's AWS, Ai, and WoW setup?"
    )
    assert "dad" in terms
    assert "aws" in terms
    assert "ai" in terms
    assert "wow" in terms
    assert "decide" in terms
    assert "setup" in terms


def test_memory_queue_auto_halves_dense_slice_on_output_limit():
    base = datetime(2026, 9, 30, 18, 0, tzinfo=UTC)
    messages = [
        Message(
            id=uuid4(),
            role="user" if i % 2 == 0 else "assistant",
            content=f"Turn {i} discussing MacBook Air setup and AWS server termination.",
            created_at=base + timedelta(seconds=i * 10),
        )
        for i in range(6)
    ]
    stub = _V2MemoryStub(messages, [])
    calls = 0

    async def flaky_complete(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("Truncated JSON from output limit")
        return json.dumps(
            {
                "episode": "2026-09-30: Switched to MacBook Air.",
                "episode_entities": ["MacBook Air"],
                "candidates": [
                    {
                        "kind": "fact",
                        "memory_type": "project",
                        "profile_slot": "projects",
                        "title": "Main Workstation",
                        "markdown": "Uses MacBook Air as primary host.",
                        "entities": ["MacBook Air"],
                        "cues": ["laptop", "machine", "host"],
                    }
                ],
            }
        )

    fake_inf = SimpleNamespace(
        evaluate_decisions=AsyncMock(
            return_value={"should_save_memory": 0.9, "should_record_episode": 0.8}
        ),
        complete_text=AsyncMock(side_effect=flaky_complete),
    )
    queue = MemoryQueue(
        stub, agent_keys=lambda: ["alpha"], inference=fake_inf, idle_delay=timedelta(0)
    )
    processed = asyncio.run(queue.poll_once())
    assert processed == 1
    assert calls == 2
    # Cursor advanced cleanly to the midpoint (messages[2]) rather than deadlocking!
    assert stub.conversation.memory_extracted_through_message_id == messages[2].id
    assert any(m.title == "Main Workstation" for m in stub.memories)


def test_episodic_observations_format_chronologically():
    t1 = datetime(2026, 9, 30, 12, 0, tzinfo=UTC)
    t2 = datetime(2026, 10, 2, 12, 0, tzinfo=UTC)
    obs = [
        MemoryObservation(
            id=uuid4(),
            agent_key="alpha",
            observed_date="2026-10-02",
            created_at=t2,
            content="Configured morning briefings.",
            entities=["Briefings"],
        ),
        MemoryObservation(
            id=uuid4(),
            agent_key="alpha",
            observed_date="2026-09-30",
            created_at=t1,
            content="Switched host to MacBook Air.",
            entities=["MacBook Air"],
        ),
    ]
    formatted = format_episodic_observations(obs)
    assert formatted.index("[2026-09-30]") < formatted.index("[2026-10-02]")

    # Under a tight char budget, the NEWEST observation is always preserved rather than truncated off.
    tight = format_episodic_observations(obs, max_chars=125)
    assert "[2026-10-02]" in tight
    assert "Configured morning briefings." in tight


def test_recall_threshold_keeps_exact_lexical_and_blocks_weak_semantic_noise():
    from kadan.api.memory_context import _passes_recall_threshold

    assert _passes_recall_threshold(0.0433, ["lexical"]) is True
    assert _passes_recall_threshold(0.0435, ["entity"]) is True
    assert _passes_recall_threshold(0.042, ["semantic"]) is False
    assert _passes_recall_threshold(0.060, ["semantic"]) is True


def test_overflow_tier1_memory_is_not_black_holed_from_archival_recall():
    from kadan.api.memory_context import recall_archival_memories

    loaded_core = _mem(
        "Core Pref 1",
        "Always loaded",
        memory_type="preference",
        profile_slot="preferences",
    )
    overflow_wow = _mem(
        "Weekly WoW Raid Schedule",
        "Main raid Fridays 8pm, Alt raid Mondays 8pm.",
        memory_type="preference",
        profile_slot="preferences",
        entities=["WoW"],
    )
    stub = _V2MemoryStub([], [loaded_core, overflow_wow])
    recalled = asyncio.run(
        recall_archival_memories(
            stub,
            "alpha",
            "When is my WoW raid?",
            exclude_ids={loaded_core.id},
        )
    )
    assert [item["title"] for item in recalled] == ["Weekly WoW Raid Schedule"]


def test_fetch_active_memories_paginates_past_200_and_merge_caps_cues():
    from kadan.api.memory_context import fetch_active_memories
    from kadan.runner.memory_queue import MAX_CUES, merge_capped_strings

    all_mems = [_mem(f"Mem {i}", f"Body {i}") for i in range(250)]

    class _PagedServices:
        client = object()

        async def list_resource_kinds(self, key, kinds, *, q="", limit=200, offset=0):
            return all_mems[offset : offset + limit]

    fetched = asyncio.run(fetch_active_memories(_PagedServices(), "alpha"))
    assert len(fetched) == 250

    merged = merge_capped_strings(
        [f"old_{i}" for i in range(60)],
        [f"new_{i}" for i in range(20)],
        max_len=MAX_CUES,
    )
    assert len(merged) == 64
    assert "new_19" in merged
    assert "old_0" not in merged


def test_dream_agent_isolates_phase_errors_so_rebalance_still_runs():
    base = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    overflow_projects = [
        _mem(
            f"Proj {i}",
            f"Details {i}",
            memory_type="project",
            profile_slot="projects",
            updated_at=base + timedelta(minutes=i),
        )
        for i in range(7)
    ]
    stub = _V2MemoryStub([], overflow_projects)
    for i in range(25):
        stub.observations.append(
            MemoryObservation(
                id=uuid4(),
                agent_key="alpha",
                observed_date="2026-10-01",
                created_at=base + timedelta(hours=i),
                content=f"Event #{i}",
                entities=["Work"],
            )
        )
    # Force reflection + dedup LLM calls to fail; rebalance MUST still run cleanly!
    fake_inf = SimpleNamespace(
        complete_text=AsyncMock(side_effect=ValueError("output limit"))
    )
    dreamer = MemoryDreamer(stub, agent_keys=lambda: ["alpha"], inference=fake_inf)
    changed = asyncio.run(
        dreamer.dream_agent("alpha", model_id="qwen4-35b-q4-engram-q4")
    )
    assert changed is True
    active_projects = [
        m
        for m in stub.memories
        if m.valid_until is None and m.profile_slot == "projects"
    ]
    assert len(active_projects) == 5


class _V2MemoryStub:
    def __init__(
        self,
        messages: list[Message],
        memories: list[Resource],
        persona: Resource | None = None,
    ):
        now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
        self.client = object()
        self.settings = SimpleNamespace(hikari_url="http://unused")
        self.conversation = Resource(
            id=uuid4(),
            agent_key="alpha",
            kind=ResourceKind.CONVERSATION,
            title="Chat",
            messages=messages,
            version=1,
            created_at=now,
            updated_at=now,
        )
        self.memories: list[Resource] = list(memories)
        self.observations: list[MemoryObservation] = []
        self.persona = persona
        self.persona_saves: list[str] = []
        self.superseded_calls: list[dict] = []
        self.reflected_calls: list[dict] = []
        self.conversations = SimpleNamespace(all=self._list_convs)

    async def _list_convs(self, key, kind):
        return [self.conversation]

    async def inference_status(self):
        return SimpleNamespace(state="ready", model_id="qwen4-35b-q4-engram-q4")

    async def agent_persona(self, key):
        return self.persona

    async def save_agent_persona(self, key, *, markdown, expected_version, title=None):
        self.persona_saves.append(markdown)
        self.persona = self.persona.model_copy(
            update={"markdown": markdown, "version": self.persona.version + 1}
        )
        return self.persona

    async def list_resource_kinds(self, key, kinds, *, q="", limit=200, offset=0):
        return [
            m for m in self.memories if m.deleted_at is None and m.valid_until is None
        ]

    async def json_request(self, service, method, path, **kwargs):
        body = kwargs.get("json", {})
        if path == "/api/agent-runs":
            return []
        if path in {"/api/image-jobs", "/api/plugin-jobs"}:
            return []
        if path == "/api/agents/alpha/memories/recall" and method == "POST":
            q = str(body.get("query", "")).casefold()
            hits = []
            for mem in self.memories:
                if mem.deleted_at is not None or mem.valid_until is not None:
                    continue
                hay = f"{mem.title} {mem.markdown} {' '.join(mem.entities)} {' '.join(mem.cues)}".casefold()
                if any(tok in hay for tok in q.split() if len(tok) >= 3):
                    hits.append(
                        {
                            "memory": mem.model_dump(mode="json"),
                            "score": 0.9,
                            "match_reasons": ["lexical"],
                        }
                    )
            return {"hits": hits[: int(body.get("limit", 5))]}
        if path.startswith("/api/agents/alpha/memories/") and path.endswith(
            "/supersede"
        ):
            mid = UUID(path.split("/")[-2])
            self.superseded_calls.append({"id": mid, **body})
            target = next(m for m in self.memories if m.id == mid)
            now = datetime.now(UTC)
            rep = None
            if body.get("replacement"):
                r = body["replacement"]
                rep = _mem(
                    r["title"],
                    r["markdown"],
                    memory_type=r.get("memory_type", "fact"),
                    profile_slot=r.get("profile_slot"),
                    entities=r.get("entities", []),
                    cues=r.get("cues", []),
                )
                self.memories.append(rep)
            sup = target.model_copy(
                update={
                    "valid_until": now,
                    "superseded_by_id": rep.id if rep else None,
                    "profile_slot": None,
                    "version": target.version + 1,
                }
            )
            self.memories = [sup if m.id == mid else m for m in self.memories]
            return {
                "superseded": sup.model_dump(mode="json"),
                "replacement": rep.model_dump(mode="json") if rep else None,
            }
        if path == "/api/agents/alpha/memories/duplicates":
            active = [m for m in self.memories if m.valid_until is None]
            if len(active) >= 2:
                return [
                    {
                        "first": active[0].model_dump(mode="json"),
                        "second": active[1].model_dump(mode="json"),
                        "similarity": 0.88,
                    }
                ]
            return []
        if path == "/api/agents/alpha/resources" and method == "GET":
            params = kwargs.get("params") or {}
            slot_filter = params.get("profile_slot")
            return [
                m.model_dump(mode="json")
                for m in self.memories
                if m.deleted_at is None
                and m.valid_until is None
                and (slot_filter is None or m.profile_slot == slot_filter)
            ]
        if path == "/api/agents/alpha/resources" and method == "POST":
            created = _mem(
                body["title"],
                body["markdown"],
                memory_type=body.get("memory_type", "fact"),
                profile_slot=body.get("profile_slot"),
                entities=body.get("entities", []),
                cues=body.get("cues", []),
                tags=body.get("tags", []),
            )
            self.memories.append(created)
            return created.model_dump(mode="json")
        if path.startswith("/api/agents/alpha/resources/") and method == "PUT":
            if path.endswith("/memory-state"):
                updates = {}
                if "memory_extracted_through_message_id" in body:
                    updates["memory_extracted_through_message_id"] = UUID(
                        body["memory_extracted_through_message_id"]
                    )
                self.conversation = self.conversation.model_copy(update=updates)
                return self.conversation.model_dump(mode="json")
            mid = UUID(path.rsplit("/", 1)[-1])
            for idx, m in enumerate(self.memories):
                if m.id == mid:
                    updated = m.model_copy(
                        update={
                            "title": body.get("title", m.title),
                            "markdown": body.get("markdown", m.markdown),
                            "profile_slot": body.get("profile_slot", m.profile_slot),
                            "tags": body.get("tags", m.tags),
                            "version": m.version + 1,
                        }
                    )
                    self.memories[idx] = updated
                    return updated.model_dump(mode="json")
        if path == "/api/agents/alpha/memory-observations" and method == "POST":
            obs = MemoryObservation(
                id=uuid4(),
                agent_key="alpha",
                observed_date=body["observed_date"],
                created_at=datetime.now(UTC),
                content=body["content"],
                entities=body.get("entities", []),
                importance=body.get("importance", 0.65),
            )
            self.observations.append(obs)
            return obs.model_dump(mode="json")
        if path == "/api/agents/alpha/memory-observations" and method == "GET":
            return [
                o.model_dump(mode="json") for o in self.observations if not o.compacted
            ]
        if path == "/api/agents/alpha/memory-observations/reflect" and method == "POST":
            self.reflected_calls.append(body)
            comp_ids = {UUID(x) for x in body["compacted_ids"]}
            self.observations = [
                o.model_copy(update={"compacted": True}) if o.id in comp_ids else o
                for o in self.observations
            ]
            created = []
            for s in body["summary_observations"]:
                obs = MemoryObservation(
                    id=uuid4(),
                    agent_key="alpha",
                    observed_date=s["observed_date"],
                    created_at=datetime.now(UTC),
                    content=s["content"],
                    entities=s.get("entities", []),
                    importance=s.get("importance", 0.75),
                )
                self.observations.append(obs)
                created.append(obs.model_dump(mode="json"))
            return created
        raise AssertionError(f"Unexpected {method} {path}")


def test_memory_queue_v2_retrieve_then_reconcile_supersedes_and_resolves():
    base = datetime(2026, 9, 30, 18, 0, tzinfo=UTC)
    old_aws = _mem(
        "AI Server Plan",
        "Hosting the agent on AWS GPU servers.",
        memory_type="project",
        profile_slot="projects",
        entities=["AWS"],
        cues=["server", "hosting", "machine"],
    )
    aws_todo = _mem(
        "AWS Cleanup Task",
        "Need to terminate both AWS test servers.",
        memory_type="project",
        entities=["AWS"],
        cues=["terminate", "cleanup", "servers"],
    )
    messages = [
        Message(
            id=uuid4(),
            role="user",
            content="Your MacBook Air is connected now. You have full freedom on it, just ping me for logins. I terminated both AWS servers.",
            created_at=base,
        ),
        Message(
            id=uuid4(),
            role="assistant",
            content="Got it! Switching over to the MacBook Air and noting both AWS servers are terminated.",
            created_at=base + timedelta(seconds=10),
        ),
    ]
    stub = _V2MemoryStub(messages, [old_aws, aws_todo])

    extract_out = json.dumps(
        {
            "episode": "2026-09-30: Switched main machine from AWS to MacBook Air and terminated both AWS servers.",
            "episode_entities": ["MacBook Air", "AWS"],
            "episode_importance": 0.9,
            "candidates": [
                {
                    "kind": "state_change",
                    "memory_type": "project",
                    "profile_slot": "projects",
                    "title": "Main Workstation",
                    "markdown": "Primary host is the MacBook Air with full local freedom (ping for logins).",
                    "entities": ["MacBook Air"],
                    "cues": ["laptop", "server", "hosting", "machine", "permissions"],
                    "replaces_hint": "AWS AI server plan",
                },
                {
                    "kind": "resolution",
                    "memory_type": "project",
                    "profile_slot": None,
                    "title": "AWS Cleanup Completed",
                    "markdown": "Both AWS test servers were terminated.",
                    "entities": ["AWS"],
                    "cues": ["terminate", "cleanup", "servers"],
                    "replaces_hint": "AWS Cleanup Task",
                },
            ],
        }
    )
    reconcile_out = json.dumps(
        {
            "decisions": [
                {
                    "candidate_index": 0,
                    "operation": "supersede",
                    "target_id": str(old_aws.id),
                    "title": "Main Workstation",
                    "markdown": "Primary host is the MacBook Air with full local freedom (ping for logins).",
                    "profile_slot": "projects",
                    "entities": ["MacBook Air"],
                    "cues": ["laptop", "server", "hosting", "machine", "permissions"],
                },
                {
                    "candidate_index": 1,
                    "operation": "resolve",
                    "target_id": str(aws_todo.id),
                },
            ]
        }
    )
    fake_inf = SimpleNamespace(
        evaluate_decisions=AsyncMock(
            return_value={
                "should_save_memory": 0.91,
                "should_record_episode": 0.88,
            }
        ),
        complete_text=AsyncMock(side_effect=[extract_out, reconcile_out]),
    )
    queue = MemoryQueue(
        stub, agent_keys=lambda: ["alpha"], inference=fake_inf, idle_delay=timedelta(0)
    )
    processed = asyncio.run(queue.poll_once())
    assert processed == 1
    assert len(stub.superseded_calls) == 2
    active = [m for m in stub.memories if m.valid_until is None]
    assert [m.title for m in active] == ["Main Workstation"]
    assert len(stub.observations) == 1
    assert "MacBook Air" in stub.observations[0].content

    # Snapshot now contains both Tier 1 Working Profile and Tier 2 Episodic Timeline!
    snap, _ = asyncio.run(build_core_memories_snapshot(stub, "alpha"))
    assert "Main Workstation" in snap
    assert "Recent episodic timeline" in snap
    assert "[2026-09-30]" in snap


def test_memory_dreamer_reflects_observations_merges_duplicates_and_rebalances_profile():
    base = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    dup1 = _mem(
        "Morning Routine",
        "Wakes at 7am weekdays.",
        memory_type="preference",
        profile_slot="preferences",
        updated_at=base,
    )
    dup2 = _mem(
        "Weekday Wake Time",
        "Wakes at 7am weekdays and wants a morning briefing.",
        memory_type="preference",
        profile_slot="preferences",
        updated_at=base + timedelta(hours=1),
    )
    overflow_projects = [
        _mem(
            f"Proj {i}",
            f"Details {i}",
            memory_type="project",
            profile_slot="projects",
            updated_at=base + timedelta(minutes=i),
        )
        for i in range(7)
    ]
    hot_archival = _mem(
        "Always Ping Logins",
        "Always ask before entering credentials.",
        memory_type="correction",
        profile_slot=None,
        recall_count=6,
        confidence=0.92,
    )
    stub = _V2MemoryStub([], [dup1, dup2, *overflow_projects, hot_archival])
    for i in range(25):
        stub.observations.append(
            MemoryObservation(
                id=uuid4(),
                agent_key="alpha",
                observed_date=f"2026-10-{(i % 20) + 1:02d}",
                created_at=base + timedelta(hours=i),
                content=f"Daily event #{i}",
                entities=["Work"],
            )
        )

    reflect_out = json.dumps(
        {
            "summaries": [
                {
                    "observed_date": "2026-10-15",
                    "content": "Completed initial October project milestones.",
                    "entities": ["Work"],
                    "importance": 0.85,
                }
            ]
        }
    )
    dedup_out = json.dumps(
        {
            "actions": [
                {
                    "pair_index": 0,
                    "action": "merge",
                    "title": "Morning Routine",
                    "markdown": "Wakes at 7am weekdays and prefers a concise morning briefing.",
                    "entities": ["Andrew"],
                    "cues": ["morning", "wake", "briefing"],
                }
            ]
        }
    )
    fake_inf = SimpleNamespace(
        complete_text=AsyncMock(side_effect=[reflect_out, dedup_out])
    )
    dreamer = MemoryDreamer(stub, agent_keys=lambda: ["alpha"], inference=fake_inf)

    did_work = asyncio.run(
        dreamer.dream_agent("alpha", model_id="qwen4-35b-q4-engram-q4")
    )
    assert did_work is True
    # 1. Observations reflected from 25 down to 8 recent + 1 milestone = 9 active.
    assert len(stub.reflected_calls) == 1
    assert len([o for o in stub.observations if not o.compacted]) == 9
    # 2. Duplicate pair merged and older duplicate retired.
    assert len(stub.superseded_calls) == 1
    assert stub.superseded_calls[0]["id"] == dup1.id
    # 3. Overflow projects demoted from 7 down to cap 5; hot archival correction promoted!
    active_projects = [
        m
        for m in stub.memories
        if m.valid_until is None and m.profile_slot == "projects"
    ]
    assert len(active_projects) == 5
    promoted = next(m for m in stub.memories if m.id == hot_archival.id)
    assert promoted.profile_slot == "corrections"


def test_sanitize_cues_drops_generic_filler_and_keeps_situation_phrases():
    from kadan.runner.memory_queue import sanitize_cues

    cleaned = sanitize_cues(
        [
            "work",
            "chat",
            "project",
            "code",
            "complex discussions",
            "deep brainstorming",
            "WoW",
            "diet",
            "a",
            "Complex Discussions",
        ]
    )
    assert "work" not in cleaned
    assert "chat" not in cleaned
    assert "project" not in cleaned
    assert "code" not in cleaned
    assert "a" not in cleaned
    assert "Complex Discussions" in cleaned
    assert "deep brainstorming" in cleaned
    assert "WoW" in cleaned
    assert "diet" in cleaned


def test_select_turn_slice_never_clips_messages_past_cursor():
    from kadan.runner.memory_queue import select_turn_slice

    base = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)
    messages = [
        Message(
            id=uuid4(),
            role="user" if i % 2 == 0 else "assistant",
            content=f"Turn {i}: " + ("technical coding discussion " * 35),
            created_at=base + timedelta(seconds=i * 15),
        )
        for i in range(16)
    ]
    selected = select_turn_slice(messages, max_messages=12, max_chars=2500)
    assert 1 <= len(selected) < len(messages)
    # Every selected message fits inside the char cap without clipping off later turns.
    assert len(selected) <= 3


def test_stage2_reconcile_pulls_same_slot_peers_for_low_overlap_superseding():
    base = datetime(2026, 9, 30, 12, 0, tzinfo=UTC)
    old_avatar = _mem(
        "Ai's cat-mage avatar",
        "Ai's active avatar on 2026-09-30 is a cat-mage design.",
        memory_type="identity",
        profile_slot="identity",
        entities=["Ai"],
        cues=["cat mage", "avatar"],
        updated_at=base,
    )
    messages = [
        Message(
            id=uuid4(),
            role="user",
            content="Your new face plus ponytail is the approved 3D baseline now.",
            created_at=base + timedelta(days=2),
        ),
        Message(
            id=uuid4(),
            role="assistant",
            content="Locked in! Using the new face and ponytail as my 3D baseline.",
            created_at=base + timedelta(days=2, seconds=10),
        ),
    ]
    stub = _V2MemoryStub(messages, [old_avatar])

    extract_out = json.dumps(
        {
            "episode": "2026-10-02: Approved new face and ponytail 3D baseline for Ai.",
            "episode_entities": ["Ai"],
            "candidates": [
                {
                    "kind": "fact",
                    "memory_type": "identity",
                    "profile_slot": None,
                    "title": "Ai's approved 3D baseline",
                    "markdown": "New face with ponytail is approved as Ai's 3D baseline.",
                    "entities": ["Ai"],
                    "cues": ["3D look", "ponytail", "appearance"],
                }
            ],
        }
    )
    reconcile_out = json.dumps(
        {
            "decisions": [
                {
                    "candidate_index": 0,
                    "operation": "supersede",
                    "target_id": str(old_avatar.id),
                    "title": "Ai's approved 3D baseline",
                    "markdown": "New face with ponytail is approved as Ai's 3D baseline.",
                    "profile_slot": None,
                    "entities": ["Ai"],
                    "cues": ["3D look", "ponytail", "appearance", "work"],
                }
            ]
        }
    )
    fake_inf = SimpleNamespace(
        evaluate_decisions=AsyncMock(
            return_value={"should_save_memory": 0.9, "should_record_episode": 0.8}
        ),
        complete_text=AsyncMock(side_effect=[extract_out, reconcile_out]),
    )
    queue = MemoryQueue(
        stub, agent_keys=lambda: ["alpha"], inference=fake_inf, idle_delay=timedelta(0)
    )
    processed = asyncio.run(queue.poll_once())
    assert processed == 1
    # Even with low lexical overlap, Stage 2 saw old_avatar via same-slot entity lookup,
    # superseded it, inherited profile_slot="identity", and stripped generic "work" cue.
    assert len(stub.superseded_calls) == 1
    assert stub.superseded_calls[0]["id"] == old_avatar.id
    active = [m for m in stub.memories if m.valid_until is None]
    assert len(active) == 1
    assert active[0].title == "Ai's approved 3D baseline"
    assert active[0].profile_slot == "identity"
    assert "work" not in active[0].cues


def test_dreamer_finds_slot_contradiction_pairs_and_inherits_profile_slot():
    from kadan.runner.memory_dreamer import _find_slot_contradiction_pairs

    base = datetime(2026, 9, 30, 12, 0, tzinfo=UTC)
    old_avatar = _mem(
        "Ai's cat-mage avatar",
        "Active avatar set on 2026-09-30 is a cat-mage design.",
        memory_type="identity",
        profile_slot="identity",
        entities=["Ai"],
        updated_at=base,
    )
    new_baseline = _mem(
        "Ai's new face + ponytail 3D baseline",
        "Approved 3D baseline look for Ai on 2026-10-02 is new face with ponytail.",
        memory_type="identity",
        profile_slot=None,
        entities=["Ai"],
        updated_at=base + timedelta(days=2),
    )
    pairs = _find_slot_contradiction_pairs([old_avatar, new_baseline], seen_pairs=set())
    assert len(pairs) == 1
    assert pairs[0][0].id == old_avatar.id
    assert pairs[0][1].id == new_baseline.id
    assert "identity" in pairs[0][2]

    # Run Dreamer consolidation with NO vector duplicates returned; contradiction pass still retires old_avatar
    # and transfers profile_slot="identity" onto new_baseline.
    stub = _V2MemoryStub([], [old_avatar, new_baseline])
    orig_json_request = stub.json_request

    async def no_vector_dups(service, method, path, **kwargs):
        if path == "/api/agents/alpha/memories/duplicates":
            return []
        return await orig_json_request(service, method, path, **kwargs)

    stub.json_request = no_vector_dups
    contradiction_out = json.dumps(
        {
            "actions": [
                {
                    "pair_index": 0,
                    "action": "supersede_first",
                }
            ]
        }
    )
    fake_inf = SimpleNamespace(complete_text=AsyncMock(return_value=contradiction_out))
    dreamer = MemoryDreamer(stub, agent_keys=lambda: ["alpha"], inference=fake_inf)
    changed = asyncio.run(
        dreamer.dream_agent("alpha", model_id="qwen4-35b-q4-engram-q4")
    )
    assert changed is True
    assert len(stub.superseded_calls) == 1
    assert stub.superseded_calls[0]["id"] == old_avatar.id
    promoted = next(m for m in stub.memories if m.id == new_baseline.id)
    assert promoted.profile_slot == "identity"


def test_dreamer_pairs_cross_domain_slot_memory_by_event_time_not_wall_clock():
    from kadan.runner.memory_dreamer import _find_slot_contradiction_pairs

    # Mirrors real 10-week export replay: cat-mage has slot="identity" + type="project",
    # face+ponytail has slot=None + type="project", written only 5 minutes apart in DB
    # but 2 days apart in valid_from!
    write_time = datetime(2026, 12, 7, 19, 30, tzinfo=UTC)
    old_avatar = _mem(
        "Ai's cat-mage avatar",
        "Active avatar set on 2026-09-30 is a cat-mage design.",
        memory_type="project",
        profile_slot="identity",
        entities=["Ai"],
        updated_at=write_time,
    ).model_copy(update={"valid_from": datetime(2026, 9, 30, 12, 0, tzinfo=UTC)})
    new_baseline = _mem(
        "Ai's new face + ponytail is the approved 3D character baseline",
        "Approved 3D character baseline look for Ai on 2026-10-02 is new face with ponytail.",
        memory_type="project",
        profile_slot=None,
        entities=["Ai"],
        updated_at=write_time + timedelta(minutes=5),
    ).model_copy(update={"valid_from": datetime(2026, 10, 2, 12, 0, tzinfo=UTC)})

    pairs = _find_slot_contradiction_pairs([old_avatar, new_baseline], seen_pairs=set())
    assert len(pairs) == 1
    assert pairs[0][0].id == old_avatar.id
    assert pairs[0][1].id == new_baseline.id


def test_stage2_noop_enriches_existing_memory_with_novel_situation_cues():
    base = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    existing = _mem(
        "Voice-first communication preference",
        "Prefers voice calls for big findings; headline in chat first.",
        memory_type="preference",
        profile_slot="preferences",
        entities=["Andrew"],
        cues=["voice", "call me", "phone"],
        updated_at=base,
    )
    messages = [
        Message(
            id=uuid4(),
            role="user",
            content="For complex discussions and brainstorming, let's switch to a voice call.",
            created_at=base + timedelta(days=3),
        ),
        Message(
            id=uuid4(),
            role="assistant",
            content="Sounds good, I'll ask to call for complex discussions.",
            created_at=base + timedelta(days=3, seconds=10),
        ),
    ]
    stub = _V2MemoryStub(messages, [existing])
    orig_json_request = stub.json_request

    async def persist_cues(service, method, path, **kwargs):
        result = await orig_json_request(service, method, path, **kwargs)
        if (
            method == "PUT"
            and path == f"/api/agents/alpha/resources/{existing.id}"
            and "cues" in (kwargs.get("json") or {})
        ):
            for idx, m in enumerate(stub.memories):
                if m.id == existing.id:
                    stub.memories[idx] = m.model_copy(
                        update={"cues": kwargs["json"]["cues"]}
                    )
        return result

    stub.json_request = persist_cues
    extract_out = json.dumps(
        {
            "episode": None,
            "candidates": [
                {
                    "kind": "fact",
                    "memory_type": "preference",
                    "profile_slot": "preferences",
                    "title": "Voice calls for complex discussions",
                    "markdown": "Prefers voice calls for complex discussions and brainstorming.",
                    "entities": ["Andrew"],
                    "cues": ["complex discussions", "deep brainstorming", "work"],
                }
            ],
        }
    )
    reconcile_out = json.dumps(
        {
            "decisions": [
                {
                    "candidate_index": 0,
                    "operation": "noop",
                    "target_id": str(existing.id),
                }
            ]
        }
    )
    fake_inf = SimpleNamespace(
        evaluate_decisions=AsyncMock(
            return_value={"should_save_memory": 0.9, "should_record_episode": 0.5}
        ),
        complete_text=AsyncMock(side_effect=[extract_out, reconcile_out]),
    )
    queue = MemoryQueue(
        stub, agent_keys=lambda: ["alpha"], inference=fake_inf, idle_delay=timedelta(0)
    )
    processed = asyncio.run(queue.poll_once())
    assert processed == 1
    updated = next(m for m in stub.memories if m.id == existing.id)
    assert "complex discussions" in updated.cues
    assert "deep brainstorming" in updated.cues
    assert "work" not in updated.cues


def test_weak_archival_neighbor_filter_skips_reconcile_llm_for_unrelated_facts():
    from kadan.runner.memory_queue import MemoryCandidate

    unrelated = _mem(
        "Han's POS vendor is SPOT",
        "Han uses SPOT for restaurant point-of-sale and wants to build his own.",
        memory_type="fact",
        entities=["Han", "SPOT"],
    )
    related = _mem(
        "Never replace existing UI design",
        "Never replace existing UI design when wiring backend APIs in Kadan.",
        memory_type="correction",
        entities=["Kadan"],
    )
    stub = _V2MemoryStub([], [unrelated, related])
    fake_inf = SimpleNamespace(
        complete_text=AsyncMock(
            return_value=json.dumps(
                {
                    "decisions": [
                        {
                            "candidate_index": 0,
                            "operation": "noop",
                            "target_id": str(related.id),
                        }
                    ]
                }
            )
        )
    )
    queue = MemoryQueue(stub, agent_keys=lambda: ["alpha"], inference=fake_inf)
    now = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)

    # 1. Distinct archival fact matching only one accidental word ("spot") skips LLM reconcile!
    ramen_fact = MemoryCandidate(
        kind="fact",
        memory_type="fact",
        profile_slot=None,
        title="Favorite ramen spot in Seattle",
        markdown="Andrew loves tonkotsu ramen in Capitol Hill Seattle.",
        entities=["Seattle"],
        cues=["seattle ramen"],
    )
    applied = asyncio.run(
        queue._reconcile_and_apply(
            agent_key="alpha",
            conversation_id=uuid4(),
            source_message_id=uuid4(),
            observed_at=now,
            candidates=[ramen_fact],
            model_id="qwen4-35b-q4-engram-q8",
            filter_weak_archival_neighbors=True,
        )
    )
    assert applied == 1
    assert fake_inf.complete_text.await_count == 0
    assert any(m.title == "Favorite ramen spot in Seattle" for m in stub.memories)

    # 2. Substantively overlapping fact STILL calls reconcile LLM!
    ui_fact = MemoryCandidate(
        kind="fact",
        memory_type="correction",
        profile_slot=None,
        title="Never replace existing UI design when wiring APIs",
        markdown="Keep the existing Kadan UI design intact when wiring backend APIs.",
        entities=["Kadan"],
        cues=["kadan ui design"],
    )
    asyncio.run(
        queue._reconcile_and_apply(
            agent_key="alpha",
            conversation_id=uuid4(),
            source_message_id=uuid4(),
            observed_at=now,
            candidates=[ui_fact],
            model_id="qwen4-35b-q4-engram-q8",
            filter_weak_archival_neighbors=True,
        )
    )
    assert fake_inf.complete_text.await_count == 1


def test_memory_dreamer_caches_kept_pairs_until_version_changes():
    base = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    mem_a = _mem(
        "Morning Coffee",
        "Andrew drinks black coffee in the morning.",
        memory_type="preference",
        profile_slot="preferences",
        updated_at=base,
    )
    mem_b = _mem(
        "Evening Tea",
        "Andrew drinks herbal tea at night.",
        memory_type="preference",
        profile_slot="preferences",
        updated_at=base + timedelta(hours=1),
    )
    stub = _V2MemoryStub([], [mem_a, mem_b])
    keep_out = json.dumps({"actions": [{"pair_index": 0, "action": "keep"}]})
    fake_inf = SimpleNamespace(complete_text=AsyncMock(return_value=keep_out))
    dreamer = MemoryDreamer(stub, agent_keys=lambda: ["alpha"], inference=fake_inf)

    # First pass evaluates the pair and caches "keep" by (id, version).
    asyncio.run(
        dreamer.dream_agent(
            "alpha",
            model_id="qwen4-35b-q4-engram-q8",
            reasoning_tokens=128,
        )
    )
    assert fake_inf.complete_text.await_count == 1
    assert fake_inf.complete_text.await_args.kwargs["reasoning_tokens"] == 128

    # Second pass with unchanged versions skips the LLM call completely!
    asyncio.run(dreamer.dream_agent("alpha", model_id="qwen4-35b-q4-engram-q8"))
    assert fake_inf.complete_text.await_count == 1

    # Once either memory's version bumps, the pair is re-evaluated.
    stub.memories[0] = stub.memories[0].model_copy(
        update={"version": mem_a.version + 1}
    )
    asyncio.run(dreamer.dream_agent("alpha", model_id="qwen4-35b-q4-engram-q8"))
    assert fake_inf.complete_text.await_count == 2


def test_fetch_core_memories_uses_core_only_and_small_agent_fallback():
    core_mem = _mem(
        "Andrew's Stack",
        "Uses Python and Rust.",
        memory_type="fact",
        profile_slot="identity",
    )
    archival_mems = [
        _mem(f"Archival #{i}", f"Historical detail #{i}", memory_type="fact")
        for i in range(8)
    ]

    # 1. With slotted/core memories, only one core_only=True request is made.
    calls: list[dict] = []

    class _CoreOnlyStub:
        client = object()

        async def list_resource_kinds(
            self, agent_key, kinds, *, limit=100, offset=0, core_only=False
        ):
            calls.append({"limit": limit, "offset": offset, "core_only": core_only})
            if core_only:
                return [core_mem]
            return [core_mem, *archival_mems][:limit]

    result = asyncio.run(fetch_core_memories(_CoreOnlyStub(), "alpha"))
    assert [m.id for m in result] == [core_mem.id]
    assert calls == [{"limit": 200, "offset": 0, "core_only": True}]

    # 2. With no core memories on a small untagged agent (<=5), falls back to a 6-row check.
    small_calls: list[dict] = []

    class _SmallUntaggedStub:
        client = object()

        async def list_resource_kinds(
            self, agent_key, kinds, *, limit=100, offset=0, core_only=False
        ):
            small_calls.append({"limit": limit, "core_only": core_only})
            if core_only:
                return []
            return archival_mems[:3]

    small_result = asyncio.run(fetch_core_memories(_SmallUntaggedStub(), "alpha"))
    assert len(small_result) == 3
    assert small_calls == [
        {"limit": 200, "core_only": True},
        {"limit": 6, "core_only": False},
    ]

    # 3. With no core memories on a large untagged store (>5), returns [] without full scan.
    class _LargeUntaggedStub:
        client = object()

        async def list_resource_kinds(
            self, agent_key, kinds, *, limit=100, offset=0, core_only=False
        ):
            if core_only:
                return []
            return archival_mems[:limit]

    assert asyncio.run(fetch_core_memories(_LargeUntaggedStub(), "alpha")) == []

    # 4. Legacy stub without core_only kwarg falls back cleanly to fetch_active_memories.
    class _LegacyStub:
        client = object()

        async def list_resource_kinds(self, agent_key, kinds, *, limit=100, offset=0):
            return [core_mem] if offset == 0 else []

    legacy_result = asyncio.run(fetch_core_memories(_LegacyStub(), "alpha"))
    assert [m.id for m in legacy_result] == [core_mem.id]


def test_extract_recall_terms_strips_contractions_and_casual_filler():
    assert extract_recall_terms("Good morning! How'd you do?") == []
    assert extract_recall_terms("Sounds good, thanks! I'm alright though.") == []
    assert extract_recall_terms("Haha yeah pretty much, we're cool tonight") == []
    terms = extract_recall_terms("What's wrong with Andrew's AMD server RAM slot?")
    assert "amd" in terms
    assert "server" in terms
    assert "ram" in terms
    assert "slot" in terms
    assert "d" not in terms
    assert "s" not in terms


def test_memory_dreamer_reports_active_agent_and_uses_tight_qwen4_budget():
    base = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    mem_a = _mem(
        "Morning Coffee",
        "Andrew drinks black coffee.",
        memory_type="preference",
        profile_slot="preferences",
        updated_at=base,
    )
    mem_b = _mem(
        "Black Coffee Habit",
        "Andrew likes black coffee every morning.",
        memory_type="preference",
        profile_slot="preferences",
        updated_at=base + timedelta(hours=1),
    )
    stub = _V2MemoryStub([], [mem_a, mem_b])
    seen_active: list[set[str]] = []
    seen_kwargs: list[dict] = []

    async def run_test():
        dreamer: MemoryDreamer

        async def fake_complete(*args, **kwargs):
            seen_active.append(dreamer.active_agent_keys())
            seen_kwargs.append(dict(kwargs))
            return json.dumps(
                {
                    "actions": [
                        {
                            "pair_index": 0,
                            "action": "merge",
                            "title": "Morning Coffee",
                            "markdown": "Andrew drinks black coffee every morning.",
                            "entities": ["Andrew"],
                            "cues": ["coffee", "morning"],
                        }
                    ]
                }
            )

        fake_inf = SimpleNamespace(
            active_model=AsyncMock(return_value="qwen4-35b-q4-engram-q8"),
            complete_text=fake_complete,
        )
        dreamer = MemoryDreamer(
            stub,
            agent_keys=lambda: ["alpha"],
            inference=fake_inf,
            idle_delay=timedelta(0),
            min_interval=timedelta(0),
        )
        assert dreamer.active_agent_keys() == set()
        dreamed = await dreamer.poll_once(now=base + timedelta(hours=2))
        assert dreamed == 1
        assert seen_active == [{"alpha"}]
        assert dreamer.active_agent_keys() == set()
        assert seen_kwargs[0]["reasoning_tokens"] == 128
        assert seen_kwargs[0]["max_tokens"] == 1536

    asyncio.run(run_test())


def test_agent_runs_caches_core_ids_per_snapshot_epoch(tmp_path):
    from kadan.api.pydantic_models.agent_runs import AgentRun
    from kadan.api.pydantic_models.resources import Agent
    from kadan.runner.agent_runs import AgentRuns

    instructions = tmp_path / "AGENT.md"
    instructions.write_text("Base instructions.")
    core_mem = _mem(
        "Primary Machine",
        "RTX 4090 Linux workstation.",
        memory_type="fact",
        profile_slot="identity",
    )
    t1 = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    t2 = t1 + timedelta(hours=1)
    user_msg = Message(
        id=uuid4(),
        role="user",
        content="What's up with the AMD server RAM slot?",
        created_at=t1,
    )
    conv_id = uuid4()
    conv = Resource(
        id=conv_id,
        agent_key="alpha",
        kind=ResourceKind.CONVERSATION,
        title="Main",
        messages=[user_msg],
        core_memories_snapshot="- Primary Machine: RTX 4090 Linux workstation.",
        core_memories_refreshed_at=t1,
        version=1,
        created_at=t1,
        updated_at=t1,
    )
    agent = Agent(key="alpha", name="Alpha", created_at=t1)

    core_calls = 0
    recall_excludes: list[list[str]] = []

    class _RunStub:
        client = object()
        settings = SimpleNamespace(
            hikari_url="http://127.0.0.1:8000/hikari",
            agent_instruction_file=str(instructions),
        )

        async def agent(self, key):
            return agent

        async def agent_persona(self, key):
            return None

        async def resource(self, key, rid):
            return conv

        async def list_resource_kinds(
            self, agent_key, kinds, *, limit=100, offset=0, core_only=False
        ):
            nonlocal core_calls
            core_calls += 1
            return [core_mem] if core_only else []

        async def json_request(self, service, method, path, **kwargs):
            if path.endswith("/memories/recall"):
                recall_excludes.append(
                    list((kwargs.get("json") or {}).get("exclude_ids", []))
                )
                return {"hits": []}
            return []

    stub = _RunStub()
    runs = AgentRuns(stub)
    run = AgentRun(
        id=uuid4(),
        agent_key="alpha",
        conversation_id=conv_id,
        trigger_message_id=user_msg.id,
        status="queued",
        version=1,
        created_at=t1,
        updated_at=t1,
    )

    async def run_check():
        nonlocal conv
        # First warm turn fetches core_only once and caches core_ids for (alpha, t1).
        await runs.context(run, limit=20000)
        assert core_calls == 1
        assert recall_excludes[-1] == [str(core_mem.id)]

        # Second turn with same core_memories_refreshed_at hits cache -> 0 extra list calls.
        await runs.context(run, limit=20000)
        assert core_calls == 1
        assert recall_excludes[-1] == [str(core_mem.id)]

        # Advancing core_memories_refreshed_at invalidates the epoch key and refreshes once.
        conv = conv.model_copy(update={"core_memories_refreshed_at": t2})
        await runs.context(run, limit=20000)
        assert core_calls == 2
        assert recall_excludes[-1] == [str(core_mem.id)]

    asyncio.run(run_check())

"""Unit tests for Tsuchi v2 cognitive memory storage, hybrid recall, superseding, and observations."""

from fastapi.testclient import TestClient
from tsuchi.config import Settings
from tsuchi.main import create_app
from tsuchi.models import (
    AgentInput,
    MarkdownContent,
    MemoryObservationInput,
    MemoryObservationReflectInput,
    MemoryRecallRequest,
    MemoryReplacementInput,
    MemorySupersedeInput,
    ResourceKind,
)
from tsuchi.repository import Repository


def _make_repo(tmp_path) -> Repository:
    repo = Repository(tmp_path)
    repo.initialize()
    repo.create_agent(AgentInput(key="alpha", name="Lumi"))
    return repo


def test_hybrid_recall_matches_short_nouns_stems_cues_and_entity_graph(tmp_path):
    repo = _make_repo(tmp_path)
    diet = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="Dietary Restrictions",
            markdown="Strictly gluten-free vegetarian.",
            tags=["food"],
            memory_type="preference",
            profile_slot="preferences",
            entities=["Andrew"],
            cues=["dinner", "lunch", "breakfast", "eat", "restaurant", "meal"],
        ),
    )
    dad_gift = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="Dad Birthday Gift",
            markdown="Bought a cast-iron skillet for Dad's birthday in October.",
            memory_type="event",
            entities=["Dad"],
            cues=["father", "present", "birthday"],
        ),
    )
    dad_hobby = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="Dad Hobbies",
            markdown="Loves smoking brisket on weekends.",
            memory_type="person",
            entities=["Dad"],
            cues=["father", "cooking", "bbq"],
        ),
    )

    # Synonym/cue recall: "dinner" finds "Dietary Restrictions" even though body never says "dinner".
    dinner_hits = repo.recall_memories(
        "alpha", MemoryRecallRequest(query="What should I eat for dinner tonight?")
    )
    assert dinner_hits.hits
    assert dinner_hits.hits[0].memory.id == diet.id
    assert "lexical" in dinner_hits.hits[0].match_reasons

    # Short noun ("dad") + 1-hop entity graph brings back both Dad memories!
    dad_hits = repo.recall_memories(
        "alpha",
        MemoryRecallRequest(
            query="What did I decide about my dad?", touch_recalled=True
        ),
    )
    hit_ids = [h.memory.id for h in dad_hits.hits]
    assert dad_gift.id in hit_ids
    assert dad_hobby.id in hit_ids
    # 2-char Title-Case / lowercase known entity ("Ai" / "ai") still matches!
    ai_name = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="Assistant Name",
            markdown="The assistant is named Ai, pronounced like 'I'.",
            memory_type="identity",
            profile_slot="identity",
            entities=["Ai"],
            cues=["name", "assistant", "Ai"],
        ),
    )
    for query in ("Ai", "ai"):
        ai_hits = repo.recall_memories("alpha", MemoryRecallRequest(query=query))
        assert ai_hits.hits
        assert ai_hits.hits[0].memory.id == ai_name.id
    # touch_recalled increments recall_count in place without bumping version.
    reloaded = repo.get_resource("alpha", dad_gift.id)
    assert reloaded.version == 1
    assert reloaded.recall_count == 1
    assert reloaded.last_recalled_at is not None


def test_supersede_hides_old_memory_from_active_recall_but_keeps_history(tmp_path):
    repo = _make_repo(tmp_path)
    old_aws = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="AI Server Plan",
            markdown="Plans to host the agent on an AWS GPU server.",
            memory_type="project",
            profile_slot="projects",
            entities=["AWS", "AI Server"],
            cues=["hosting", "server", "machine", "cloud"],
        ),
    )
    result = repo.supersede_memory(
        "alpha",
        old_aws.id,
        MemorySupersedeInput(
            replacement=MemoryReplacementInput(
                title="Main Workstation",
                markdown="Switched primary host to MacBook Air; terminated both AWS servers.",
                memory_type="project",
                profile_slot="projects",
                entities=["MacBook Air", "AWS"],
                cues=["hosting", "server", "machine", "laptop"],
            )
        ),
    )
    assert result.superseded.valid_until is not None
    assert result.superseded.profile_slot is None
    assert result.replacement is not None
    assert result.superseded.superseded_by_id == result.replacement.id
    assert result.replacement.supersedes_id == old_aws.id

    # Active listing & recall exclude superseded memory by default.
    active = repo.list_resources("alpha", kind=ResourceKind.MEMORY)
    assert [m.id for m in active] == [result.replacement.id]

    recalled = repo.recall_memories(
        "alpha", MemoryRecallRequest(query="Which server or machine am I using?")
    )
    assert [h.memory.id for h in recalled.hits] == [result.replacement.id]

    # History mode includes superseded memory for UI inspection / audit.
    with_history = repo.list_resources(
        "alpha", kind=ResourceKind.MEMORY, include_superseded=True
    )
    assert {m.id for m in with_history} == {old_aws.id, result.replacement.id}


def test_resolve_without_replacement_marks_completed_plan_inactive(tmp_path):
    repo = _make_repo(tmp_path)
    task = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="Terminate AWS Servers",
            markdown="Need to shut down both AWS test boxes.",
            memory_type="project",
            profile_slot="projects",
            entities=["AWS"],
        ),
    )
    res = repo.supersede_memory("alpha", task.id, MemorySupersedeInput())
    assert res.replacement is None
    assert res.superseded.valid_until is not None
    assert repo.list_resources("alpha", kind=ResourceKind.MEMORY) == []


def test_duplicate_detection_and_observations_lifecycle(tmp_path):
    repo = _make_repo(tmp_path)
    m1 = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="Morning Routine",
            markdown="Wakes up at 7am weekdays and likes a concise morning briefing.",
            memory_type="preference",
            entities=["Andrew"],
            cues=["morning", "wake", "briefing", "routine"],
        ),
    )
    m2 = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="Weekday Morning Routine",
            markdown="Wakes at 7am on weekdays and wants a concise morning briefing.",
            memory_type="preference",
            entities=["Andrew"],
            cues=["morning", "wake", "briefing", "routine"],
        ),
    )
    pairs = repo.find_memory_duplicates("alpha", min_similarity=0.70)
    assert pairs
    assert {pairs[0].first.id, pairs[0].second.id} == {m1.id, m2.id}

    # Tier 2 episodic observations + reflection compaction.
    obs1 = repo.create_memory_observation(
        "alpha",
        MemoryObservationInput(
            observed_date="2026-09-30",
            content="Set up MacBook Air as main host and shut down AWS servers.",
            entities=["MacBook Air", "AWS"],
            importance=0.85,
        ),
    )
    obs2 = repo.create_memory_observation(
        "alpha",
        MemoryObservationInput(
            observed_date="2026-10-01",
            content="Configured weekday 7am and weekend 9am morning briefings.",
            entities=["Morning Briefing"],
            importance=0.7,
        ),
    )
    active_obs = repo.list_memory_observations("alpha")
    assert len(active_obs) == 2

    created = repo.reflect_memory_observations(
        "alpha",
        MemoryObservationReflectInput(
            compacted_ids=[obs1.id, obs2.id],
            summary_observations=[
                MemoryObservationInput(
                    observed_date="2026-10-01",
                    content="Week of Sept 30: Moved host to MacBook Air, retired AWS, set morning briefings.",
                    entities=["MacBook Air", "AWS"],
                    importance=0.9,
                )
            ],
        ),
    )
    assert len(created) == 1
    assert len(repo.list_memory_observations("alpha")) == 1
    assert len(repo.list_memory_observations("alpha", include_compacted=True)) == 3


def test_tsuchi_http_routes_for_recall_supersede_and_observations(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/agents", json={"key": "alpha", "name": "Lumi"}
            ).status_code
            == 201
        )
        created = client.post(
            "/api/agents/alpha/resources",
            json={
                "kind": "memory",
                "title": "WoW Raid Schedule",
                "markdown": "Raids Tuesdays and Thursdays at 8pm EST.",
                "memory_type": "preference",
                "entities": ["WoW"],
                "cues": ["gaming", "raiding", "tuesday", "thursday", "schedule"],
            },
        )
        assert created.status_code == 201
        mem = created.json()
        assert mem["memory_type"] == "preference"
        assert mem["valid_from"] is not None

        # Partial PUT without memory metadata preserves memory_type, entities, cues!
        updated = client.put(
            f"/api/agents/alpha/resources/{mem['id']}",
            json={
                "kind": "memory",
                "title": "WoW Raid Schedule",
                "markdown": "Raids Tuesdays and Thursdays at 8:30pm EST.",
                "expected_version": 1,
            },
        )
        assert updated.status_code == 200
        assert updated.json()["entities"] == ["WoW"]
        assert "raiding" in updated.json()["cues"]

        recalled = client.post(
            "/api/agents/alpha/memories/recall",
            json={"query": "When do I game on Thursdays?"},
        )
        assert recalled.status_code == 200
        hits = recalled.json()["hits"]
        assert len(hits) == 1
        assert hits[0]["memory"]["id"] == mem["id"]

        # Observations route round-trip.
        obs = client.post(
            "/api/agents/alpha/memory-observations",
            json={
                "observed_date": "2026-10-05",
                "content": "Adjusted WoW raid start to 8:30pm EST.",
                "entities": ["WoW"],
            },
        )
        assert obs.status_code == 201
        listed = client.get("/api/agents/alpha/memory-observations")
        assert listed.status_code == 200
        assert len(listed.json()) == 1

        # Deleting agent cleanly removes all memory index & observation rows without FK errors.
        deleted = client.delete("/api/agents/alpha")
        assert deleted.status_code == 204


def test_recall_idf_entity_scoring_ranks_rare_entity_above_common_project_entity(
    tmp_path,
):
    repo = _make_repo(tmp_path)

    # Create 35 generic Kadan memories so 'kadan' has high document frequency.
    for i in range(35):
        repo.create_resource(
            "alpha",
            MarkdownContent(
                kind=ResourceKind.MEMORY,
                title=f"Kadan PR Note #{i}",
                markdown=f"General Kadan repository status update #{i} on PR checks.",
                memory_type="project",
                entities=["Kadan"],
                cues=["kadan pr", "repo status"],
            ),
        )

    # Create 1 rare memory with entity 'docstrings' (plus 'ghalrym/Kadan', not bare 'Kadan').
    docstrings = repo.create_resource(
        "alpha",
        MarkdownContent(
            kind=ResourceKind.MEMORY,
            title="Docstring convention on functions",
            markdown="Include concise docstrings on functions and methods in Kadan PRs.",
            memory_type="correction",
            entities=["ghalrym/Kadan", "docstrings"],
            cues=["docstrings", "function docs", "code readability"],
        ),
    )

    resp = repo.recall_memories(
        "alpha",
        MemoryRecallRequest(
            query="how do I want docstrings handled in Kadan PRs?",
            limit=6,
            touch_recalled=False,
        ),
    )
    assert resp.hits
    assert resp.hits[0].memory.id == docstrings.id
    assert "entity" in resp.hits[0].match_reasons

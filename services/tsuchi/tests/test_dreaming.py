"""Unit tests for durable Sleep & Dreaming v1 storage in Tsuchi."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from tsuchi.config import Settings
from tsuchi.main import create_app
from tsuchi.models import (
    LOCAL_TRAINABLE_HARNESSES,
    AgentDreamDatasetItemCreate,
    AgentDreamRunCreate,
    AgentDreamRunUpdate,
    AgentInput,
    ExportManifest,
    utc_now,
)
from tsuchi.repository import Repository


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as test_client:
        yield test_client, tmp_path


def _create_agent(test_client: TestClient, key: str = "kadan", name: str = "Kadan"):
    response = test_client.post("/api/agents", json={"key": key, "name": name})
    assert response.status_code == 201
    return response.json()


def _sample_messages(text: str = "Hello") -> str:
    return json.dumps(
        [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "Concise verified response."},
        ]
    )


# ── Migration & Durability ───────────────────────────────────────────────────


def test_initialize_upgrades_existing_database_with_dreaming_tables(tmp_path):
    repo = Repository(tmp_path)
    repo.initialize()
    repo.create_agent(AgentInput(key="kadan", name="Kadan"))

    # Simulate a pre-dreaming SQLite database by dropping the new tables.
    with sqlite3.connect(repo.database_path) as db:
        db.executescript("""
            DROP TABLE agent_dream_dataset_refs;
            DROP TABLE agent_dream_dataset;
            DROP TABLE agent_dream_runs;
            DROP TABLE agent_dream_settings;
        """)

    # Re-initializing must cleanly create all dreaming tables without losing existing data.
    reopened = Repository(tmp_path)
    reopened.initialize()
    assert reopened.get_agent("kadan").name == "Kadan"

    settings = reopened.get_dream_settings("kadan")
    assert settings.enabled is False
    assert settings.sleep_time == "23:00"
    assert settings.wake_time == "07:00"
    assert settings.web_curiosity_enabled is True
    assert settings.version == 1


# ── Sleep & Dreaming Settings ────────────────────────────────────────────────


def test_dream_settings_crud_timezones_and_optimistic_locking(client):
    test_client, tmp_path = client
    _create_agent(test_client)

    initial = test_client.get("/api/agents/kadan/dream-settings")
    assert initial.status_code == 200
    body = initial.json()
    assert body["enabled"] is False
    assert body["sleep_time"] == "23:00"
    assert body["wake_time"] == "07:00"
    assert body["timezone"] is None
    assert body["web_curiosity_enabled"] is True
    assert body["deferred_until"] is None
    assert body["woken_early_until"] is None
    assert body["needs_cognitive_adapter_rebuild"] is False
    assert body["needs_chat_adapter_rebuild"] is False
    assert body["needs_harness_adapter_rebuild"] is False
    assert body["version"] == 1

    defer = (datetime.now(UTC) + timedelta(minutes=30)).isoformat()
    updated = test_client.put(
        "/api/agents/kadan/dream-settings",
        json={
            "enabled": True,
            "sleep_time": "22:30",
            "wake_time": "06:45",
            "timezone": "America/New_York",
            "web_curiosity_enabled": False,
            "deferred_until": defer,
            "expected_version": 1,
        },
    )
    assert updated.status_code == 200
    u_body = updated.json()
    assert u_body["enabled"] is True
    assert u_body["sleep_time"] == "22:30"
    assert u_body["wake_time"] == "06:45"
    assert u_body["timezone"] == "America/New_York"
    assert u_body["web_curiosity_enabled"] is False
    assert u_body["deferred_until"] is not None
    assert u_body["version"] == 2

    # Stale expected_version returns 409.
    conflict = test_client.put(
        "/api/agents/kadan/dream-settings",
        json={"sleep_time": "23:15", "expected_version": 1},
    )
    assert conflict.status_code == 409

    # Fixed timezone offset works across Windows and Linux.
    fixed_tz = test_client.put(
        "/api/agents/kadan/dream-settings",
        json={"timezone": "-05:00", "expected_version": 2},
    )
    assert fixed_tz.status_code == 200
    assert fixed_tz.json()["timezone"] == "-05:00"
    assert fixed_tz.json()["sleep_time"] == "22:30"
    assert fixed_tz.json()["version"] == 3

    # Validation guards: identical sleep/wake times, bad time, bad timezone, naive timestamp.
    assert (
        test_client.put(
            "/api/agents/kadan/dream-settings",
            json={"sleep_time": "06:45", "expected_version": 3},
        ).status_code
        == 422
    )
    assert (
        test_client.put(
            "/api/agents/kadan/dream-settings",
            json={"sleep_time": "25:00"},
        ).status_code
        == 422
    )
    assert (
        test_client.put(
            "/api/agents/kadan/dream-settings",
            json={"timezone": "Mars/Olympus"},
        ).status_code
        == 422
    )
    assert (
        test_client.put(
            "/api/agents/kadan/dream-settings",
            json={"deferred_until": "2026-12-01T23:00:00"},
        ).status_code
        == 422
    )

    # Persists durably across repository restarts.
    reopened = Repository(tmp_path)
    reopened.initialize()
    persisted = reopened.get_dream_settings("kadan")
    assert persisted.enabled is True
    assert persisted.timezone == "-05:00"
    assert persisted.version == 3


# ── Dreaming Runs, Leases, Checkpoints & Keyset Pagination ───────────────────


def test_dream_run_lifecycle_checkpoints_lease_fencing_and_pagination(client):
    test_client, tmp_path = client
    _create_agent(test_client)

    worker_a = str(uuid4())
    worker_b = str(uuid4())
    start_1 = datetime(2026, 12, 1, 4, 0, tzinfo=UTC)
    end_1 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)

    created = test_client.post(
        "/api/agents/kadan/dream-runs",
        json={
            "sleep_window_start": start_1.isoformat(),
            "sleep_window_end": end_1.isoformat(),
            "status": "running",
            "current_stage": "day_review",
            "worker_id": worker_a,
            "lease_seconds": 60,
        },
    )
    assert created.status_code == 201
    run = created.json()
    run_id = run["id"]
    assert run["status"] == "running"
    assert run["current_stage"] == "day_review"
    assert run["worker_id"] == worker_a
    assert run["version"] == 1

    # Duplicate active run for the same sleep window or agent is blocked (409).
    dup = test_client.post(
        "/api/agents/kadan/dream-runs",
        json={
            "sleep_window_start": start_1.isoformat(),
            "sleep_window_end": end_1.isoformat(),
            "status": "running",
            "worker_id": worker_b,
        },
    )
    assert dup.status_code == 409

    # Worker B cannot steal live lease or update run.
    steal = test_client.post(
        f"/api/agents/kadan/dream-runs/{run_id}/claim",
        json={"worker_id": worker_b, "lease_seconds": 60},
    )
    assert steal.status_code == 409

    wrong_worker = test_client.put(
        f"/api/agents/kadan/dream-runs/{run_id}",
        json={
            "expected_version": 1,
            "worker_id": worker_b,
            "current_stage": "memory_consolidation",
        },
    )
    assert wrong_worker.status_code == 409

    # Worker A pauses with a durable stage checkpoint (e.g., yielding to a Routine).
    paused = test_client.put(
        f"/api/agents/kadan/dream-runs/{run_id}",
        json={
            "expected_version": 1,
            "worker_id": worker_a,
            "status": "paused",
            "current_stage": "web_research",
            "stage_checkpoint": {"completed_tracks": ["cognitive"], "next_item": 2},
        },
    )
    assert paused.status_code == 200
    p_body = paused.json()
    assert p_body["status"] == "paused"
    assert p_body["worker_id"] is None
    assert p_body["lease_expires_at"] is None
    assert p_body["stage_checkpoint"] == {
        "completed_tracks": ["cognitive"],
        "next_item": 2,
    }
    assert p_body["version"] == 2

    # Stale expected_version fails with 409.
    stale = test_client.put(
        f"/api/agents/kadan/dream-runs/{run_id}",
        json={"expected_version": 1, "worker_id": worker_a, "status": "completed"},
    )
    assert stale.status_code == 409

    # Worker B claims the paused run cleanly and finishes it with a Dream Journal summary.
    resumed = test_client.post(
        f"/api/agents/kadan/dream-runs/{run_id}/claim",
        json={"worker_id": worker_b, "lease_seconds": 60, "expected_version": 2},
    )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "running"
    assert resumed.json()["worker_id"] == worker_b
    assert resumed.json()["version"] == 3

    completed = test_client.put(
        f"/api/agents/kadan/dream-runs/{run_id}",
        json={
            "expected_version": 3,
            "worker_id": worker_b,
            "status": "completed",
            "current_stage": "dataset_curation",
            "stage_checkpoint": {"done": True},
            "journal_summary": "Reflected on 2 chats, tidied memories, and read up on Rust traits.",
            "journal_highlights": {"topics_read": ["Rust traits"]},
        },
    )
    assert completed.status_code == 200
    c_body = completed.json()
    assert c_body["status"] == "completed"
    assert c_body["finished_at"] is not None
    assert c_body["worker_id"] is None
    assert "Rust traits" in c_body["journal_summary"]

    # Create a skipped run (computer offline) and an interrupted run (early wake).
    start_2 = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    end_2 = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
    skipped = test_client.post(
        "/api/agents/kadan/dream-runs",
        json={
            "sleep_window_start": start_2.isoformat(),
            "sleep_window_end": end_2.isoformat(),
            "status": "skipped",
            "skip_reason": "computer_offline",
            "journal_summary": "Computer was offline during your sleep window.",
        },
    )
    assert skipped.status_code == 201
    assert skipped.json()["current_stage"] is None
    assert skipped.json()["skip_reason"] == "computer_offline"

    start_3 = datetime(2026, 12, 3, 4, 0, tzinfo=UTC)
    end_3 = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    run_3 = test_client.post(
        "/api/agents/kadan/dream-runs",
        json={
            "sleep_window_start": start_3.isoformat(),
            "sleep_window_end": end_3.isoformat(),
            "status": "running",
            "worker_id": worker_a,
        },
    )
    assert run_3.status_code == 201
    run_3_id = run_3.json()["id"]

    interrupted = test_client.post(
        f"/api/agents/kadan/dream-runs/{run_3_id}/interrupt",
        json={"reason": "wake_early"},
    )
    assert interrupted.status_code == 200
    assert interrupted.json()["status"] == "interrupted"
    assert interrupted.json()["worker_id"] is None
    assert interrupted.json()["journal_highlights"]["interrupt_reason"] == "wake_early"

    # Keyset pagination returns newest sleep_window_start first.
    page1 = test_client.get("/api/agents/kadan/dream-runs", params={"limit": 2})
    assert page1.status_code == 200
    p1 = page1.json()
    assert p1["total"] == 3
    assert p1["has_more"] is True
    assert [item["id"] for item in p1["items"]] == [run_3_id, skipped.json()["id"]]

    page2 = test_client.get(
        "/api/agents/kadan/dream-runs",
        params={"limit": 2, "cursor": p1["next_cursor"]},
    )
    assert page2.status_code == 200
    p2 = page2.json()
    assert p2["has_more"] is False
    assert p2["next_cursor"] is None
    assert [item["id"] for item in p2["items"]] == [run_id]

    assert (
        test_client.get(
            "/api/agents/kadan/dream-runs", params={"cursor": "bad-cursor"}
        ).status_code
        == 422
    )

    # Expired lease fencing: force-expire a running run and confirm old worker is fenced out
    # while a new worker can claim it cleanly.
    repo = Repository(tmp_path)
    start_4 = datetime(2026, 12, 4, 4, 0, tzinfo=UTC)
    end_4 = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    run_4 = repo.create_dream_run(
        "kadan",
        AgentDreamRunCreate(
            sleep_window_start=start_4,
            sleep_window_end=end_4,
            status="running",
            worker_id=uuid4(),
            lease_seconds=10,
        ),
    )
    expired = run_4.model_copy(
        update={"lease_expires_at": utc_now() - timedelta(seconds=5)}
    )
    with repo.connect(write=True) as db:
        repo._save_dream_run(db, expired)

    with pytest.raises(Exception) as exc_info:
        repo.update_dream_run(
            "kadan",
            run_4.id,
            AgentDreamRunUpdate(
                expected_version=run_4.version,
                worker_id=run_4.worker_id,
                status="completed",
            ),
        )
    assert getattr(exc_info.value, "status_code", None) == 409

    reclaimed = test_client.post(
        f"/api/agents/kadan/dream-runs/{run_4.id}/claim",
        json={"worker_id": worker_b, "lease_seconds": 60},
    )
    assert reclaimed.status_code == 200
    assert reclaimed.json()["worker_id"] == worker_b


# ── Three-Domain Dream Dataset Guardrails & Retention Cap ────────────────────


def test_dream_dataset_anti_distillation_and_cognitive_isolation_guardrails(client):
    test_client, _ = client
    _create_agent(test_client)
    assert LOCAL_TRAINABLE_HARNESSES == frozenset({"kadan", "inkling"})

    work_thread_id = str(uuid4())
    mem_id = str(uuid4())
    msg_id = str(uuid4())

    # 1. Valid writes across all three domains + compression metadata.
    cog_work = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "cognitive",
            "category": "efficient_reasoning",
            "messages_json": _sample_messages("Solve binary search"),
            "quality_score": 0.95,
            "weight_variant": "base",
            "source_harness_id": "inkling",
            "prompt_origin": "user_work_replay",
            "source_work_thread_id": work_thread_id,
            "original_thinking_tokens": 900,
            "compressed_thinking_tokens": 180,
            "sample_weight": 1.75,
            "rejected_reasoning": "Long rambling initial reasoning chain...",
        },
    )
    assert cog_work.status_code == 201
    assert cog_work.json()["original_thinking_tokens"] == 900
    assert cog_work.json()["compressed_thinking_tokens"] == 180
    assert cog_work.json()["sample_weight"] == 1.75
    assert "rambling" in cog_work.json()["rejected_reasoning"]

    chat_item = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "chat",
            "category": "correction_replay",
            "messages_json": _sample_messages("Remember my tea preference"),
            "quality_score": 0.9,
            "weight_variant": "abliterated",
            "prompt_origin": "chat",
            "source_message_ids": [msg_id],
            "source_memory_ids": [mem_id],
        },
    )
    assert chat_item.status_code == 201

    harness_item = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "harness",
            "category": "harness_tool_efficiency",
            "messages_json": _sample_messages("Edit foo.py cleanly"),
            "quality_score": 0.88,
            "weight_variant": "base",
            "source_harness_id": "inkling",
            "prompt_origin": "local_work",
            "source_work_thread_id": work_thread_id,
        },
    )
    assert harness_item.status_code == 201

    # 2. LOCAL_TRAINABLE_HARNESSES 422 enforcement: block external harnesses everywhere
    # and require source_harness_id for harness and Work-sourced cognitive items.
    for bad_harness in ("claude", "codex", "gemini", "cursor", ""):
        res = test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "harness",
                "category": "harness_correction",
                "messages_json": _sample_messages(),
                "weight_variant": "base",
                "source_harness_id": bad_harness,
                "prompt_origin": "local_work",
            },
        )
        assert res.status_code == 422

    # Missing source_harness_id on harness domain -> 422.
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "harness",
                "category": "anchor",
                "messages_json": _sample_messages(),
                "weight_variant": "base",
                "prompt_origin": "anchor",
            },
        ).status_code
        == 422
    )

    # Missing or external source_harness_id on Work-sourced cognitive item -> 422.
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "cognitive",
                "category": "efficient_reasoning",
                "messages_json": _sample_messages(),
                "weight_variant": "base",
                "prompt_origin": "local_work",
            },
        ).status_code
        == 422
    )
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "cognitive",
                "category": "efficient_reasoning",
                "messages_json": _sample_messages(),
                "weight_variant": "base",
                "source_harness_id": "codex",
                "prompt_origin": "user_work_replay",
            },
        ).status_code
        == 422
    )
    # External harness cannot even sneak into chat domain -> 422.
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "chat",
                "category": "correction_replay",
                "messages_json": _sample_messages(),
                "weight_variant": "abliterated",
                "source_harness_id": "claude",
                "prompt_origin": "chat",
            },
        ).status_code
        == 422
    )

    # 3. Private-data isolation for domain="cognitive" -> 422.
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "cognitive",
                "category": "web_synthesis",
                "messages_json": _sample_messages(),
                "weight_variant": "base",
                "prompt_origin": "web_curiosity",
                "source_memory_ids": [mem_id],
            },
        ).status_code
        == 422
    )
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "cognitive",
                "category": "web_synthesis",
                "messages_json": _sample_messages(),
                "weight_variant": "base",
                "prompt_origin": "web_curiosity",
                "source_message_ids": [msg_id],
            },
        ).status_code
        == 422
    )
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "cognitive",
                "category": "efficient_reasoning",
                "messages_json": _sample_messages(),
                "weight_variant": "base",
                "prompt_origin": "chat",
            },
        ).status_code
        == 422
    )
    # Cognitive and harness require weight_variant="base".
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "cognitive",
                "category": "anchor",
                "messages_json": _sample_messages(),
                "weight_variant": "abliterated",
                "prompt_origin": "anchor",
            },
        ).status_code
        == 422
    )
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "harness",
                "category": "anchor",
                "messages_json": _sample_messages(),
                "weight_variant": "abliterated",
                "source_harness_id": "inkling",
                "prompt_origin": "anchor",
            },
        ).status_code
        == 422
    )
    # Domain/category mismatch -> 422.
    assert (
        test_client.post(
            "/api/agents/kadan/dream-dataset",
            json={
                "domain": "cognitive",
                "category": "in_character_wildcard",
                "messages_json": _sample_messages(),
                "weight_variant": "base",
                "prompt_origin": "anchor",
            },
        ).status_code
        == 422
    )

    # Domain counts and filtering work cleanly.
    listing = test_client.get("/api/agents/kadan/dream-dataset").json()
    assert listing["total"] == 3
    assert listing["counts_by_domain"] == {"cognitive": 1, "chat": 1, "harness": 1}
    cog_only = test_client.get(
        "/api/agents/kadan/dream-dataset", params={"domain": "cognitive"}
    ).json()
    assert cog_only["total"] == 1
    assert cog_only["items"][0]["id"] == cog_work.json()["id"]


def test_dream_dataset_per_domain_rolling_cap_preserves_anchors_and_high_signal(
    tmp_path,
):
    repo = Repository(tmp_path)
    repo.dream_dataset_retention_cap = 5
    repo.initialize()
    repo.create_agent(AgentInput(key="kadan", name="Kadan"))

    # Add 1 low-score anchor + 6 non-anchor items with varying quality scores in cognitive.
    anchor = repo.create_dream_dataset_item(
        "kadan",
        AgentDreamDatasetItemCreate(
            domain="cognitive",
            category="anchor",
            messages_json=_sample_messages("Anchor reasoning"),
            quality_score=0.50,
            weight_variant="base",
            prompt_origin="anchor",
        ),
    )
    created_scores = []
    for score in (0.30, 0.99, 0.40, 0.92, 0.85, 0.95):
        item = repo.create_dream_dataset_item(
            "kadan",
            AgentDreamDatasetItemCreate(
                domain="cognitive",
                category="web_synthesis",
                messages_json=_sample_messages(f"Score {score}"),
                quality_score=score,
                weight_variant="base",
                prompt_origin="web_curiosity",
            ),
        )
        created_scores.append((score, item.id))

    # Also add an item to chat to verify caps are enforced per (agent_key, domain) independently.
    chat_item = repo.create_dream_dataset_item(
        "kadan",
        AgentDreamDatasetItemCreate(
            domain="chat",
            category="in_character_wildcard",
            messages_json=_sample_messages("Wildcard"),
            quality_score=0.20,
            weight_variant="abliterated",
            prompt_origin="chat",
        ),
    )

    cog_page = repo.list_dream_dataset("kadan", domain="cognitive")
    assert cog_page.total == 5
    kept_ids = {item.id for item in cog_page.items}
    # Anchor must be preserved even though its quality_score (0.50) is below the top 5 non-anchors.
    assert anchor.id in kept_ids
    # The 4 highest-scoring non-anchors (0.99, 0.95, 0.92, 0.85) must be kept; 0.30 and 0.40 dropped.
    expected_top_4 = {item_id for score, item_id in created_scores if score >= 0.85}
    assert expected_top_4.issubset(kept_ids)
    # Chat domain stayed untouched.
    assert repo.list_dream_dataset("kadan", domain="chat").total == 1
    assert repo.get_dream_dataset_item("kadan", chat_item.id).id == chat_item.id


# ── Forget & Privacy Integrity Cascade ───────────────────────────────────────


def test_forget_memory_clear_conversation_and_delete_work_thread_cascade(client):
    test_client, _ = client
    _create_agent(test_client)

    # Create a memory, a conversation with two messages, and a Work machine/project/thread.
    memory = test_client.post(
        "/api/agents/kadan/resources",
        json={"kind": "memory", "title": "Favorite tea", "markdown": "Oolong tea"},
    ).json()
    msg_a = str(uuid4())
    msg_b = str(uuid4())
    now_iso = datetime.now(UTC).isoformat()
    conv_res = test_client.post(
        "/api/agents/kadan/resources",
        json={
            "kind": "conversation",
            "title": "Primary Chat",
            "messages": [
                {
                    "id": msg_a,
                    "role": "user",
                    "content": "Secret detail A",
                    "created_at": now_iso,
                },
                {
                    "id": msg_b,
                    "role": "assistant",
                    "content": "Noted A",
                    "created_at": now_iso,
                },
            ],
        },
    )
    assert conv_res.status_code == 201
    conv = conv_res.json()

    machine = test_client.post(
        "/api/work/machines",
        json={
            "id": str(uuid4()),
            "display_name": "Dev Box",
            "role": "host",
            "os": "linux",
            "hostname": "devbox",
        },
    )
    assert machine.status_code == 200
    machine = machine.json()
    project = test_client.post(
        "/api/work/projects",
        json={"machine_id": machine["id"], "title": "Demo", "root_path": "/tmp/demo"},
    )
    assert project.status_code == 201
    project = project.json()
    work_thread = test_client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Fix bug",
            "harness": "inkling",
            "origin_agent_key": "kadan",
        },
    )
    assert work_thread.status_code == 201
    work_thread = work_thread.json()

    # Seed dataset entries across all 3 domains referencing those sources.
    chat_from_mem = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "chat",
            "category": "conversation_variation",
            "messages_json": _sample_messages("Oolong follow-up"),
            "weight_variant": "abliterated",
            "prompt_origin": "chat",
            "source_memory_ids": [memory["id"]],
        },
    ).json()
    chat_from_msg = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "chat",
            "category": "correction_replay",
            "messages_json": _sample_messages("Secret detail A"),
            "weight_variant": "abliterated",
            "prompt_origin": "chat",
            "source_message_ids": [msg_a],
        },
    ).json()
    chat_unrelated = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "chat",
            "category": "in_character_wildcard",
            "messages_json": _sample_messages("Unrelated"),
            "weight_variant": "abliterated",
            "prompt_origin": "chat",
        },
    ).json()
    harness_from_work = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "harness",
            "category": "harness_correction",
            "messages_json": _sample_messages("Fix bug"),
            "weight_variant": "base",
            "source_harness_id": "inkling",
            "prompt_origin": "local_work",
            "source_work_thread_id": work_thread["id"],
        },
    ).json()
    cognitive_from_work = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "cognitive",
            "category": "efficient_reasoning",
            "messages_json": _sample_messages("General algorithm"),
            "weight_variant": "base",
            "source_harness_id": "inkling",
            "prompt_origin": "user_work_replay",
            "source_work_thread_id": work_thread["id"],
        },
    ).json()

    # 1. Forget (trash) the memory -> purges chat_from_mem & sets needs_chat_adapter_rebuild.
    trashed_mem = test_client.delete(
        f"/api/agents/kadan/resources/{memory['id']}",
        params={"expected_version": memory["version"]},
    )
    assert trashed_mem.status_code == 200
    assert (
        test_client.get(
            f"/api/agents/kadan/dream-dataset/{chat_from_mem['id']}"
        ).status_code
        == 404
    )
    settings_after_mem = test_client.get("/api/agents/kadan/dream-settings").json()
    assert settings_after_mem["needs_chat_adapter_rebuild"] is True
    assert settings_after_mem["needs_harness_adapter_rebuild"] is False
    assert settings_after_mem["needs_cognitive_adapter_rebuild"] is False

    # Reset chat rebuild flag to test conversation-clear cascade cleanly.
    test_client.put(
        "/api/agents/kadan/dream-settings",
        json={
            "needs_chat_adapter_rebuild": False,
            "expected_version": settings_after_mem["version"],
        },
    )

    # 2. Clear conversation messages -> purges chat_from_msg & flips needs_chat_adapter_rebuild.
    cleared_conv = test_client.put(
        f"/api/agents/kadan/resources/{conv['id']}",
        json={
            "kind": "conversation",
            "title": "Primary Chat",
            "messages": [],
            "expected_version": conv["version"],
        },
    )
    assert cleared_conv.status_code == 200
    assert (
        test_client.get(
            f"/api/agents/kadan/dream-dataset/{chat_from_msg['id']}"
        ).status_code
        == 404
    )
    assert (
        test_client.get(
            f"/api/agents/kadan/dream-dataset/{chat_unrelated['id']}"
        ).status_code
        == 200
    )
    settings_after_conv = test_client.get("/api/agents/kadan/dream-settings").json()
    assert settings_after_conv["needs_chat_adapter_rebuild"] is True
    assert settings_after_conv["needs_harness_adapter_rebuild"] is False

    # 3. Delete Work thread -> purges harness_from_work & sets needs_harness_adapter_rebuild,
    # while leaving domain="cognitive" completely untouched!
    deleted_work = test_client.delete(f"/api/work/threads/{work_thread['id']}")
    assert deleted_work.status_code == 204
    assert (
        test_client.get(
            f"/api/agents/kadan/dream-dataset/{harness_from_work['id']}"
        ).status_code
        == 404
    )
    assert (
        test_client.get(
            f"/api/agents/kadan/dream-dataset/{cognitive_from_work['id']}"
        ).status_code
        == 200
    )
    settings_after_work = test_client.get("/api/agents/kadan/dream-settings").json()
    assert settings_after_work["needs_harness_adapter_rebuild"] is True
    assert settings_after_work["needs_cognitive_adapter_rebuild"] is False


# ── Export Manifest & Agent Deletion ─────────────────────────────────────────


def test_dreaming_records_included_in_export_manifest_and_cleaned_on_agent_delete(
    client, tmp_path
):
    test_client, _ = client
    _create_agent(test_client, "kadan", "Kadan")
    _create_agent(test_client, "other", "Other")

    test_client.put(
        "/api/agents/kadan/dream-settings",
        json={"enabled": True, "sleep_time": "23:30", "wake_time": "07:15"},
    )
    test_client.put(
        "/api/agents/other/dream-settings",
        json={"enabled": True, "sleep_time": "22:00", "wake_time": "06:00"},
    )

    start = datetime(2026, 12, 1, 4, 30, tzinfo=UTC)
    end = datetime(2026, 12, 1, 12, 15, tzinfo=UTC)
    run = test_client.post(
        "/api/agents/kadan/dream-runs",
        json={
            "sleep_window_start": start.isoformat(),
            "sleep_window_end": end.isoformat(),
            "status": "skipped",
            "skip_reason": "computer_offline",
        },
    ).json()
    item = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "cognitive",
            "category": "anchor",
            "messages_json": _sample_messages("Anchor"),
            "weight_variant": "base",
            "prompt_origin": "anchor",
        },
    ).json()
    other_item = test_client.post(
        "/api/agents/other/dream-dataset",
        json={
            "domain": "chat",
            "category": "anchor",
            "messages_json": _sample_messages("Other anchor"),
            "weight_variant": "base",
            "prompt_origin": "anchor",
        },
    ).json()

    # Export ZIP contains dream_settings, agent_dream_runs, and agent_dream_dataset.
    exported = test_client.get("/api/agents/kadan/export")
    assert exported.status_code == 200
    export_zip = tmp_path / "kadan-export.zip"
    export_zip.write_bytes(exported.content)
    with zipfile.ZipFile(export_zip) as archive:
        manifest = ExportManifest.model_validate_json(archive.read("manifest.json"))
    assert manifest.dream_settings is not None
    assert manifest.dream_settings.enabled is True
    assert manifest.dream_settings.sleep_time == "23:30"
    assert [r.id for r in manifest.agent_dream_runs] == [run["id"]] or [
        str(r.id) for r in manifest.agent_dream_runs
    ] == [run["id"]]
    assert [str(i.id) for i in manifest.agent_dream_dataset] == [item["id"]]

    # Deleting kadan removes all kadan dreaming rows while preserving other's data.
    assert test_client.delete("/api/agents/kadan").status_code == 204
    assert (
        test_client.get(
            f"/api/agents/other/dream-dataset/{other_item['id']}"
        ).status_code
        == 200
    )
    assert test_client.get("/api/agents/other/dream-settings").json()["enabled"] is True

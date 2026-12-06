"""Unit tests for native Work durable storage: projects, threads, buckets, snooze, runs, activity."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tsuchi.config import Settings
from tsuchi.main import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def test_work_project_crud_and_delete_guard(client):
    created = client.post(
        "/api/work/projects",
        json={
            "title": "Kadan",
            "root_path": "/srv/projects/kadan",
        },
    )
    assert created.status_code == 201
    project = created.json()
    assert project["version"] == 1
    assert project["root_path"] == "/srv/projects/kadan"

    # Duplicate root_path is rejected.
    dup = client.post(
        "/api/work/projects",
        json={"title": "Dup", "root_path": "/srv/projects/kadan"},
    )
    assert dup.status_code == 409

    # Optimistic-locking update.
    updated = client.put(
        f"/api/work/projects/{project['id']}",
        json={
            "title": "Kadan Repo",
            "root_path": "/srv/projects/kadan",
            "expected_version": 1,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["version"] == 2
    assert updated.json()["title"] == "Kadan Repo"

    stale = client.put(
        f"/api/work/projects/{project['id']}",
        json={
            "title": "Stale",
            "root_path": "/srv/projects/kadan",
            "expected_version": 1,
        },
    )
    assert stale.status_code == 409

    # Create a thread referencing the project; non-force delete is rejected.
    thread = client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Fix login",
            "harness": "codex",
        },
    )
    assert thread.status_code == 201
    assert client.delete(f"/api/work/projects/{project['id']}").status_code == 409

    # Force delete removes project and cascading threads.
    assert (
        client.delete(
            f"/api/work/projects/{project['id']}", params={"force": "true"}
        ).status_code
        == 204
    )
    assert client.get("/api/work/projects").json() == []
    assert client.get("/api/work/threads").json() == []


def test_work_thread_idempotency_buckets_and_snooze_wakeup(client):
    project = client.post(
        "/api/work/projects",
        json={"title": "Demo", "root_path": "/tmp/demo"},
    ).json()

    payload = {
        "client_request_id": "launch-action-1",
        "project_id": project["id"],
        "title": "Add sidebar",
        "harness": "claude",
        "model": "claude-sonnet-4-6",
        "origin_agent_key": "kadan",
        "origin_conversation_id": str(uuid4()),
        "origin_run_id": str(uuid4()),
    }
    first = client.post("/api/work/threads", json=payload)
    assert first.status_code == 201
    second = client.post("/api/work/threads", json=payload)
    assert second.status_code == 201
    assert first.json()["id"] == second.json()["id"]
    thread_id = first.json()["id"]

    # Snooze without snoozed_until is rejected.
    bad_snooze = client.post(
        f"/api/work/threads/{thread_id}/organize",
        json={"bucket": "snoozed"},
    )
    assert bad_snooze.status_code == 422

    # Snooze into the past, then wake via wake-snoozed.
    past = (datetime.now(UTC) - timedelta(minutes=2)).isoformat()
    snoozed = client.post(
        f"/api/work/threads/{thread_id}/organize",
        json={"bucket": "snoozed", "snoozed_until": past, "expected_version": 1},
    )
    assert snoozed.status_code == 200
    assert snoozed.json()["bucket"] == "snoozed"
    assert snoozed.json()["version"] == 2

    # Future-snoozed thread stays snoozed while past-snoozed thread wakes.
    future = (datetime.now(UTC) + timedelta(hours=2)).isoformat()
    other = client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Later task",
            "harness": "grok",
            "bucket": "snoozed",
            "snoozed_until": future,
        },
    ).json()

    woken = client.post("/api/work/threads/wake-snoozed")
    assert woken.status_code == 200
    woken_ids = [item["id"] for item in woken.json()]
    assert woken_ids == [thread_id]
    assert woken.json()[0]["bucket"] == "default"
    assert woken.json()[0]["snoozed_until"] is None

    still_snoozed = client.get(f"/api/work/threads/{other['id']}").json()
    assert still_snoozed["bucket"] == "snoozed"

    # Settle and unsettle.
    settled = client.post(
        f"/api/work/threads/{thread_id}/organize",
        json={"bucket": "settled"},
    )
    assert settled.status_code == 200
    assert settled.json()["bucket"] == "settled"

    by_settled = client.get(
        "/api/work/threads", params={"bucket": "settled", "q": "sidebar"}
    ).json()
    assert [row["id"] for row in by_settled] == [thread_id]

    unsettled = client.post(
        f"/api/work/threads/{thread_id}/organize",
        json={"bucket": "default"},
    )
    assert unsettled.status_code == 200
    assert unsettled.json()["bucket"] == "default"


def test_work_runs_activity_and_pending_requests(client):
    project = client.post(
        "/api/work/projects",
        json={"title": "App", "root_path": "/tmp/app"},
    ).json()
    thread = client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Build feature",
            "harness": "antigravity",
        },
    ).json()
    thread_id = thread["id"]

    # Idempotent run creation moves thread to working.
    run1 = client.post(
        f"/api/work/threads/{thread_id}/runs",
        json={"client_request_id": "send-1", "prompt": "Implement feature"},
    )
    assert run1.status_code == 201
    run1_replay = client.post(
        f"/api/work/threads/{thread_id}/runs",
        json={"client_request_id": "send-1", "prompt": "Implement feature"},
    )
    assert run1_replay.status_code == 201
    assert run1.json()["id"] == run1_replay.json()["id"]
    assert run1.json()["ordinal"] == 1

    reloaded = client.get(f"/api/work/threads/{thread_id}").json()
    assert reloaded["bucket"] == "working"
    assert reloaded["run_status"] == "queued"

    # Claim run with lease & owner.
    owner = str(uuid4())
    lease = (datetime.now(UTC) + timedelta(seconds=60)).isoformat()
    claimed = client.put(
        f"/api/work/runs/{run1.json()['id']}",
        json={
            "status": "running",
            "owner_id": owner,
            "lease_expires_at": lease,
            "expected_version": 1,
        },
    )
    assert claimed.status_code == 200
    assert claimed.json()["version"] == 2

    # Pending approval moves thread to default/waiting so user notices it.
    paused = client.post(
        f"/api/work/threads/{thread_id}/pending-requests",
        json={
            "id": "perm-1",
            "kind": "approval",
            "title": "Run pytest",
            "prompt": "Allow running pytest?",
            "tool_name": "bash",
            "arguments": {"command": "pytest"},
        },
    )
    assert paused.status_code == 200
    assert paused.json()["run_status"] == "waiting"
    assert paused.json()["bucket"] == "default"
    assert len(paused.json()["pending_requests"]) == 1

    # Responding is idempotent and moves thread back to working.
    answered = client.post(
        f"/api/work/threads/{thread_id}/pending-requests/perm-1/respond",
        json={"response": {"decision": "approve"}},
    )
    assert answered.status_code == 200
    assert answered.json()["run_status"] == "running"
    assert answered.json()["bucket"] == "working"
    assert answered.json()["pending_requests"][0]["status"] == "answered"

    answered_again = client.post(
        f"/api/work/threads/{thread_id}/pending-requests/perm-1/respond",
        json={"response": {"decision": "approve"}},
    )
    assert answered_again.status_code == 200
    assert answered_again.json()["version"] == answered.json()["version"]

    # Append idempotent activity items.
    act = client.post(
        f"/api/work/threads/{thread_id}/activity",
        json=[
            {
                "id": "item-1",
                "run_id": run1.json()["id"],
                "kind": "user_message",
                "text": "Implement feature",
            },
            {
                "id": "item-2",
                "run_id": run1.json()["id"],
                "kind": "assistant_message",
                "text": "Done!",
            },
        ],
    )
    assert act.status_code == 201
    assert [row["position"] for row in act.json()] == [0, 1]

    # Re-appending item-1 returns existing without duplicating.
    replay_act = client.post(
        f"/api/work/threads/{thread_id}/activity",
        json=[{"id": "item-1", "kind": "user_message", "text": "Implement feature"}],
    )
    assert replay_act.status_code == 201
    assert replay_act.json()[0]["position"] == 0
    assert len(client.get(f"/api/work/threads/{thread_id}/activity").json()) == 2
    assert (
        len(
            client.get(
                f"/api/work/threads/{thread_id}/activity",
                params={"after_position": 0},
            ).json()
        )
        == 1
    )

    # Streaming activity items update in place until finalized, then remain immutable.
    stream_first = client.post(
        f"/api/work/threads/{thread_id}/activity",
        json=[
            {
                "id": "reason-1",
                "run_id": run1.json()["id"],
                "kind": "reasoning",
                "text": "Checking files",
                "data": {"streaming": True},
            }
        ],
    )
    assert stream_first.status_code == 201
    assert stream_first.json()[0]["position"] == 2
    stream_next = client.post(
        f"/api/work/threads/{thread_id}/activity",
        json=[
            {
                "id": "reason-1",
                "run_id": run1.json()["id"],
                "kind": "reasoning",
                "text": "Checking files and running tests.",
                "data": {},
            }
        ],
    )
    assert stream_next.status_code == 201
    assert stream_next.json()[0]["position"] == 2
    assert stream_next.json()[0]["text"] == "Checking files and running tests."
    assert stream_next.json()[0]["data"] == {}
    # Once finalized (streaming cleared), a replay does not overwrite it.
    stream_replay = client.post(
        f"/api/work/threads/{thread_id}/activity",
        json=[
            {
                "id": "reason-1",
                "run_id": run1.json()["id"],
                "kind": "reasoning",
                "text": "Stale overwrite attempt",
                "data": {},
            }
        ],
    )
    assert stream_replay.status_code == 201
    assert stream_replay.json()[0]["text"] == "Checking files and running tests."
    assert len(client.get(f"/api/work/threads/{thread_id}/activity").json()) == 3

    # Cancel active run.
    cancelled = client.post(f"/api/work/runs/{run1.json()['id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert client.get(f"/api/work/threads/{thread_id}").json()["bucket"] == "default"


def test_work_harness_config_and_work_event_run_kind(client):
    saved = client.put(
        "/api/work/harnesses/grok",
        json={
            "credential": "xai-secret",
            "auth_mode": "api_key",
            "account_label": "Grok",
        },
    )
    assert saved.status_code == 200
    assert saved.json()["version"] == 1
    assert client.get("/api/work/harnesses/grok").json()["account_label"] == "Grok"
    assert client.delete("/api/work/harnesses/grok").status_code == 204
    assert client.get("/api/work/harnesses/grok").json() is None

    # Verify RunEvent accepts kind="work".
    client.post("/api/agents", json={"key": "kadan", "name": "Kadan"})
    convo = client.post(
        "/api/agents/kadan/resources",
        json={"kind": "conversation", "title": "Chat"},
    ).json()
    msg_id = str(uuid4())
    origin_run = client.post(
        f"/api/agents/kadan/resources/{convo['id']}/runs",
        json={
            "expected_version": 1,
            "message": {
                "id": msg_id,
                "role": "user",
                "content": "Start work",
                "created_at": datetime.now(UTC).isoformat(),
            },
        },
    ).json()
    event_id = str(uuid4())
    event_run = client.post(
        f"/api/agents/kadan/resources/{convo['id']}/event-runs",
        json={
            "id": event_id,
            "origin_run_id": origin_run["id"],
            "event": {"kind": "work", "content": '{"event_type":"thread_settled"}'},
        },
    )
    assert event_run.status_code == 201
    assert event_run.json()["trigger_event"]["kind"] == "work"


def test_work_run_persists_and_validates_image_attachments(client):
    project = client.post(
        "/api/work/projects",
        json={"title": "Vision", "root_path": "/tmp/vision"},
    ).json()
    thread = client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Inspect screenshot",
            "harness": "inkling",
        },
    ).json()

    valid_img = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
    )
    created = client.post(
        f"/api/work/threads/{thread['id']}/runs",
        json={
            "prompt": "Check this mockup",
            "mode": "send",
            "images": [valid_img],
        },
    )
    assert created.status_code == 201
    assert created.json()["images"] == [valid_img]

    fetched = client.get(f"/api/work/runs/{created.json()['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["images"] == [valid_img]

    invalid = client.post(
        f"/api/work/threads/{thread['id']}/runs",
        json={
            "prompt": "Bad image",
            "mode": "send",
            "images": ["https://example.com/not-a-data-url.png"],
        },
    )
    assert invalid.status_code == 422


def test_work_settings_defaults_to_full_auto_and_persists(client):
    initial = client.get("/api/work/settings")
    assert initial.status_code == 200
    assert initial.json()["default_permission_mode"] == "full_auto"
    assert initial.json()["updated_at"] is None

    supervised = client.put(
        "/api/work/settings", json={"default_permission_mode": "ask"}
    )
    assert supervised.status_code == 200
    assert supervised.json()["default_permission_mode"] == "ask"
    assert supervised.json()["updated_at"] is not None
    assert client.get("/api/work/settings").json()["default_permission_mode"] == "ask"

    back_to_full = client.put(
        "/api/work/settings", json={"default_permission_mode": "full_auto"}
    )
    assert back_to_full.status_code == 200
    assert back_to_full.json()["default_permission_mode"] == "full_auto"

    invalid = client.put(
        "/api/work/settings", json={"default_permission_mode": "unknown"}
    )
    assert invalid.status_code == 422


def test_work_activity_supports_tail_and_before_position_pagination(client):
    project = client.post(
        "/api/work/projects",
        json={"title": "Long", "root_path": "/tmp/long"},
    ).json()
    thread = client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Long thread",
            "harness": "claude",
        },
    ).json()
    thread_id = thread["id"]

    items = [
        {"id": f"item-{i}", "kind": "status", "text": f"Step {i}"} for i in range(350)
    ]
    res = client.post(f"/api/work/threads/{thread_id}/activity", json=items)
    assert res.status_code == 201

    # Default query remains forward-ordered from the start.
    first_page = client.get(
        f"/api/work/threads/{thread_id}/activity", params={"limit": 50}
    ).json()
    assert [row["position"] for row in first_page] == list(range(50))

    # tail=true returns the latest N items in ascending position order.
    tail_page = client.get(
        f"/api/work/threads/{thread_id}/activity",
        params={"tail": "true", "limit": 100},
    ).json()
    assert [row["position"] for row in tail_page] == list(range(250, 350))

    # before_position pages backward cleanly in ascending position order.
    earlier = client.get(
        f"/api/work/threads/{thread_id}/activity",
        params={"before_position": 250, "limit": 100},
    ).json()
    assert [row["position"] for row in earlier] == list(range(150, 250))

    oldest = client.get(
        f"/api/work/threads/{thread_id}/activity",
        params={"before_position": 20, "limit": 100},
    ).json()
    assert [row["position"] for row in oldest] == list(range(20))


def test_work_settings_subagent_options_and_partial_updates(client):
    initial = client.get("/api/work/settings").json()
    assert initial["default_permission_mode"] == "full_auto"
    assert initial["max_subagent_depth"] == 2
    assert initial["prefer_kadan_subagents"] is False

    updated = client.put(
        "/api/work/settings",
        json={"max_subagent_depth": 5, "prefer_kadan_subagents": True},
    )
    assert updated.status_code == 200
    body = updated.json()
    assert body["default_permission_mode"] == "full_auto"
    assert body["max_subagent_depth"] == 5
    assert body["prefer_kadan_subagents"] is True

    # Updating only default_permission_mode preserves subagent settings.
    perm_only = client.put(
        "/api/work/settings", json={"default_permission_mode": "ask"}
    ).json()
    assert perm_only["default_permission_mode"] == "ask"
    assert perm_only["max_subagent_depth"] == 5
    assert perm_only["prefer_kadan_subagents"] is True


def test_work_subagent_child_threads_filtering_counts_and_cascade_delete(client):
    project = client.post(
        "/api/work/projects",
        json={"title": "App", "root_path": "/tmp/app"},
    ).json()
    parent = client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Parent task",
            "harness": "claude",
        },
    ).json()
    parent_run = client.post(
        f"/api/work/threads/{parent['id']}/runs",
        json={"prompt": "Coordinate helpers", "mode": "send"},
    ).json()
    child = client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Research helper",
            "harness": "kadan",
            "model": "qwen4-35b-q4-engram-q8",
            "parent_thread_id": parent["id"],
            "parent_run_id": parent_run["id"],
            "subagent_role": "research",
            "subagent_depth": 1,
        },
    ).json()
    grandchild = client.post(
        "/api/work/threads",
        json={
            "project_id": project["id"],
            "title": "Nested leaf",
            "harness": "kadan",
            "parent_thread_id": child["id"],
            "subagent_role": "research",
            "subagent_depth": 2,
        },
    ).json()
    # Queue a run on child so it counts as active.
    client.post(
        f"/api/work/threads/{child['id']}/runs",
        json={"prompt": "Say hello", "mode": "send"},
    )

    # Default listing hides child threads and reports live subagent counts on parent.
    top_level = client.get("/api/work/threads").json()
    assert [t["id"] for t in top_level] == [parent["id"]]
    assert top_level[0]["subagent_count"] == 1
    assert top_level[0]["active_subagent_count"] == 1

    # Finishing the parent's own run keeps the parent in 'working' while a child is active.
    client.put(
        f"/api/work/runs/{parent_run['id']}",
        json={"status": "completed", "expected_version": parent_run["version"]},
    )
    parent_after = client.get(f"/api/work/threads/{parent['id']}").json()
    assert parent_after["bucket"] == "working"

    # Filtering by parent_thread_id returns direct children only.
    direct_children = client.get(
        "/api/work/threads", params={"parent_thread_id": parent["id"]}
    ).json()
    assert [t["id"] for t in direct_children] == [child["id"]]
    assert direct_children[0]["subagent_count"] == 1

    # include_subagents=true returns all 3 threads.
    all_threads = client.get(
        "/api/work/threads", params={"include_subagents": "true"}
    ).json()
    assert {t["id"] for t in all_threads} == {
        parent["id"],
        child["id"],
        grandchild["id"],
    }

    # Deleting parent cascade-deletes child and grandchild.
    deleted = client.delete(f"/api/work/threads/{parent['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/api/work/threads/{child['id']}").status_code == 404
    assert client.get(f"/api/work/threads/{grandchild['id']}").status_code == 404

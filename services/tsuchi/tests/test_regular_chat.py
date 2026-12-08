"""Unit tests for isolated multi-thread Regular Chat storage, search, and backup in Tsuchi."""

import io
import json
import sqlite3
import zipfile
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from tsuchi.config import Settings
from tsuchi.main import create_app
from tsuchi.models import (
    ExportManifest,
    RegularChatMessageInput,
    RegularChatThread,
    RegularChatThreadInput,
    utc_now,
)
from tsuchi.repository import Repository


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color=(24, 96, 180)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path: Path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as test_client:
        yield test_client, tmp_path


def _create_agent(test_client: TestClient, key: str = "alpha", name: str = "Alpha"):
    res = test_client.post("/api/agents", json={"key": key, "name": name})
    assert res.status_code == 201
    return res.json()


def _upload_asset(
    test_client: TestClient,
    key: str = "alpha",
    filename: str = "notes.txt",
    content: bytes = b"regular chat attachment",
    media_type: str = "text/plain",
) -> dict:
    res = test_client.post(
        f"/api/agents/{key}/assets",
        files={"file": (filename, content, media_type)},
        data={"title": filename},
    )
    assert res.status_code == 201
    return res.json()


# ── Model validation ──────────────────────────────────────────────────────────


def test_regular_chat_model_validation():
    now = utc_now()
    # external_source and external_id must be paired.
    with pytest.raises(ValidationError):
        RegularChatThreadInput(title="Imported", external_source="chatgpt")
    with pytest.raises(ValidationError):
        RegularChatThreadInput(title="Imported", external_id="conv-1")
    with pytest.raises(ValidationError):
        RegularChatThreadInput(title="   ")
    with pytest.raises(ValidationError):
        RegularChatThreadInput(
            title="Backwards timestamps",
            created_at=now,
            updated_at=now - timedelta(seconds=1),
        )
    # Naive timestamps rejected.
    with pytest.raises(ValidationError):
        RegularChatThreadInput(title="Naive", created_at=datetime(2024, 1, 1, 12, 0))
    with pytest.raises(ValidationError):
        RegularChatMessageInput(
            role="user", content="Hi", created_at=datetime(2024, 1, 1, 12, 0)
        )
    # Only user and assistant roles are permitted.
    with pytest.raises(ValidationError):
        RegularChatMessageInput(role="system", content="No system role")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RegularChatMessageInput(role="tool", content="No tool role")  # type: ignore[arg-type]

    # Attachment IDs are deduplicated preserving order.
    a1, a2 = uuid4(), uuid4()
    msg_in = RegularChatMessageInput(
        role="user", content="Check files", attachment_ids=[a1, a2, a1]
    )
    assert msg_in.attachment_ids == [a1, a2]

    # memory_cursor / memory_cursor_seq invariants.
    with pytest.raises(ValidationError):
        RegularChatThread(
            id=uuid4(),
            agent_key="alpha",
            title="Bad cursor",
            memory_cursor=None,
            memory_cursor_seq=2,
            version=1,
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ValidationError):
        RegularChatThread(
            id=uuid4(),
            agent_key="alpha",
            title="Bad cursor",
            memory_cursor=uuid4(),
            memory_cursor_seq=0,
            version=1,
            created_at=now,
            updated_at=now,
        )


# ── Migration & self-healing FTS5 backfill ───────────────────────────────────


def test_initialize_migrates_legacy_database_without_touching_primary_chat(
    tmp_path: Path,
):
    # Start from a normal repository, create primary conversation, then drop regular_chat_*
    # tables to simulate an existing pre-Regular-Chat Tsuchi database volume.
    repo = Repository(tmp_path)
    repo.initialize()
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as tc:
        _create_agent(tc, "alpha", "Alpha")
        conv = tc.post(
            "/api/agents/alpha/resources",
            json={"kind": "conversation", "title": "Primary Chat"},
        ).json()
        msg_id = str(uuid4())
        updated = tc.post(
            f"/api/agents/alpha/resources/{conv['id']}/messages",
            json={
                "expected_version": 1,
                "message": {
                    "id": msg_id,
                    "role": "user",
                    "content": "Primary thread message before migration",
                    "created_at": utc_now().isoformat(),
                },
            },
        )
        assert updated.status_code == 200

    with closing(sqlite3.connect(tmp_path / "tsuchi.sqlite3")) as db:
        db.executescript(
            """
            DROP TABLE IF EXISTS regular_chat_search;
            DROP TABLE IF EXISTS regular_chat_messages;
            DROP TABLE IF EXISTS regular_chat_threads;
            """
        )
        db.commit()

    # Re-initializing upgrades the schema cleanly.
    upgraded = Repository(tmp_path)
    upgraded.initialize()

    with TestClient(create_app(Settings(data_dir=tmp_path))) as tc:
        # Primary conversation is completely intact.
        got = tc.get(f"/api/agents/alpha/resources/{conv['id']}").json()
        assert len(got["messages"]) == 1
        assert (
            got["messages"][0]["content"] == "Primary thread message before migration"
        )

        # Regular Chat works immediately after migration.
        created = tc.post(
            "/api/agents/alpha/regular-chats", json={"title": "Post-migration chat"}
        )
        assert created.status_code == 201
        assert created.json()["conversation_scope"] == "regular_chat"


def test_initialize_backfills_missing_regular_chat_fts_and_cleans_orphans(
    tmp_path: Path,
):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as tc:
        _create_agent(tc, "alpha", "Alpha")
        thread = tc.post(
            "/api/agents/alpha/regular-chats", json={"title": "Rust Lifetimes"}
        ).json()
        tc.post(
            f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
            json={"role": "user", "content": "Explain borrow checker elision rules"},
        )

    # Corrupt/empty the FTS table and inject an orphaned row.
    with closing(sqlite3.connect(tmp_path / "tsuchi.sqlite3")) as db:
        db.execute("DELETE FROM regular_chat_search")
        db.execute(
            "INSERT INTO regular_chat_search (thread_id, agent_key, title, content) "
            "VALUES (?, ?, ?, ?)",
            (str(uuid4()), "alpha", "Ghost thread", "Orphaned content"),
        )
        db.commit()

    restarted = Repository(tmp_path)
    restarted.initialize()

    by_title = restarted.list_regular_chat_threads("alpha", query="Lifetimes")
    assert [str(item.id) for item in by_title.items] == [thread["id"]]
    by_content = restarted.list_regular_chat_threads("alpha", query="elision")
    assert [str(item.id) for item in by_content.items] == [thread["id"]]
    ghost = restarted.list_regular_chat_threads("alpha", query="Ghost")
    assert ghost.items == []


# ── CRUD, rename, optimistic concurrency, delete & attachments ───────────────


def test_regular_chat_thread_crud_rename_and_delete(client):
    tc, _ = client
    _create_agent(tc, "alpha", "Alpha")
    _create_agent(tc, "beta", "Beta")

    created = tc.post("/api/agents/alpha/regular-chats", json={})
    assert created.status_code == 201
    thread = created.json()
    assert thread["title"] == "New chat"
    assert thread["agent_key"] == "alpha"
    assert thread["conversation_scope"] == "regular_chat"
    assert thread["version"] == 1
    assert thread["message_count"] == 0
    assert thread["memory_cursor"] is None
    assert thread["memory_cursor_seq"] == 0

    # Cross-agent lookup returns 404.
    assert tc.get(f"/api/agents/beta/regular-chats/{thread['id']}").status_code == 404
    assert (
        tc.get(f"/api/agents/missing/regular-chats/{thread['id']}").status_code == 404
    )

    # Rename with optimistic version check.
    stale = tc.put(
        f"/api/agents/alpha/regular-chats/{thread['id']}",
        json={"title": "Renamed", "expected_version": 99},
    )
    assert stale.status_code == 409

    renamed = tc.put(
        f"/api/agents/alpha/regular-chats/{thread['id']}",
        json={"title": "  Tax Checklist 2026  ", "expected_version": 1},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Tax Checklist 2026"
    assert renamed.json()["version"] == 2

    # Rename with preserve_updated_at keeps historical timestamp intact.
    t_old = datetime(2023, 5, 10, 14, 0, tzinfo=UTC)
    historical = tc.post(
        "/api/agents/alpha/regular-chats",
        json={"title": "Old Chat", "created_at": t_old.isoformat()},
    ).json()
    preserved = tc.put(
        f"/api/agents/alpha/regular-chats/{historical['id']}",
        json={"title": "Old Chat Retitled", "preserve_updated_at": True},
    )
    assert preserved.status_code == 200
    assert datetime.fromisoformat(preserved.json()["updated_at"]) == t_old

    # Delete enforces optional expected_version and removes thread + messages + search.
    tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        json={"role": "user", "content": "Schedule C deductions"},
    )
    bad_del = tc.delete(
        f"/api/agents/alpha/regular-chats/{thread['id']}",
        params={"expected_version": 1},
    )
    assert bad_del.status_code == 409

    deleted = tc.delete(
        f"/api/agents/alpha/regular-chats/{thread['id']}",
        params={"expected_version": 3},
    )
    assert deleted.status_code == 204
    assert tc.get(f"/api/agents/alpha/regular-chats/{thread['id']}").status_code == 404
    assert (
        tc.get(f"/api/agents/alpha/regular-chats/{thread['id']}/messages").status_code
        == 404
    )
    assert (
        tc.get("/api/agents/alpha/regular-chats", params={"q": "deductions"}).json()[
            "items"
        ]
        == []
    )


def test_regular_chat_attachments_validation_and_asset_protection(client):
    tc, _ = client
    _create_agent(tc, "alpha", "Alpha")
    _create_agent(tc, "beta", "Beta")

    alpha_file = _upload_asset(tc, "alpha", "diagram.png", _png_bytes(), "image/png")
    beta_file = _upload_asset(tc, "beta", "secret.txt", b"beta secret", "text/plain")
    trashed_file = _upload_asset(tc, "alpha", "old.txt", b"old", "text/plain")
    assert (
        tc.delete(
            f"/api/agents/alpha/assets/{trashed_file['id']}",
            params={"expected_version": 1},
        ).status_code
        == 200
    )

    thread = tc.post(
        "/api/agents/alpha/regular-chats", json={"title": "Attachment Test"}
    ).json()

    # Cross-agent or missing attachment rejected with 404.
    assert (
        tc.post(
            f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
            json={
                "role": "user",
                "content": "Steal beta asset",
                "attachment_ids": [beta_file["id"]],
            },
        ).status_code
        == 404
    )
    # Trashed attachment rejected.
    assert (
        tc.post(
            f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
            json={
                "role": "user",
                "content": "Trashed asset",
                "attachment_ids": [trashed_file["id"]],
            },
        ).status_code
        == 400
    )

    # Valid active attachment succeeds and preserves sources & deduplicated attachment_ids.
    appended = tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        json={
            "role": "user",
            "content": "Review this architecture diagram",
            "attachment_ids": [alpha_file["id"], alpha_file["id"]],
            "sources": [{"label": "Docs", "url": "https://example.com/docs"}],
        },
    )
    assert appended.status_code == 201
    msg = appended.json()["message"]
    assert msg["attachment_ids"] == [alpha_file["id"]]
    assert msg["sources"] == [{"label": "Docs", "url": "https://example.com/docs"}]

    # Asset cannot be trashed while referenced by an active Regular Chat message.
    blocked = tc.delete(
        f"/api/agents/alpha/assets/{alpha_file['id']}",
        params={"expected_version": 1},
    )
    assert blocked.status_code == 409

    # Deleting the thread frees the asset to be trashed cleanly.
    assert (
        tc.delete(f"/api/agents/alpha/regular-chats/{thread['id']}").status_code == 204
    )
    freed = tc.delete(
        f"/api/agents/alpha/assets/{alpha_file['id']}",
        params={"expected_version": 1},
    )
    assert freed.status_code == 200


# ── Historical timestamps, idempotent ChatGPT imports, and batch append ──────


def test_idempotent_external_source_threads_and_messages_with_historical_timestamps(
    client,
):
    tc, _ = client
    _create_agent(tc, "alpha", "Alpha")
    _create_agent(tc, "beta", "Beta")

    t1 = datetime(2023, 8, 15, 9, 0, tzinfo=UTC)
    t2 = datetime(2023, 8, 15, 9, 2, tzinfo=UTC)
    t3 = datetime(2023, 8, 15, 9, 5, tzinfo=UTC)
    t4 = datetime(2023, 8, 15, 9, 7, tzinfo=UTC)

    # First import creates the thread (201).
    first = tc.post(
        "/api/agents/alpha/regular-chats",
        json={
            "title": "Sourdough Starter Guide",
            "external_source": "chatgpt",
            "external_id": "chatgpt-conv-42",
            "created_at": t1.isoformat(),
        },
    )
    assert first.status_code == 201
    thread = first.json()
    assert datetime.fromisoformat(thread["created_at"]) == t1
    assert datetime.fromisoformat(thread["updated_at"]) == t1

    # Same external_source + external_id is allowed in a different agent namespace.
    beta_thread = tc.post(
        "/api/agents/beta/regular-chats",
        json={
            "title": "Beta Sourdough",
            "external_source": "chatgpt",
            "external_id": "chatgpt-conv-42",
            "created_at": t1.isoformat(),
        },
    )
    assert beta_thread.status_code == 201
    assert beta_thread.json()["id"] != thread["id"]

    # User renames the imported thread in Kadan.
    tc.put(
        f"/api/agents/alpha/regular-chats/{thread['id']}",
        json={"title": "My Sourdough Notes", "preserve_updated_at": True},
    )

    # Monthly re-import with same external_source + external_id returns 200 and keeps user's rename.
    reimported = tc.post(
        "/api/agents/alpha/regular-chats",
        json={
            "title": "Sourdough Starter Guide",
            "external_source": "chatgpt",
            "external_id": "chatgpt-conv-42",
            "created_at": t1.isoformat(),
        },
    )
    assert reimported.status_code == 200
    assert reimported.json()["id"] == thread["id"]
    assert reimported.json()["title"] == "My Sourdough Notes"

    # Conflicting explicit thread ID for the same external pair raises 409.
    conflict_thread = tc.post(
        "/api/agents/alpha/regular-chats",
        json={
            "id": str(uuid4()),
            "title": "Conflict",
            "external_source": "chatgpt",
            "external_id": "chatgpt-conv-42",
        },
    )
    assert conflict_thread.status_code == 409

    # Batch append historical messages.
    batch1 = tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages/batch",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "How do I start a rye sourdough starter?",
                    "created_at": t1.isoformat(),
                    "external_id": "node-1",
                },
                {
                    "role": "assistant",
                    "content": "Mix 50g dark rye flour with 50g water at 24C.",
                    "created_at": t2.isoformat(),
                    "external_id": "node-2",
                },
            ]
        },
    )
    assert batch1.status_code == 201
    b1 = batch1.json()
    assert b1["created_count"] == 2
    assert b1["existing_count"] == 0
    assert b1["thread"]["message_count"] == 2
    # Historical timestamps are preserved; updated_at does NOT jump to utc_now().
    assert datetime.fromisoformat(b1["thread"]["last_message_at"]) == t2
    assert datetime.fromisoformat(b1["thread"]["updated_at"]) == t2

    # Single message replay by external_id (even with old expected_version) returns 200, no duplicate.
    replay = tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        json={
            "role": "user",
            "content": "How do I start a rye sourdough starter?",
            "created_at": t1.isoformat(),
            "external_id": "node-1",
            "expected_version": 1,
        },
    )
    assert replay.status_code == 200
    assert replay.json()["created"] is False
    assert replay.json()["message"]["id"] == b1["messages"][0]["id"]
    assert replay.json()["thread"]["message_count"] == 2

    # Conflicting content for an existing external_id raises 409.
    conflict_msg = tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        json={
            "role": "user",
            "content": "Tampered message body",
            "created_at": t1.isoformat(),
            "external_id": "node-1",
        },
    )
    assert conflict_msg.status_code == 409

    # Re-importing the same conversation with 2 existing + 2 new turns appends ONLY the 2 new turns.
    batch2 = tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages/batch",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "How do I start a rye sourdough starter?",
                    "created_at": t1.isoformat(),
                    "external_id": "node-1",
                },
                {
                    "role": "assistant",
                    "content": "Mix 50g dark rye flour with 50g water at 24C.",
                    "created_at": t2.isoformat(),
                    "external_id": "node-2",
                },
                {
                    "role": "user",
                    "content": "When should I feed it again?",
                    "created_at": t3.isoformat(),
                    "external_id": "node-3",
                },
                {
                    "role": "assistant",
                    "content": "Feed every 24 hours until it doubles consistently.",
                    "created_at": t4.isoformat(),
                    "external_id": "node-4",
                },
            ]
        },
    )
    assert batch2.status_code == 201
    b2 = batch2.json()
    assert b2["existing_count"] == 2
    assert b2["created_count"] == 2
    assert b2["thread"]["message_count"] == 4
    assert [m["seq"] for m in b2["messages"]] == [1, 2, 3, 4]
    assert datetime.fromisoformat(b2["thread"]["updated_at"]) == t4

    # Re-running the full batch again is a pure 200 no-op.
    batch3 = tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages/batch",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "When should I feed it again?",
                    "created_at": t3.isoformat(),
                    "external_id": "node-3",
                }
            ]
        },
    )
    assert batch3.status_code == 200
    assert batch3.json()["created_count"] == 0
    assert batch3.json()["existing_count"] == 1

    # Continuing the historical thread today bubbles updated_at to current time.
    before_live = utc_now()
    live = tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        json={"role": "user", "content": "Continuing this thread years later!"},
    )
    assert live.status_code == 201
    assert datetime.fromisoformat(live.json()["thread"]["updated_at"]) >= before_live
    assert live.json()["thread"]["message_count"] == 5

    # Same external_id is permitted on a message in another thread.
    other_msg = tc.post(
        f"/api/agents/beta/regular-chats/{beta_thread.json()['id']}/messages",
        json={"role": "user", "content": "Different thread", "external_id": "node-1"},
    )
    assert other_msg.status_code == 201


def test_batch_append_rolls_back_atomically_on_conflict(client):
    tc, _ = client
    _create_agent(tc, "alpha", "Alpha")
    thread = tc.post("/api/agents/alpha/regular-chats", json={"title": "Batch"}).json()
    tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        json={"role": "user", "content": "Original", "external_id": "ext-1"},
    )

    failed = tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages/batch",
        json={
            "messages": [
                {
                    "role": "assistant",
                    "content": "Should roll back",
                    "external_id": "ext-2",
                },
                {"role": "user", "content": "Conflicting body", "external_id": "ext-1"},
            ]
        },
    )
    assert failed.status_code == 409

    page = tc.get(f"/api/agents/alpha/regular-chats/{thread['id']}/messages").json()
    assert page["total"] == 1
    assert [m["external_id"] for m in page["messages"]] == ["ext-1"]


# ── Search, listing order, and pagination ────────────────────────────────────


def test_regular_chat_list_ordering_search_and_pagination(client):
    tc, _ = client
    _create_agent(tc, "alpha", "Alpha")
    _create_agent(tc, "beta", "Beta")

    base = datetime(2025, 1, 1, 10, 0, tzinfo=UTC)
    specs = [
        ("PostgreSQL Tuning", "Use pg_dump and vacuum analyze", base, "chatgpt", "c1"),
        (
            "Docker Networking",
            "Bridge vs host mode containers",
            base + timedelta(hours=1),
            "chatgpt",
            "c2",
        ),
        (
            "Italian Espresso",
            "Dial in 18g dose for 36g yield",
            base + timedelta(hours=2),
            None,
            None,
        ),
        (
            "Kubernetes Ingress",
            "Configure TLS cert-manager with PostgreSQL",
            base + timedelta(hours=3),
            None,
            None,
        ),
        (
            "Weekend Hiking",
            "Trail gear checklist for Cascade Pass",
            base + timedelta(hours=4),
            None,
            None,
        ),
    ]
    created_ids: list[str] = []
    for title, body, ts, src, ext_id in specs:
        payload: dict[str, object] = {"title": title, "created_at": ts.isoformat()}
        if src is not None:
            payload["external_source"] = src
            payload["external_id"] = ext_id
        t = tc.post("/api/agents/alpha/regular-chats", json=payload).json()
        tc.post(
            f"/api/agents/alpha/regular-chats/{t['id']}/messages",
            json={"role": "user", "content": body, "created_at": ts.isoformat()},
        )
        created_ids.append(t["id"])

    # Beta has a matching keyword that must never appear in alpha searches.
    beta_t = tc.post(
        "/api/agents/beta/regular-chats",
        json={
            "title": "Beta PostgreSQL",
            "created_at": (base + timedelta(days=1)).isoformat(),
        },
    ).json()
    tc.post(
        f"/api/agents/beta/regular-chats/{beta_t['id']}/messages",
        json={"role": "user", "content": "pg_dump secret"},
    )

    # Newest activity first with keyset cursor pagination.
    expected_desc = list(reversed(created_ids))
    p1 = tc.get("/api/agents/alpha/regular-chats", params={"limit": 2}).json()
    assert p1["total"] == 5
    assert p1["has_more"] is True
    assert p1["next_cursor"] is not None
    assert [item["id"] for item in p1["items"]] == expected_desc[:2]

    p2 = tc.get(
        "/api/agents/alpha/regular-chats",
        params={"limit": 2, "cursor": p1["next_cursor"]},
    ).json()
    assert p2["total"] == 5
    assert p2["has_more"] is True
    assert [item["id"] for item in p2["items"]] == expected_desc[2:4]

    p3 = tc.get(
        "/api/agents/alpha/regular-chats",
        params={"limit": 2, "cursor": p2["next_cursor"]},
    ).json()
    assert p3["total"] == 5
    assert p3["has_more"] is False
    assert p3["next_cursor"] is None
    assert [item["id"] for item in p3["items"]] == expected_desc[4:]

    # Offset pagination returns exact slice.
    offset_page = tc.get(
        "/api/agents/alpha/regular-chats", params={"limit": 2, "offset": 2}
    ).json()
    assert [item["id"] for item in offset_page["items"]] == expected_desc[2:4]

    # Invalid pagination parameters return 422.
    assert (
        tc.get(
            "/api/agents/alpha/regular-chats",
            params={"cursor": p1["next_cursor"], "offset": 1},
        ).status_code
        == 422
    )
    assert (
        tc.get(
            "/api/agents/alpha/regular-chats", params={"cursor": "not-valid"}
        ).status_code
        == 422
    )

    # Search by title AND message content (newest activity first, isolated to alpha).
    pg = tc.get("/api/agents/alpha/regular-chats", params={"q": "PostgreSQL"}).json()
    assert [item["id"] for item in pg["items"]] == [created_ids[3], created_ids[0]]

    # Cross-field search: word from title + word from message content.
    cross = tc.get(
        "/api/agents/alpha/regular-chats", params={"q": "PostgreSQL pg_dump"}
    ).json()
    assert [item["id"] for item in cross["items"]] == [created_ids[0]]

    # Prefix search + punctuation-only query + FTS operator injection safety.
    prefix = tc.get("/api/agents/alpha/regular-chats", params={"q": "espres"}).json()
    assert [item["id"] for item in prefix["items"]] == [created_ids[2]]

    punct = tc.get("/api/agents/alpha/regular-chats", params={"q": "!!!"}).json()
    assert punct["items"] == [] and punct["total"] == 0

    operator_query = tc.get(
        "/api/agents/alpha/regular-chats", params={"q": 'PostgreSQL OR "Hiking"'}
    ).json()
    # FTS operators are neutralized into literal AND tokens, so nothing matches all 3 words.
    assert operator_query["items"] == []

    # Filter by external_source and external_id.
    by_source = tc.get(
        "/api/agents/alpha/regular-chats", params={"external_source": "chatgpt"}
    ).json()
    assert [item["id"] for item in by_source["items"]] == [
        created_ids[1],
        created_ids[0],
    ]
    by_ext = tc.get(
        "/api/agents/alpha/regular-chats",
        params={"external_source": "chatgpt", "external_id": "c1"},
    ).json()
    assert [item["id"] for item in by_ext["items"]] == [created_ids[0]]

    # New activity on the oldest thread bubbles it to the top.
    newer_ts = base + timedelta(hours=10)
    tc.post(
        f"/api/agents/alpha/regular-chats/{created_ids[0]}/messages",
        json={
            "role": "assistant",
            "content": "Also tune shared_buffers",
            "created_at": newer_ts.isoformat(),
        },
    )
    top = tc.get("/api/agents/alpha/regular-chats", params={"limit": 1}).json()
    assert top["items"][0]["id"] == created_ids[0]


def test_regular_chat_message_pagination_modes(client):
    tc, _ = client
    _create_agent(tc, "alpha", "Alpha")
    thread = tc.post(
        "/api/agents/alpha/regular-chats", json={"title": "Long Thread"}
    ).json()

    base = datetime(2025, 2, 1, 12, 0, tzinfo=UTC)
    tc.post(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages/batch",
        json={
            "messages": [
                {
                    "role": "user" if i % 2 == 1 else "assistant",
                    "content": f"Turn {i}",
                    "created_at": (base + timedelta(minutes=i)).isoformat(),
                }
                for i in range(1, 8)
            ]
        },
    )

    # Default (no cursor) returns latest `limit` messages in chronological order.
    latest = tc.get(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        params={"limit": 3},
    ).json()
    assert latest["total"] == 7
    assert latest["latest_seq"] == 7
    assert latest["has_more"] is True
    assert latest["next_before_seq"] == 5
    assert latest["next_after_seq"] is None
    assert [m["seq"] for m in latest["messages"]] == [5, 6, 7]

    # Scroll backward with before_seq.
    older = tc.get(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        params={"before_seq": latest["next_before_seq"], "limit": 3},
    ).json()
    assert older["has_more"] is True
    assert older["next_before_seq"] == 2
    assert [m["seq"] for m in older["messages"]] == [2, 3, 4]

    oldest = tc.get(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        params={"before_seq": older["next_before_seq"], "limit": 3},
    ).json()
    assert oldest["has_more"] is False
    assert oldest["next_before_seq"] is None
    assert [m["seq"] for m in oldest["messages"]] == [1]

    # Forward pagination with after_seq=0 (used for Memory v2 extraction catchup).
    fwd1 = tc.get(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        params={"after_seq": 0, "limit": 4},
    ).json()
    assert fwd1["has_more"] is True
    assert fwd1["next_after_seq"] == 4
    assert [m["seq"] for m in fwd1["messages"]] == [1, 2, 3, 4]

    fwd2 = tc.get(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        params={"after_seq": fwd1["next_after_seq"], "limit": 4},
    ).json()
    assert fwd2["has_more"] is False
    assert fwd2["next_after_seq"] is None
    assert [m["seq"] for m in fwd2["messages"]] == [5, 6, 7]

    # Bounded range (after_seq + before_seq).
    bounded = tc.get(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        params={"after_seq": 2, "before_seq": 6, "limit": 10},
    ).json()
    assert bounded["has_more"] is False
    assert [m["seq"] for m in bounded["messages"]] == [3, 4, 5]

    # Offset pagination.
    by_offset = tc.get(
        f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
        params={"offset": 2, "limit": 3},
    ).json()
    assert by_offset["has_more"] is True
    assert [m["seq"] for m in by_offset["messages"]] == [3, 4, 5]

    # Combining offset with after_seq or before_seq returns 422.
    assert (
        tc.get(
            f"/api/agents/alpha/regular-chats/{thread['id']}/messages",
            params={"offset": 0, "after_seq": 1},
        ).status_code
        == 422
    )


# ── Memory cursor advancement & invariants ───────────────────────────────────


def test_regular_chat_memory_cursor_advancement_and_monotonicity(client):
    tc, _ = client
    _create_agent(tc, "alpha", "Alpha")

    historical = datetime(2024, 3, 1, 8, 0, tzinfo=UTC)
    t1 = tc.post(
        "/api/agents/alpha/regular-chats",
        json={"title": "Project Ideas", "created_at": historical.isoformat()},
    ).json()
    t2 = tc.post(
        "/api/agents/alpha/regular-chats",
        json={"title": "Other Thread"},
    ).json()

    b = tc.post(
        f"/api/agents/alpha/regular-chats/{t1['id']}/messages/batch",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "I live in Seattle",
                    "created_at": historical.isoformat(),
                },
                {
                    "role": "assistant",
                    "content": "Noted!",
                    "created_at": (historical + timedelta(seconds=10)).isoformat(),
                },
                {
                    "role": "user",
                    "content": "I am building a synthesizer",
                    "created_at": (historical + timedelta(seconds=20)).isoformat(),
                },
            ]
        },
    ).json()
    other_msg = tc.post(
        f"/api/agents/alpha/regular-chats/{t2['id']}/messages",
        json={"role": "user", "content": "Message in another thread"},
    ).json()["message"]

    msg1, msg2, msg3 = b["messages"]
    version_before = b["thread"]["version"]
    updated_before = b["thread"]["updated_at"]

    # Missing or cross-thread message ID rejected with 409.
    assert (
        tc.put(
            f"/api/agents/alpha/regular-chats/{t1['id']}/memory-cursor",
            json={"memory_cursor": str(uuid4())},
        ).status_code
        == 409
    )
    assert (
        tc.put(
            f"/api/agents/alpha/regular-chats/{t1['id']}/memory-cursor",
            json={"memory_cursor": other_msg["id"]},
        ).status_code
        == 409
    )

    # Stale expected_version rejected with 409.
    assert (
        tc.put(
            f"/api/agents/alpha/regular-chats/{t1['id']}/memory-cursor",
            json={"memory_cursor": msg2["id"], "expected_version": version_before + 5},
        ).status_code
        == 409
    )

    # Advance to msg2: version and updated_at stay unchanged!
    adv1 = tc.put(
        f"/api/agents/alpha/regular-chats/{t1['id']}/memory-cursor",
        json={"memory_cursor": msg2["id"], "expected_version": version_before},
    )
    assert adv1.status_code == 200
    assert adv1.json()["memory_cursor"] == msg2["id"]
    assert adv1.json()["memory_cursor_seq"] == 2
    assert adv1.json()["version"] == version_before
    assert adv1.json()["updated_at"] == updated_before

    # Idempotent replay to the same cursor succeeds.
    same = tc.put(
        f"/api/agents/alpha/regular-chats/{t1['id']}/memory-cursor",
        json={"memory_cursor": msg2["id"]},
    )
    assert same.status_code == 200
    assert same.json()["memory_cursor"] == msg2["id"]

    # Moving backwards to msg1 is rejected with 409.
    backwards = tc.put(
        f"/api/agents/alpha/regular-chats/{t1['id']}/memory-cursor",
        json={"memory_cursor": msg1["id"]},
    )
    assert backwards.status_code == 409

    # Incremental catchup read using memory_cursor_seq returns only msg3.
    unprocessed = tc.get(
        f"/api/agents/alpha/regular-chats/{t1['id']}/messages",
        params={"after_seq": adv1.json()["memory_cursor_seq"]},
    ).json()
    assert [m["id"] for m in unprocessed["messages"]] == [msg3["id"]]

    # Advance forward to msg3.
    adv2 = tc.put(
        f"/api/agents/alpha/regular-chats/{t1['id']}/memory-cursor",
        json={"memory_cursor": msg3["id"]},
    )
    assert adv2.status_code == 200
    assert adv2.json()["memory_cursor"] == msg3["id"]
    assert adv2.json()["memory_cursor_seq"] == 3


# ── Strict primary-chat isolation ────────────────────────────────────────────


def test_regular_chat_is_strictly_isolated_from_primary_chat_persona_and_compaction(
    client,
):
    tc, _ = client
    _create_agent(tc, "alpha", "Alpha")

    # Set up owned persona + primary conversation + compaction + memory cursor.
    persona = tc.put(
        "/api/agents/alpha/persona",
        json={
            "title": "Alpha Persona",
            "markdown": "You are a warm companion named Alpha.",
            "expected_version": None,
        },
    ).json()
    primary = tc.post(
        "/api/agents/alpha/resources",
        json={"kind": "conversation", "title": "Primary Relationship Chat"},
    ).json()
    p_msg_1 = str(uuid4())
    p_msg_2 = str(uuid4())
    tc.post(
        f"/api/agents/alpha/resources/{primary['id']}/messages",
        json={
            "expected_version": 1,
            "message": {
                "id": p_msg_1,
                "role": "user",
                "content": "PrimaryKeywordAlpha hello",
                "created_at": utc_now().isoformat(),
            },
        },
    )
    tc.post(
        f"/api/agents/alpha/resources/{primary['id']}/messages",
        json={
            "expected_version": 2,
            "message": {
                "id": p_msg_2,
                "role": "assistant",
                "content": "Primary reply here",
                "created_at": utc_now().isoformat(),
            },
        },
    )
    compacted = tc.put(
        f"/api/agents/alpha/resources/{primary['id']}/compaction",
        json={
            "expected_version": 3,
            "compacted_summary": "Summary of primary chat",
            "compacted_through_message_id": p_msg_1,
        },
    ).json()
    tc.put(
        f"/api/agents/alpha/resources/{primary['id']}/memory-state",
        json={"memory_extracted_through_message_id": p_msg_2},
    )
    primary_before = tc.get(f"/api/agents/alpha/resources/{primary['id']}").json()
    stats_before = tc.get("/api/agents/alpha/stats").json()

    # Exercise full Regular Chat lifecycle with unique keyword.
    rc = tc.post(
        "/api/agents/alpha/regular-chats", json={"title": "RegularUtilityThread"}
    ).json()
    rc_msg = tc.post(
        f"/api/agents/alpha/regular-chats/{rc['id']}/messages",
        json={"role": "user", "content": "RegularKeywordZeta utility question"},
    ).json()["message"]
    tc.put(
        f"/api/agents/alpha/regular-chats/{rc['id']}/memory-cursor",
        json={"memory_cursor": rc_msg["id"]},
    )

    # Regular Chat never appears in primary resources, conversation list, resource search, or stats.
    assert [
        r["id"]
        for r in tc.get(
            "/api/agents/alpha/resources", params={"kind": "conversation"}
        ).json()
    ] == [primary["id"]]
    assert (
        tc.get("/api/agents/alpha/resources", params={"q": "RegularKeywordZeta"}).json()
        == []
    )
    assert (
        tc.get(
            "/api/agents/alpha/resources", params={"q": "RegularUtilityThread"}
        ).json()
        == []
    )
    assert (
        tc.get("/api/agents/alpha/stats").json()["resources"]
        == stats_before["resources"]
    )

    # Primary chat's messages, compaction cursor, memory state, version, and persona are untouched.
    primary_after = tc.get(f"/api/agents/alpha/resources/{primary['id']}").json()
    assert primary_after == primary_before
    assert primary_after["compacted_summary"] == compacted["compacted_summary"]
    assert primary_after["compacted_through_message_id"] == p_msg_1
    assert primary_after["memory_extracted_through_message_id"] == p_msg_2
    assert tc.get("/api/agents/alpha/persona").json() == persona
    assert tc.get("/api/agent-runs").json() == []

    # Conversely, primary chat never appears in Regular Chat listing or search.
    rc_list = tc.get("/api/agents/alpha/regular-chats").json()
    assert [t["id"] for t in rc_list["items"]] == [rc["id"]]
    assert (
        tc.get(
            "/api/agents/alpha/regular-chats", params={"q": "PrimaryKeywordAlpha"}
        ).json()["items"]
        == []
    )


# ── Export ZIP & SQLite Backup / Restore ─────────────────────────────────────


def test_export_and_sqlite_backup_restore_preserve_regular_chats(
    client, tmp_path: Path
):
    tc, data_dir = client
    _create_agent(tc, "alpha", "Alpha")
    _create_agent(tc, "beta", "Beta")

    asset = _upload_asset(
        tc, "alpha", "spec.txt", b"spec attachment bytes", "text/plain"
    )
    t_hist = datetime(2024, 6, 12, 16, 30, tzinfo=UTC)

    alpha_thread = tc.post(
        "/api/agents/alpha/regular-chats",
        json={
            "title": "Imported Architecture Chat",
            "external_source": "chatgpt",
            "external_id": "conv-arch-99",
            "created_at": t_hist.isoformat(),
        },
    ).json()
    m1 = tc.post(
        f"/api/agents/alpha/regular-chats/{alpha_thread['id']}/messages",
        json={
            "role": "user",
            "content": "Compare SQLite WAL vs rollback journal",
            "created_at": t_hist.isoformat(),
            "attachment_ids": [asset["id"]],
            "external_id": "msg-arch-1",
        },
    ).json()["message"]
    m2 = tc.post(
        f"/api/agents/alpha/regular-chats/{alpha_thread['id']}/messages",
        json={
            "role": "assistant",
            "content": "WAL allows concurrent readers alongside one writer.",
            "created_at": (t_hist + timedelta(seconds=15)).isoformat(),
            "external_id": "msg-arch-2",
        },
    ).json()["message"]
    tc.put(
        f"/api/agents/alpha/regular-chats/{alpha_thread['id']}/memory-cursor",
        json={"memory_cursor": m1["id"]},
    )

    # Beta's regular chat must never leak into alpha's export.
    beta_thread = tc.post(
        "/api/agents/beta/regular-chats", json={"title": "Beta Private Chat"}
    ).json()
    tc.post(
        f"/api/agents/beta/regular-chats/{beta_thread['id']}/messages",
        json={"role": "user", "content": "Beta secret message"},
    )

    # 1) Export ZIP includes alpha's regular chat threads, messages, and attached asset blob.
    exported = tc.get("/api/agents/alpha/export")
    assert exported.status_code == 200
    zip_path = tmp_path / "alpha-regular-chat-export.zip"
    zip_path.write_bytes(exported.content)
    with zipfile.ZipFile(zip_path) as archive:
        manifest = ExportManifest.model_validate_json(archive.read("manifest.json"))
        assert archive.read(f"files/{asset['id']}") == b"spec attachment bytes"

    assert [str(t.id) for t in manifest.regular_chat_threads] == [alpha_thread["id"]]
    exported_thread = manifest.regular_chat_threads[0]
    assert exported_thread.external_source == "chatgpt"
    assert exported_thread.external_id == "conv-arch-99"
    assert str(exported_thread.memory_cursor) == m1["id"]
    assert exported_thread.memory_cursor_seq == 1
    assert [str(m.id) for m in manifest.regular_chat_messages] == [m1["id"], m2["id"]]
    assert [str(a) for a in manifest.regular_chat_messages[0].attachment_ids] == [
        asset["id"]
    ]
    assert all(t.agent_key == "alpha" for t in manifest.regular_chat_threads)

    # Manifest round-trips through JSON and legacy manifests without regular_chat_* validate.
    parsed = json.loads(manifest.model_dump_json())
    assert ExportManifest.model_validate(parsed) == manifest
    legacy_payload = dict(parsed)
    legacy_payload.pop("regular_chat_threads")
    legacy_payload.pop("regular_chat_messages")
    legacy_manifest = ExportManifest.model_validate(legacy_payload)
    assert legacy_manifest.regular_chat_threads == []
    assert legacy_manifest.regular_chat_messages == []

    # 2) Full SQLite backup + restore into a fresh data directory preserves everything cleanly.
    restored_dir = tmp_path / "restored-store"
    restored_dir.mkdir()
    with (
        closing(sqlite3.connect(data_dir / "tsuchi.sqlite3")) as src,
        closing(sqlite3.connect(restored_dir / "tsuchi.sqlite3")) as dst,
    ):
        src.backup(dst)

    restored_repo = Repository(restored_dir)
    restored_repo.initialize()

    restored_threads = restored_repo.list_regular_chat_threads("alpha")
    assert [str(t.id) for t in restored_threads.items] == [alpha_thread["id"]]
    rt = restored_threads.items[0]
    assert rt.title == "Imported Architecture Chat"
    assert rt.external_source == "chatgpt"
    assert rt.external_id == "conv-arch-99"
    assert str(rt.memory_cursor) == m1["id"]
    assert rt.memory_cursor_seq == 1

    restored_msgs = restored_repo.list_regular_chat_messages("alpha", rt.id)
    assert [str(m.id) for m in restored_msgs.messages] == [m1["id"], m2["id"]]
    assert restored_msgs.messages[0].created_at == t_hist
    assert [str(a) for a in restored_msgs.messages[0].attachment_ids] == [asset["id"]]

    # Search works on restored database.
    searched = restored_repo.list_regular_chat_threads(
        "alpha", query="concurrent readers"
    )
    assert [str(t.id) for t in searched.items] == [alpha_thread["id"]]

    # Idempotency constraint remains intact after restore.
    replayed = restored_repo.create_regular_chat_thread(
        "alpha",
        RegularChatThreadInput(
            title="Duplicate Import",
            external_source="chatgpt",
            external_id="conv-arch-99",
        ),
    )
    assert replayed.created is False
    assert replayed.thread.id == rt.id

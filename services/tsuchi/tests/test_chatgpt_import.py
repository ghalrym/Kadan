import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from tsuchi.config import Settings
from tsuchi.main import create_app
from tsuchi.models import (
    ChatGptImportJobCreate,
    ChatGptImportJobUpdate,
    ChatGptImportLedgerLookupRequest,
)
from tsuchi.repository import Repository


def _make_client(tmp_path):
    return TestClient(create_app(Settings(data_dir=tmp_path)))


def _create_agent(client: TestClient, key: str = "alpha", name: str = "Alpha") -> None:
    resp = client.post("/api/agents", json={"key": key, "name": name})
    assert resp.status_code == 201


def test_initialize_upgrades_existing_database_with_chatgpt_import_tables(tmp_path):
    db_path = tmp_path / "tsuchi.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE agents (key TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO agents VALUES (?, ?, ?)",
            ("legacy", "Legacy Agent", datetime.now(UTC).isoformat()),
        )
        db.commit()

    repo = Repository(tmp_path)
    repo.initialize()

    assert repo.get_agent("legacy").name == "Legacy Agent"
    with sqlite3.connect(db_path) as db:
        tables = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert "chatgpt_import_jobs" in tables
        assert "chatgpt_import_ledger" in tables
        # SQLite CHECK constraint forbids cancel/rollback states at the storage layer too.
        with pytest.raises(sqlite3.IntegrityError):
            now = datetime.now(UTC).isoformat()
            db.execute(
                """INSERT INTO chatgpt_import_jobs (
                    id, agent_key, status, selected_categories_json,
                    selected_dot_room_id, staged_zip_path, source_filename,
                    progress_json, checkpoint_json, summary_json, error,
                    version, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(uuid4()),
                    "legacy",
                    "cancelled",
                    '["dot_chat"]',
                    None,
                    None,
                    None,
                    "{}",
                    "{}",
                    "{}",
                    None,
                    1,
                    now,
                    now,
                    None,
                ),
            )


def test_chatgpt_import_model_validation_rules():
    created = ChatGptImportJobCreate(
        selected_categories=["dot_chat", "spaces_pages", "dot_chat"],
        selected_dot_room_id="  room-1  ",
        staged_zip_path=r"  C:\Users\Alex\AppData\Local\Temp\ChatGPT Export.zip  ",
    )
    assert created.selected_categories == ["dot_chat", "spaces_pages"]
    assert created.selected_dot_room_id == "room-1"
    assert (
        created.staged_zip_path
        == r"C:\Users\Alex\AppData\Local\Temp\ChatGPT Export.zip"
    )

    with pytest.raises(ValidationError):
        ChatGptImportJobCreate(selected_categories=[])

    with pytest.raises(ValidationError):
        ChatGptImportJobUpdate(status="cancelled")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ChatGptImportJobUpdate(
            staged_zip_path="/tmp/export.zip", clear_staged_zip_path=True
        )

    with pytest.raises(ValidationError):
        ChatGptImportJobUpdate(error="Failed", clear_error=True)

    with pytest.raises(ValidationError):
        ChatGptImportLedgerLookupRequest(source_ids=["msg-1"])


def test_chatgpt_import_job_lifecycle_checkpoints_and_restart_resumability(tmp_path):
    windows_zip_path = r"C:\Users\Alex\AppData\Local\Kadan\imports\ChatGPT Export.zip"
    job_id = str(uuid4())

    with _make_client(tmp_path) as client:
        _create_agent(client, "alpha", "Alpha")
        _create_agent(client, "beta", "Beta")

        # Create job with explicit ID and Windows-style staged path.
        payload = {
            "id": job_id,
            "selected_categories": [
                "dot_chat",
                "regular_chat",
                "spaces_pages",
                "images_library",
                "sites",
            ],
            "selected_dot_room_id": "dot-room-42",
            "staged_zip_path": windows_zip_path,
            "source_filename": "ChatGPT Data Export.zip",
        }
        create_resp = client.post("/api/agents/alpha/chatgpt-imports", json=payload)
        assert create_resp.status_code == 201
        job = create_resp.json()
        assert job["id"] == job_id
        assert job["agent_key"] == "alpha"
        assert job["status"] == "queued"
        assert job["selected_dot_room_id"] == "dot-room-42"
        assert job["staged_zip_path"] == windows_zip_path
        assert job["version"] == 1
        assert job["completed_at"] is None
        assert set(job["progress"]["categories"].keys()) == set(
            payload["selected_categories"]
        )

        # Idempotent create with same ID and matching parameters returns same job.
        replay = client.post("/api/agents/alpha/chatgpt-imports", json=payload)
        assert replay.status_code == 201
        assert replay.json()["id"] == job_id

        # Conflicting parameters with same ID return 409.
        conflict = client.post(
            "/api/agents/alpha/chatgpt-imports",
            json={**payload, "selected_dot_room_id": "other-room"},
        )
        assert conflict.status_code == 409

        # Second concurrent active job for same agent is rejected (409).
        second = client.post(
            "/api/agents/alpha/chatgpt-imports",
            json={"selected_categories": ["dot_chat"]},
        )
        assert second.status_code == 409

        # Different agent can start its own import concurrently.
        beta_resp = client.post(
            "/api/agents/beta/chatgpt-imports",
            json={"selected_categories": ["spaces_pages"]},
        )
        assert beta_resp.status_code == 201
        beta_job_id = beta_resp.json()["id"]

        # Transition alpha job to running with per-category progress & durable checkpoint.
        checkpoint = {
            "phase": "importing",
            "category": "dot_chat",
            "message_cursor": 420,
            "last_source_id": "msg-0420",
            "inferred_folders": {"dir_abc": "Design Assets"},
        }
        progress = {
            "phase": "importing",
            "current_category": "dot_chat",
            "categories": {
                "dot_chat": {
                    "status": "running",
                    "total_items": 1000,
                    "processed_items": 420,
                    "imported_items": 400,
                    "skipped_items": 20,
                    "failed_items": 0,
                    "memory_total": 1000,
                    "memory_processed": 250,
                    "detail": "Importing Dot Chat history",
                },
                "regular_chat": {"status": "pending"},
                "spaces_pages": {"status": "pending"},
                "images_library": {"status": "pending"},
                "sites": {"status": "pending"},
            },
            "memory_total": 1000,
            "memory_processed": 250,
            "message": "Importing Dot Chat messages and learning memories",
        }
        running_resp = client.put(
            f"/api/agents/alpha/chatgpt-imports/{job_id}",
            json={
                "status": "running",
                "progress": progress,
                "checkpoint": checkpoint,
                "expected_version": 1,
            },
        )
        assert running_resp.status_code == 200
        running = running_resp.json()
        assert running["status"] == "running"
        assert running["version"] == 2
        assert running["checkpoint"] == checkpoint
        assert running["progress"]["memory_processed"] == 250

        # Stale expected_version returns 409.
        stale = client.put(
            f"/api/agents/alpha/chatgpt-imports/{job_id}",
            json={"expected_version": 1, "checkpoint": {"stale": True}},
        )
        assert stale.status_code == 409

    # Simulate crash/restart: reopen a fresh app instance on the same data_dir.
    with _make_client(tmp_path) as restarted:
        active_resp = restarted.get("/api/chatgpt-imports/active")
        assert active_resp.status_code == 200
        active_ids = [item["id"] for item in active_resp.json()]
        assert active_ids == [job_id, beta_job_id]

        loaded = restarted.get(f"/api/agents/alpha/chatgpt-imports/{job_id}").json()
        assert loaded["status"] == "running"
        assert loaded["staged_zip_path"] == windows_zip_path
        assert loaded["checkpoint"] == checkpoint
        assert loaded["progress"]["categories"]["dot_chat"]["imported_items"] == 400

        # Record a transient failure, then resume back to running from the saved checkpoint.
        failed_resp = restarted.put(
            f"/api/agents/alpha/chatgpt-imports/{job_id}",
            json={
                "status": "failed",
                "error": "Could not read the export file while disk was busy.",
                "summary": {
                    "imported_count": 400,
                    "skipped_count": 20,
                    "failed_count": 1,
                    "errors": ["Could not read the export file while disk was busy."],
                },
                "expected_version": 2,
            },
        )
        assert failed_resp.status_code == 200
        failed = failed_resp.json()
        assert failed["status"] == "failed"
        assert failed["completed_at"] is not None
        assert failed["error"] == "Could not read the export file while disk was busy."
        assert [
            j["id"] for j in restarted.get("/api/chatgpt-imports/active").json()
        ] == [beta_job_id]

        resumed_resp = restarted.put(
            f"/api/agents/alpha/chatgpt-imports/{job_id}",
            json={"status": "running", "expected_version": 3},
        )
        assert resumed_resp.status_code == 200
        resumed = resumed_resp.json()
        assert resumed["status"] == "running"
        assert resumed["completed_at"] is None
        assert resumed["error"] is None
        assert resumed["checkpoint"] == checkpoint

        # Complete the job, clearing staged_zip_path and recording final summary.
        done_resp = restarted.put(
            f"/api/agents/alpha/chatgpt-imports/{job_id}",
            json={
                "status": "completed",
                "clear_staged_zip_path": True,
                "summary": {
                    "imported_count": 1180,
                    "skipped_count": 120,
                    "failed_count": 0,
                    "memories_learned": 85,
                    "categories": {
                        "dot_chat": {
                            "imported": 980,
                            "skipped": 20,
                            "failed": 0,
                            "memories_learned": 60,
                        },
                        "images_library": {
                            "imported": 200,
                            "skipped": 100,
                            "failed": 0,
                            "memories_learned": 25,
                        },
                    },
                    "warnings": [
                        "2 inline image references were not included in the export."
                    ],
                    "unresolved_assets": ["CalpicoFile_abc", "library-file:fde1_xyz"],
                    "headline": "Imported 1,180 new items and skipped 120 already-imported items.",
                },
                "expected_version": 4,
            },
        )
        assert done_resp.status_code == 200
        done = done_resp.json()
        assert done["status"] == "completed"
        assert done["staged_zip_path"] is None
        assert done["completed_at"] is not None
        assert done["summary"]["imported_count"] == 1180
        assert done["summary"]["skipped_count"] == 120
        assert done["summary"]["unresolved_assets"] == [
            "CalpicoFile_abc",
            "library-file:fde1_xyz",
        ]

        # Completed jobs are terminal.
        mutate_completed = restarted.put(
            f"/api/agents/alpha/chatgpt-imports/{job_id}",
            json={"status": "running"},
        )
        assert mutate_completed.status_code == 409

        # A follow-up monthly re-import job can now be created for alpha.
        monthly = restarted.post(
            "/api/agents/alpha/chatgpt-imports",
            json={"selected_categories": ["dot_chat", "images_library"]},
        )
        assert monthly.status_code == 201
        monthly_id = monthly.json()["id"]

        listed = restarted.get("/api/agents/alpha/chatgpt-imports").json()
        assert [item["id"] for item in listed] == [monthly_id, job_id]
        completed_only = restarted.get(
            "/api/agents/alpha/chatgpt-imports?status=completed"
        ).json()
        assert [item["id"] for item in completed_only] == [job_id]


def test_chatgpt_import_ledger_bulk_upsert_lookup_isolation_and_reimport(tmp_path):
    with _make_client(tmp_path) as client:
        _create_agent(client, "alpha", "Alpha")
        _create_agent(client, "beta", "Beta")

        offset_tz = timezone(timedelta(hours=5, minutes=30))
        source_ts = datetime(2026, 11, 1, 12, 30, 0, tzinfo=offset_tz)
        folder_kadan_id = str(uuid4())
        file_kadan_id = str(uuid4())
        msg_kadan_id = str(uuid4())
        deck_kadan_id = str(uuid4())

        entries = [
            {
                "source_type": "dot_message",
                "source_id": "dot-msg-001",
                "kadan_id": msg_kadan_id,
                "source_updated_at": source_ts.isoformat(),
                "metadata": {"room_id": "dot-room-1", "role": "assistant"},
            },
            {
                "source_type": "regular_thread",
                "source_id": "conv-abc-123",
                "kadan_id": str(uuid4()),
                "source_updated_at": source_ts.isoformat(),
                "metadata": {"title": "Architecture notes"},
            },
            {
                "source_type": "regular_message",
                "source_id": "conv-abc-123:node-7",
                "kadan_id": str(uuid4()),
            },
            {
                "source_type": "space_page",
                "source_id": "spaces/work/roadmap.md",
                "kadan_id": str(uuid4()),
            },
            {
                "source_type": "space_deck",
                "source_id": "pages/q4-deck.granola",
                "kadan_id": deck_kadan_id,
                "metadata": {"slides": 12},
            },
            {
                "source_type": "library_directory",
                "source_id": "dir_8f42a9",
                "kadan_id": folder_kadan_id,
                "metadata": {"folder_name": "Design Assets", "inferred": True},
            },
            {
                "source_type": "library_file",
                "source_id": "file_1234abcd",
                "kadan_id": file_kadan_id,
                "metadata": {"filename": "hero.png", "directory_id": "dir_8f42a9"},
            },
            {
                "source_type": "site",
                "source_id": "sites/portfolio.bundle",
                "kadan_id": "portfolio",
                "metadata": {"slug": "portfolio"},
            },
        ]

        first = client.put(
            "/api/agents/alpha/chatgpt-imports/ledger",
            json={"entries": entries},
        )
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["inserted"] == len(entries)
        assert first_body["updated"] == 0
        assert len(first_body["entries"]) == len(entries)
        dir_created_at = next(
            e["created_at"]
            for e in first_body["entries"]
            if e["source_type"] == "library_directory"
        )

        # Exact idempotent replay produces zero inserts and zero updates.
        replay = client.put(
            "/api/agents/alpha/chatgpt-imports/ledger",
            json={"entries": entries},
        )
        assert replay.status_code == 200
        assert replay.json()["inserted"] == 0
        assert replay.json()["updated"] == 0

        # Updating metadata on one entry preserves created_at and counts 1 update.
        updated = client.put(
            "/api/agents/alpha/chatgpt-imports/ledger",
            json={
                "entries": [
                    {
                        "source_type": "library_directory",
                        "source_id": "dir_8f42a9",
                        "kadan_id": folder_kadan_id,
                        "metadata": {
                            "folder_name": "Brand & Design Assets",
                            "inferred": True,
                        },
                    }
                ]
            },
        )
        assert updated.status_code == 200
        assert updated.json()["inserted"] == 0
        assert updated.json()["updated"] == 1
        assert updated.json()["entries"][0]["created_at"] == dir_created_at
        assert (
            updated.json()["entries"][0]["metadata"]["folder_name"]
            == "Brand & Design Assets"
        )

        # Namespace isolation: beta can map the exact same source_id to its own kadan_id.
        beta_folder_id = str(uuid4())
        beta_put = client.put(
            "/api/agents/beta/chatgpt-imports/ledger",
            json={
                "entries": [
                    {
                        "source_type": "library_directory",
                        "source_id": "dir_8f42a9",
                        "kadan_id": beta_folder_id,
                        "metadata": {"folder_name": "Beta Folder"},
                    }
                ]
            },
        )
        assert beta_put.status_code == 200
        assert beta_put.json()["inserted"] == 1

        # Listing by source_type returns only that agent's inferred directory mappings.
        alpha_dirs = client.get(
            "/api/agents/alpha/chatgpt-imports/ledger?source_type=library_directory"
        ).json()
        assert len(alpha_dirs) == 1
        assert alpha_dirs[0]["kadan_id"] == folder_kadan_id

        # Querying by source_id with slashes/colons works cleanly without path issues.
        slash_entry = client.get(
            "/api/agents/alpha/chatgpt-imports/ledger",
            params={"source_type": "space_page", "source_id": "spaces/work/roadmap.md"},
        ).json()
        assert len(slash_entry) == 1
        assert slash_entry[0]["source_id"] == "spaces/work/roadmap.md"

        # Heterogeneous bulk lookup returns matched entries + missing keys in order.
        lookup = client.post(
            "/api/agents/alpha/chatgpt-imports/ledger/lookup",
            json={
                "items": [
                    {"source_type": "library_directory", "source_id": "dir_8f42a9"},
                    {"source_type": "library_file", "source_id": "file_missing"},
                    {"source_type": "site", "source_id": "sites/portfolio.bundle"},
                ]
            },
        )
        assert lookup.status_code == 200
        lookup_body = lookup.json()
        assert [(e["source_type"], e["source_id"]) for e in lookup_body["entries"]] == [
            ("library_directory", "dir_8f42a9"),
            ("site", "sites/portfolio.bundle"),
        ]
        assert lookup_body["missing"] == [
            {"source_type": "library_file", "source_id": "file_missing"}
        ]


def test_chatgpt_import_ledger_large_bulk_chunking_over_sqlite_param_limit(
    tmp_path, monkeypatch
):
    """Bulk upsert & lookup over the SQLite parameter limit must chunk cleanly."""
    real_connect = sqlite3.connect

    def capped_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        # Chunk size is 400 (+ 2 fixed params for agent_key and source_type).
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 402)
        return conn

    monkeypatch.setattr(sqlite3, "connect", capped_connect)

    with _make_client(tmp_path) as client:
        _create_agent(client, "alpha", "Alpha")

        total = 401
        bulk_entries = [
            {
                "source_type": "library_file",
                "source_id": f"file_{idx:05d}",
                "kadan_id": str(uuid4()),
            }
            for idx in range(total)
        ]
        upsert_resp = client.put(
            "/api/agents/alpha/chatgpt-imports/ledger",
            json={"entries": bulk_entries},
        )
        assert upsert_resp.status_code == 200
        assert upsert_resp.json()["inserted"] == total
        assert upsert_resp.json()["updated"] == 0

        # Lookup all 401 existing IDs plus 1 missing ID in one request (> 400 chunk).
        lookup_ids = [f"file_{idx:05d}" for idx in range(total + 1)]
        lookup_resp = client.post(
            "/api/agents/alpha/chatgpt-imports/ledger/lookup",
            json={"source_type": "library_file", "source_ids": lookup_ids},
        )
        assert lookup_resp.status_code == 200
        body = lookup_resp.json()
        assert len(body["entries"]) == total
        assert body["missing"] == [
            {
                "source_type": "library_file",
                "source_id": f"file_{total:05d}",
            }
        ]


def test_delete_agent_removes_chatgpt_import_jobs_and_ledger(tmp_path):
    with _make_client(tmp_path) as client:
        _create_agent(client, "alpha", "Alpha")
        _create_agent(client, "beta", "Beta")

        job_alpha = client.post(
            "/api/agents/alpha/chatgpt-imports",
            json={"selected_categories": ["dot_chat"]},
        ).json()["id"]
        job_beta = client.post(
            "/api/agents/beta/chatgpt-imports",
            json={"selected_categories": ["sites"]},
        ).json()["id"]

        client.put(
            "/api/agents/alpha/chatgpt-imports/ledger",
            json={
                "entries": [
                    {
                        "source_type": "dot_message",
                        "source_id": "m1",
                        "kadan_id": str(uuid4()),
                    }
                ]
            },
        )
        client.put(
            "/api/agents/beta/chatgpt-imports/ledger",
            json={
                "entries": [
                    {
                        "source_type": "site",
                        "source_id": "s1",
                        "kadan_id": "my-site",
                    }
                ]
            },
        )

        delete_resp = client.delete("/api/agents/alpha")
        assert delete_resp.status_code == 204

        assert (
            client.get(f"/api/agents/alpha/chatgpt-imports/{job_alpha}").status_code
            == 404
        )
        assert (
            client.get(f"/api/agents/beta/chatgpt-imports/{job_beta}").status_code
            == 200
        )
        assert len(client.get("/api/agents/beta/chatgpt-imports/ledger").json()) == 1
        assert [j["id"] for j in client.get("/api/chatgpt-imports/active").json()] == [
            job_beta
        ]


def test_http_asset_upload_route_has_no_default_upload_limit(tmp_path):
    payload = b"PK\x03\x04test-zip-bytes"
    assert Settings(data_dir=tmp_path).max_upload_bytes is None

    with _make_client(tmp_path / "default") as client:
        _create_agent(client, "alpha", "Alpha")
        resp = client.post(
            "/api/agents/alpha/assets",
            files={"file": ("archive.zip", payload)},
            data={"title": "Export Archive"},
        )
        assert resp.status_code == 201
        asset = resp.json()
        assert asset["title"] == "Export Archive"
        assert asset["size_bytes"] == len(payload)

    capped_app = create_app(
        Settings(data_dir=tmp_path / "capped", max_upload_bytes=len(payload) - 1)
    )
    with TestClient(capped_app) as capped_client:
        _create_agent(capped_client, "alpha", "Alpha")
        rejected = capped_client.post(
            "/api/agents/alpha/assets",
            files={"file": ("archive.zip", payload)},
            data={"title": "Export Archive"},
        )
        assert rejected.status_code == 413

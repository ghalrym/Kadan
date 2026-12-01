"""Route unit tests for owner-authenticated Sleep & Dreaming v1 API endpoints (#589)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from kadan.api.config import Settings
from kadan.api.owner_auth import OWNER_SESSION_COOKIE
from kadan.api.server import create_app
from kadan.api.services import LocalServices


class _FakeDreamingTsuchi:
    def __init__(self, *, now: datetime | None = None):
        self.now = (now or datetime.now(UTC)).astimezone(UTC)
        self.settings: dict[str, dict[str, Any]] = {
            "kadan": {
                "agent_key": "kadan",
                "enabled": False,
                "sleep_time": "23:00",
                "wake_time": "07:00",
                "timezone": "UTC",
                "web_curiosity_enabled": True,
                "deferred_until": None,
                "woken_early_until": None,
                "needs_cognitive_adapter_rebuild": False,
                "needs_chat_adapter_rebuild": False,
                "needs_harness_adapter_rebuild": False,
                "version": 1,
                "created_at": self.now.isoformat(),
                "updated_at": self.now.isoformat(),
            }
        }
        self.dream_runs: list[dict[str, Any]] = []
        self.dataset: list[dict[str, Any]] = []
        self.agent_runs: list[dict[str, Any]] = []
        self.pet_expressions: list[dict[str, Any]] = []
        self.conversation_id = str(uuid4())
        self.conversation: dict[str, Any] = {
            "id": self.conversation_id,
            "agent_key": "kadan",
            "kind": "conversation",
            "title": "Chat",
            "markdown": "",
            "parent_id": None,
            "tags": [],
            "sources": [],
            "messages": [],
            "pinned": False,
            "version": 1,
            "created_at": self.now.isoformat(),
            "updated_at": self.now.isoformat(),
        }
        self.sessions: dict[str, dict[str, Any]] = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        body = json.loads(request.content) if request.content else {}

        if path == "/api/owner-auth/status":
            return httpx.Response(200, json={"configured": True})
        if path == "/api/owner-auth/sessions/resolve":
            token_hash = body.get("token_hash")
            return httpx.Response(200, json=self.sessions.get(token_hash))

        if path == "/api/agents/kadan" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "key": "kadan",
                    "name": "Kadan",
                    "created_at": self.now.isoformat(),
                },
            )
        if path == "/api/agents/kadan/heartbeat" and method == "GET":
            return httpx.Response(
                200,
                json={"agent_key": "kadan", "pulsing": False, "pet_expression": None},
            )
        if path == "/api/agents/kadan/routine-runs" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [],
                    "total": 0,
                    "has_more": False,
                    "next_cursor": None,
                    "unread_failed_count": 0,
                },
            )
        if path == "/api/agents/kadan/pet-expression" and method == "PUT":
            self.pet_expressions.append(body)
            return httpx.Response(200, json=body)

        if path == "/api/agent-runs" and method == "GET":
            return httpx.Response(200, json=self.agent_runs)

        if (
            path == f"/api/agents/kadan/resources/{self.conversation_id}"
            and method == "GET"
        ):
            return httpx.Response(200, json=self.conversation)
        if (
            path == f"/api/agents/kadan/resources/{self.conversation_id}/runs"
            and method == "GET"
        ):
            return httpx.Response(200, json=self.agent_runs)
        if (
            path == f"/api/agents/kadan/resources/{self.conversation_id}/image-jobs"
            and method == "GET"
        ):
            return httpx.Response(200, json=[])

        # Dream settings
        if path == "/api/agents/kadan/dream-settings" and method == "GET":
            return httpx.Response(200, json=self.settings["kadan"])
        if path == "/api/agents/kadan/dream-settings" and method == "PUT":
            cur = self.settings["kadan"]
            expected = body.get("expected_version")
            if expected is not None and expected != cur["version"]:
                return httpx.Response(409, json={"detail": "Version conflict"})
            updated = dict(cur)
            for key, val in body.items():
                if key != "expected_version":
                    updated[key] = val
            if updated["sleep_time"] == updated["wake_time"]:
                return httpx.Response(
                    422, json={"detail": "sleep_time and wake_time must differ"}
                )
            updated["version"] = cur["version"] + 1
            updated["updated_at"] = datetime.now(UTC).isoformat()
            self.settings["kadan"] = updated
            return httpx.Response(200, json=updated)

        # Dream runs / journal
        if path == "/api/agents/kadan/dream-runs" and method == "GET":
            status_filter = request.url.params.get("status")
            limit = int(request.url.params.get("limit", "50"))
            cursor = request.url.params.get("cursor")
            items = [
                r
                for r in self.dream_runs
                if status_filter is None or r["status"] == status_filter
            ]
            start_idx = int(cursor) if cursor else 0
            sliced = items[start_idx : start_idx + limit]
            has_more = start_idx + limit < len(items)
            return httpx.Response(
                200,
                json={
                    "items": sliced,
                    "total": len(items),
                    "has_more": has_more,
                    "next_cursor": str(start_idx + limit) if has_more else None,
                },
            )
        if path.startswith("/api/agents/kadan/dream-runs/"):
            parts = path.split("/")
            run_id = parts[5]
            run = next((r for r in self.dream_runs if r["id"] == run_id), None)
            if run is None:
                return httpx.Response(404, json={"detail": "Dream run not found"})
            if len(parts) == 6 and method == "GET":
                return httpx.Response(200, json=run)
            if len(parts) == 7 and parts[6] == "interrupt" and method == "POST":
                run["status"] = "interrupted"
                run["worker_id"] = None
                run["lease_expires_at"] = None
                run["version"] += 1
                if body.get("journal_summary"):
                    run["journal_summary"] = body["journal_summary"]
                return httpx.Response(200, json=run)

        # Dream dataset
        if path == "/api/agents/kadan/dream-dataset" and method == "GET":
            domain = request.url.params.get("domain")
            counts = {
                "cognitive": sum(1 for i in self.dataset if i["domain"] == "cognitive"),
                "chat": sum(1 for i in self.dataset if i["domain"] == "chat"),
                "harness": sum(1 for i in self.dataset if i["domain"] == "harness"),
            }
            filtered = [
                i for i in self.dataset if domain is None or i["domain"] == domain
            ]
            return httpx.Response(
                200,
                json={
                    "items": filtered,
                    "total": len(filtered),
                    "has_more": False,
                    "next_cursor": None,
                    "counts_by_domain": counts,
                },
            )
        if path.startswith("/api/agents/kadan/dream-dataset/") and method == "DELETE":
            item_id = path.rsplit("/", 1)[-1]
            before = len(self.dataset)
            self.dataset = [i for i in self.dataset if i["id"] != item_id]
            if len(self.dataset) == before:
                return httpx.Response(404, json={"detail": "Not found"})
            return httpx.Response(204)

        return httpx.Response(404, json={"detail": f"Unhandled {method} {path}"})


@pytest.fixture
def dreaming_app():
    store = _FakeDreamingTsuchi()
    settings = Settings(
        tsuchi_url="http://tsuchi.local", hikari_url="http://hikari.local"
    )
    app = create_app(settings)
    with TestClient(app) as client:
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(store.handle))
        app.state.services = LocalServices(async_client, settings)
        yield client, store


def test_dreaming_routes_require_owner_auth_for_remote_requests(dreaming_app):
    client, store = dreaming_app
    # Remote Host header without valid owner session cookie -> 401.
    remote_headers = {"host": "kadan.example.ts.net"}
    res = client.get("/api/agents/kadan/dreaming/settings", headers=remote_headers)
    assert res.status_code == 401

    res_wake = client.post(
        "/api/agents/kadan/dreaming/wake",
        headers={**remote_headers, "cookie": f"{OWNER_SESSION_COOKIE}=invalid"},
    )
    assert res_wake.status_code == 401

    # Valid remote owner session with mismatched Origin is rejected by CSRF check (403).
    raw_token = "kdn_own_test_token_1234567890"
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    now = datetime.now(UTC)
    store.sessions[token_hash] = {
        "id": str(uuid4()),
        "label": "Browser",
        "kind": "browser",
        "created_at": now.isoformat(),
        "last_used_at": now.isoformat(),
        "expires_at": (now + timedelta(days=7)).isoformat(),
        "revoked_at": None,
    }
    csrf_res = client.put(
        "/api/agents/kadan/dreaming/settings",
        json={"enabled": True},
        headers={
            "host": "kadan.example.ts.net",
            "cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
            "origin": "https://evil.example.com",
        },
    )
    assert csrf_res.status_code == 403

    # Same-origin valid remote owner session succeeds (200).
    ok_res = client.put(
        "/api/agents/kadan/dreaming/settings",
        json={"enabled": True},
        headers={
            "host": "kadan.example.ts.net",
            "x-forwarded-proto": "https",
            "cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
            "origin": "https://kadan.example.ts.net",
        },
    )
    assert ok_res.status_code == 200


def test_dreaming_settings_validation_and_optimistic_locking(dreaming_app):
    client, _ = dreaming_app

    get_res = client.get("/api/agents/kadan/dreaming/settings")
    assert get_res.status_code == 200
    assert get_res.json()["enabled"] is False
    assert get_res.json()["effective_timezone"] == "UTC"

    # Plain-language validation errors.
    bad_time = client.put(
        "/api/agents/kadan/dreaming/settings", json={"sleep_time": "25:99"}
    )
    assert bad_time.status_code == 422
    assert "HH:MM" in str(bad_time.json())

    same_time = client.put(
        "/api/agents/kadan/dreaming/settings",
        json={"sleep_time": "23:00", "wake_time": "23:00"},
    )
    assert same_time.status_code == 422
    assert "different" in str(same_time.json()).lower()

    # Valid update bumps version to 2.
    saved = client.put(
        "/api/agents/kadan/dreaming/settings",
        json={
            "enabled": True,
            "sleep_time": "22:30",
            "wake_time": "06:30",
            "web_curiosity_enabled": True,
            "expected_version": 1,
        },
    )
    assert saved.status_code == 200
    assert saved.json()["enabled"] is True
    assert saved.json()["version"] == 2

    # Stale expected_version returns 409 with plain-language message.
    conflict = client.put(
        "/api/agents/kadan/dreaming/settings",
        json={"sleep_time": "23:00", "expected_version": 1},
    )
    assert conflict.status_code == 409
    assert "Reload and try saving again" in conflict.json()["detail"]


def test_dreaming_status_early_wake_and_conversation_runs_enrichment(dreaming_app):
    client, store = dreaming_app
    now = datetime.now(UTC)
    # Configure a sleep window that is definitely active RIGHT NOW!
    sleep_start = (now - timedelta(hours=1)).replace(second=0, microsecond=0)
    sleep_end = (now + timedelta(hours=3)).replace(second=0, microsecond=0)
    store.settings["kadan"].update(
        {
            "enabled": True,
            "sleep_time": sleep_start.strftime("%H:%M"),
            "wake_time": sleep_end.strftime("%H:%M"),
            "timezone": "UTC",
        }
    )

    run_id = str(uuid4())
    store.dream_runs.append(
        {
            "id": run_id,
            "agent_key": "kadan",
            "sleep_window_start": sleep_start.isoformat(),
            "sleep_window_end": sleep_end.isoformat(),
            "status": "running",
            "current_stage": "web_research",
            "stage_checkpoint": {},
            "journal_summary": None,
            "journal_highlights": {},
            "skip_reason": None,
            "version": 1,
            "created_at": sleep_start.isoformat(),
            "updated_at": now.isoformat(),
        }
    )
    store.agent_runs.append(
        {
            "id": str(uuid4()),
            "agent_key": "kadan",
            "conversation_id": store.conversation_id,
            "trigger_message_id": str(uuid4()),
            "status": "queued",
            "version": 1,
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
    )

    # 1. Live status reflects sleeping, active stage, local wake time, and queued count.
    status_res = client.get("/api/agents/kadan/dreaming/status")
    assert status_res.status_code == 200
    st = status_res.json()
    assert st["phase"] == "sleeping"
    assert st["active_stage"] == "web_research"
    assert st["active_run_id"] == run_id
    assert st["queued_message_count"] == 1
    assert st["next_wake_local"] is not None

    # 2. ConversationRuns snapshot includes sleep_phase, wake_at, wake_at_local, dreaming_stage.
    conv_runs = client.get(
        f"/api/agents/kadan/conversations/{store.conversation_id}/runs"
    )
    assert conv_runs.status_code == 200
    cr = conv_runs.json()
    assert cr["sleep_phase"] == "sleeping"
    assert cr["wake_at"] is not None
    assert cr["wake_at_local"] is not None
    assert cr["dreaming_stage"] == "web_research"

    # 3. POST /dreaming/wake interrupts active dream run, flips phase to awake, emits startled.
    wake_res = client.post("/api/agents/kadan/dreaming/wake")
    assert wake_res.status_code == 200
    wb = wake_res.json()
    assert wb["woken"] is True
    assert wb["interrupted_run_id"] == run_id
    assert wb["status"]["phase"] == "awake"
    assert wb["status"]["woken_early"] is True
    assert store.dream_runs[0]["status"] == "interrupted"
    assert any(expr["state"] == "startled" for expr in store.pet_expressions)


def test_dream_journal_pagination_detail_and_three_domain_dataset_routes(dreaming_app):
    client, store = dreaming_app
    now = datetime.now(UTC)

    for idx in range(3):
        start = now - timedelta(days=idx + 1, hours=8)
        end = now - timedelta(days=idx + 1)
        store.dream_runs.append(
            {
                "id": str(uuid4()),
                "agent_key": "kadan",
                "sleep_window_start": start.isoformat(),
                "sleep_window_end": end.isoformat(),
                "status": "completed",
                "current_stage": "dataset_curation",
                "stage_checkpoint": {},
                "journal_summary": f"Night {idx + 1} summary.",
                "journal_highlights": {"topics_read": [f"Topic {idx + 1}"]},
                "skip_reason": None,
                "version": 1,
                "created_at": start.isoformat(),
                "updated_at": end.isoformat(),
            }
        )

    page1 = client.get("/api/agents/kadan/dreaming/journal", params={"limit": 2})
    assert page1.status_code == 200
    p1 = page1.json()
    assert p1["total"] == 3
    assert p1["has_more"] is True
    assert len(p1["items"]) == 2

    page2 = client.get(
        "/api/agents/kadan/dreaming/journal",
        params={"limit": 2, "cursor": p1["next_cursor"]},
    )
    assert page2.status_code == 200
    assert len(page2.json()["items"]) == 1
    assert page2.json()["has_more"] is False

    first_id = p1["items"][0]["id"]
    detail = client.get(f"/api/agents/kadan/dreaming/journal/{first_id}")
    assert detail.status_code == 200
    assert detail.json()["journal_summary"] == "Night 1 summary."

    # Three-domain dataset filtering & deletion.
    for domain, cat, variant, harness, origin in (
        ("cognitive", "efficient_reasoning", "base", "inkling", "local_work"),
        ("chat", "correction_replay", "abliterated", None, "chat"),
        ("harness", "harness_correction", "base", "inkling", "local_work"),
    ):
        store.dataset.append(
            {
                "id": str(uuid4()),
                "agent_key": "kadan",
                "domain": domain,
                "category": cat,
                "messages_json": '[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]',
                "quality_score": 0.9,
                "weight_variant": variant,
                "source_harness_id": harness,
                "prompt_origin": origin,
                "source_work_thread_id": None,
                "source_message_ids": [],
                "source_memory_ids": [],
                "original_thinking_tokens": 300,
                "compressed_thinking_tokens": 90,
                "sample_weight": 1.5,
                "rejected_reasoning": None,
                "created_at": now.isoformat(),
                "active": True,
            }
        )

    all_ds = client.get("/api/agents/kadan/dreaming/dataset")
    assert all_ds.status_code == 200
    assert all_ds.json()["counts_by_domain"] == {
        "cognitive": 1,
        "chat": 1,
        "harness": 1,
    }

    cog_ds = client.get(
        "/api/agents/kadan/dreaming/dataset", params={"domain": "cognitive"}
    )
    assert cog_ds.status_code == 200
    assert cog_ds.json()["total"] == 1
    assert cog_ds.json()["items"][0]["domain"] == "cognitive"

    chat_item_id = next(i["id"] for i in store.dataset if i["domain"] == "chat")
    deleted = client.delete(f"/api/agents/kadan/dreaming/dataset/{chat_item_id}")
    assert deleted.status_code == 204
    after_del = client.get("/api/agents/kadan/dreaming/dataset").json()
    assert after_del["counts_by_domain"]["chat"] == 0

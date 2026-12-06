"""Unit tests for Kadan routine management, audit-log, heartbeat, and auth routes."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from kadan.api.config import Settings
from kadan.api.owner_auth import OWNER_SESSION_COOKIE
from kadan.api.pydantic_models.routines import (
    AgentRoutine,
    AgentRoutineInput,
    AgentRoutineUpdate,
    OnceTimerSchedule,
)
from kadan.api.routes.agents.routines import _routine_bucket
from kadan.api.routine_schedules import compute_next_run_at
from kadan.api.server import create_app
from kadan.api.services import LocalServices


class _FakeRoutinesTsuchi:
    """In-memory Tsuchi stand-in for routine CRUD, audit runs, heartbeat, chat snapshot, and owner auth."""

    def __init__(self, *, now: datetime | None = None):
        self.now = (now or datetime(2026, 11, 29, 15, 0, tzinfo=UTC)).astimezone(UTC)
        self.agents: dict[str, dict[str, Any]] = {
            "kadan": {
                "key": "kadan",
                "name": "Kadan",
                "created_at": self.now.isoformat(),
            }
        }
        self.routines: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        self.heartbeat: dict[str, dict[str, Any]] = {
            "kadan": {
                "agent_key": "kadan",
                "last_heartbeat_at": None,
                "last_wake_at": None,
                "last_decision_reason": None,
                "updated_at": None,
                "pulsing": False,
                "pulse_until": None,
            }
        }
        self.conversations: dict[str, dict[str, Any]] = {}
        self.fail_heartbeat = False
        self.fail_routine_runs = False
        self.concurrent_bump_on_put: set[str] = set()
        self.wrong_agent_on_list = False
        self.trigger_requests: list[dict[str, Any]] = []

        # Owner auth state (mirrors test_owner_auth.py)
        self.password: str | None = None
        self.password_updated_at: str | None = None
        self.sessions: dict[str, dict[str, Any]] = {}

    def add_conversation(self, agent_key: str = "kadan") -> str:
        cid = str(uuid4())
        iso = self.now.isoformat()
        self.conversations[cid] = {
            "id": cid,
            "agent_key": agent_key,
            "kind": "conversation",
            "title": "Chat",
            "markdown": "",
            "parent_id": None,
            "tags": [],
            "sources": [],
            "attachment_ids": [],
            "deck": None,
            "messages": [],
            "version": 1,
            "created_at": iso,
            "updated_at": iso,
            "deleted_at": None,
        }
        return cid

    def add_run(
        self,
        *,
        agent_key: str = "kadan",
        source: str = "routine",
        routine_id: str | None = None,
        title: str = "Morning check-in",
        trigger_reason: str = "scheduled",
        status: str = "completed",
        error: str | None = None,
        error_seen_at: str | None = None,
        posted_to_primary_chat: bool = False,
        primary_chat_message_ids: list[str] | None = None,
        transcript: list[dict[str, Any]] | None = None,
        events: list[dict[str, Any]] | None = None,
        created_at: datetime | None = None,
        finished_at: datetime | None = None,
    ) -> dict[str, Any]:
        run_id = str(uuid4())
        created = created_at or self.now
        finished = (
            finished_at
            if finished_at is not None
            else (
                created + timedelta(seconds=15)
                if status in {"completed", "failed", "cancelled"}
                else None
            )
        )
        record = {
            "trace_parent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "id": run_id,
            "agent_key": agent_key,
            "source": source,
            "routine_id": routine_id,
            "idempotency_key": f"idem-{run_id}",
            "routine_title_snapshot": title,
            "trigger_reason": trigger_reason,
            "scheduled_for": created.isoformat(),
            "instructions_snapshot": "Check the weather and share a summary.",
            "status": status,
            "error": error,
            "error_seen_at": error_seen_at,
            "posted_to_primary_chat": posted_to_primary_chat,
            "primary_chat_message_ids": primary_chat_message_ids or [],
            "transcript": transcript or [],
            "events": events or [],
            "runner_id": "runner-local-1",
            "worker_id": str(uuid4()),
            "lease_expires_at": (created + timedelta(minutes=2)).isoformat(),
            "started_at": created.isoformat(),
            "finished_at": finished.isoformat() if finished else None,
            "version": 1,
            "created_at": created.isoformat(),
            "updated_at": (finished or created).isoformat(),
        }
        self.runs[run_id] = record
        return record

    def _unread_failed_count(self, agent_key: str) -> int:
        return sum(
            1
            for item in self.runs.values()
            if item["agent_key"] == agent_key
            and item["status"] == "failed"
            and item["error_seen_at"] is None
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        iso_now = self.now.isoformat()

        # Owner auth endpoints
        if path == "/api/owner-auth/status" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "configured": self.password is not None,
                    "created_at": self.password_updated_at,
                    "updated_at": self.password_updated_at,
                    "password_updated_at": self.password_updated_at,
                },
            )
        if path == "/api/owner-auth/password" and method == "PUT":
            body = json.loads(request.content)
            self.password = body["password"]
            self.password_updated_at = iso_now
            return httpx.Response(
                200,
                json={
                    "configured": True,
                    "created_at": iso_now,
                    "updated_at": iso_now,
                    "password_updated_at": iso_now,
                },
            )
        if path == "/api/owner-auth/verify-password" and method == "POST":
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "configured": self.password is not None,
                    "valid": (
                        self.password is not None and body["password"] == self.password
                    ),
                },
            )
        if path == "/api/owner-auth/sessions" and method == "POST":
            body = json.loads(request.content)
            rec = {
                "id": str(uuid4()),
                "label": body.get("label", "Remote browser"),
                "client_ip": body.get("client_ip"),
                "created_at": iso_now,
                "last_used_at": iso_now,
                "expires_at": body["expires_at"],
                "revoked_at": None,
            }
            self.sessions[body["token_hash"]] = rec
            return httpx.Response(201, json=rec)
        if path == "/api/owner-auth/sessions/resolve" and method == "POST":
            body = json.loads(request.content)
            rec = self.sessions.get(body["token_hash"])
            if rec is None or rec["revoked_at"] is not None:
                return httpx.Response(200, json=None)
            return httpx.Response(200, json=rec)

        # Agent lookup
        if path.startswith("/api/agents/"):
            parts = path.removeprefix("/api/agents/").split("/")
            agent_key = parts[0]
            if agent_key not in self.agents:
                return httpx.Response(404, json={"detail": "Agent namespace not found"})

            if len(parts) == 1 and method == "GET":
                return httpx.Response(200, json=self.agents[agent_key])

            # Conversation resources for snapshot test
            if len(parts) >= 3 and parts[1] == "resources":
                cid = parts[2]
                if len(parts) == 3 and method == "GET":
                    convo = self.conversations.get(cid)
                    if convo is None:
                        return httpx.Response(404, json={"detail": "Not found"})
                    return httpx.Response(200, json=convo)
                if len(parts) == 4 and parts[3] == "runs" and method == "GET":
                    return httpx.Response(200, json=[])
                if len(parts) == 4 and parts[3] == "image-jobs" and method == "GET":
                    return httpx.Response(200, json=[])

            # Heartbeat
            if len(parts) == 2 and parts[1] == "pet-expression" and method == "GET":
                return httpx.Response(
                    200, json=self.heartbeat[agent_key].get("pet_expression")
                )

            if len(parts) == 2 and parts[1] == "heartbeat" and method == "GET":
                if self.fail_heartbeat:
                    return httpx.Response(503, json={"detail": "Heartbeat store busy"})
                return httpx.Response(200, json=self.heartbeat[agent_key])

            # Routines collection
            if len(parts) == 2 and parts[1] == "routines":
                if method == "GET":
                    q = request.url.params.get("q", "").strip().casefold()
                    rows = [
                        dict(item)
                        for item in self.routines.values()
                        if item["agent_key"] == agent_key
                    ]
                    rows.sort(key=lambda r: (r["next_run_at"], r["id"]))
                    if q:
                        rows = [
                            r
                            for r in rows
                            if q in r["title"].casefold()
                            or q in r["instructions"].casefold()
                        ]
                    if self.wrong_agent_on_list and rows:
                        rows[0]["agent_key"] = "other"
                    return httpx.Response(200, json=rows)

                if method == "POST":
                    payload = AgentRoutineInput.model_validate(
                        json.loads(request.content)
                    )
                    rid = payload.id or uuid4()
                    schedule = payload.schedule
                    next_run = payload.next_run_at or compute_next_run_at(
                        schedule, now=self.now
                    )
                    if (
                        isinstance(schedule, OnceTimerSchedule)
                        and schedule.run_at is None
                    ):
                        schedule = schedule.model_copy(update={"run_at": next_run})
                    routine = AgentRoutine(
                        id=rid,
                        agent_key=agent_key,
                        title=payload.title,
                        instructions=payload.instructions,
                        schedule=schedule,
                        only_when_idle=payload.only_when_idle,
                        next_run_at=next_run,
                        last_run_at=None,
                        version=1,
                        created_at=self.now,
                        updated_at=self.now,
                    )
                    dumped = routine.model_dump(mode="json")
                    self.routines[str(rid)] = dumped
                    return httpx.Response(201, json=dumped)

            # Single routine
            if len(parts) == 3 and parts[1] == "routines":
                rid = parts[2]
                current = self.routines.get(rid)
                if current is None or current["agent_key"] != agent_key:
                    return httpx.Response(
                        404, json={"detail": "Agent routine not found"}
                    )

                if method == "GET":
                    return httpx.Response(200, json=current)

                if method == "PUT":
                    if rid in self.concurrent_bump_on_put:
                        self.concurrent_bump_on_put.discard(rid)
                        current["version"] += 1
                    payload = AgentRoutineUpdate.model_validate(
                        json.loads(request.content)
                    )
                    if payload.expected_version != current["version"]:
                        return httpx.Response(
                            409,
                            json={
                                "detail": "This item changed. Reload it before saving again."
                            },
                        )
                    schedule = payload.schedule
                    next_run = payload.next_run_at or compute_next_run_at(
                        schedule, now=self.now
                    )
                    if (
                        isinstance(schedule, OnceTimerSchedule)
                        and schedule.run_at is None
                    ):
                        schedule = schedule.model_copy(update={"run_at": next_run})
                    updated = AgentRoutine(
                        id=UUID(rid),
                        agent_key=agent_key,
                        title=payload.title,
                        instructions=payload.instructions,
                        schedule=schedule,
                        only_when_idle=payload.only_when_idle,
                        next_run_at=next_run,
                        last_run_at=current["last_run_at"],
                        version=current["version"] + 1,
                        created_at=current["created_at"],
                        updated_at=self.now,
                    )
                    dumped = updated.model_dump(mode="json")
                    self.routines[rid] = dumped
                    return httpx.Response(200, json=dumped)

                if method == "DELETE":
                    expected = request.url.params.get("expected_version")
                    if expected is not None and int(expected) != current["version"]:
                        return httpx.Response(
                            409,
                            json={
                                "detail": "This item changed. Reload it before saving again."
                            },
                        )
                    del self.routines[rid]
                    return httpx.Response(204)

            # Routine runs collection
            if len(parts) == 2 and parts[1] == "routine-runs" and method == "GET":
                if self.fail_routine_runs:
                    return httpx.Response(503, json={"detail": "Runs store busy"})
                bucket = request.url.params.get("bucket")
                routine_id = request.url.params.get("routine_id")
                status = request.url.params.get("status")
                source = request.url.params.get("source")
                q = request.url.params.get("q", "").strip().casefold()
                limit = int(request.url.params.get("limit", "50"))
                cursor = request.url.params.get("cursor")

                rows = [
                    dict(item)
                    for item in self.runs.values()
                    if item["agent_key"] == agent_key
                ]
                if bucket == "running":
                    rows = [r for r in rows if r["status"] in {"queued", "running"}]
                    rows.sort(key=lambda r: (r["created_at"], r["id"]))
                elif bucket == "settled":
                    rows = [
                        r
                        for r in rows
                        if r["status"] in {"completed", "failed", "cancelled"}
                    ]
                    rows.sort(
                        key=lambda r: (
                            r["finished_at"] or r["created_at"],
                            r["created_at"],
                            r["id"],
                        ),
                        reverse=True,
                    )
                else:
                    rows.sort(
                        key=lambda r: (
                            r["finished_at"] or r["created_at"],
                            r["created_at"],
                            r["id"],
                        ),
                        reverse=True,
                    )

                if routine_id:
                    rows = [r for r in rows if r["routine_id"] == routine_id]
                if status:
                    rows = [r for r in rows if r["status"] == status]
                if source:
                    rows = [r for r in rows if r["source"] == source]
                if q:
                    rows = [
                        r
                        for r in rows
                        if q in r["routine_title_snapshot"].casefold()
                        or q in r["instructions_snapshot"].casefold()
                        or q in r["trigger_reason"].casefold()
                        or (r["error"] and q in r["error"].casefold())
                    ]

                total = len(rows)
                start_index = 0
                if cursor is not None:
                    if not cursor.startswith("idx:"):
                        return httpx.Response(
                            422, json={"detail": "Invalid pagination cursor"}
                        )
                    try:
                        start_index = int(cursor.split(":", 1)[1])
                    except ValueError:
                        return httpx.Response(
                            422, json={"detail": "Invalid pagination cursor"}
                        )
                page_slice = rows[start_index : start_index + limit + 1]
                has_more = len(page_slice) > limit
                items = page_slice[:limit]
                next_cursor = f"idx:{start_index + limit}" if has_more else None
                return httpx.Response(
                    200,
                    json={
                        "items": items,
                        "total": total,
                        "has_more": has_more,
                        "next_cursor": next_cursor,
                        "unread_failed_count": self._unread_failed_count(agent_key),
                    },
                )

            # Trigger a routine (Run now)
            if (
                len(parts) == 4
                and parts[1] == "routines"
                and parts[3] == "trigger"
                and method == "POST"
            ):
                rid = parts[2]
                current = self.routines.get(rid)
                if current is None or current["agent_key"] != agent_key:
                    return httpx.Response(
                        404, json={"detail": "Agent routine not found"}
                    )
                body = json.loads(request.content or b"{}")
                active = [
                    r
                    for r in self.runs.values()
                    if r["routine_id"] == rid and r["status"] in {"queued", "running"}
                ]
                if active:
                    return httpx.Response(
                        200,
                        json={
                            "triggered": False,
                            "skipped_reason": "already_running",
                            "routine": current,
                            "run": active[0],
                        },
                    )
                run = self.add_run(
                    routine_id=rid,
                    title=current["title"],
                    trigger_reason=body.get("trigger_reason", "scheduled"),
                    status="queued",
                )
                self.trigger_requests.append(body)
                return httpx.Response(
                    200, json={"triggered": True, "routine": current, "run": run}
                )

            # Single routine run + actions
            if len(parts) >= 3 and parts[1] == "routine-runs":
                run_id = parts[2]
                run = self.runs.get(run_id)
                if run is None or run["agent_key"] != agent_key:
                    return httpx.Response(404, json={"detail": "Routine run not found"})

                if len(parts) == 3 and method == "GET":
                    return httpx.Response(200, json=run)

                if len(parts) == 4 and parts[3] == "stop" and method == "POST":
                    if run["status"] in {"queued", "running"}:
                        run["status"] = "cancelled"
                        run["runner_id"] = None
                        run["worker_id"] = None
                        run["lease_expires_at"] = None
                        run["finished_at"] = iso_now
                        run["updated_at"] = iso_now
                        run["version"] += 1
                    return httpx.Response(200, json=run)

                if len(parts) == 4 and parts[3] == "acknowledge" and method == "POST":
                    if run["status"] != "failed":
                        return httpx.Response(
                            409,
                            json={
                                "detail": "Only failed routine runs can be acknowledged"
                            },
                        )
                    if run["error_seen_at"] is None:
                        run["error_seen_at"] = iso_now
                        run["updated_at"] = iso_now
                        run["version"] += 1
                    return httpx.Response(200, json=run)

        return httpx.Response(404, json={"detail": f"Unhandled {method} {path}"})


def _make_client(tsuchi: _FakeRoutinesTsuchi) -> TestClient:
    app = create_app(
        Settings(tsuchi_url="http://tsuchi.test", hikari_url="http://hikari.test")
    )
    client = TestClient(app)
    client.__enter__()
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(tsuchi.handle))
    app.state.services = LocalServices(
        mock_http,
        Settings(tsuchi_url="http://tsuchi.test", hikari_url="http://hikari.test"),
    )
    return client


def test_create_list_detail_update_and_delete_routines(monkeypatch):
    monkeypatch.setattr(
        "kadan.api.routes.agents.routines.local_timezone_name",
        lambda: "America/New_York",
    )
    now = datetime.now(UTC)
    tsuchi = _FakeRoutinesTsuchi(now=now)
    client = _make_client(tsuchi)
    try:
        # 1. Create a once_timer routine with omitted title -> auto-generated title
        timer_resp = client.post(
            "/api/agents/kadan/routines",
            json={
                "instructions": "# Check the oven\nMake sure the sourdough loaf is golden brown",
                "schedule": {"kind": "once_timer", "duration_seconds": 900},
            },
        )
        assert timer_resp.status_code == 201
        timer = timer_resp.json()
        assert timer["title"] == "Check the oven"
        assert timer["schedule"]["kind"] == "once_timer"
        assert timer["schedule_summary"] == "Timer (15 minutes)"
        assert timer["bucket"] == "upcoming"
        assert timer["only_when_idle"] is False
        assert timer["version"] == 1

        # 2. Create a recurring_fuzzy routine with blank title & omitted timezone -> defaults
        fuzzy_resp = client.post(
            "/api/agents/kadan/routines",
            json={
                "title": "   ",
                "instructions": "Review open pull requests and send a quick status note",
                "schedule": {
                    "kind": "recurring_fuzzy",
                    "cadence": "weekdays",
                    "time_of_day": "09:00",
                },
                "only_when_idle": True,
            },
        )
        assert fuzzy_resp.status_code == 201
        fuzzy = fuzzy_resp.json()
        assert fuzzy["title"].startswith("Review open pull requests")
        assert fuzzy["schedule"]["timezone"] == "America/New_York"
        assert fuzzy["schedule"]["jitter_minutes"] == 10
        assert "±10m" in fuzzy["schedule_summary"]
        assert "America/New_York" in fuzzy["schedule_summary"]
        assert fuzzy["only_when_idle"] is True

        # 3. Create a once_exact routine 5 days from now -> bucket "later"
        far_date = (now + timedelta(days=5)).strftime("%Y-%m-%dT14:30")
        later_resp = client.post(
            "/api/agents/kadan/routines",
            json={
                "title": "Submit quarterly report",
                "instructions": "Prepare and double-check quarterly numbers",
                "schedule": {"kind": "once_exact", "local_datetime": far_date},
            },
        )
        assert later_resp.status_code == 201
        later = later_resp.json()
        assert later["schedule"]["timezone"] == "America/New_York"
        assert later["bucket"] == "later"

        # 4. List routines returns host_timezone, items, and supports search query q
        listed = client.get("/api/agents/kadan/routines")
        assert listed.status_code == 200
        list_body = listed.json()
        assert list_body["host_timezone"] == "America/New_York"
        assert len(list_body["items"]) == 3
        by_id = {item["id"]: item for item in list_body["items"]}
        assert by_id[timer["id"]]["bucket"] == "upcoming"
        assert by_id[later["id"]]["bucket"] == "later"

        filtered = client.get("/api/agents/kadan/routines", params={"q": "quarterly"})
        assert filtered.status_code == 200
        assert [item["id"] for item in filtered.json()["items"]] == [later["id"]]

        # 5. Routine detail returns routine + last 10 settled runs (excluding active runs & internal fields)
        for idx in range(12):
            tsuchi.add_run(
                routine_id=fuzzy["id"],
                title=fuzzy["title"],
                status="completed",
                created_at=now - timedelta(hours=12 - idx),
            )
        tsuchi.add_run(
            routine_id=fuzzy["id"],
            title=fuzzy["title"],
            status="running",
            created_at=now,
        )
        detail_resp = client.get(f"/api/agents/kadan/routines/{fuzzy['id']}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["routine"]["id"] == fuzzy["id"]
        assert detail["host_timezone"] == "America/New_York"
        assert len(detail["recent_runs"]) == 10
        assert all(r["status"] == "completed" for r in detail["recent_runs"])
        detail_text = json.dumps(detail)
        for forbidden in (
            "worker_id",
            "runner_id",
            "lease_expires_at",
            "trace_parent",
            "idempotency_key",
        ):
            assert forbidden not in detail_text

        # 6. PUT edits fields with optional expected_version and preserves timezone
        put_resp = client.put(
            f"/api/agents/kadan/routines/{fuzzy['id']}",
            json={
                "title": "PR triage",
                "schedule": {
                    "kind": "recurring_fuzzy",
                    "cadence": "daily",
                    "time_of_day": "10:15",
                    "jitter_minutes": 15,
                },
                "expected_version": 1,
            },
        )
        assert put_resp.status_code == 200
        updated = put_resp.json()
        assert updated["title"] == "PR triage"
        assert updated["version"] == 2
        assert updated["schedule"]["timezone"] == "America/New_York"
        assert updated["schedule"]["jitter_minutes"] == 15
        assert "10:15 AM (±15m)" in updated["schedule_summary"]

        # Blank title on PUT regenerates a concise title from instructions
        regen_resp = client.put(
            f"/api/agents/kadan/routines/{fuzzy['id']}",
            json={"title": "  ", "instructions": "Ping team about standup"},
        )
        assert regen_resp.status_code == 200
        assert regen_resp.json()["title"] == "Ping team about standup"
        assert regen_resp.json()["version"] == 3

        # Stale expected_version returns plain-language 409 version_conflict
        conflict = client.put(
            f"/api/agents/kadan/routines/{fuzzy['id']}",
            json={"title": "Stale edit", "expected_version": 1},
        )
        assert conflict.status_code == 409
        assert conflict.json()["code"] == "version_conflict"
        assert "Reload" in conflict.json()["detail"]

        # Concurrent race in Tsuchi also returns plain-language 409 version_conflict
        tsuchi.concurrent_bump_on_put.add(fuzzy["id"])
        race_conflict = client.put(
            f"/api/agents/kadan/routines/{fuzzy['id']}",
            json={"title": "Racy edit", "expected_version": 3},
        )
        assert race_conflict.status_code == 409
        assert race_conflict.json()["code"] == "version_conflict"

        # 7. DELETE returns 204 and preserves past settled runs
        del_resp = client.delete(f"/api/agents/kadan/routines/{fuzzy['id']}")
        assert del_resp.status_code == 204
        assert (
            client.get(f"/api/agents/kadan/routines/{fuzzy['id']}").status_code == 404
        )
        runs_after_delete = client.get(
            "/api/agents/kadan/routine-runs",
            params={"bucket": "settled", "routine_id": fuzzy["id"]},
        )
        assert runs_after_delete.status_code == 200
        assert runs_after_delete.json()["total"] == 12
    finally:
        client.__exit__(None, None, None)


@pytest.mark.parametrize(
    "payload",
    [
        # Unknown/paused field rejected (no paused state)
        {
            "instructions": "Do something",
            "schedule": {"kind": "once_timer", "duration_seconds": 60},
            "paused": True,
        },
        # Blank instructions rejected
        {
            "instructions": "   ",
            "schedule": {"kind": "once_timer", "duration_seconds": 60},
        },
        # Invalid schedule kind
        {
            "instructions": "Do something",
            "schedule": {"kind": "cron", "expression": "* * * * *"},
        },
        # Missing interval_minutes for interval cadence
        {
            "instructions": "Do something",
            "schedule": {"kind": "recurring_fixed", "cadence": "interval"},
        },
        # time_of_day disallowed on interval cadence
        {
            "instructions": "Do something",
            "schedule": {
                "kind": "recurring_fixed",
                "cadence": "interval",
                "interval_minutes": 30,
                "time_of_day": "09:00",
            },
        },
        # Unknown timezone
        {
            "instructions": "Do something",
            "schedule": {
                "kind": "recurring_fixed",
                "cadence": "daily",
                "time_of_day": "09:00",
                "timezone": "Mars/Olympus_Mons",
            },
        },
        # Weekly without weekdays
        {
            "instructions": "Do something",
            "schedule": {
                "kind": "recurring_fixed",
                "cadence": "weekly",
                "time_of_day": "09:00",
            },
        },
        # Out-of-bounds jitter_minutes
        {
            "instructions": "Do something",
            "schedule": {
                "kind": "recurring_fuzzy",
                "cadence": "daily",
                "time_of_day": "09:00",
                "jitter_minutes": 0,
            },
        },
        # Strict boolean for only_when_idle
        {
            "instructions": "Do something",
            "schedule": {"kind": "once_timer", "duration_seconds": 60},
            "only_when_idle": "yes",
        },
    ],
)
def test_create_routine_strict_validation_errors(payload):
    tsuchi = _FakeRoutinesTsuchi()
    client = _make_client(tsuchi)
    try:
        resp = client.post("/api/agents/kadan/routines", json=payload)
        assert resp.status_code == 422
    finally:
        client.__exit__(None, None, None)


def test_update_routine_validation_and_not_found_errors():
    tsuchi = _FakeRoutinesTsuchi()
    client = _make_client(tsuchi)
    try:
        missing_id = uuid4()
        # Missing routine under a valid agent -> 404 routine_not_found (even when Tsuchi says "Agent routine not found")
        for method, body in (
            ("GET", None),
            ("PUT", {"title": "Updated"}),
            ("DELETE", None),
        ):
            missing = client.request(
                method, f"/api/agents/kadan/routines/{missing_id}", json=body
            )
            assert missing.status_code == 404
            assert missing.json()["code"] == "routine_not_found"

        # Missing routine run under a valid agent -> 404 routine_run_not_found
        missing_run_id = uuid4()
        for method, path in (
            ("GET", f"/api/agents/kadan/routine-runs/{missing_run_id}"),
            ("POST", f"/api/agents/kadan/routine-runs/{missing_run_id}/stop"),
            ("POST", f"/api/agents/kadan/routine-runs/{missing_run_id}/acknowledge"),
        ):
            missing_run = client.request(method, path)
            assert missing_run.status_code == 404
            assert missing_run.json()["code"] == "routine_run_not_found"

        # Empty update payload -> 422
        empty_put = client.put(f"/api/agents/kadan/routines/{missing_id}", json={})
        assert empty_put.status_code == 422

        # Unknown field -> 422
        extra_put = client.put(
            f"/api/agents/kadan/routines/{missing_id}",
            json={"title": "Ok", "paused": True},
        )
        assert extra_put.status_code == 422

        # Unknown agent -> 404 agent_not_found across routine, run, and heartbeat routes
        for method, path, body in (
            ("GET", "/api/agents/ghost/routines", None),
            ("GET", f"/api/agents/ghost/routines/{missing_id}", None),
            ("PUT", f"/api/agents/ghost/routines/{missing_id}", {"title": "Edited"}),
            ("DELETE", f"/api/agents/ghost/routines/{missing_id}", None),
            ("GET", "/api/agents/ghost/routine-runs", None),
            ("GET", f"/api/agents/ghost/routine-runs/{missing_run_id}", None),
            ("GET", "/api/agents/ghost/heartbeat", None),
        ):
            unknown_agent = client.request(method, path, json=body)
            assert unknown_agent.status_code == 404
            assert unknown_agent.json()["code"] == "agent_not_found"
    finally:
        client.__exit__(None, None, None)


@pytest.mark.parametrize(
    ("tz_name", "offset_hours"),
    [
        ("America/New_York", -5),
        ("-05:00", -5),
        ("Asia/Tokyo", 9),
        ("+09:00", 9),
    ],
)
def test_routine_bucket_host_local_midnight_and_timezone_boundaries(
    tz_name: str, offset_hours: int
):
    # Pick a UTC instant where host-local date differs from UTC date for one sign or the other:
    # Local 2026-11-29 12:00:00 in the target zone.
    offset = timedelta(hours=offset_hours)
    now_utc = datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC) - offset

    # Tomorrow 23:59:59 in host local time -> still "upcoming"
    tomorrow_last_second_utc = datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC) - offset
    assert (
        _routine_bucket(tomorrow_last_second_utc, now=now_utc, host_tz_name=tz_name)
        == "upcoming"
    )

    # Day+2 00:00:00 in host local time -> crosses midnight into "later"
    day_plus_two_midnight_utc = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC) - offset
    assert (
        _routine_bucket(day_plus_two_midnight_utc, now=now_utc, host_tz_name=tz_name)
        == "later"
    )

    # Late evening local time (23:30) where UTC is already the next day (negative offset)
    # or early morning local time (00:30) where UTC is still the previous day (positive offset).
    edge_now_utc = (
        datetime(2026, 11, 29, 23, 30, 0, tzinfo=UTC) - offset
        if offset_hours < 0
        else datetime(2026, 11, 29, 0, 30, 0, tzinfo=UTC) - offset
    )
    assert (
        _routine_bucket(
            tomorrow_last_second_utc, now=edge_now_utc, host_tz_name=tz_name
        )
        == "upcoming"
    )
    assert (
        _routine_bucket(
            day_plus_two_midnight_utc, now=edge_now_utc, host_tz_name=tz_name
        )
        == "later"
    )


def test_routine_runs_list_pagination_sanitization_detail_stop_and_acknowledge():
    now = datetime(2026, 11, 29, 15, 0, tzinfo=UTC)
    tsuchi = _FakeRoutinesTsuchi(now=now)
    client = _make_client(tsuchi)
    try:
        created = client.post(
            "/api/agents/kadan/routines",
            json={
                "title": "Daily briefing",
                "instructions": "Summarize the day",
                "schedule": {
                    "kind": "recurring_fixed",
                    "cadence": "daily",
                    "time_of_day": "08:00",
                    "timezone": "UTC",
                },
            },
        ).json()
        routine_id = created["id"]
        msg_id = str(uuid4())
        event_id = str(uuid4())
        call_id = "call-1"

        active_run = tsuchi.add_run(
            routine_id=routine_id,
            title="Daily briefing",
            status="running",
            created_at=now - timedelta(minutes=1),
        )
        completed_run = tsuchi.add_run(
            routine_id=routine_id,
            title="Daily briefing",
            status="completed",
            posted_to_primary_chat=True,
            primary_chat_message_ids=[msg_id],
            created_at=now - timedelta(hours=2),
            transcript=[
                {
                    "role": "system",
                    "content": "SECRET SYSTEM PROMPT DO NOT SHOW",
                    "created_at": (now - timedelta(hours=2)).isoformat(),
                },
                {
                    "role": "user",
                    "content": "Synthetic task prompt",
                    "created_at": (now - timedelta(hours=2)).isoformat(),
                },
                {
                    "role": "call",
                    "call_id": call_id,
                    "command": {
                        "tool": "send_to_primary_chat",
                        "arguments": {"content": "Good morning!"},
                    },
                    "created_at": (now - timedelta(hours=2, minutes=-1)).isoformat(),
                },
                {
                    "role": "result",
                    "call_id": call_id,
                    "data": {"sent": True, "message_id": msg_id},
                    "created_at": (now - timedelta(hours=2, minutes=-2)).isoformat(),
                },
                {
                    "role": "event",
                    "name": "work_event",
                    "data": {"event_id": event_id, "content": "Work thread completed."},
                    "created_at": (now - timedelta(hours=2, minutes=-3)).isoformat(),
                },
                {
                    "role": "observation",
                    "name": "recalled_memories",
                    "data": {"count": 2},
                    "created_at": (now - timedelta(hours=2, minutes=-4)).isoformat(),
                },
                {
                    "role": "assistant",
                    "content": "Wrapped up the daily briefing.",
                    "created_at": (now - timedelta(hours=2, minutes=-5)).isoformat(),
                },
            ],
            events=[
                {
                    "id": event_id,
                    "idempotency_key": "secret-event-idem",
                    "kind": "work",
                    "content": "Work thread completed.",
                    "data": {},
                    "created_at": (now - timedelta(hours=2, minutes=-3)).isoformat(),
                    "consumed_at": (now - timedelta(hours=2, minutes=-4)).isoformat(),
                }
            ],
        )
        failed_run_1 = tsuchi.add_run(
            source="heartbeat",
            routine_id=None,
            title="Heartbeat check-in",
            trigger_reason="heartbeat:check_in",
            status="failed",
            error=(
                "Traceback (most recent call last):\n"
                '  File "/app/runner.py", line 10\n'
                "httpx.ConnectError: http://127.0.0.1:8000 Hikari unavailable "
                "worker_id=11111111-1111-1111-1111-111111111111 kdn_own_secret123"
            ),
            created_at=now - timedelta(hours=3),
        )
        failed_run_2 = tsuchi.add_run(
            routine_id=routine_id,
            title="Daily briefing",
            status="failed",
            error="Could not reach calendar feed right now.",
            created_at=now - timedelta(hours=4),
        )

        # 1. List Running bucket
        running_resp = client.get(
            "/api/agents/kadan/routine-runs", params={"bucket": "running"}
        )
        assert running_resp.status_code == 200
        running_body = running_resp.json()
        assert [item["id"] for item in running_body["items"]] == [active_run["id"]]
        assert running_body["unread_failed_count"] == 2
        assert running_body["has_more"] is False
        assert running_body["next_cursor"] is None
        running_json = json.dumps(running_body)
        for forbidden in (
            "worker_id",
            "runner_id",
            "lease_expires_at",
            "trace_parent",
            "idempotency_key",
            "transcript",
        ):
            assert forbidden not in running_json

        # 2. List Settled bucket with keyset cursor pagination (limit=2)
        page1_resp = client.get(
            "/api/agents/kadan/routine-runs",
            params={"bucket": "settled", "limit": 2},
        )
        assert page1_resp.status_code == 200
        page1 = page1_resp.json()
        assert page1["total"] == 3
        assert page1["has_more"] is True
        assert page1["next_cursor"] is not None
        assert page1["unread_failed_count"] == 2
        assert [item["id"] for item in page1["items"]] == [
            completed_run["id"],
            failed_run_1["id"],
        ]
        # Technical error on failed_run_1 is sanitized to plain language in summary
        assert "Traceback" not in page1["items"][1]["error"]
        assert "worker_id" not in page1["items"][1]["error"]
        assert "kdn_own_" not in page1["items"][1]["error"]
        assert "unavailable" in page1["items"][1]["error"].casefold()

        page2_resp = client.get(
            "/api/agents/kadan/routine-runs",
            params={
                "bucket": "settled",
                "limit": 2,
                "cursor": page1["next_cursor"],
            },
        )
        assert page2_resp.status_code == 200
        page2 = page2_resp.json()
        assert [item["id"] for item in page2["items"]] == [failed_run_2["id"]]
        assert page2["has_more"] is False
        assert page2["next_cursor"] is None
        assert page2["items"][0]["error"] == "Could not reach calendar feed right now."

        # Invalid cursor returns plain-language 422
        bad_cursor = client.get(
            "/api/agents/kadan/routine-runs", params={"cursor": "bad"}
        )
        assert bad_cursor.status_code == 422
        assert bad_cursor.json()["code"] == "invalid_cursor"

        # 3. Audit detail for completed run
        detail_resp = client.get(
            f"/api/agents/kadan/routine-runs/{completed_run['id']}"
        )
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["routine_exists"] is True
        assert detail["posted_to_primary_chat"] is True
        assert detail["primary_chat_message_ids"] == [msg_id]
        assert (
            detail["instructions_snapshot"] == "Check the weather and share a summary."
        )
        kinds = [entry["kind"] for entry in detail["transcript"]]
        assert kinds == [
            "tool_call",
            "tool_result",
            "event",
            "observation",
            "assistant",
        ]
        assert detail["transcript"][0]["tool"] == "send_to_primary_chat"
        assert detail["transcript"][1]["tool"] == "send_to_primary_chat"
        assert detail["transcript"][2]["content"] == "Work thread completed."
        assert detail["transcript"][4]["content"] == "Wrapped up the daily briefing."
        assert len(detail["events"]) == 1
        assert "idempotency_key" not in detail["events"][0]
        detail_serialized = json.dumps(detail)
        for forbidden in (
            "SECRET SYSTEM PROMPT",
            "Synthetic task prompt",
            "worker_id",
            "runner_id",
            "lease_expires_at",
            "trace_parent",
            "idempotency_key",
            "secret-event-idem",
        ):
            assert forbidden not in detail_serialized

        # Audit detail for failed heartbeat run scrubs internal lease/worker/token strings
        failed_detail = client.get(
            f"/api/agents/kadan/routine-runs/{failed_run_1['id']}"
        ).json()
        assert failed_detail["routine_exists"] is False
        assert failed_detail["source"] == "heartbeat"
        assert "worker_id" not in failed_detail["error"]
        assert "worker_id" not in failed_detail["error_details"]
        assert "kdn_own_secret123" not in failed_detail["error_details"]
        assert "[internal detail omitted]" in failed_detail["error_details"]
        assert "[redacted]" in failed_detail["error_details"]

        # Delete parent routine -> completed_run detail now reports routine_exists=False
        assert (
            client.delete(f"/api/agents/kadan/routines/{routine_id}").status_code == 204
        )
        after_del_detail = client.get(
            f"/api/agents/kadan/routine-runs/{completed_run['id']}"
        ).json()
        assert after_del_detail["routine_exists"] is False
        assert after_del_detail["routine_id"] == routine_id

        # 4. Stop active run -> returns sanitized summary with status=cancelled
        stop_resp = client.post(
            f"/api/agents/kadan/routine-runs/{active_run['id']}/stop"
        )
        assert stop_resp.status_code == 200
        stopped = stop_resp.json()
        assert stopped["status"] == "cancelled"
        assert stopped["finished_at"] is not None
        assert "worker_id" not in stopped
        assert "lease_expires_at" not in stopped

        # 5. Acknowledge failed run clears unread_failed_count step by step
        ack1 = client.post(
            f"/api/agents/kadan/routine-runs/{failed_run_1['id']}/acknowledge"
        )
        assert ack1.status_code == 200
        assert ack1.json()["run"]["error_seen_at"] is not None
        assert ack1.json()["unread_failed_count"] == 1

        # Acknowledge non-failed run returns plain-language 409
        bad_ack = client.post(
            f"/api/agents/kadan/routine-runs/{completed_run['id']}/acknowledge"
        )
        assert bad_ack.status_code == 409
        assert bad_ack.json()["code"] == "run_not_failed"

        # Acknowledge second failed run brings unread_failed_count to 0
        ack2 = client.post(
            f"/api/agents/kadan/routine-runs/{failed_run_2['id']}/acknowledge"
        )
        assert ack2.status_code == 200
        assert ack2.json()["unread_failed_count"] == 0

        # Missing run -> 404
        assert (
            client.get(f"/api/agents/kadan/routine-runs/{uuid4()}").status_code == 404
        )
    finally:
        client.__exit__(None, None, None)


def test_heartbeat_route_and_graceful_conversation_runs_snapshot():
    now = datetime(2026, 11, 29, 15, 0, tzinfo=UTC)
    tsuchi = _FakeRoutinesTsuchi(now=now)
    cid = tsuchi.add_conversation("kadan")
    expression = {
        "state": "happy",
        "source": "decision",
        "intensity": 2,
        "set_at": now.isoformat().replace("+00:00", "Z"),
        "expires_at": (now + timedelta(seconds=7)).isoformat().replace("+00:00", "Z"),
        "conversation_id": cid,
    }
    tsuchi.heartbeat["kadan"] = {
        "pet_expression": expression,
        "agent_key": "kadan",
        "pulsing": True,
        "pulse_until": (now + timedelta(seconds=6)).isoformat(),
        "last_heartbeat_at": now.isoformat(),
        "last_wake_at": (now - timedelta(minutes=20)).isoformat(),
        "last_decision_reason": "Recent chat is quiet; no wake needed.",
        "updated_at": now.isoformat(),
    }
    tsuchi.add_run(status="failed", error="Network hiccup")
    tsuchi.add_run(status="failed", error="Timeout", error_seen_at=now.isoformat())

    client = _make_client(tsuchi)
    try:
        hb = client.get("/api/agents/kadan/heartbeat")
        assert hb.status_code == 200
        assert hb.json() == {
            "pet_expression": expression,
            "agent_key": "kadan",
            "pulsing": True,
            "pulse_until": (now + timedelta(seconds=6))
            .isoformat()
            .replace("+00:00", "Z"),
            "last_heartbeat_at": now.isoformat().replace("+00:00", "Z"),
            "last_wake_at": (now - timedelta(minutes=20))
            .isoformat()
            .replace("+00:00", "Z"),
            "last_decision_reason": "Recent chat is quiet; no wake needed.",
        }

        assert client.get("/api/agents/kadan/pet-expression").json() == expression

        missing_hb = client.get("/api/agents/unknown-agent/heartbeat")
        assert missing_hb.status_code == 404
        assert missing_hb.json()["code"] == "agent_not_found"

        # Conversation runs snapshot exposes lightweight heartbeat_pulsing + unread_failed_routine_runs
        snap = client.get(f"/api/agents/kadan/conversations/{cid}/runs")
        assert snap.status_code == 200
        snap_body = snap.json()
        assert snap_body["pet_expression"] == expression
        assert snap_body["heartbeat_pulsing"] is True
        assert snap_body["last_heartbeat_at"] == now.isoformat().replace("+00:00", "Z")
        assert snap_body["unread_failed_routine_runs"] == 1

        # Graceful degradation: if heartbeat and routine-runs fail, chat snapshot STILL succeeds
        tsuchi.fail_heartbeat = True
        tsuchi.fail_routine_runs = True
        degraded = client.get(f"/api/agents/kadan/conversations/{cid}/runs")
        assert degraded.status_code == 200
        degraded_body = degraded.json()
        assert degraded_body["pet_expression"] is None
        assert degraded_body["heartbeat_pulsing"] is False
        assert degraded_body["last_heartbeat_at"] is None
        assert degraded_body["unread_failed_routine_runs"] == 0
        assert degraded_body["conversation"]["id"] == cid
    finally:
        client.__exit__(None, None, None)


def test_owner_remote_auth_protects_all_routine_and_heartbeat_routes():
    tsuchi = _FakeRoutinesTsuchi()
    client = _make_client(tsuchi)
    remote = {
        "Host": "kadan.tail.ts.net",
        "X-Forwarded-Proto": "https",
        "X-Forwarded-For": "203.0.113.10",
    }
    try:
        # Local trusted request creates a routine and run cleanly
        created = client.post(
            "/api/agents/kadan/routines",
            json={
                "title": "Water plants",
                "instructions": "Remind me to water the ferns",
                "schedule": {"kind": "once_timer", "duration_seconds": 3600},
            },
        )
        assert created.status_code == 201
        rid = created.json()["id"]
        run = tsuchi.add_run(routine_id=rid, status="failed", error="Sample error")
        run_id = run["id"]

        protected_calls = [
            ("GET", "/api/agents/kadan/routines", None),
            (
                "POST",
                "/api/agents/kadan/routines",
                {
                    "instructions": "Remote test",
                    "schedule": {"kind": "once_timer", "duration_seconds": 60},
                },
            ),
            ("GET", f"/api/agents/kadan/routines/{rid}", None),
            ("PUT", f"/api/agents/kadan/routines/{rid}", {"title": "Edited"}),
            ("POST", f"/api/agents/kadan/routines/{rid}/run-now", None),
            ("DELETE", f"/api/agents/kadan/routines/{rid}", None),
            ("GET", "/api/agents/kadan/routine-runs", None),
            ("GET", f"/api/agents/kadan/routine-runs/{run_id}", None),
            ("POST", f"/api/agents/kadan/routine-runs/{run_id}/stop", None),
            ("POST", f"/api/agents/kadan/routine-runs/{run_id}/acknowledge", None),
            ("GET", "/api/agents/kadan/heartbeat", None),
        ]

        # Before owner password setup: remote requests receive 401 auth_not_configured
        for method, path, body in protected_calls:
            resp = client.request(method, path, headers=remote, json=body)
            assert resp.status_code == 401, (
                f"{method} {path} returned {resp.status_code}"
            )
            assert resp.json()["code"] == "auth_not_configured"

        # Configure owner password locally
        assert (
            client.post(
                "/api/auth/setup", json={"password": "strong-owner-pass"}
            ).status_code
            == 201
        )

        # After setup: unauthenticated remote requests receive 401 auth_required
        for method, path, body in protected_calls:
            resp = client.request(method, path, headers=remote, json=body)
            assert resp.status_code == 401, (
                f"{method} {path} returned {resp.status_code}"
            )
            assert resp.json()["code"] == "auth_required"

        # Sign in remotely to obtain session cookie
        login = client.post(
            "/api/auth/login",
            headers=remote,
            json={"password": "strong-owner-pass"},
        )
        assert login.status_code == 200
        raw_token = login.cookies[OWNER_SESSION_COOKIE]

        # Cross-origin cookie mutation is blocked with 403 CSRF error
        evil_headers = {
            **remote,
            "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
            "Origin": "https://evil.example",
        }
        csrf_resp = client.post(
            "/api/agents/kadan/routines",
            headers=evil_headers,
            json={
                "instructions": "Blocked",
                "schedule": {"kind": "once_timer", "duration_seconds": 60},
            },
        )
        assert csrf_resp.status_code == 403
        assert csrf_resp.json()["code"] == "csrf_origin_mismatch"

        # Same-origin authenticated remote requests succeed
        authed_remote = {
            **remote,
            "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
            "Origin": "https://kadan.tail.ts.net",
        }
        assert (
            client.get("/api/agents/kadan/routines", headers=authed_remote).status_code
            == 200
        )
        assert (
            client.get(
                "/api/agents/kadan/routine-runs", headers=authed_remote
            ).status_code
            == 200
        )
        assert (
            client.get("/api/agents/kadan/heartbeat", headers=authed_remote).status_code
            == 200
        )
        assert (
            client.post(
                f"/api/agents/kadan/routine-runs/{run_id}/acknowledge",
                headers=authed_remote,
            ).status_code
            == 200
        )
    finally:
        client.__exit__(None, None, None)


def test_run_now_queues_one_run_and_keeps_the_schedule():
    tsuchi = _FakeRoutinesTsuchi(now=datetime.now(UTC))
    client = _make_client(tsuchi)
    try:
        created = client.post(
            "/api/agents/kadan/routines",
            json={
                "instructions": "Check my notes and tell me anything urgent.",
                "schedule": {
                    "kind": "recurring_fixed",
                    "cadence": "daily",
                    "time_of_day": "08:30",
                    "timezone": "UTC",
                },
            },
        ).json()

        first = client.post(f"/api/agents/kadan/routines/{created['id']}/run-now")
        assert first.status_code == 202
        run = first.json()
        assert run["status"] == "queued"
        assert run["routine_id"] == created["id"]
        assert run["trigger_reason"] == "Run now"
        sent = tsuchi.trigger_requests[0]
        assert sent["next_run_at"].startswith(created["next_run_at"][:16])
        assert sent["advance_on_skip"] is False
        assert sent["idempotency_key"].startswith(f"routine:{created['id']}:manual:")

        # A routine that is already running is refused rather than stacked.
        second = client.post(f"/api/agents/kadan/routines/{created['id']}/run-now")
        assert second.status_code == 409
        assert "already running" in second.json()["detail"]

        missing = client.post(f"/api/agents/kadan/routines/{uuid4()}/run-now")
        assert missing.status_code == 404
    finally:
        client.__exit__(None, None, None)

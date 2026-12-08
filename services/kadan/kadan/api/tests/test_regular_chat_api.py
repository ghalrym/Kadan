"""Unit tests for Kadan Regular Chat client, neutral turn broker, routes, streaming, and isolation."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from kadan.api.config import ServiceError, Settings
from kadan.api.pydantic_models.regular_chat import (
    DEFAULT_REGULAR_CHAT_TITLE,
    RegularChatMemoryCursorUpdate,
    RegularChatMessageImportRequest,
    RegularChatMessageInput,
    RegularChatThreadCreate,
    RegularChatThreadRename,
    RegularChatTurnClaimRequest,
    RegularChatTurnCompleteInput,
    RegularChatTurnEventInput,
    RegularChatTurnFailInput,
    RegularChatUserMessageCreate,
)
from kadan.api.regular_chat_broker import RegularChatTurnBroker
from kadan.api.regular_chat_client import suggest_fallback_title
from kadan.api.server import create_app
from kadan.api.services import LocalServices


def _parse_sse(body: str) -> list[tuple[int | None, str | None, dict[str, Any]]]:
    events: list[tuple[int | None, str | None, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_id: int | None = None
        event_name: str | None = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("id:"):
                event_id = int(line[3:].strip())
            elif line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
        if data_lines:
            events.append((event_id, event_name, json.loads("\n".join(data_lines))))
    return events


class _FakeRegularChatTsuchi:
    """In-memory stand-in matching Tsuchi's Regular Chat, Assets, and Owner Auth contracts."""

    def __init__(self, *, now: datetime | None = None):
        self.base_time = (now or datetime(2026, 12, 7, 18, 0, tzinfo=UTC)).astimezone(
            UTC
        )
        self.clock = 0
        self.agents: dict[str, dict[str, Any]] = {
            "kadan": {
                "key": "kadan",
                "name": "Kadan",
                "created_at": self.base_time.isoformat(),
            },
            "ember": {
                "key": "ember",
                "name": "Ember",
                "created_at": self.base_time.isoformat(),
            },
        }
        self.threads: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.assets: dict[str, dict[str, Any]] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.password_configured = False
        self.corrupt_next_list_agent = False
        self.corrupt_next_thread_json = False

    def tick(self) -> datetime:
        self.clock += 1
        return self.base_time + timedelta(seconds=self.clock)

    def add_asset(
        self,
        *,
        agent_key: str = "kadan",
        asset_id: UUID | None = None,
        title: str = "Quarterly Report",
        filename: str = "report.pdf",
        media_type: str = "application/pdf",
        size_bytes: int = 250 * 1024 * 1024,
        is_image: bool = False,
        deleted_at: str | None = None,
    ) -> dict[str, Any]:
        aid = str(asset_id or uuid4())
        ts = self.tick().isoformat()
        record = {
            "id": aid,
            "agent_key": agent_key,
            "title": title,
            "filename": filename,
            "media_type": media_type,
            "size_bytes": size_bytes,
            "sha256": "a" * 64,
            "is_image": is_image,
            "tags": [],
            "sources": [],
            "pinned": False,
            "folder_id": None,
            "version": 1,
            "created_at": ts,
            "updated_at": ts,
            "deleted_at": deleted_at,
        }
        self.assets[aid] = record
        return record

    @staticmethod
    def _encode_cursor(thread: dict[str, Any]) -> str:
        raw = json.dumps(
            {"updated_at": thread["updated_at"], "id": thread["id"]},
            separators=(",", ":"),
        ).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii")

    @staticmethod
    def _decode_cursor(cursor: str) -> tuple[str, str]:
        decoded = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")))
        return str(decoded["updated_at"]), str(decoded["id"])

    def _append_message_internal(
        self,
        agent_key: str,
        thread: dict[str, Any],
        item: dict[str, Any],
        *,
        expected_version: int | None,
    ) -> tuple[dict[str, Any], dict[str, Any], bool] | httpx.Response:
        tid = thread["id"]
        rows = self.messages.setdefault(tid, [])
        item_id = item.get("id")
        item_ext_id = item.get("external_id")

        existing = None
        if item_id is not None:
            existing = next((r for r in rows if r["id"] == item_id), None)
        if existing is None and item_ext_id is not None:
            existing = next(
                (r for r in rows if r.get("external_id") == item_ext_id), None
            )

        if existing is not None:
            if (
                existing["role"] != item["role"]
                or existing["content"] != item.get("content", "")
                or existing["attachment_ids"] != item.get("attachment_ids", [])
            ):
                return httpx.Response(
                    409,
                    json={
                        "detail": "Message ID or external_id already exists with different content"
                    },
                )
            return thread, dict(existing), False

        if expected_version is not None and thread["version"] != expected_version:
            return httpx.Response(
                409,
                json={
                    "detail": "This regular chat thread changed. Reload it before saving again."
                },
            )

        seq = (rows[-1]["seq"] + 1) if rows else 1
        created_at = item.get("created_at") or self.tick().isoformat()
        message = {
            "id": item_id or str(uuid4()),
            "thread_id": tid,
            "agent_key": agent_key,
            "seq": seq,
            "role": item["role"],
            "content": item.get("content", ""),
            "created_at": created_at,
            "attachment_ids": list(dict.fromkeys(item.get("attachment_ids", []))),
            "sources": list(item.get("sources", [])),
            "external_id": item_ext_id,
        }
        rows.append(message)
        msg_dt = datetime.fromisoformat(created_at)
        prev_last = (
            datetime.fromisoformat(thread["last_message_at"])
            if thread["last_message_at"]
            else None
        )
        prev_updated = datetime.fromisoformat(thread["updated_at"])
        thread["message_count"] = len(rows)
        thread["last_message_at"] = (
            max(prev_last, msg_dt).isoformat() if prev_last else msg_dt.isoformat()
        )
        thread["updated_at"] = max(prev_updated, msg_dt).isoformat()
        thread["version"] += 1
        return thread, dict(message), True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method = request.method
        path = request.url.path
        params = dict(request.url.params)
        self.requests.append((method, path, params))

        if path == "/api/owner-auth/status" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "configured": self.password_configured,
                    "password_updated_at": None,
                },
            )

        if not path.startswith("/api/agents/"):
            return httpx.Response(404, json={"detail": "Not found"})

        parts = path.removeprefix("/api/agents/").split("/")
        agent_key = parts[0]
        if agent_key not in self.agents:
            return httpx.Response(404, json={"detail": "Agent namespace not found"})

        # Assets lookup
        if len(parts) == 3 and parts[1] == "assets" and method == "GET":
            asset = self.assets.get(parts[2])
            if asset is None or asset["agent_key"] != agent_key:
                return httpx.Response(404, json={"detail": "Asset not found"})
            return httpx.Response(200, json=dict(asset))

        # Regular Chat threads collection
        if len(parts) == 2 and parts[1] == "regular-chats":
            if method == "GET":
                q = params.get("q", "").strip().casefold()
                ext_source = params.get("external_source")
                ext_id = params.get("external_id")
                limit = int(params.get("limit", "50"))
                offset = int(params.get("offset", "0"))
                cursor = params.get("cursor")

                matched = []
                for thread in self.threads.values():
                    if thread["agent_key"] != agent_key:
                        continue
                    if (
                        ext_source is not None
                        and thread["external_source"] != ext_source
                    ):
                        continue
                    if ext_id is not None and thread["external_id"] != ext_id:
                        continue
                    if q:
                        haystack = " ".join(
                            [
                                thread["title"],
                                *(
                                    m["content"]
                                    for m in self.messages.get(thread["id"], [])
                                ),
                            ]
                        ).casefold()
                        if q not in haystack:
                            continue
                    matched.append(dict(thread))

                matched.sort(
                    key=lambda t: (t["updated_at"], t["id"]),
                    reverse=True,
                )
                total = len(matched)
                if cursor is not None:
                    c_updated, c_id = self._decode_cursor(cursor)
                    page_pool = [
                        t
                        for t in matched
                        if (t["updated_at"], t["id"]) < (c_updated, c_id)
                    ]
                else:
                    page_pool = matched[offset:]
                has_more = len(page_pool) > limit
                items = page_pool[:limit]
                if self.corrupt_next_list_agent and items:
                    self.corrupt_next_list_agent = False
                    items[0]["agent_key"] = "ember" if agent_key != "ember" else "kadan"
                next_cursor = (
                    self._encode_cursor(items[-1]) if has_more and items else None
                )
                return httpx.Response(
                    200,
                    json={
                        "items": items,
                        "total": total,
                        "has_more": has_more,
                        "next_cursor": next_cursor,
                    },
                )

            if method == "POST":
                body = json.loads(request.content)
                tid = body.get("id")
                ext_source = body.get("external_source")
                ext_id = body.get("external_id")
                title = body.get("title", DEFAULT_REGULAR_CHAT_TITLE)

                existing = None
                if tid is not None and tid in self.threads:
                    existing = self.threads[tid]
                elif ext_source is not None and ext_id is not None:
                    existing = next(
                        (
                            t
                            for t in self.threads.values()
                            if t["agent_key"] == agent_key
                            and t["external_source"] == ext_source
                            and t["external_id"] == ext_id
                        ),
                        None,
                    )

                if existing is not None:
                    if (
                        existing["agent_key"] != agent_key
                        or existing["title"] != title
                        or existing["external_source"] != ext_source
                        or existing["external_id"] != ext_id
                    ):
                        return httpx.Response(
                            409,
                            json={
                                "detail": "A regular chat thread with this ID or external_id already exists"
                            },
                        )
                    return httpx.Response(200, json=dict(existing))

                created_at = body.get("created_at") or self.tick().isoformat()
                updated_at = body.get("updated_at") or created_at
                new_id = tid or str(uuid4())
                thread = {
                    "id": new_id,
                    "agent_key": agent_key,
                    "conversation_scope": "regular_chat",
                    "title": title,
                    "external_source": ext_source,
                    "external_id": ext_id,
                    "memory_cursor": None,
                    "memory_cursor_seq": 0,
                    "message_count": 0,
                    "last_message_at": None,
                    "version": 1,
                    "created_at": created_at,
                    "updated_at": updated_at,
                }
                self.threads[new_id] = thread
                self.messages[new_id] = []
                return httpx.Response(201, json=dict(thread))

        # Single thread routes
        if len(parts) >= 3 and parts[1] == "regular-chats":
            tid = parts[2]
            thread = self.threads.get(tid)
            if thread is None or thread["agent_key"] != agent_key:
                return httpx.Response(
                    404, json={"detail": "Regular chat thread not found"}
                )

            if len(parts) == 3:
                if method == "GET":
                    if self.corrupt_next_thread_json:
                        self.corrupt_next_thread_json = False
                        return httpx.Response(200, json={"broken": True})
                    return httpx.Response(200, json=dict(thread))

                if method == "PUT":
                    body = json.loads(request.content)
                    expected = body.get("expected_version")
                    if expected is not None and thread["version"] != expected:
                        return httpx.Response(
                            409,
                            json={
                                "detail": "This regular chat thread changed. Reload it before saving again."
                            },
                        )
                    thread["title"] = body["title"]
                    thread["version"] += 1
                    if not body.get("preserve_updated_at", False):
                        now = self.tick()
                        prev = datetime.fromisoformat(thread["updated_at"])
                        thread["updated_at"] = max(prev, now).isoformat()
                    return httpx.Response(200, json=dict(thread))

                if method == "DELETE":
                    expected = (
                        int(params["expected_version"])
                        if "expected_version" in params
                        else None
                    )
                    if expected is not None and thread["version"] != expected:
                        return httpx.Response(
                            409,
                            json={
                                "detail": "This regular chat thread changed. Reload it before deleting."
                            },
                        )
                    del self.threads[tid]
                    self.messages.pop(tid, None)
                    return httpx.Response(204)

            if len(parts) == 4 and parts[3] == "messages":
                if method == "GET":
                    rows = list(self.messages.get(tid, []))
                    total = len(rows)
                    latest_seq = rows[-1]["seq"] if rows else 0
                    limit = int(params.get("limit", "100"))
                    after_seq = (
                        int(params["after_seq"]) if "after_seq" in params else None
                    )
                    before_seq = (
                        int(params["before_seq"]) if "before_seq" in params else None
                    )
                    offset = int(params["offset"]) if "offset" in params else None

                    next_after_seq = None
                    next_before_seq = None
                    if offset is not None:
                        sliced = rows[offset : offset + limit + 1]
                        has_more = len(sliced) > limit
                        page_msgs = sliced[:limit]
                        if has_more and page_msgs:
                            next_after_seq = page_msgs[-1]["seq"]
                        if offset > 0 and page_msgs:
                            next_before_seq = page_msgs[0]["seq"]
                    elif after_seq is not None and before_seq is not None:
                        filtered = [
                            m for m in rows if after_seq < m["seq"] < before_seq
                        ]
                        has_more = len(filtered) > limit
                        page_msgs = filtered[:limit]
                        if has_more and page_msgs:
                            next_after_seq = page_msgs[-1]["seq"]
                    elif after_seq is not None:
                        filtered = [m for m in rows if m["seq"] > after_seq]
                        has_more = len(filtered) > limit
                        page_msgs = filtered[:limit]
                        if has_more and page_msgs:
                            next_after_seq = page_msgs[-1]["seq"]
                    elif before_seq is not None:
                        filtered = [m for m in rows if m["seq"] < before_seq]
                        has_more = len(filtered) > limit
                        page_msgs = filtered[-limit:] if filtered else []
                        if has_more and page_msgs:
                            next_before_seq = page_msgs[0]["seq"]
                    else:
                        has_more = len(rows) > limit
                        page_msgs = rows[-limit:] if rows else []
                        if has_more and page_msgs:
                            next_before_seq = page_msgs[0]["seq"]

                    return httpx.Response(
                        200,
                        json={
                            "thread": dict(thread),
                            "messages": page_msgs,
                            "total": total,
                            "latest_seq": latest_seq,
                            "has_more": has_more,
                            "next_after_seq": next_after_seq,
                            "next_before_seq": next_before_seq,
                        },
                    )

                if method == "POST":
                    body = json.loads(request.content)
                    outcome = self._append_message_internal(
                        agent_key,
                        thread,
                        body,
                        expected_version=body.get("expected_version"),
                    )
                    if isinstance(outcome, httpx.Response):
                        return outcome
                    updated_thread, msg, created = outcome
                    return httpx.Response(
                        201 if created else 200,
                        json={
                            "thread": dict(updated_thread),
                            "message": msg,
                            "created": created,
                        },
                    )

            if (
                len(parts) == 5
                and parts[3] == "messages"
                and parts[4] == "batch"
                and method == "POST"
            ):
                body = json.loads(request.content)
                pending_expected = body.get("expected_version")
                saved: list[dict[str, Any]] = []
                created_count = 0
                existing_count = 0
                for item in body["messages"]:
                    outcome = self._append_message_internal(
                        agent_key,
                        thread,
                        item,
                        expected_version=pending_expected
                        if pending_expected is not None
                        else item.get("expected_version"),
                    )
                    if isinstance(outcome, httpx.Response):
                        return outcome
                    thread, msg, created = outcome
                    saved.append(msg)
                    if created:
                        created_count += 1
                        pending_expected = None
                    else:
                        existing_count += 1
                return httpx.Response(
                    201 if created_count > 0 else 200,
                    json={
                        "thread": dict(thread),
                        "messages": saved,
                        "created_count": created_count,
                        "existing_count": existing_count,
                    },
                )

            if len(parts) == 4 and parts[3] == "memory-cursor" and method == "PUT":
                body = json.loads(request.content)
                expected = body.get("expected_version")
                if expected is not None and thread["version"] != expected:
                    return httpx.Response(
                        409,
                        json={
                            "detail": "This regular chat thread changed. Reload it before updating memory cursor."
                        },
                    )
                target_id = body["memory_cursor"]
                msg = next(
                    (m for m in self.messages.get(tid, []) if m["id"] == target_id),
                    None,
                )
                if msg is None:
                    return httpx.Response(
                        409,
                        json={
                            "detail": "Memory cursor message was not found in this thread"
                        },
                    )
                if msg["seq"] < thread["memory_cursor_seq"]:
                    return httpx.Response(
                        409,
                        json={
                            "detail": "Memory cursor cannot move backwards to an earlier message"
                        },
                    )
                thread["memory_cursor"] = target_id
                thread["memory_cursor_seq"] = msg["seq"]
                return httpx.Response(200, json=dict(thread))

        return httpx.Response(404, json={"detail": "Not found"})


def _make_client(tsuchi: _FakeRegularChatTsuchi) -> tuple[TestClient, Any]:
    app = create_app(Settings(tsuchi_url="http://tsuchi.test"))
    client = TestClient(app)
    client.__enter__()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(tsuchi))
    app.state.services = LocalServices(
        http_client, Settings(tsuchi_url="http://tsuchi.test")
    )
    app.state._test_http_client = http_client
    return client, app


def _close_client(client: TestClient, app: Any) -> None:
    asyncio.run(app.state.services.regular_chat_turns.close())
    asyncio.run(app.state._test_http_client.aclose())
    client.__exit__(None, None, None)


# ── Model Validation Tests ───────────────────────────────────────────────────


def test_models_reject_unknown_fields_and_invalid_invariants():
    with pytest.raises(ValidationError):
        RegularChatThreadCreate(title="Ok", unexpected=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        RegularChatThreadCreate(title="   ")

    with pytest.raises(ValidationError):
        RegularChatThreadCreate(external_source="chatgpt")

    with pytest.raises(ValidationError):
        RegularChatThreadCreate(
            created_at=datetime(2026, 12, 7, 12, 0),  # naive
        )

    with pytest.raises(ValidationError):
        RegularChatThreadCreate(
            created_at=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
            updated_at=datetime(2026, 12, 7, 11, 0, tzinfo=UTC),
        )

    with pytest.raises(ValidationError):
        RegularChatThreadRename(title="Valid", extra_key="nope")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        RegularChatUserMessageCreate(content="   ", attachment_ids=[])

    dup = uuid4()
    with pytest.raises(ValidationError):
        RegularChatUserMessageCreate(content="hi", attachment_ids=[dup, dup])

    with pytest.raises(ValidationError):
        RegularChatMessageImportRequest(messages=[])

    with pytest.raises(ValidationError):
        RegularChatMemoryCursorUpdate(memory_cursor=uuid4(), extra=1)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        RegularChatTurnClaimRequest(worker_id=uuid4(), unknown=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        RegularChatTurnEventInput(kind="delta", delta="")

    with pytest.raises(ValidationError):
        RegularChatTurnEventInput(kind="delta", delta="hi", title="conflict")

    with pytest.raises(ValidationError):
        RegularChatTurnEventInput(kind="title_updated")

    with pytest.raises(ValidationError):
        RegularChatTurnCompleteInput(content="ok", extra_field=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        RegularChatTurnFailInput(error="   ")

    assert suggest_fallback_title("   ") == DEFAULT_REGULAR_CHAT_TITLE
    assert suggest_fallback_title("  How   does   SQLite FTS5 work?  ") == (
        "How does SQLite FTS5 work?"
    )
    assert suggest_fallback_title("a" * 80, max_length=10) == "aaaaaaaaa…"


# ── Thread CRUD, Search, Pagination & Error Mapping ──────────────────────────


def test_thread_crud_search_pagination_and_version_conflicts():
    tsuchi = _FakeRegularChatTsuchi()
    client, app = _make_client(tsuchi)
    try:
        # Create default & titled threads + external_source idempotency
        r1 = client.post("/api/agents/kadan/chats", json={})
        assert r1.status_code == 201
        t1 = r1.json()
        assert t1["title"] == "New chat"
        assert t1["conversation_scope"] == "regular_chat"
        assert t1["version"] == 1

        r2 = client.post(
            "/api/agents/kadan/chats",
            json={
                "title": "PostgreSQL indexing notes",
                "external_source": "chatgpt",
                "external_id": "conv-pg-1",
            },
        )
        assert r2.status_code == 201
        t2 = r2.json()
        assert t2["external_source"] == "chatgpt"
        assert t2["external_id"] == "conv-pg-1"

        # Idempotent replay returns 200 with the exact same thread ID
        r2_replay = client.post(
            "/api/agents/kadan/chats",
            json={
                "title": "PostgreSQL indexing notes",
                "external_source": "chatgpt",
                "external_id": "conv-pg-1",
            },
        )
        assert r2_replay.status_code == 200
        assert r2_replay.json()["id"] == t2["id"]

        # Conflicting replay with different title returns 409
        r2_conflict = client.post(
            "/api/agents/kadan/chats",
            json={
                "title": "Different title",
                "external_source": "chatgpt",
                "external_id": "conv-pg-1",
            },
        )
        assert r2_conflict.status_code == 409

        r3 = client.post(
            "/api/agents/kadan/chats",
            json={"title": "Sourdough hydration chart"},
        )
        assert r3.status_code == 201
        t3 = r3.json()

        # List newest activity first with cursor pagination
        page1 = client.get("/api/agents/kadan/chats", params={"limit": 2})
        assert page1.status_code == 200
        body1 = page1.json()
        assert body1["total"] == 3
        assert body1["has_more"] is True
        assert body1["next_cursor"] is not None
        assert [item["id"] for item in body1["items"]] == [t3["id"], t2["id"]]

        page2 = client.get(
            "/api/agents/kadan/chats",
            params={"limit": 2, "cursor": body1["next_cursor"]},
        )
        assert page2.status_code == 200
        body2 = page2.json()
        assert body2["has_more"] is False
        assert body2["next_cursor"] is None
        assert [item["id"] for item in body2["items"]] == [t1["id"]]

        # Query validation errors (422)
        bad_cursor_offset = client.get(
            "/api/agents/kadan/chats",
            params={"cursor": body1["next_cursor"], "offset": 1},
        )
        assert bad_cursor_offset.status_code == 422

        bad_ext = client.get(
            "/api/agents/kadan/chats", params={"external_source": "   "}
        )
        assert bad_ext.status_code == 422

        # External source lookup
        ext_lookup = client.get(
            "/api/agents/kadan/chats",
            params={"external_source": "chatgpt", "external_id": "conv-pg-1"},
        )
        assert ext_lookup.status_code == 200
        assert [item["id"] for item in ext_lookup.json()["items"]] == [t2["id"]]

        # FTS search across title and message content
        post_msg = client.post(
            f"/api/agents/kadan/chats/{t1['id']}/messages",
            json={
                "content": "Explain B-tree vs GIN indexes in SQLite",
                "trigger_reply": False,
            },
        )
        assert post_msg.status_code == 201

        search_title = client.get("/api/agents/kadan/chats", params={"q": "sourdough"})
        assert [item["id"] for item in search_title.json()["items"]] == [t3["id"]]

        search_content = client.get("/api/agents/kadan/chats", params={"q": "B-tree"})
        assert [item["id"] for item in search_content.json()["items"]] == [t1["id"]]

        # Rename via PATCH and PUT + optimistic version check
        patch_resp = client.patch(
            f"/api/agents/kadan/chats/{t3['id']}",
            json={"title": "Sourdough Starter Notes", "expected_version": 1},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["title"] == "Sourdough Starter Notes"
        assert patch_resp.json()["version"] == 2

        stale_put = client.put(
            f"/api/agents/kadan/chats/{t3['id']}",
            json={"title": "Stale rename", "expected_version": 1},
        )
        assert stale_put.status_code == 409
        assert stale_put.json()["code"] == "version_conflict"

        put_resp = client.put(
            f"/api/agents/kadan/chats/{t3['id']}",
            json={
                "title": "Sourdough Master Guide",
                "expected_version": 2,
                "preserve_updated_at": True,
            },
        )
        assert put_resp.status_code == 200
        assert put_resp.json()["version"] == 3
        assert put_resp.json()["updated_at"] == patch_resp.json()["updated_at"]

        # Delete with stale version -> 409, then clean delete -> 204, then 404
        stale_del = client.delete(
            f"/api/agents/kadan/chats/{t3['id']}", params={"expected_version": 1}
        )
        assert stale_del.status_code == 409
        assert stale_del.json()["code"] == "version_conflict"

        ok_del = client.delete(
            f"/api/agents/kadan/chats/{t3['id']}", params={"expected_version": 3}
        )
        assert ok_del.status_code == 204

        missing = client.get(f"/api/agents/kadan/chats/{t3['id']}")
        assert missing.status_code == 404
        assert missing.json()["code"] == "not_found"
    finally:
        _close_client(client, app)


# ── Attachments, Pagination & Historical Import Upsert ───────────────────────


def test_historical_import_attachments_pagination_and_continuation():
    tsuchi = _FakeRegularChatTsuchi()
    client, app = _make_client(tsuchi)
    try:
        # Seed active image, active >100 MiB file, and trashed asset
        img = tsuchi.add_asset(
            title="Whiteboard Diagram",
            filename="diagram.png",
            media_type="image/png",
            size_bytes=42_000,
            is_image=True,
        )
        huge = tsuchi.add_asset(
            title="Raw Dataset Archive",
            filename="dataset.tar.gz",
            media_type="application/gzip",
            size_bytes=250 * 1024 * 1024,
            is_image=False,
        )
        trashed = tsuchi.add_asset(
            title="Old Draft",
            filename="old.txt",
            media_type="text/plain",
            size_bytes=120,
            deleted_at="2026-12-01T00:00:00Z",
        )
        missing_id = str(uuid4())

        # Create imported ChatGPT thread with backdated timestamp
        created = client.post(
            "/api/agents/kadan/chats",
            json={
                "title": "Imported Rust lifetimes thread",
                "external_source": "chatgpt",
                "external_id": "chatgpt-conv-99",
                "created_at": "2025-05-01T10:00:00Z",
                "updated_at": "2025-05-01T10:05:00Z",
            },
        )
        assert created.status_code == 201
        thread_id = created.json()["id"]

        import_payload = {
            "messages": [
                {
                    "role": "user",
                    "content": "Why does this borrow outlive the scope?",
                    "created_at": "2025-05-01T10:01:00Z",
                    "attachment_ids": [img["id"], huge["id"]],
                    "external_id": "chatgpt-node-1",
                },
                {
                    "role": "assistant",
                    "content": "Because the reference is held across the await point.",
                    "created_at": "2025-05-01T10:02:00Z",
                    "sources": [
                        {
                            "label": "Rust Reference",
                            "url": "https://doc.rust-lang.org/reference/",
                        }
                    ],
                    "external_id": "chatgpt-node-2",
                },
                {
                    "role": "user",
                    "content": "And what about this old draft?",
                    "created_at": "2025-05-01T10:03:00Z",
                    "attachment_ids": [trashed["id"], missing_id],
                    "external_id": "chatgpt-node-3",
                },
            ]
        }

        first_import = client.post(
            f"/api/agents/kadan/chats/{thread_id}/messages/import",
            json=import_payload,
        )
        assert first_import.status_code == 201
        res1 = first_import.json()
        assert res1["created_count"] == 3
        assert res1["existing_count"] == 0
        assert res1["thread"]["message_count"] == 3
        assert [m["seq"] for m in res1["messages"]] == [1, 2, 3]
        # Import must never queue an interactive reply turn
        assert (
            app.state.services.regular_chat_turns.active_turn_for_thread(
                "kadan", UUID(thread_id)
            )
            is None
        )

        # Re-importing the exact same messages via /batch alias is idempotent (200)
        replay_import = client.post(
            f"/api/agents/kadan/chats/{thread_id}/messages/batch",
            json=import_payload,
        )
        assert replay_import.status_code == 200
        res2 = replay_import.json()
        assert res2["created_count"] == 0
        assert res2["existing_count"] == 3
        assert res2["thread"]["message_count"] == 3

        # Monthly re-import adding a newly added historical turn appends cleanly
        incremental = client.post(
            f"/api/agents/kadan/chats/{thread_id}/messages/import",
            json={
                "messages": [
                    *import_payload["messages"],
                    {
                        "role": "assistant",
                        "content": "Drop the guard before calling `.await`.",
                        "created_at": "2025-05-01T10:04:00Z",
                        "external_id": "chatgpt-node-4",
                    },
                ]
            },
        )
        assert incremental.status_code == 201
        assert incremental.json()["created_count"] == 1
        assert incremental.json()["existing_count"] == 3
        assert incremental.json()["thread"]["message_count"] == 4

        # Read thread detail with resolved attachments (including >100 MiB and unavailable fallbacks)
        detail = client.get(f"/api/agents/kadan/chats/{thread_id}")
        assert detail.status_code == 200
        detail_body = detail.json()
        assert detail_body["total"] == 4
        assert detail_body["latest_seq"] == 4
        assert detail_body["active_turn"] is None
        msg1 = detail_body["messages"][0]
        assert len(msg1["attachments"]) == 2
        assert msg1["attachments"][0]["filename"] == "diagram.png"
        assert msg1["attachments"][0]["is_image"] is True
        assert msg1["attachments"][0]["available"] is True
        assert (
            msg1["attachments"][0]["content_url"]
            == f"/api/agents/kadan/assets/{img['id']}/content"
        )
        assert msg1["attachments"][1]["size_bytes"] == 250 * 1024 * 1024
        assert msg1["attachments"][1]["available"] is True

        msg3 = detail_body["messages"][2]
        assert [a["available"] for a in msg3["attachments"]] == [False, False]

        # Pagination via offset and after_seq/before_seq + invalid combo 422
        page_a = client.get(
            f"/api/agents/kadan/chats/{thread_id}/messages",
            params={"offset": 0, "limit": 2},
        )
        assert page_a.status_code == 200
        assert [m["seq"] for m in page_a.json()["messages"]] == [1, 2]
        assert page_a.json()["has_more"] is True
        assert page_a.json()["next_after_seq"] == 2

        page_b = client.get(
            f"/api/agents/kadan/chats/{thread_id}",
            params={"after_seq": 2, "limit": 10},
        )
        assert page_b.status_code == 200
        assert [m["seq"] for m in page_b.json()["messages"]] == [3, 4]
        assert page_b.json()["has_more"] is False

        invalid_page = client.get(
            f"/api/agents/kadan/chats/{thread_id}",
            params={"offset": 0, "after_seq": 1},
        )
        assert invalid_page.status_code == 422

        # Continue imported ChatGPT thread interactively with a new attachment-only message
        cont = client.post(
            f"/api/agents/kadan/chats/{thread_id}/messages",
            json={"content": "", "attachment_ids": [huge["id"]]},
        )
        assert cont.status_code == 201
        cont_body = cont.json()
        assert cont_body["message"]["attachments"][0]["size_bytes"] == 250 * 1024 * 1024
        assert cont_body["turn"]["conversation_scope"] == "regular_chat"
        assert cont_body["turn"]["persona_mode"] == "neutral"
        # Existing titled imported thread does NOT request auto-titling
        assert cont_body["turn"]["auto_title"] is False
    finally:
        _close_client(client, app)


# ── Interactive Turn, Runner Handoff, Auto-Title & SSE Streaming ─────────────


def test_interactive_turn_runner_handoff_auto_title_and_sse_replay():
    tsuchi = _FakeRegularChatTsuchi()
    client, app = _make_client(tsuchi)
    try:
        worker_id = str(uuid4())
        # Empty queue returns 204
        empty_claim = client.post(
            "/api/regular-chat/turns/claim",
            json={"worker_id": worker_id, "agent_keys": ["kadan"], "wait_seconds": 0},
        )
        assert empty_claim.status_code == 204

        thread = client.post("/api/agents/kadan/chats", json={}).json()
        thread_id = thread["id"]

        # User sends first prompt -> queues neutral turn with auto_title=True
        user_msg_id = str(uuid4())
        post = client.post(
            f"/api/agents/kadan/chats/{thread_id}/messages",
            json={
                "message_id": user_msg_id,
                "content": "Compare Python dataclasses vs Pydantic models.",
            },
        )
        assert post.status_code == 201
        post_body = post.json()
        turn = post_body["turn"]
        assert turn["id"] == user_msg_id
        assert turn["status"] == "queued"
        assert turn["conversation_scope"] == "regular_chat"
        assert turn["persona_mode"] == "neutral"
        assert turn["auto_title"] is True
        assert (
            turn["events_url"]
            == f"/api/agents/kadan/chats/{thread_id}/events?turn_id={user_msg_id}"
        )

        # Idempotent retry with same message_id returns 200 and same turn
        replay = client.post(
            f"/api/agents/kadan/chats/{thread_id}/messages",
            json={
                "message_id": user_msg_id,
                "content": "Compare Python dataclasses vs Pydantic models.",
            },
        )
        assert replay.status_code == 200
        assert replay.json()["created"] is False
        assert replay.json()["turn"]["id"] == user_msg_id

        # Second concurrent message while turn is active returns 409 turn_in_progress
        concurrent = client.post(
            f"/api/agents/kadan/chats/{thread_id}/messages",
            json={"content": "Another question right away"},
        )
        assert concurrent.status_code == 409
        assert concurrent.json()["code"] == "turn_in_progress"

        # Thread detail exposes active_turn
        detail = client.get(f"/api/agents/kadan/chats/{thread_id}").json()
        assert detail["active_turn"]["id"] == user_msg_id

        # Claim filtered to another agent returns 204
        other_claim = client.post(
            "/api/regular-chat/turns/claim",
            json={"worker_id": worker_id, "agent_keys": ["ember"], "wait_seconds": 0},
        )
        assert other_claim.status_code == 204

        # Claim for kadan transitions queued -> running
        claimed = client.post(
            "/api/regular-chat/turns/claim",
            json={"worker_id": worker_id, "agent_keys": ["kadan"], "wait_seconds": 0},
        )
        assert claimed.status_code == 200
        assert claimed.json()["status"] == "running"
        assert claimed.json()["worker_id"] == worker_id

        # Runner publishes streamed deltas and sources
        ev1 = client.post(
            f"/api/agents/kadan/chats/{thread_id}/turns/{user_msg_id}/events",
            json={"kind": "delta", "delta": "Dataclasses are stdlib "},
        )
        assert ev1.status_code == 200
        assert ev1.json()["assistant_content"] == "Dataclasses are stdlib "

        ev2 = client.post(
            f"/api/agents/kadan/chats/{thread_id}/turns/{user_msg_id}/events",
            json={"kind": "delta", "delta": "while Pydantic validates at runtime."},
        )
        assert ev2.status_code == 200

        ev3 = client.post(
            f"/api/agents/kadan/chats/{thread_id}/turns/{user_msg_id}/events",
            json={
                "kind": "sources",
                "sources": [
                    {"label": "Pydantic Docs", "url": "https://docs.pydantic.dev/"}
                ],
            },
        )
        assert ev3.status_code == 200

        # Runner completes the turn with an auto-generated title (omitting content uses streamed buffer)
        completed = client.post(
            f"/api/agents/kadan/chats/{thread_id}/turns/{user_msg_id}/complete",
            json={"title": "Dataclasses vs Pydantic"},
        )
        assert completed.status_code == 200
        comp_body = completed.json()
        assert comp_body["turn"]["status"] == "completed"
        assert comp_body["thread"]["title"] == "Dataclasses vs Pydantic"
        assert (
            comp_body["message"]["content"]
            == "Dataclasses are stdlib while Pydantic validates at runtime."
        )
        assert comp_body["message"]["role"] == "assistant"
        assert comp_body["message"]["sources"][0]["label"] == "Pydantic Docs"

        # GET /events replays the complete SSE timeline cleanly
        sse_resp = client.get(
            f"/api/agents/kadan/chats/{thread_id}/events",
            params={"turn_id": user_msg_id},
        )
        assert sse_resp.status_code == 200
        assert sse_resp.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(sse_resp.text)
        assert [name for _, name, _ in events] == [
            "message_saved",
            "turn_started",
            "delta",
            "delta",
            "sources",
            "title_updated",
            "turn_completed",
        ]
        assert events[5][2]["title"] == "Dataclasses vs Pydantic"
        assert events[6][2]["message"]["id"] == comp_body["message"]["id"]

        # Reconnect with Last-Event-ID skips already-seen events
        resumed = client.get(
            f"/api/agents/kadan/chats/{thread_id}/events",
            headers={"Last-Event-ID": "4"},
        )
        assert resumed.status_code == 200
        resumed_events = _parse_sse(resumed.text)
        assert [seq for seq, _, _ in resumed_events] == [5, 6, 7]
        assert [name for _, name, _ in resumed_events] == [
            "sources",
            "title_updated",
            "turn_completed",
        ]

        # Completing an already-completed turn returns 409 turn_not_active
        double_complete = client.post(
            f"/api/agents/kadan/chats/{thread_id}/turns/{user_msg_id}/complete",
            json={"content": "duplicate"},
        )
        assert double_complete.status_code == 409
        assert double_complete.json()["code"] == "turn_not_active"
    finally:
        _close_client(client, app)


def test_stream_chat_message_forces_reply_and_streams_queued_turn():
    tsuchi = _FakeRegularChatTsuchi()
    client, app = _make_client(tsuchi)
    try:
        thread = client.post(
            "/api/agents/kadan/chats", json={"title": "Stream Route"}
        ).json()
        thread_id = thread["id"]
        broker = app.state.services.regular_chat_turns
        real_subscribe = broker.subscribe
        subscribed: list[tuple[str, UUID, UUID, int]] = []

        async def drive_queued_turn(
            agent_key: str, chat_id: UUID, turn_id: UUID
        ) -> None:
            claimed = await broker.claim(worker_id=uuid4(), agent_keys=[agent_key])
            assert claimed is not None
            assert claimed.id == turn_id
            assert claimed.agent_key == agent_key
            assert claimed.thread_id == chat_id
            broker.publish_delta(agent_key, chat_id, turn_id, "Hello from stream")
            write_result = await app.state.services.regular_chat.append_message(
                agent_key,
                chat_id,
                RegularChatMessageInput(
                    id=uuid4(),
                    role="assistant",
                    content="Hello from stream",
                ),
            )
            hydrated = (
                await app.state.services.regular_chat.hydrate_messages(
                    agent_key, [write_result.message]
                )
            )[0]
            broker.complete(
                agent_key,
                chat_id,
                turn_id,
                thread=write_result.thread,
                message=hydrated,
            )

        async def wrapped_subscribe(
            agent_key: str,
            chat_id: UUID,
            turn_id: UUID,
            *,
            after_event_id: int = 0,
        ):
            subscribed.append((agent_key, chat_id, turn_id, after_event_id))
            turn = broker.get_turn(agent_key, chat_id, turn_id)
            assert turn.status == "queued"
            chunks: list[str] = []

            async def collect_stream() -> None:
                async with asyncio.timeout(5.0):
                    async for chunk in real_subscribe(
                        agent_key, chat_id, turn_id, after_event_id=after_event_id
                    ):
                        chunks.append(chunk)

            async with asyncio.TaskGroup() as tg:
                tg.create_task(collect_stream())
                tg.create_task(drive_queued_turn(agent_key, chat_id, turn_id))

            for chunk in chunks:
                yield chunk

        broker.subscribe = wrapped_subscribe  # type: ignore[method-assign]

        resp = client.post(
            f"/api/agents/kadan/chats/{thread_id}/messages/stream",
            json={"content": "Please stream this", "trigger_reply": False},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers.get("cache-control") == "no-cache, no-store"

        stored_messages = tsuchi.messages[thread_id]
        assert len(stored_messages) == 2
        user_msg_id = UUID(stored_messages[0]["id"])
        assistant_msg_id = stored_messages[1]["id"]
        assert subscribed == [("kadan", UUID(thread_id), user_msg_id, 0)]

        events = _parse_sse(resp.text)
        assert [seq for seq, _, _ in events] == [1, 2, 3, 4]
        assert [name for _, name, _ in events] == [
            "message_saved",
            "turn_started",
            "delta",
            "turn_completed",
        ]
        assert events[0][2]["turn_id"] == str(user_msg_id)
        assert events[0][2]["thread"]["id"] == thread_id
        assert events[0][2]["message"]["id"] == str(user_msg_id)
        assert events[0][2]["message"]["content"] == "Please stream this"
        assert events[1][2]["turn_id"] == str(user_msg_id)
        assert events[1][2]["thread_id"] == thread_id
        assert events[2][2]["turn_id"] == str(user_msg_id)
        assert events[2][2]["delta"] == "Hello from stream"
        assert events[3][2]["turn"]["id"] == str(user_msg_id)
        assert events[3][2]["turn"]["status"] == "completed"
        assert events[3][2]["thread"]["id"] == thread_id
        assert events[3][2]["message"]["id"] == assistant_msg_id
        assert events[3][2]["message"]["role"] == "assistant"
        assert events[3][2]["message"]["content"] == "Hello from stream"
    finally:
        _close_client(client, app)


def test_turn_cancellation_failure_and_already_persisted_complete():
    tsuchi = _FakeRegularChatTsuchi()
    client, app = _make_client(tsuchi)
    try:
        t = client.post("/api/agents/kadan/chats", json={"title": "Ops"}).json()
        tid = t["id"]

        # 1. Cancel active turn -> subsequent /complete rejected with 409
        p1 = client.post(
            f"/api/agents/kadan/chats/{tid}/messages",
            json={"content": "First attempt"},
        ).json()
        turn1_id = p1["turn"]["id"]

        cancelled = client.post(
            f"/api/agents/kadan/chats/{tid}/turns/{turn1_id}/cancel"
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"

        late_complete = client.post(
            f"/api/agents/kadan/chats/{tid}/turns/{turn1_id}/complete",
            json={"content": "Too late"},
        )
        assert late_complete.status_code == 409
        assert late_complete.json()["code"] == "turn_not_active"

        # 2. Fail active turn -> thread becomes free for next message
        p2 = client.post(
            f"/api/agents/kadan/chats/{tid}/messages",
            json={"content": "Second attempt"},
        ).json()
        turn2_id = p2["turn"]["id"]

        failed = client.post(
            f"/api/agents/kadan/chats/{tid}/turns/{turn2_id}/fail",
            json={
                "error": "The language model is not downloaded yet.",
                "code": "model_required",
            },
        )
        assert failed.status_code == 200
        assert failed.json()["status"] == "failed"
        assert failed.json()["error_code"] == "model_required"

        # 3. Complete referencing already_persisted_message_id
        p3 = client.post(
            f"/api/agents/kadan/chats/{tid}/messages",
            json={"content": "Third attempt"},
        ).json()
        turn3_id = p3["turn"]["id"]

        # Runner saves assistant message directly via import/batch or Tsuchi, then completes
        pre_saved_id = str(uuid4())
        batch = client.post(
            f"/api/agents/kadan/chats/{tid}/messages/import",
            json={
                "messages": [
                    {
                        "id": pre_saved_id,
                        "role": "assistant",
                        "content": "Already persisted reply.",
                    }
                ]
            },
        )
        assert batch.status_code == 201

        comp3 = client.post(
            f"/api/agents/kadan/chats/{tid}/turns/{turn3_id}/complete",
            json={"already_persisted_message_id": pre_saved_id},
        )
        assert comp3.status_code == 200
        assert comp3.json()["message"]["id"] == pre_saved_id
        assert comp3.json()["message"]["content"] == "Already persisted reply."
        # No duplicate message appended
        detail = client.get(f"/api/agents/kadan/chats/{tid}").json()
        assert detail["total"] == 4
    finally:
        _close_client(client, app)


# ── Memory Cursor, Isolation, Upstream Validation & Auth ─────────────────────


def test_memory_cursor_advancement_and_strict_primary_chat_isolation():
    tsuchi = _FakeRegularChatTsuchi()
    client, app = _make_client(tsuchi)
    try:
        thread = client.post(
            "/api/agents/kadan/chats", json={"title": "Travel planning"}
        ).json()
        tid = thread["id"]

        m1 = client.post(
            f"/api/agents/kadan/chats/{tid}/messages",
            json={"content": "I am flying to Kyoto next month", "trigger_reply": False},
        ).json()["message"]
        m2 = client.post(
            f"/api/agents/kadan/chats/{tid}/messages",
            json={
                "content": "Prefer direct flights from Boston",
                "trigger_reply": False,
            },
        ).json()["message"]

        # Advance memory_cursor to m2 -> updates cursor without bumping version/updated_at
        before = client.get(f"/api/agents/kadan/chats/{tid}").json()["thread"]
        cur = client.put(
            f"/api/agents/kadan/chats/{tid}/memory-cursor",
            json={"memory_cursor": m2["id"], "expected_version": before["version"]},
        )
        assert cur.status_code == 200
        updated = cur.json()
        assert updated["memory_cursor"] == m2["id"]
        assert updated["memory_cursor_seq"] == 2
        assert updated["version"] == before["version"]
        assert updated["updated_at"] == before["updated_at"]

        # Moving cursor backwards returns 409
        backwards = client.put(
            f"/api/agents/kadan/chats/{tid}/memory-cursor",
            json={"memory_cursor": m1["id"]},
        )
        assert backwards.status_code == 409

        # Unknown message ID returns 409
        missing_msg = client.put(
            f"/api/agents/kadan/chats/{tid}/memory-cursor",
            json={"memory_cursor": str(uuid4())},
        )
        assert missing_msg.status_code == 409

        # Delete cancels active turn cleanly
        started = client.post(
            f"/api/agents/kadan/chats/{tid}/messages",
            json={"content": "One more question"},
        ).json()
        turn_id = UUID(started["turn"]["id"])
        deleted = client.delete(f"/api/agents/kadan/chats/{tid}")
        assert deleted.status_code == 204
        assert (
            app.state.services.regular_chat_turns.get_turn(
                "kadan", UUID(tid), turn_id
            ).status
            == "cancelled"
        )

        # Primary-chat / persona isolation audit: NEVER touched primary resources, persona, runs, or pet mood
        forbidden_segments = (
            "/resources",
            "/persona",
            "/runs",
            "/heartbeat",
            "/pet-expression",
            "/routine-runs",
        )
        for _, path, _ in tsuchi.requests:
            for forbidden in forbidden_segments:
                assert forbidden not in path, f"Unexpected primary-chat call: {path}"
    finally:
        _close_client(client, app)


def test_upstream_corruption_returns_502_and_remote_requests_require_owner_auth():
    tsuchi = _FakeRegularChatTsuchi()
    client, app = _make_client(tsuchi)
    try:
        thread = client.post(
            "/api/agents/kadan/chats", json={"title": "Integrity"}
        ).json()
        tid = thread["id"]

        # Cross-agent thread leak from Tsuchi is rejected with 502
        tsuchi.corrupt_next_list_agent = True
        bad_list = client.get("/api/agents/kadan/chats")
        assert bad_list.status_code == 502
        assert bad_list.json()["code"] == "invalid_response"

        # Malformed thread JSON from Tsuchi is rejected with 502
        tsuchi.corrupt_next_thread_json = True
        bad_get = client.get(f"/api/agents/kadan/chats/{tid}/events")
        assert bad_get.status_code == 502
        assert bad_get.json()["code"] == "invalid_response"

        # Remote unauthenticated request (via proxy/funnel headers) is rejected with 401
        remote_unauth = client.get(
            "/api/agents/kadan/chats",
            headers={"x-forwarded-for": "203.0.113.10"},
        )
        assert remote_unauth.status_code == 401
        assert remote_unauth.json()["code"] == "auth_not_configured"
    finally:
        _close_client(client, app)


def test_broker_wait_claim_and_delete_isolation():
    async def _run() -> None:
        broker = RegularChatTurnBroker(keepalive_seconds=0.05)
        now = datetime.now(UTC)
        tid = uuid4()
        uid = uuid4()
        from kadan.api.pydantic_models.regular_chat import (
            RegularChatMessageView,
            RegularChatThread,
        )

        thread = RegularChatThread(
            id=tid,
            agent_key="kadan",
            title="New chat",
            message_count=1,
            version=2,
            created_at=now,
            updated_at=now,
        )
        msg = RegularChatMessageView(
            id=uid,
            thread_id=tid,
            agent_key="kadan",
            seq=1,
            role="user",
            content="Wait test",
            created_at=now,
        )

        worker_id = uuid4()
        claim_task = asyncio.create_task(
            broker.claim(worker_id=worker_id, agent_keys=["kadan"], wait_seconds=2.0)
        )
        await asyncio.sleep(0)
        assert not claim_task.done()
        turn, created = broker.enqueue(
            agent_key="kadan",
            thread=thread,
            user_message=msg,
            auto_title=True,
        )
        assert created is True
        claimed = await claim_task
        assert claimed is not None
        assert claimed.id == turn.id
        assert claimed.status == "running"
        assert claimed.worker_id == worker_id

        # Wrong agent cannot access this turn
        with pytest.raises(ServiceError) as err:
            broker.get_turn("ember", tid, turn.id)
        assert err.value.status == 404

        await broker.close()
        assert broker.get_turn("kadan", tid, turn.id).status == "cancelled"

    asyncio.run(_run())

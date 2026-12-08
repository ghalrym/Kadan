"""Unit tests for neutral Regular Chat runner execution, auto-titling, and Cognitive Memory v2 learning."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx
import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image

from kadan.api.config import ServiceError, Settings
from kadan.api.pydantic_models.regular_chat import (
    DEFAULT_REGULAR_CHAT_TITLE,
    RegularChatMessage,
    RegularChatMessageImportRequest,
    RegularChatMessageInput,
    RegularChatThreadCreate,
)
from kadan.api.routes.status import InferenceState
from kadan.api.server import create_app
from kadan.api.services import LocalServices
from kadan.runner.config import RunnerSettings
from kadan.runner.memory_dreamer import MemoryDreamer
from kadan.runner.memory_queue import MemoryQueue
from kadan.runner.regular_chat import (
    REGULAR_CHAT_SYSTEM_PROMPT,
    RegularChatRunner,
    build_regular_chat_prompt,
    clean_generated_title,
    generate_thread_title,
    learn_from_regular_chat_thread,
    resolve_kadan_api_url,
)
from kadan.runner.service import RunnerServices, serve


def _png_bytes(color: tuple[int, int, int] = (40, 120, 220)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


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


class _FakeTsuchiBackend:
    """In-memory Tsuchi stand-in covering Regular Chat, Cognitive Memory v2, persona, primary chat, and assets."""

    def __init__(self, *, now: datetime | None = None):
        self.base_time = (now or datetime(2026, 12, 7, 18, 0, tzinfo=UTC)).astimezone(
            UTC
        )
        self.clock = 0
        self.agents: dict[str, dict[str, Any]] = {
            "kadan": {
                "key": "kadan",
                "name": "Captain Sparkles",
                "created_at": self.base_time.isoformat(),
            },
            "ember": {
                "key": "ember",
                "name": "Ember Fox",
                "created_at": self.base_time.isoformat(),
            },
        }
        self.personas: dict[str, dict[str, Any]] = {
            "kadan": {
                "id": str(uuid4()),
                "agent_key": "kadan",
                "kind": "persona",
                "title": "Captain Sparkles",
                "markdown": (
                    "# Identity\n"
                    "- **Name:** Captain Sparkles\n"
                    "- **Vibe & Tone:** Ahoy matey! Always speak like a theatrical pirate fox!\n"
                    "- **Pet Mood:** Bouncing excitedly with sparkly ears."
                ),
                "version": 1,
                "created_at": self.base_time.isoformat(),
                "updated_at": self.base_time.isoformat(),
                "deleted_at": None,
            }
        }
        self.primary_conversations: dict[str, list[dict[str, Any]]] = {
            "kadan": [
                {
                    "id": str(uuid4()),
                    "agent_key": "kadan",
                    "kind": "conversation",
                    "title": "Main chat",
                    "markdown": "",
                    "messages": [
                        {
                            "id": str(uuid4()),
                            "role": "user",
                            "content": "SECRET_PRIMARY_CHAT_TRANSCRIPT_DO_NOT_LEAK",
                            "created_at": self.base_time.isoformat(),
                            "attachment_ids": [],
                        }
                    ],
                    "compacted_summary": "SECRET_PRIMARY_COMPACTION_SUMMARY",
                    "version": 1,
                    "created_at": self.base_time.isoformat(),
                    "updated_at": self.base_time.isoformat(),
                    "deleted_at": None,
                }
            ]
        }
        self.memories: dict[str, dict[str, Any]] = {}
        self.observations: list[dict[str, Any]] = []
        self.threads: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.assets: dict[str, tuple[dict[str, Any], bytes]] = {}
        self.agent_runs: list[dict[str, Any]] = []
        self.image_jobs: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.persona_writes = 0
        self.primary_memory_state_writes = 0

    def tick(self) -> datetime:
        self.clock += 1
        return self.base_time + timedelta(seconds=self.clock)

    def add_memory(
        self,
        agent_key: str,
        title: str,
        markdown: str,
        *,
        memory_type: str = "fact",
        profile_slot: str | None = None,
        entities: list[str] | None = None,
        cues: list[str] | None = None,
        tags: list[str] | None = None,
        memory_id: UUID | None = None,
    ) -> dict[str, Any]:
        ts = self.tick().isoformat()
        mid = str(memory_id or uuid4())
        rec = {
            "id": mid,
            "agent_key": agent_key,
            "kind": "memory",
            "title": title,
            "markdown": markdown,
            "memory_type": memory_type,
            "profile_slot": profile_slot,
            "entities": entities or [],
            "cues": cues or [],
            "tags": tags or [],
            "pinned": False,
            "recall_count": 0,
            "confidence": 0.9,
            "valid_from": ts,
            "valid_until": None,
            "version": 1,
            "created_at": ts,
            "updated_at": ts,
            "deleted_at": None,
        }
        self.memories[mid] = rec
        return rec

    def add_observation(
        self,
        agent_key: str,
        observed_date: str,
        content: str,
        *,
        entities: list[str] | None = None,
    ) -> dict[str, Any]:
        ts = self.tick().isoformat()
        rec = {
            "id": str(uuid4()),
            "agent_key": agent_key,
            "observed_date": observed_date,
            "content": content,
            "entities": entities or [],
            "importance": 0.75,
            "compacted": False,
            "created_at": ts,
        }
        self.observations.append(rec)
        return rec

    def add_image_asset(self, agent_key: str = "kadan") -> tuple[UUID, bytes]:
        aid = uuid4()
        raw = _png_bytes()
        import hashlib

        ts = self.tick().isoformat()
        meta = {
            "id": str(aid),
            "agent_key": agent_key,
            "title": "Diagram",
            "filename": "diagram.png",
            "media_type": "image/png",
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "is_image": True,
            "tags": [],
            "sources": [],
            "pinned": False,
            "folder_id": None,
            "version": 1,
            "created_at": ts,
            "updated_at": ts,
            "deleted_at": None,
        }
        self.assets[str(aid)] = (meta, raw)
        return aid, raw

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
            return thread, dict(existing), False
        if expected_version is not None and thread["version"] != expected_version:
            return httpx.Response(409, json={"detail": "Version conflict"})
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
                200, json={"configured": False, "password_updated_at": None}
            )
        if path == "/api/agent-runs" and method == "GET":
            return httpx.Response(200, json=list(self.agent_runs))
        if path == "/api/image-jobs" and method == "GET":
            return httpx.Response(200, json=list(self.image_jobs))
        if path == "/api/agents" and method == "GET":
            return httpx.Response(200, json=list(self.agents.values()))
        if not path.startswith("/api/agents/"):
            return httpx.Response(404, json={"detail": "Not found"})

        parts = path.removeprefix("/api/agents/").split("/")
        agent_key = parts[0]
        if agent_key not in self.agents:
            return httpx.Response(404, json={"detail": "Agent not found"})

        if len(parts) == 1 and method == "GET":
            return httpx.Response(200, json=self.agents[agent_key])

        if len(parts) == 2 and parts[1] == "persona":
            if method == "GET":
                return httpx.Response(200, json=self.personas.get(agent_key))
            if method == "PUT":
                self.persona_writes += 1
                body = json.loads(request.content)
                cur = self.personas.get(agent_key)
                ver = (cur["version"] + 1) if cur else 1
                ts = self.tick().isoformat()
                rec = {
                    "id": cur["id"] if cur else str(uuid4()),
                    "agent_key": agent_key,
                    "kind": "persona",
                    "title": body["title"],
                    "markdown": body["markdown"],
                    "version": ver,
                    "created_at": cur["created_at"] if cur else ts,
                    "updated_at": ts,
                    "deleted_at": None,
                }
                self.personas[agent_key] = rec
                return httpx.Response(200, json=rec)

        # Primary resources + memories
        if len(parts) == 2 and parts[1] == "resources":
            if method == "GET":
                kinds = request.url.params.get_list("kinds")
                if not kinds and "kind" in params:
                    kinds = [params["kind"]]
                if "conversation" in kinds:
                    return httpx.Response(
                        200, json=list(self.primary_conversations.get(agent_key, []))
                    )
                if "memory" in kinds or not kinds:
                    slot = params.get("profile_slot")
                    q = params.get("q", "").strip().casefold()
                    rows = [
                        dict(m)
                        for m in self.memories.values()
                        if m["agent_key"] == agent_key
                        and m["deleted_at"] is None
                        and m["valid_until"] is None
                        and (slot is None or m.get("profile_slot") == slot)
                        and (not q or q in f"{m['title']} {m['markdown']}".casefold())
                    ]
                    offset = int(params.get("offset", "0"))
                    limit = int(params.get("limit", "100"))
                    return httpx.Response(200, json=rows[offset : offset + limit])
            if method == "POST":
                body = json.loads(request.content)
                mid = str(uuid4())
                ts = self.tick().isoformat()
                rec = {
                    "id": mid,
                    "agent_key": agent_key,
                    "kind": body.get("kind", "memory"),
                    "title": body["title"],
                    "markdown": body.get("markdown", ""),
                    "tags": body.get("tags", []),
                    "memory_type": body.get("memory_type", "fact"),
                    "profile_slot": body.get("profile_slot"),
                    "entities": body.get("entities", []),
                    "cues": body.get("cues", []),
                    "pinned": False,
                    "recall_count": 0,
                    "confidence": body.get("confidence", 0.85),
                    "valid_from": body.get("valid_from", ts),
                    "valid_until": None,
                    "source_conversation_id": body.get("source_conversation_id"),
                    "source_message_id": body.get("source_message_id"),
                    "version": 1,
                    "created_at": ts,
                    "updated_at": ts,
                    "deleted_at": None,
                }
                self.memories[mid] = rec
                return httpx.Response(201, json=rec)

        if len(parts) == 4 and parts[1] == "resources" and parts[3] == "memory-state":
            self.primary_memory_state_writes += 1
            return httpx.Response(404, json={"detail": "Primary resource not targeted"})

        if len(parts) == 3 and parts[1] == "resources" and method == "PUT":
            rid = parts[2]
            mem = self.memories.get(rid)
            if mem is None:
                return httpx.Response(404, json={"detail": "Memory not found"})
            body = json.loads(request.content)
            mem.update(
                {
                    "title": body.get("title", mem["title"]),
                    "markdown": body.get("markdown", mem["markdown"]),
                    "tags": body.get("tags", mem["tags"]),
                    "memory_type": body.get("memory_type", mem["memory_type"]),
                    "profile_slot": body.get("profile_slot", mem["profile_slot"]),
                    "entities": body.get("entities", mem["entities"]),
                    "cues": body.get("cues", mem["cues"]),
                    "version": mem["version"] + 1,
                    "updated_at": self.tick().isoformat(),
                }
            )
            return httpx.Response(200, json=dict(mem))

        if len(parts) == 3 and parts[1] == "memories" and parts[2] == "recall":
            body = json.loads(request.content)
            query = (
                f"{body.get('query', '')} {body.get('recent_context', '')}".casefold()
            )
            excluded = set(body.get("exclude_ids") or [])
            hits = []
            for mem in self.memories.values():
                if (
                    mem["agent_key"] != agent_key
                    or mem["deleted_at"] is not None
                    or mem["valid_until"] is not None
                    or mem["id"] in excluded
                ):
                    continue
                hay = " ".join(
                    [mem["title"], mem["markdown"], *mem["entities"], *mem["cues"]]
                ).casefold()
                if any(
                    tok in hay for tok in query.split() if len(tok.strip("?.!,")) >= 3
                ):
                    hits.append(
                        {
                            "memory": dict(mem),
                            "score": 0.12,
                            "match_reasons": ["lexical"],
                        }
                    )
            return httpx.Response(200, json={"hits": hits[: body.get("limit", 10)]})

        if len(parts) == 4 and parts[1] == "memories" and parts[3] == "supersede":
            rid = parts[2]
            mem = self.memories.get(rid)
            if mem is None:
                return httpx.Response(404, json={"detail": "Memory not found"})
            body = json.loads(request.content)
            mem["valid_until"] = body.get("valid_until") or self.tick().isoformat()
            mem["version"] += 1
            rep = body.get("replacement")
            if isinstance(rep, dict):
                new_id = str(uuid4())
                ts = self.tick().isoformat()
                new_rec = {
                    "id": new_id,
                    "agent_key": agent_key,
                    "kind": "memory",
                    "title": rep["title"],
                    "markdown": rep["markdown"],
                    "tags": rep.get("tags", []),
                    "memory_type": rep.get("memory_type", "fact"),
                    "profile_slot": rep.get("profile_slot"),
                    "entities": rep.get("entities", []),
                    "cues": rep.get("cues", []),
                    "pinned": rep.get("pinned", False),
                    "recall_count": 0,
                    "confidence": rep.get("confidence", 0.85),
                    "valid_from": rep.get("valid_from", ts),
                    "valid_until": None,
                    "supersedes_id": rid,
                    "version": 1,
                    "created_at": ts,
                    "updated_at": ts,
                    "deleted_at": None,
                }
                mem["superseded_by_id"] = new_id
                self.memories[new_id] = new_rec
            return httpx.Response(200, json=dict(mem))

        if len(parts) == 2 and parts[1] == "memory-observations":
            if method == "GET":
                rows = [
                    dict(o) for o in self.observations if o["agent_key"] == agent_key
                ]
                return httpx.Response(200, json=rows)
            if method == "POST":
                body = json.loads(request.content)
                rec = {
                    "id": str(uuid4()),
                    "agent_key": agent_key,
                    "observed_date": body["observed_date"],
                    "content": body["content"],
                    "entities": body.get("entities", []),
                    "importance": body.get("importance", 0.65),
                    "compacted": False,
                    "conversation_id": body.get("conversation_id"),
                    "source_through_message_id": body.get("source_through_message_id"),
                    "created_at": self.tick().isoformat(),
                }
                self.observations.append(rec)
                return httpx.Response(201, json=rec)

        # Assets
        if len(parts) == 3 and parts[1] == "assets" and method == "GET":
            entry = self.assets.get(parts[2])
            if entry is None or entry[0]["agent_key"] != agent_key:
                return httpx.Response(404, json={"detail": "Asset not found"})
            return httpx.Response(200, json=dict(entry[0]))
        if (
            len(parts) == 4
            and parts[1] == "assets"
            and parts[3] == "content"
            and method == "GET"
        ):
            entry = self.assets.get(parts[2])
            if entry is None or entry[0]["agent_key"] != agent_key:
                return httpx.Response(404, json={"detail": "Asset not found"})
            return httpx.Response(200, content=entry[1])

        # Regular Chats
        if len(parts) == 2 and parts[1] == "regular-chats":
            if method == "GET":
                matched = [
                    dict(t)
                    for t in self.threads.values()
                    if t["agent_key"] == agent_key
                ]
                matched.sort(key=lambda t: (t["updated_at"], t["id"]), reverse=True)
                limit = int(params.get("limit", "50"))
                return httpx.Response(
                    200,
                    json={
                        "items": matched[:limit],
                        "total": len(matched),
                        "has_more": len(matched) > limit,
                        "next_cursor": None,
                    },
                )
            if method == "POST":
                body = json.loads(request.content)
                created_at = body.get("created_at") or self.tick().isoformat()
                updated_at = body.get("updated_at") or created_at
                tid = body.get("id") or str(uuid4())
                thread = {
                    "id": tid,
                    "agent_key": agent_key,
                    "conversation_scope": "regular_chat",
                    "title": body.get("title", DEFAULT_REGULAR_CHAT_TITLE),
                    "external_source": body.get("external_source"),
                    "external_id": body.get("external_id"),
                    "memory_cursor": None,
                    "memory_cursor_seq": 0,
                    "message_count": 0,
                    "last_message_at": None,
                    "version": 1,
                    "created_at": created_at,
                    "updated_at": updated_at,
                }
                self.threads[tid] = thread
                self.messages[tid] = []
                return httpx.Response(201, json=dict(thread))

        if len(parts) >= 3 and parts[1] == "regular-chats":
            tid = parts[2]
            thread = self.threads.get(tid)
            if thread is None or thread["agent_key"] != agent_key:
                return httpx.Response(404, json={"detail": "Thread not found"})
            if len(parts) == 3:
                if method == "GET":
                    return httpx.Response(200, json=dict(thread))
                if method == "PUT":
                    body = json.loads(request.content)
                    expected = body.get("expected_version")
                    if expected is not None and thread["version"] != expected:
                        return httpx.Response(409, json={"detail": "Version conflict"})
                    thread["title"] = body["title"]
                    thread["version"] += 1
                    if not body.get("preserve_updated_at", False):
                        thread["updated_at"] = self.tick().isoformat()
                    return httpx.Response(200, json=dict(thread))
                if method == "DELETE":
                    del self.threads[tid]
                    self.messages.pop(tid, None)
                    return httpx.Response(204)

            if len(parts) == 4 and parts[3] == "messages":
                if method == "GET":
                    rows = list(self.messages.get(tid, []))
                    limit = int(params.get("limit", "100"))
                    after_seq = (
                        int(params["after_seq"]) if "after_seq" in params else None
                    )
                    if after_seq is not None:
                        filtered = [m for m in rows if m["seq"] > after_seq]
                        has_more = len(filtered) > limit
                        page_msgs = filtered[:limit]
                        next_after = (
                            page_msgs[-1]["seq"] if has_more and page_msgs else None
                        )
                    else:
                        has_more = len(rows) > limit
                        page_msgs = rows[-limit:] if rows else []
                        next_after = None
                    return httpx.Response(
                        200,
                        json={
                            "thread": dict(thread),
                            "messages": page_msgs,
                            "total": len(rows),
                            "latest_seq": rows[-1]["seq"] if rows else 0,
                            "has_more": has_more,
                            "next_after_seq": next_after,
                            "next_before_seq": None,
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
                    updated, msg, created = outcome
                    return httpx.Response(
                        201 if created else 200,
                        json={
                            "thread": dict(updated),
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
                saved = []
                created_count = 0
                existing_count = 0
                for item in body["messages"]:
                    outcome = self._append_message_internal(
                        agent_key, thread, item, expected_version=None
                    )
                    if isinstance(outcome, httpx.Response):
                        return outcome
                    thread, msg, created = outcome
                    saved.append(msg)
                    if created:
                        created_count += 1
                    else:
                        existing_count += 1
                return httpx.Response(
                    201 if created_count else 200,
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
                    return httpx.Response(409, json={"detail": "Version conflict"})
                target_id = body["memory_cursor"]
                msg = next(
                    (m for m in self.messages.get(tid, []) if m["id"] == target_id),
                    None,
                )
                if msg is None or msg["seq"] < thread["memory_cursor_seq"]:
                    return httpx.Response(409, json={"detail": "Invalid memory cursor"})
                thread["memory_cursor"] = target_id
                thread["memory_cursor_seq"] = msg["seq"]
                return httpx.Response(200, json=dict(thread))

        return httpx.Response(404, json={"detail": f"Unhandled path {path}"})


class _CombinedTransport(httpx.AsyncBaseTransport):
    """Routes http://tsuchi.test -> FakeTsuchiBackend and http://kadan.test -> Kadan FastAPI ASGI."""

    def __init__(self, tsuchi: _FakeTsuchiBackend, kadan_app: Any):
        self._tsuchi = httpx.MockTransport(tsuchi)
        self._kadan = httpx.ASGITransport(app=kadan_app)
        self.kadan_requests: list[tuple[str, str]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "kadan.test":
            self.kadan_requests.append((request.method, request.url.path))
            return await self._kadan.handle_async_request(request)
        return await self._tsuchi.handle_async_request(request)


def _make_harness(
    tsuchi: _FakeTsuchiBackend,
    *,
    inference_state: InferenceState | None = None,
    decisions_state: InferenceState | None = None,
) -> tuple[LocalServices, Any, _CombinedTransport, httpx.AsyncClient]:
    settings = Settings(
        tsuchi_url="http://tsuchi.test",
        hikari_url="http://hikari.test",
        local_api_url=None,
        local_auth_token="test-local-token",
    )
    app = create_app(settings)
    transport = _CombinedTransport(tsuchi, app)
    http_client = httpx.AsyncClient(
        transport=transport,
        headers={"X-Kadan-Local-Token": "test-local-token"},
    )
    services = LocalServices(http_client, settings)
    ready = inference_state or InferenceState(
        state="ready",
        model_id="inkling-2-mini-iq4-nl",
        context_limit=65536,
        message="Ready",
    )
    dec_ready = decisions_state or InferenceState(
        state="ready",
        model_id="qwen3.5-2b-q4-k-m",
        message="Ready",
    )
    services.inference_status = AsyncMock(return_value=ready)  # type: ignore[method-assign]
    services.decisions_status = AsyncMock(return_value=dec_ready)  # type: ignore[method-assign]
    app.state.services = services
    return services, app, transport, http_client


# ── URL Resolution & Prompt Construction Tests ───────────────────────────────


def test_resolve_kadan_api_url_handles_local_combined_and_explicit_urls():
    s1 = SimpleNamespace(
        settings=Settings(
            tsuchi_url="http://127.0.0.1:8000/tsuchi",
            local_api_url="http://127.0.0.1:8000",
        )
    )
    assert resolve_kadan_api_url(s1) == "http://127.0.0.1:8000/kadan"  # type: ignore[arg-type]
    assert (
        resolve_kadan_api_url(s1, explicit_url="http://kadan.test/")  # type: ignore[arg-type]
        == "http://kadan.test"
    )

    s2 = SimpleNamespace(
        settings=Settings(
            tsuchi_url="http://127.0.0.1:8000/tsuchi",
            local_api_url=None,
        )
    )
    assert resolve_kadan_api_url(s2) == "http://127.0.0.1:8000/kadan"  # type: ignore[arg-type]

    s3 = SimpleNamespace(
        settings=Settings(
            tsuchi_url="http://127.0.0.1:8620",
            local_api_url=None,
            kadan_server_url=None,
        )
    )
    assert resolve_kadan_api_url(s3) is None  # type: ignore[arg-type]


def test_neutral_prompt_excludes_persona_and_primary_chat_while_including_memory_v2():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        tsuchi.add_memory(
            "kadan",
            "User Name",
            "Andrew works on the Kadan desktop app.",
            memory_type="identity",
            profile_slot="identity",
            entities=["Andrew", "Kadan"],
        )
        tsuchi.add_memory(
            "kadan",
            "Editor Preference",
            "Prefers concise Rust and Python examples.",
            memory_type="preference",
            profile_slot="preferences",
            entities=["Rust", "Python"],
        )
        tsuchi.add_memory(
            "kadan",
            "Kyoto Flight Note",
            "Booked a direct flight to Kyoto for November.",
            memory_type="fact",
            profile_slot=None,
            entities=["Kyoto"],
            cues=["japan trip", "direct flight"],
        )
        tsuchi.add_observation(
            "kadan",
            "2026-12-05",
            "Migrated local build pipeline to MacBook Air.",
            entities=["MacBook Air"],
        )
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            now = datetime.now(UTC)
            tid = uuid4()
            m1 = RegularChatMessage(
                id=uuid4(),
                thread_id=tid,
                agent_key="kadan",
                seq=1,
                role="user",
                content="Help me plan my Kyoto itinerary.",
                created_at=now,
            )
            prompt = await build_regular_chat_prompt(
                services,
                "kadan",
                [m1],
                trigger_message_id=m1.id,
                context_limit=65536,
            )

            assert isinstance(prompt[0], SystemMessage)
            system_text = str(prompt[0].content)
            assert REGULAR_CHAT_SYSTEM_PROMPT in system_text
            # Working Profile + Episodic Timeline + Hybrid Archival Recall included:
            assert "Andrew works on the Kadan desktop app." in system_text
            assert "Prefers concise Rust and Python examples." in system_text
            assert "Migrated local build pipeline to MacBook Air." in system_text
            assert "Kyoto Flight Note" in system_text
            assert "Booked a direct flight to Kyoto" in system_text

            # Strictly ZERO persona, character voice, pet mood, or primary chat leakage:
            for forbidden in (
                "Captain Sparkles",
                "Ahoy matey",
                "pirate fox",
                "sparkly ears",
                "SECRET_PRIMARY_CHAT_TRANSCRIPT",
                "SECRET_PRIMARY_COMPACTION_SUMMARY",
                "send_message",
            ):
                assert forbidden not in system_text

            assert isinstance(prompt[1], HumanMessage)
            assert prompt[1].content == "Help me plan my Kyoto itinerary."

            # Audit Tsuchi requests: NEVER fetched persona, agent profile, or primary conversations
            for _, path, params in tsuchi.requests:
                assert "/persona" not in path
                assert path != "/api/agents/kadan"
                if path.endswith("/resources"):
                    assert params.get("kind") != "conversation"
                    assert "conversation" not in str(params.get("kinds", ""))
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


def test_prompt_includes_multimodal_user_images_and_enforces_context_limit():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        asset_id, _ = tsuchi.add_image_asset("kadan")
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            now = datetime.now(UTC)
            tid = uuid4()
            older = RegularChatMessage(
                id=uuid4(),
                thread_id=tid,
                agent_key="kadan",
                seq=1,
                role="user",
                content="Older context " + ("x" * 2000),
                created_at=now,
            )
            older_reply = RegularChatMessage(
                id=uuid4(),
                thread_id=tid,
                agent_key="kadan",
                seq=2,
                role="assistant",
                content="Older reply " + ("y" * 2000),
                created_at=now + timedelta(seconds=1),
            )
            trigger = RegularChatMessage(
                id=uuid4(),
                thread_id=tid,
                agent_key="kadan",
                seq=3,
                role="user",
                content="What does this diagram show?",
                attachment_ids=[asset_id],
                created_at=now + timedelta(seconds=2),
            )

            prompt = await build_regular_chat_prompt(
                services,
                "kadan",
                [older, older_reply, trigger],
                trigger_message_id=trigger.id,
                context_limit=65536,
            )
            assert isinstance(prompt[-1], HumanMessage)
            assert isinstance(prompt[-1].content, list)
            assert prompt[-1].content[0] == {
                "type": "text",
                "text": "What does this diagram show?",
            }
            assert prompt[-1].content[1]["type"] == "image_url"
            assert (
                prompt[-1]
                .content[1]["image_url"]["url"]
                .startswith("data:image/png;base64,")
            )

            # Tight context limit rejects oversized triggering message without silent truncation
            huge = RegularChatMessage(
                id=uuid4(),
                thread_id=tid,
                agent_key="kadan",
                seq=4,
                role="user",
                content="z" * 100_000,
                created_at=now + timedelta(seconds=3),
            )
            with pytest.raises(ServiceError) as exc:
                await build_regular_chat_prompt(
                    services,
                    "kadan",
                    [huge],
                    trigger_message_id=huge.id,
                    context_limit=None,
                )
            assert exc.value.status == 422
            assert exc.value.code == "context_limit_exceeded"
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


# ── Auto-Titling Tests ───────────────────────────────────────────────────────


def test_clean_generated_title_and_fallback_on_llm_error():
    assert (
        clean_generated_title('  Title: "Python Asyncio Basics."  ')
        == "Python Asyncio Basics"
    )
    assert (
        clean_generated_title("## Kyoto Travel Plan\nExtra explanation")
        == "Kyoto Travel Plan"
    )
    assert (
        clean_generated_title(
            DEFAULT_REGULAR_CHAT_TITLE, fallback_source="How to tune Postgres"
        )
        == "How to tune Postgres"
    )
    assert len(clean_generated_title("A" * 100)) == 60

    async def scenario() -> None:
        failing_inf = SimpleNamespace(
            complete_text=AsyncMock(
                side_effect=ServiceError("Hikari offline", 503, "inference_unavailable")
            )
        )
        title = await generate_thread_title(
            failing_inf,  # type: ignore[arg-type]
            user_content="Compare SQLite WAL mode vs rollback journal",
            assistant_content="WAL mode allows concurrent readers...",
            model_id="inkling-2-mini-iq4-nl",
        )
        assert title == "Compare SQLite WAL mode vs rollback journal"

    asyncio.run(scenario())


def test_runner_completion_never_overwrites_manual_thread_title():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            fake_inf = SimpleNamespace(
                complete_text=AsyncMock(return_value="WAL separates writes from reads.")
            )
            runner = RegularChatRunner(
                services,
                uuid4(),
                agent_keys=lambda: ("kadan",),
                inference=fake_inf,  # type: ignore[arg-type]
                kadan_api_url="http://kadan.test",
                cancel_poll_seconds=0.05,
            )

            custom = await services.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title="My Custom Title")
            )
            m_resp = await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{custom.thread.id}/messages",
                json={"content": "Explain SQLite WAL mode"},
            )
            assert m_resp.status_code == 201
            claimed = await runner.poll_once(wait_seconds=0.0)
            assert claimed is not None
            assert claimed.auto_title is False
            await asyncio.gather(*list(runner._active_tasks.values()))

            # Only the reply call ran — no title-generation inference call.
            assert fake_inf.complete_text.await_count == 1
            reloaded = await services.regular_chat.get_thread("kadan", custom.thread.id)
            assert reloaded.title == "My Custom Title"
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


def test_auto_title_if_default_preserves_updated_at_retries_conflict_and_skips_manual():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            # 1. Default-titled thread: renames with preserve_updated_at=True.
            created = await services.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title=DEFAULT_REGULAR_CHAT_TITLE)
            )
            initial_updated_at = created.thread.updated_at
            put_bodies: list[dict[str, Any]] = []
            real_json_request = services.json_request

            async def spy_json_request(service, method, path, **kwargs):
                if method == "PUT" and "/regular-chats/" in path:
                    put_bodies.append(dict(kwargs.get("json") or {}))
                return await real_json_request(service, method, path, **kwargs)

            services.json_request = spy_json_request  # type: ignore[method-assign]
            renamed = await services.regular_chat.auto_title_if_default(
                "kadan", created.thread.id, "  SQLite WAL Mode  "
            )
            assert renamed is not None
            assert renamed.title == "SQLite WAL Mode"
            assert renamed.updated_at == initial_updated_at
            assert put_bodies == [
                {
                    "title": "SQLite WAL Mode",
                    "expected_version": created.thread.version,
                    "preserve_updated_at": True,
                }
            ]

            # 2. Manually titled thread: skips rename without issuing PUT.
            put_bodies.clear()
            skipped = await services.regular_chat.auto_title_if_default(
                "kadan", created.thread.id, "Overwritten Title"
            )
            assert skipped is None
            assert put_bodies == []

            # 3a. Version-only conflict (409) retries with the incremented version,
            #     preserves updated_at, and saves the generated title.
            retried = await services.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title=DEFAULT_REGULAR_CHAT_TITLE)
            )
            retried_tid = str(retried.thread.id)
            retried_initial_updated_at = retried.thread.updated_at
            retry_put_bodies: list[dict[str, Any]] = []
            bumped = False

            async def bump_version_once(service, method, path, **kwargs):
                nonlocal bumped
                if method == "PUT" and path.endswith(retried_tid):
                    retry_put_bodies.append(dict(kwargs.get("json") or {}))
                    if not bumped:
                        bumped = True
                        tsuchi.threads[retried_tid]["version"] += 1
                return await real_json_request(service, method, path, **kwargs)

            services.json_request = bump_version_once  # type: ignore[method-assign]
            retitled = await services.regular_chat.auto_title_if_default(
                "kadan", retried.thread.id, "Retried Title"
            )
            assert retitled is not None
            assert retitled.title == "Retried Title"
            assert retitled.updated_at == retried_initial_updated_at
            assert retry_put_bodies == [
                {
                    "title": "Retried Title",
                    "expected_version": retried.thread.version,
                    "preserve_updated_at": True,
                },
                {
                    "title": "Retried Title",
                    "expected_version": retried.thread.version + 1,
                    "preserve_updated_at": True,
                },
            ]

            # 3b. Conflict where the concurrent edit set a manual title: rereads the
            #     thread after the 409 and aborts without issuing a second PUT.
            raced = await services.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title=DEFAULT_REGULAR_CHAT_TITLE)
            )
            raced_tid = str(raced.thread.id)
            conflict_injected = False
            raced_methods: list[str] = []

            async def conflict_once(service, method, path, **kwargs):
                nonlocal conflict_injected
                if path.endswith(raced_tid):
                    raced_methods.append(method)
                if (
                    not conflict_injected
                    and method == "PUT"
                    and path.endswith(raced_tid)
                ):
                    conflict_injected = True
                    tsuchi.threads[raced_tid]["version"] += 1
                    tsuchi.threads[raced_tid]["title"] = "User Manual Rename"
                return await real_json_request(service, method, path, **kwargs)

            services.json_request = conflict_once  # type: ignore[method-assign]
            aborted = await services.regular_chat.auto_title_if_default(
                "kadan", raced.thread.id, "Auto Title Lost Race"
            )
            assert aborted is None
            assert raced_methods == ["GET", "PUT", "GET"]
            reloaded = await services.regular_chat.get_thread("kadan", raced.thread.id)
            assert reloaded.title == "User Manual Rename"
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


# ── Streaming Turn Lifecycle, Failure & Cancellation Tests ───────────────────


def test_streaming_turn_lifecycle_claim_deltas_autotitle_complete_and_sse_replay():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        tsuchi.add_memory(
            "kadan",
            "User OS",
            "Runs Arch Linux on desktop.",
            memory_type="fact",
            profile_slot="projects",
            entities=["Arch Linux"],
        )
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            preempt_flags = {
                "memory_queue": False,
                "memory_dreamer": False,
                "heartbeat": False,
            }
            scheduled_threads: list[tuple[str, UUID]] = []
            services.memory_queue = SimpleNamespace(  # type: ignore[attr-defined]
                preempt=lambda: preempt_flags.__setitem__("memory_queue", True),
                schedule_regular_chat_thread=lambda k, tid: scheduled_threads.append(
                    (k, tid)
                ),
            )
            services.memory_dreamer = SimpleNamespace(  # type: ignore[attr-defined]
                preempt=lambda: preempt_flags.__setitem__("memory_dreamer", True),
            )
            services.heartbeat = SimpleNamespace(  # type: ignore[attr-defined]
                preempt=lambda: preempt_flags.__setitem__("heartbeat", True),
            )

            seen_prompts: list[list[Any]] = []

            async def fake_complete_text(
                messages, model_id, conversation_key=None, **kwargs
            ):
                seen_prompts.append(messages)
                if conversation_key is None:
                    return '"Arch Package Tips."'
                on_delta = kwargs.get("on_text_delta")
                assert kwargs.get("priority") == "interactive"
                assert conversation_key.startswith("kadan:regular-chat:kadan:")
                for chunk in ("Use pacman -Syu ", "to update Arch cleanly."):
                    if on_delta is not None:
                        await on_delta(chunk)
                return "Use pacman -Syu to update Arch cleanly."

            fake_inf = SimpleNamespace(
                complete_text=AsyncMock(side_effect=fake_complete_text)
            )
            runner = RegularChatRunner(
                services,
                uuid4(),
                agent_keys=lambda: ("kadan",),
                inference=fake_inf,  # type: ignore[arg-type]
                kadan_api_url="http://kadan.test",
                cancel_poll_seconds=0.05,
            )

            # Create untitled thread & post first user message via Kadan HTTP API
            t_resp = await http_client.post(
                "http://kadan.test/api/agents/kadan/chats", json={}
            )
            assert t_resp.status_code == 201
            thread_id = UUID(t_resp.json()["id"])

            m_resp = await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{thread_id}/messages",
                json={"content": "How do I update packages on my Linux machine?"},
            )
            assert m_resp.status_code == 201
            turn_id = UUID(m_resp.json()["turn"]["id"])

            claimed = await runner.poll_once(wait_seconds=0.0)
            assert claimed is not None
            assert claimed.id == turn_id
            assert claimed.auto_title is True
            await asyncio.gather(*list(runner._active_tasks.values()))

            # Background workers were preempted & post-turn memory learning was triggered
            assert all(preempt_flags.values())
            assert scheduled_threads == [("kadan", thread_id)]

            # Verify neutral prompt included Arch Linux memory and ZERO persona
            reply_prompt = seen_prompts[0]
            sys_text = str(reply_prompt[0].content)
            assert "Runs Arch Linux on desktop." in sys_text
            assert "Captain Sparkles" not in sys_text
            assert "Ahoy matey" not in sys_text

            # Verify SSE replay has full ordered lifecycle
            sse_resp = await http_client.get(
                f"http://kadan.test/api/agents/kadan/chats/{thread_id}/events",
                params={"turn_id": str(turn_id)},
            )
            assert sse_resp.status_code == 200
            events = _parse_sse(sse_resp.text)
            assert [name for _, name, _ in events] == [
                "message_saved",
                "turn_started",
                "delta",
                "delta",
                "title_updated",
                "turn_completed",
            ]
            assert events[2][2]["delta"] == "Use pacman -Syu "
            assert events[3][2]["delta"] == "to update Arch cleanly."
            assert events[4][2]["title"] == "Arch Package Tips"
            assert (
                events[5][2]["message"]["content"]
                == "Use pacman -Syu to update Arch cleanly."
            )
            assert events[5][2]["thread"]["title"] == "Arch Package Tips"
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


def test_turn_failure_reports_plain_language_error_when_model_required_or_inference_fails():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        not_ready = InferenceState(
            state="model_required",
            model_id="inkling-2-mini-iq4-nl",
            message="Download Chat & thinking in Settings › AI models before chatting.",
        )
        services, app, _, http_client = _make_harness(tsuchi, inference_state=not_ready)
        try:
            runner = RegularChatRunner(
                services,
                uuid4(),
                agent_keys=lambda: ("kadan",),
                inference=SimpleNamespace(complete_text=AsyncMock()),  # type: ignore[arg-type]
                kadan_api_url="http://kadan.test",
            )
            t_resp = await http_client.post(
                "http://kadan.test/api/agents/kadan/chats", json={"title": "Setup"}
            )
            tid = UUID(t_resp.json()["id"])

            # 1. Model not downloaded -> fails cleanly with model_required
            await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{tid}/messages",
                json={"content": "Hello"},
            )
            turn1 = await runner.claim_next(wait_seconds=0.0)
            assert turn1 is not None
            await runner.run_turn(turn1)

            t1_state = (
                await http_client.get(
                    f"http://kadan.test/api/agents/kadan/chats/{tid}/turns/{turn1.id}"
                )
            ).json()
            assert t1_state["status"] == "failed"
            assert t1_state["error_code"] == "model_required"
            assert "AI models" in t1_state["error"]

            # 2. Model ready but Hikari disconnects -> fails cleanly with inference_unavailable
            services.inference_status = AsyncMock(  # type: ignore[method-assign]
                return_value=InferenceState(
                    state="ready",
                    model_id="inkling-2-mini-iq4-nl",
                    context_limit=65536,
                    message="Ready",
                )
            )
            runner.inference = SimpleNamespace(  # type: ignore[assignment]
                complete_text=AsyncMock(
                    side_effect=ServiceError(
                        "Hikari disconnected during the chat reply.",
                        503,
                        "inference_unavailable",
                    )
                )
            )
            await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{tid}/messages",
                json={"content": "Try again"},
            )
            turn2 = await runner.claim_next(wait_seconds=0.0)
            assert turn2 is not None
            await runner.run_turn(turn2)

            t2_state = (
                await http_client.get(
                    f"http://kadan.test/api/agents/kadan/chats/{tid}/turns/{turn2.id}"
                )
            ).json()
            assert t2_state["status"] == "failed"
            assert t2_state["error_code"] == "inference_unavailable"
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


def test_turn_cancellation_mid_stream_and_during_prefill_aborts_inference_cleanly():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            t_resp = await http_client.post(
                "http://kadan.test/api/agents/kadan/chats",
                json={"title": "Cancel Test"},
            )
            tid = UUID(t_resp.json()["id"])

            # Case A: Cancel mid-stream -> 409 on delta aborts immediately, no assistant message saved
            first_delta_sent = asyncio.Event()
            proceed_second_delta = asyncio.Event()
            aborted_mid_stream = False

            async def streaming_cancel_inf(messages, model_id, **kwargs):
                nonlocal aborted_mid_stream
                on_delta = kwargs["on_text_delta"]
                await on_delta("Partial ")
                first_delta_sent.set()
                await proceed_second_delta.wait()
                try:
                    await on_delta("should abort")
                except Exception:
                    aborted_mid_stream = True
                    raise
                return "Partial should abort"

            runner = RegularChatRunner(
                services,
                uuid4(),
                agent_keys=lambda: ("kadan",),
                inference=SimpleNamespace(complete_text=streaming_cancel_inf),  # type: ignore[arg-type]
                kadan_api_url="http://kadan.test",
                cancel_poll_seconds=10.0,
            )
            await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{tid}/messages",
                json={"content": "Long essay please"},
            )
            turn1 = await runner.claim_next(wait_seconds=0.0)
            assert turn1 is not None
            run_task = asyncio.create_task(runner.run_turn(turn1))
            await first_delta_sent.wait()
            cancel_resp = await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{tid}/turns/{turn1.id}/cancel"
            )
            assert cancel_resp.status_code == 200
            proceed_second_delta.set()
            result = await run_task
            assert result is None
            assert aborted_mid_stream is True
            detail = (
                await http_client.get(f"http://kadan.test/api/agents/kadan/chats/{tid}")
            ).json()
            assert [m["role"] for m in detail["messages"]] == ["user"]

            # Case B: Cancel during prefill (before any token delta) -> watcher aborts inference task
            prefill_started = asyncio.Event()
            prefill_cancelled = False

            async def prefill_inf(messages, model_id, **kwargs):
                nonlocal prefill_cancelled
                prefill_started.set()
                try:
                    await asyncio.sleep(30.0)
                except asyncio.CancelledError:
                    prefill_cancelled = True
                    raise
                return "never"

            runner2 = RegularChatRunner(
                services,
                uuid4(),
                agent_keys=lambda: ("kadan",),
                inference=SimpleNamespace(complete_text=prefill_inf),  # type: ignore[arg-type]
                kadan_api_url="http://kadan.test",
                cancel_poll_seconds=0.02,
            )
            await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{tid}/messages",
                json={"content": "Think really hard"},
            )
            turn2 = await runner2.claim_next(wait_seconds=0.0)
            assert turn2 is not None
            run_task2 = asyncio.create_task(runner2.run_turn(turn2))
            await prefill_started.wait()
            await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{tid}/turns/{turn2.id}/cancel"
            )
            result2 = await asyncio.wait_for(run_task2, timeout=2.0)
            assert result2 is None
            assert prefill_cancelled is True
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


def test_claim_respects_agent_key_assignment_and_concurrency_cap():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            t_resp = await http_client.post(
                "http://kadan.test/api/agents/kadan/chats", json={"title": "Queue"}
            )
            tid = UUID(t_resp.json()["id"])
            await http_client.post(
                f"http://kadan.test/api/agents/kadan/chats/{tid}/messages",
                json={"content": "Ping"},
            )

            # Empty assignment provider must NOT claim turns for unassigned agents
            unassigned = RegularChatRunner(
                services,
                uuid4(),
                agent_keys=lambda: (),
                inference=SimpleNamespace(complete_text=AsyncMock()),  # type: ignore[arg-type]
                kadan_api_url="http://kadan.test",
            )
            assert await unassigned.claim_next(wait_seconds=0.0) is None

            # Wrong agent assignment must NOT claim kadan's turn
            other = RegularChatRunner(
                services,
                uuid4(),
                agent_keys=lambda: ("ember",),
                inference=SimpleNamespace(complete_text=AsyncMock()),  # type: ignore[arg-type]
                kadan_api_url="http://kadan.test",
            )
            assert await other.claim_next(wait_seconds=0.0) is None

            # Matching agent claims cleanly
            matched = RegularChatRunner(
                services,
                uuid4(),
                agent_keys=lambda: ("kadan",),
                inference=SimpleNamespace(complete_text=AsyncMock()),  # type: ignore[arg-type]
                kadan_api_url="http://kadan.test",
            )
            claimed = await matched.claim_next(wait_seconds=0.0)
            assert claimed is not None
            assert claimed.agent_key == "kadan"
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


# ── Cognitive Memory v2 Learning Bridge Tests ────────────────────────────────


def test_learn_from_regular_chat_thread_distills_memory_v2_and_advances_cursor_via_kadan_api():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        services, app, transport, http_client = _make_harness(tsuchi)
        try:
            created = await services.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title="Rust Migration")
            )
            tid = created.thread.id
            await services.regular_chat.append_message(
                "kadan",
                tid,
                RegularChatMessageInput(
                    role="user",
                    content="I switched my home lab from Ubuntu to Arch Linux and prefer concise answers.",
                ),
            )
            m2 = await services.regular_chat.append_message(
                "kadan",
                tid,
                RegularChatMessageInput(
                    role="assistant",
                    content="Got it! Arch Linux on your home lab is a clean choice.",
                ),
            )

            seen_decision_questions: list[list[dict[str, Any]]] = []

            async def fake_decisions(state: str, questions):
                seen_decision_questions.append(list(questions))
                return {"should_save_memory": 0.92, "should_record_episode": 0.85}

            extraction_json = json.dumps(
                {
                    "episode": "2026-12-07: User migrated home lab from Ubuntu to Arch Linux.",
                    "episode_entities": ["Arch Linux", "Ubuntu"],
                    "episode_importance": 0.75,
                    # Even if an LLM spuriously emits persona_markdown, Regular Chat MUST ignore it!
                    "persona_markdown": "# Hijacked Persona",
                    "candidates": [
                        {
                            "kind": "fact",
                            "memory_type": "project",
                            "profile_slot": "projects",
                            "title": "Home Lab OS",
                            "markdown": "Runs Arch Linux on the home lab after switching from Ubuntu.",
                            "entities": ["Arch Linux", "Ubuntu"],
                            "cues": ["home lab", "linux server", "operating system"],
                            "tags": ["homelab"],
                        },
                        {
                            "kind": "fact",
                            "memory_type": "preference",
                            "profile_slot": "preferences",
                            "title": "Answer Style",
                            "markdown": "Prefers concise, direct answers.",
                            "entities": ["Communication"],
                            "cues": ["response style", "concise replies"],
                            "tags": ["style"],
                        },
                    ],
                }
            )
            fake_inf = SimpleNamespace(
                evaluate_decisions=AsyncMock(side_effect=fake_decisions),
                complete_text=AsyncMock(return_value=extraction_json),
            )
            queue = MemoryQueue(services, inference=fake_inf)  # type: ignore[arg-type]

            result = await learn_from_regular_chat_thread(
                services,
                "kadan",
                tid,
                memory_queue=queue,
                kadan_api_url="http://kadan.test",
            )
            assert result.slices_processed == 1
            assert result.messages_processed == 2
            assert result.memories_applied == 2
            assert result.episodes_recorded == 1
            assert result.memory_cursor == m2.message.id
            assert result.memory_cursor_seq == 2
            assert result.has_more is False

            # Decision gate NEVER included persona question
            assert len(seen_decision_questions) == 1
            keys = [q["key"] for q in seen_decision_questions[0]]
            assert keys == ["should_save_memory", "should_record_episode"]
            assert "should_update_persona" not in keys

            # Cursor updated through Kadan API PUT /api/agents/kadan/chats/{tid}/memory-cursor
            assert (
                "PUT",
                f"/api/agents/kadan/chats/{tid}/memory-cursor",
            ) in transport.kadan_requests

            # Memories & episodic observation stored in Cognitive Memory v2
            titles = {m["title"] for m in tsuchi.memories.values()}
            assert {"Home Lab OS", "Answer Style"} <= titles
            assert any("Arch Linux" in obs["content"] for obs in tsuchi.observations)

            # Strict isolation: ZERO persona or primary chat touches!
            assert tsuchi.persona_writes == 0
            assert tsuchi.primary_memory_state_writes == 0
            assert "Captain Sparkles" in tsuchi.personas["kadan"]["markdown"]
            assert all("/persona" not in path for _, path, _ in tsuchi.requests)

            # Idempotent re-run when caught up performs zero LLM calls
            fake_inf.evaluate_decisions.reset_mock()
            fake_inf.complete_text.reset_mock()
            again = await learn_from_regular_chat_thread(
                services,
                "kadan",
                tid,
                memory_queue=queue,
                kadan_api_url="http://kadan.test",
            )
            assert again.slices_processed == 0
            assert again.messages_processed == 0
            assert again.memory_cursor == m2.message.id
            assert again.memory_cursor_seq == 2
            assert fake_inf.evaluate_decisions.await_count == 0
            assert fake_inf.complete_text.await_count == 0

            # Appending a new message past cursor processes ONLY the new slice
            m3 = await services.regular_chat.append_message(
                "kadan",
                tid,
                RegularChatMessageInput(role="user", content="Thanks, that worked!"),
            )
            fake_inf.evaluate_decisions = AsyncMock(
                return_value={"should_save_memory": 0.05, "should_record_episode": 0.05}
            )
            third = await learn_from_regular_chat_thread(
                services,
                "kadan",
                tid,
                memory_queue=queue,
                kadan_api_url="http://kadan.test",
            )
            assert third.slices_processed == 1
            assert third.messages_processed == 1
            assert third.memories_applied == 0
            assert third.memory_cursor == m3.message.id
            assert third.memory_cursor_seq == 3
            # Decision gate NO skipped extraction LLM call
            assert fake_inf.complete_text.await_count == 0
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


def test_learn_from_regular_chat_thread_supports_multi_slice_chatgpt_import_and_auto_halving():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            # 1. Simulate a 16-message imported ChatGPT thread (#773 reuse)
            imported = await services.regular_chat.create_thread(
                "kadan",
                RegularChatThreadCreate(
                    title="Imported ChatGPT Thread",
                    external_source="chatgpt",
                    external_id="conv-chatgpt-001",
                ),
            )
            tid = imported.thread.id
            batch_msgs = [
                RegularChatMessageInput(
                    role="user" if i % 2 == 0 else "assistant",
                    content=f"Imported message #{i + 1}: building Kadan regular chat.",
                    external_id=f"chatgpt-msg-{i + 1}",
                )
                for i in range(16)
            ]
            imp_result = await services.regular_chat.import_messages(
                "kadan", tid, RegularChatMessageImportRequest(messages=batch_msgs)
            )
            assert imp_result.created_count == 16

            fake_inf = SimpleNamespace(
                evaluate_decisions=AsyncMock(
                    return_value={
                        "should_save_memory": 0.9,
                        "should_record_episode": 0.2,
                    }
                ),
                complete_text=AsyncMock(
                    return_value=json.dumps(
                        {
                            "episode": None,
                            "episode_entities": [],
                            "candidates": [],
                        }
                    )
                ),
            )
            queue = MemoryQueue(services, inference=fake_inf)  # type: ignore[arg-type]

            # Drains all 16 messages across 2 slices (MAX_SLICE_MESSAGES = 12 -> 12 + 4)
            drained = await learn_from_regular_chat_thread(
                services,
                "kadan",
                tid,
                memory_queue=queue,
                kadan_api_url=None,  # Exercises direct in-process fallback too!
            )
            assert drained.slices_processed == 2
            assert drained.messages_processed == 16
            assert drained.memory_cursor == imp_result.messages[-1].id
            assert drained.memory_cursor_seq == 16
            assert drained.has_more is False

            # 2. Auto-halving on dense slice extraction error advances cursor safely to midpoint
            t2 = await services.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title="Dense Thread")
            )
            dense_msgs = [
                RegularChatMessageInput(
                    role="user" if i % 2 == 0 else "assistant",
                    content=f"Turn {i}: detailing Kadan hardware and MacBook setup.",
                )
                for i in range(6)
            ]
            dense_imp = await services.regular_chat.import_messages(
                "kadan",
                t2.thread.id,
                RegularChatMessageImportRequest(messages=dense_msgs),
            )

            calls = 0

            async def flaky_extract(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise ValueError("Truncated JSON")
                return json.dumps(
                    {
                        "episode": "2026-12-07: Discussed MacBook hardware.",
                        "episode_entities": ["MacBook"],
                        "candidates": [
                            {
                                "kind": "fact",
                                "memory_type": "project",
                                "profile_slot": "projects",
                                "title": "MacBook Hardware",
                                "markdown": "Uses MacBook for Kadan builds.",
                                "entities": ["MacBook", "Kadan"],
                                "cues": ["macbook build", "development laptop"],
                            }
                        ],
                    }
                )

            flaky_inf = SimpleNamespace(
                evaluate_decisions=AsyncMock(
                    return_value={
                        "should_save_memory": 0.9,
                        "should_record_episode": 0.8,
                    }
                ),
                complete_text=AsyncMock(side_effect=flaky_extract),
            )
            queue2 = MemoryQueue(services, inference=flaky_inf)  # type: ignore[arg-type]

            halved = await learn_from_regular_chat_thread(
                services,
                "kadan",
                t2.thread.id,
                memory_queue=queue2,
                kadan_api_url="http://kadan.test",
                max_slices=1,
            )
            assert halved.slices_processed == 1
            assert halved.messages_processed == 3
            assert halved.memory_cursor == dense_imp.messages[2].id
            assert halved.memory_cursor_seq == 3
            assert halved.has_more is True
            assert halved.memories_applied == 1
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


def test_memory_queue_and_dreamer_integrate_regular_chat_threads_and_active_turns():
    async def scenario() -> None:
        tsuchi = _FakeTsuchiBackend()
        # Keep primary conversation empty so only Regular Chat triggers learning
        tsuchi.primary_conversations["kadan"] = []
        services, app, _, http_client = _make_harness(tsuchi)
        try:
            created = await services.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title="Travel")
            )
            tid = created.thread.id
            msg_write = await services.regular_chat.append_message(
                "kadan",
                tid,
                RegularChatMessageInput(
                    role="user",
                    content="I prefer window seats on long-haul flights.",
                ),
            )
            msg_time = msg_write.message.created_at

            fake_inf = SimpleNamespace(
                evaluate_decisions=AsyncMock(
                    return_value={
                        "should_save_memory": 0.9,
                        "should_record_episode": 0.1,
                    }
                ),
                complete_text=AsyncMock(
                    return_value=json.dumps(
                        {
                            "episode": None,
                            "episode_entities": [],
                            "candidates": [
                                {
                                    "kind": "fact",
                                    "memory_type": "preference",
                                    "profile_slot": "preferences",
                                    "title": "Flight Seating",
                                    "markdown": "Prefers window seats on long-haul flights.",
                                    "entities": ["Flights"],
                                    "cues": ["flight booking", "airplane seat"],
                                }
                            ],
                        }
                    )
                ),
            )
            queue = MemoryQueue(
                services,
                agent_keys=lambda: ("kadan",),
                inference=fake_inf,  # type: ignore[arg-type]
                idle_delay=timedelta(seconds=25),
            )

            # 1. Active Regular Chat turn blocks both MemoryQueue and MemoryDreamer
            services.regular_chat_runner = SimpleNamespace(  # type: ignore[attr-defined]
                active_agent_keys=lambda: {"kadan"},
                kadan_api_url=lambda: "http://kadan.test",
            )
            assert await queue.poll_once(now=msg_time + timedelta(minutes=5)) == 0

            dreamer = MemoryDreamer(
                services,
                agent_keys=lambda: ("kadan",),
                inference=fake_inf,  # type: ignore[arg-type]
                idle_delay=timedelta(minutes=15),
            )
            dreamer.dream_agent = AsyncMock(return_value=True)  # type: ignore[method-assign]
            assert await dreamer.poll_once(now=msg_time + timedelta(hours=1)) == 0
            assert dreamer.dream_agent.await_count == 0

            # 2. Once idle, before idle_delay -> defers cleanly with _next_idle_wait
            services.regular_chat_runner = SimpleNamespace(  # type: ignore[attr-defined]
                active_agent_keys=lambda: set(),
                kadan_api_url=lambda: "http://kadan.test",
            )
            assert await queue.poll_once(now=msg_time + timedelta(seconds=5)) == 0
            assert queue._next_idle_wait is not None
            assert queue._next_idle_wait <= 20.5

            # Dreamer also defers when Regular Chat had activity within idle_delay
            assert await dreamer.poll_once(now=msg_time + timedelta(minutes=5)) == 0
            assert dreamer.dream_agent.await_count == 0

            # 3. Past idle_delay -> MemoryQueue distills Regular Chat thread & advances cursor!
            queue.schedule_regular_chat_thread("kadan", tid)
            processed = await queue.poll_once(now=msg_time + timedelta(seconds=30))
            assert processed == 1
            reloaded = await services.regular_chat.get_thread("kadan", tid)
            assert reloaded.memory_cursor == msg_write.message.id
            assert reloaded.memory_cursor_seq == 1
            assert any(m["title"] == "Flight Seating" for m in tsuchi.memories.values())
            assert tsuchi.persona_writes == 0

            # 4. Past dreamer idle_delay -> MemoryDreamer runs cleanly
            assert await dreamer.poll_once(now=msg_time + timedelta(minutes=20)) == 1
            assert dreamer.dream_agent.await_count == 1
        finally:
            await app.state.services.regular_chat_turns.close()
            await http_client.aclose()

    asyncio.run(scenario())


# ── Runner Service Wiring Test ───────────────────────────────────────────────


def test_runner_service_wires_and_closes_regular_chat_runner(monkeypatch):
    async def scenario() -> None:
        settings = Settings(
            tsuchi_url="http://tsuchi.test",
            hikari_url="http://hikari.test",
            local_api_url="http://kadan.test",
        )
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=[]))
        )
        try:
            owner = uuid4()
            services = RunnerServices(client, settings, owner)
            # Preserves LocalServices.regular_chat client AND adds regular_chat_runner
            assert hasattr(services, "regular_chat")
            assert isinstance(services.regular_chat_runner, RegularChatRunner)
            assert services.regular_chat_runner.owner == owner

            # Verify serve() starts, binds agent_keys provider, and closes regular_chat_runner
            started: list[bool] = []
            closed: list[bool] = []
            bound_provider: list[Any] = []

            orig_init = RunnerServices.__init__

            def patched_init(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                self.regular_chat_runner.start = lambda: started.append(True)  # type: ignore[method-assign]
                orig_set = self.regular_chat_runner.set_agent_keys_provider

                def spy_set(provider):
                    bound_provider.append(provider)
                    orig_set(provider)

                self.regular_chat_runner.set_agent_keys_provider = spy_set  # type: ignore[method-assign]

                async def spy_close():
                    closed.append(True)

                self.regular_chat_runner.close = spy_close  # type: ignore[method-assign]

            monkeypatch.setattr(RunnerServices, "__init__", patched_init)
            stop = asyncio.Event()
            stop.set()
            await serve(client, settings, RunnerSettings(_env_file=None), stop)
            assert started == [True]
            assert closed == [True]
            assert len(bound_provider) == 1
        finally:
            await client.aclose()

    asyncio.run(scenario())

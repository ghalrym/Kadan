"""Unit tests for the ChatGPT Import runner worker (zero inference runs)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from kadan.api.chatgpt_import import (
    LEDGER_LIBRARY_DIRECTORY,
    ChatGptZipStaging,
    encode_yjs_map_update,
)
from kadan.api.config import ServiceError, Settings
from kadan.api.pydantic_models.agent_runs import AgentRun
from kadan.api.pydantic_models.assets import Asset
from kadan.api.pydantic_models.chatgpt_import import (
    ChatGptImportCategoryProgress,
    ChatGptImportJob,
    ChatGptImportJobCreate,
    ChatGptImportJobUpdate,
    ChatGptImportLedgerBulkUpsertResponse,
    ChatGptImportLedgerEntry,
    ChatGptImportLedgerEntryInput,
    ChatGptImportLedgerKey,
    ChatGptImportLedgerLookupResponse,
    ChatGptImportProgress,
    ChatGptImportSummary,
)
from kadan.api.pydantic_models.regular_chat import (
    RegularChatMemoryCursorUpdate,
    RegularChatMessage,
    RegularChatMessageImportRequest,
    RegularChatMessageImportResult,
    RegularChatMessagesPage,
    RegularChatThread,
    RegularChatThreadCreate,
    RegularChatThreadWriteResult,
)
from kadan.api.pydantic_models.resources import (
    Agent,
    Deck,
    MemoryObservation,
    Message,
    Resource,
    ResourceKind,
    Slide,
)
from kadan.api.pydantic_models.runners import Runner
from kadan.api.pydantic_models.sites import (
    Site,
    SiteCreate,
    SiteFileEntry,
    SiteVersion,
)
from kadan.api.pydantic_models.space import SpaceItem
from kadan.api.routes.status import InferenceState
from kadan.api.services import DEFAULT_AGENT_NAME, STARTER_PERSONA_MARKDOWN
from kadan.runner.chatgpt_import import (
    ATTRIBUTION_BATCH_MAX_STATE_CHARS,
    ATTRIBUTION_BATCH_SIZE,
    ATTRIBUTION_SYMMETRIC_CONF_THRESHOLD,
    ChatGptImportWorker,
    RawDotMessage,
    attribute_dot_batch,
    attribute_dot_message,
    audit_dot_attributions_chunk,
    build_attribution_batch_window,
    chunk_document_text,
    chunk_needs_audit,
    dot_message_uuid,
    extract_dot_room_messages,
    format_document_decision_excerpt,
    format_packed_space_documents,
    format_site_for_memory,
    format_space_resource_for_memory,
    inspect_persona_gaps,
    make_llm_folder_namer,
    merge_messages_chronologically,
    name_library_folder,
    pack_space_document_chunks,
    parse_audit_flips_json,
    plan_attribution_batches,
    sanitize_folder_name,
    seed_persona_gap_onboarding,
    symmetric_debiased_log_odds,
)
from kadan.runner.config import RunnerSettings
from kadan.runner.memory_dreamer import MemoryDreamer
from kadan.runner.memory_queue import MemoryQueue
from kadan.runner.service import AgentRunner, RunnerServices

NOW = datetime(2026, 12, 7, 15, 0, 0, tzinfo=UTC)
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00"
    b"\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _write_zip(path: Path, files: dict[str, bytes | str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            payload = data.encode("utf-8") if isinstance(data, str) else data
            zf.writestr(name, payload)
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps({"filename": path.name}), encoding="utf-8")
    return path


# ── Fake Inference & In-Memory Kadan/Tsuchi Harness ───────────────────────────


class FakeInference:
    """Deterministic fake `AgentInference` with zero model execution."""

    def __init__(self) -> None:
        self.decision_calls: list[tuple[str, list[dict[str, Any]]]] = []
        self.complete_calls: list[tuple[str, str, dict[str, Any]]] = []
        self.decision_handler: Any = None
        self.complete_handler: Any = None

    async def decision_answers(
        self, state: str, questions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        self.decision_calls.append((state, [dict(q) for q in questions]))
        if self.decision_handler is not None:
            return self.decision_handler(state, questions)
        answers: list[dict[str, Any]] = []
        for q in questions:
            if q["type"] == "Choice":
                # Default heuristic for tests: messages containing assistant-like phrases -> assistant
                q_key = str(q.get("key") or "")
                if q_key.startswith("target_"):
                    marker = f"[M{q_key.removeprefix('target_')}]:"
                    target_line = next(
                        (ln for ln in state.splitlines() if ln.startswith(marker)),
                        state,
                    )
                else:
                    target_line = next(
                        (ln for ln in state.splitlines() if ln.startswith("[TARGET]:")),
                        state,
                    )
                is_assistant = any(
                    tok in target_line.lower()
                    for tok in ("here's", "sure!", "i can help", "got it,")
                )
                probs = (
                    {"user": 0.15, "assistant": 0.85}
                    if is_assistant
                    else {"user": 0.85, "assistant": 0.15}
                )
                winner = "assistant" if is_assistant else "user"
                answers.append(
                    {
                        "key": q["key"],
                        "type": "Choice",
                        "value": winner,
                        "confidence": probs[winner],
                        "probabilities": probs,
                    }
                )
            else:
                answers.append(
                    {
                        "key": q["key"],
                        "type": "Noul",
                        "value": 0.85,
                    }
                )
        return answers

    async def evaluate_decisions(
        self, state: str, questions: list[dict[str, Any]]
    ) -> dict[str, float]:
        answers = await self.decision_answers(state, questions)
        return {ans["key"]: float(ans["value"]) for ans in answers}

    async def complete_text(
        self,
        messages: list[Any],
        model_id: str | None,
        conversation_key: str | None = None,
        **kwargs: Any,
    ) -> str:
        sys_text = str(messages[0].content) if messages else ""
        user_text = str(messages[-1].content) if len(messages) > 1 else ""
        call_kwargs = {"conversation_key": conversation_key, **kwargs}
        self.complete_calls.append((sys_text, user_text, call_kwargs))
        if self.complete_handler is not None:
            return self.complete_handler(sys_text, user_text, call_kwargs)
        if "name folders" in sys_text.lower():
            return "Album Artwork"
        if "audit tentative speaker role labels" in sys_text.lower():
            return json.dumps({"flips": []})
        if "progressively evolve an ai companion" in sys_text.lower():
            return json.dumps({"persona_markdown": None, "agent_name": None})
        if "summarize an imported interactive web site" in sys_text.lower():
            return json.dumps(
                {
                    "episode": "Imported Recipe Box site.",
                    "episode_entities": ["Recipe Box", "recipe-box"],
                    "episode_importance": 0.6,
                    "candidates": [
                        {
                            "kind": "fact",
                            "memory_type": "project",
                            "profile_slot": None,
                            "title": "Site: Recipe Box",
                            "markdown": "Recipe Box (slug `recipe-box`) is an interactive recipe organizer web app with index.html and app.js.",
                            "entities": ["Recipe Box", "recipe-box"],
                            "cues": ["recipe box site", "recipe web app"],
                            "tags": ["site", "chatgpt-import"],
                            "confidence": 0.88,
                        }
                    ],
                }
            )
        if "reconcile newly extracted memory candidates" in sys_text.lower():
            return json.dumps(
                {"decisions": [{"candidate_index": 0, "operation": "add"}]}
            )
        return json.dumps(
            {
                "episode": "2026-11-10 Imported note recorded.",
                "episode_entities": ["Kadan"],
                "episode_importance": 0.65,
                "candidates": [
                    {
                        "kind": "fact",
                        "memory_type": "fact",
                        "profile_slot": None,
                        "title": "Imported Fact",
                        "markdown": "A durable imported fact extracted during test.",
                        "entities": ["Kadan"],
                        "cues": ["imported test fact"],
                        "tags": ["imported"],
                        "confidence": 0.85,
                    }
                ],
            }
        )


class FakeRunnerServices:
    """In-memory fake of `LocalServices` supporting jobs, ledger, primary chat, persona, Space, Chats, Sites, and Memory v2."""

    def __init__(
        self,
        staging_dir: Path,
        *,
        agent_key: str = "kadan",
        agent_name: str = DEFAULT_AGENT_NAME,
        initial_persona: str | None = STARTER_PERSONA_MARKDOWN,
    ) -> None:
        self.client = None
        self.settings = Settings(
            chatgpt_import_staging_dir=str(staging_dir),
            local_api_url=None,
            tsuchi_url="http://tsuchi.local",
            hikari_url="http://hikari.local",
        )
        self.agent_key = agent_key
        self.agent_record = Agent(key=agent_key, name=agent_name, created_at=NOW)
        self.staging = ChatGptZipStaging(staging_dir)

        self.inference_ready = True
        self.decisions_ready = True
        self.active_runs: list[AgentRun] = []

        self.jobs: dict[UUID, ChatGptImportJob] = {}
        self.ledger: dict[tuple[str, str], ChatGptImportLedgerEntry] = {}
        self.assets: dict[UUID, tuple[Asset, bytes]] = {}
        self.folders: dict[UUID, SpaceItem] = {}
        self.space_resources: dict[UUID, Resource] = {}
        self.threads: dict[UUID, RegularChatThread] = {}
        self.messages_by_thread: dict[UUID, list[RegularChatMessage]] = {}
        self.sites_by_id: dict[UUID, tuple[Site, dict[str, bytes]]] = {}

        # Primary chat conversation & persona & Memory v2 stores
        conv_id = uuid4()
        self.primary_conversation = Resource(
            id=conv_id,
            agent_key=agent_key,
            kind=ResourceKind.CONVERSATION,
            title="New chat",
            messages=[],
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.persona_resource: Resource | None = (
            Resource(
                id=uuid4(),
                agent_key=agent_key,
                kind=ResourceKind.PERSONA,
                title=agent_name,
                markdown=initial_persona,
                version=1,
                created_at=NOW,
                updated_at=NOW,
            )
            if initial_persona is not None
            else None
        )
        self.persona_saves: list[str] = []
        self.memories: dict[UUID, Resource] = {}
        self.observations: list[MemoryObservation] = []

        self.chatgpt_imports = _FakeImportClient(self)
        self.conversations = _FakeConversationsClient(self)
        self.space = _FakeSpaceClient(self)
        self.regular_chat = _FakeRegularChatClient(self)
        self.sites = _FakeSitesClient(self)

    async def inference_status(self) -> InferenceState:
        if self.inference_ready:
            return InferenceState(
                state="ready", model_id="inkling-2-mini-iq4-nl", message="Ready"
            )
        return InferenceState(state="unavailable", message="Loading model")

    async def decisions_status(self) -> InferenceState:
        if self.decisions_ready:
            return InferenceState(
                state="ready", model_id="inkling-2-mini-iq4-nl", message="Ready"
            )
        return InferenceState(state="unavailable", message="Decisions loading")

    async def agent(self, key: str) -> Agent:
        assert key == self.agent_key
        return self.agent_record

    async def rename_agent(self, key: str, *, name: str, expected_name: str) -> Agent:
        assert key == self.agent_key
        if self.agent_record.name != expected_name:
            raise ServiceError("Name changed", 409, "version_conflict")
        self.agent_record = self.agent_record.model_copy(update={"name": name})
        return self.agent_record

    async def agent_persona(self, key: str) -> Resource | None:
        assert key == self.agent_key
        return self.persona_resource

    async def save_agent_persona(
        self,
        key: str,
        *,
        markdown: str,
        expected_version: int | None,
        title: str | None = None,
    ) -> Resource:
        assert key == self.agent_key
        if self.persona_resource is None:
            self.persona_resource = Resource(
                id=uuid4(),
                agent_key=key,
                kind=ResourceKind.PERSONA,
                title=title or self.agent_record.name,
                markdown=markdown,
                version=1,
                created_at=NOW,
                updated_at=NOW,
            )
        else:
            if (
                expected_version is not None
                and expected_version != self.persona_resource.version
            ):
                raise ServiceError("Persona version conflict", 409, "version_conflict")
            self.persona_resource = self.persona_resource.model_copy(
                update={
                    "markdown": markdown,
                    "version": self.persona_resource.version + 1,
                    "updated_at": NOW,
                }
            )
        self.persona_saves.append(markdown)
        return self.persona_resource

    async def list_resource_kinds(
        self,
        key: str,
        kinds: tuple[ResourceKind, ...],
        *,
        q: str = "",
        limit: int = 100,
        offset: int = 0,
        **kwargs: Any,
    ) -> list[Resource]:
        if ResourceKind.MEMORY in kinds:
            items = list(self.memories.values())
            if q:
                items = [
                    m for m in items if q.lower() in f"{m.title} {m.markdown}".lower()
                ]
            return items[offset : offset + limit]
        return []

    async def json_request(
        self, service: str, method: str, path: str, **kwargs: Any
    ) -> Any:
        assert service == "Tsuchi"
        if method == "GET" and path == "/api/agent-runs":
            return [r.model_dump(mode="json") for r in self.active_runs]
        if method == "GET" and path in {"/api/image-jobs", "/api/plugin-jobs"}:
            return []
        if method == "POST" and path == f"/api/agents/{self.agent_key}/assets":
            name, stream, _ = kwargs["files"]["file"]
            payload = stream.read()
            asset_id = UUID(kwargs["data"]["asset_id"])
            title = kwargs["data"]["title"]
            folder_raw = kwargs["data"].get("folder_id")
            folder_id = UUID(folder_raw) if folder_raw else None
            is_png = payload.startswith(b"\x89PNG\r\n\x1a\n")
            asset = Asset(
                id=asset_id,
                agent_key=self.agent_key,
                title=title,
                filename=name,
                media_type="image/png" if is_png else "application/octet-stream",
                size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                is_image=is_png,
                folder_id=folder_id,
                version=1,
                created_at=NOW,
                updated_at=NOW,
                deleted_at=None,
            )
            self.assets[asset_id] = (asset, payload)
            return asset.model_dump(mode="json")

        conv_path = (
            f"/api/agents/{self.agent_key}/resources/{self.primary_conversation.id}"
        )
        if method == "PUT" and path == conv_path:
            body = kwargs["json"]
            if body.get("expected_version") != self.primary_conversation.version:
                raise ServiceError("Version conflict", 409, "version_conflict")
            msgs = [Message.model_validate(m) for m in body.get("messages", [])]
            self.primary_conversation = self.primary_conversation.model_copy(
                update={
                    "messages": msgs,
                    "version": self.primary_conversation.version + 1,
                    "updated_at": NOW,
                }
            )
            return self.primary_conversation.model_dump(mode="json")

        if method == "PUT" and path == f"{conv_path}/memory-state":
            body = kwargs["json"]
            updates: dict[str, Any] = {}
            if "memory_extracted_through_message_id" in body:
                cursor_raw = body.get("memory_extracted_through_message_id")
                updates["memory_extracted_through_message_id"] = (
                    UUID(cursor_raw) if cursor_raw else None
                )
            if "core_memories_snapshot" in body and not (
                body.get("only_if_snapshot_unset")
                and self.primary_conversation.core_memories_snapshot is not None
            ):
                updates["core_memories_snapshot"] = body["core_memories_snapshot"]
                updates["core_memories_refreshed_at"] = (
                    NOW if body["core_memories_snapshot"] is not None else None
                )
            if updates:
                self.primary_conversation = self.primary_conversation.model_copy(
                    update=updates
                )
            return self.primary_conversation.model_dump(mode="json")

        # Memory v2 endpoints
        if method == "GET" and path == f"/api/agents/{self.agent_key}/resources":
            params = kwargs.get("params") or {}
            slot = params.get("profile_slot")
            mems = list(self.memories.values())
            if slot is not None:
                mems = [m for m in mems if m.profile_slot == slot]
            return [m.model_dump(mode="json") for m in mems]

        if method == "POST" and path == f"/api/agents/{self.agent_key}/memories/recall":
            return {"hits": []}

        if method == "POST" and path == f"/api/agents/{self.agent_key}/resources":
            body = kwargs["json"]
            mem = Resource(
                id=uuid4(),
                agent_key=self.agent_key,
                kind=ResourceKind.MEMORY,
                title=body["title"],
                markdown=body.get("markdown", ""),
                tags=body.get("tags", []),
                memory_type=body.get("memory_type", "fact"),
                profile_slot=body.get("profile_slot"),
                entities=body.get("entities", []),
                cues=body.get("cues", []),
                confidence=body.get("confidence", 0.8),
                source_conversation_id=(
                    UUID(body["source_conversation_id"])
                    if body.get("source_conversation_id")
                    else None
                ),
                source_message_id=(
                    UUID(body["source_message_id"])
                    if body.get("source_message_id")
                    else None
                ),
                version=1,
                created_at=NOW,
                updated_at=NOW,
            )
            self.memories[mem.id] = mem
            return mem.model_dump(mode="json")

        if (
            method == "POST"
            and path == f"/api/agents/{self.agent_key}/memory-observations"
        ):
            body = kwargs["json"]
            obs = MemoryObservation(
                id=uuid4(),
                agent_key=self.agent_key,
                conversation_id=(
                    UUID(body["conversation_id"])
                    if body.get("conversation_id")
                    else None
                ),
                observed_date=body["observed_date"],
                created_at=NOW,
                content=body["content"],
                entities=body.get("entities", []),
                importance=body.get("importance", 0.6),
                source_through_message_id=(
                    UUID(body["source_through_message_id"])
                    if body.get("source_through_message_id")
                    else None
                ),
            )
            self.observations.append(obs)
            return obs.model_dump(mode="json")

        if (
            method == "GET"
            and path == f"/api/agents/{self.agent_key}/memory-observations"
        ):
            return [obs.model_dump(mode="json") for obs in reversed(self.observations)]

        if (
            method == "GET"
            and path == f"/api/agents/{self.agent_key}/memories/duplicates"
        ):
            return []

        raise AssertionError(f"Unexpected Tsuchi json_request: {method} {path}")


class _FakeImportClient:
    def __init__(self, backend: FakeRunnerServices) -> None:
        self.backend = backend
        self.staging = backend.staging
        self.update_history: list[ChatGptImportJob] = []

    async def list_active_jobs(self) -> list[ChatGptImportJob]:
        return [
            j for j in self.backend.jobs.values() if j.status in {"queued", "running"}
        ]

    async def create_job(
        self, agent_key: str, value: ChatGptImportJobCreate
    ) -> ChatGptImportJob:
        job_id = value.id or uuid4()
        job = ChatGptImportJob(
            id=job_id,
            agent_key=agent_key,
            status="queued",
            selected_categories=value.selected_categories,
            selected_dot_room_id=value.selected_dot_room_id,
            staged_zip_path=value.staged_zip_path,
            source_filename=value.source_filename,
            progress=value.progress
            or ChatGptImportProgress(
                categories={
                    c: ChatGptImportCategoryProgress(status="pending")
                    for c in value.selected_categories
                }
            ),
            checkpoint=dict(value.checkpoint),
            summary=ChatGptImportSummary(),
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.backend.jobs[job_id] = job
        return job

    async def get_job(self, agent_key: str, job_id: UUID) -> ChatGptImportJob:
        job = self.backend.jobs.get(job_id)
        if job is None or job.agent_key != agent_key:
            raise ServiceError("Job not found", 404, "not_found")
        return job

    async def update_job(
        self,
        agent_key: str,
        job_id: UUID,
        value: ChatGptImportJobUpdate,
        *,
        staged_zip_path_to_cleanup: str | None = None,
    ) -> ChatGptImportJob:
        current = await self.get_job(agent_key, job_id)
        if (
            value.expected_version is not None
            and value.expected_version != current.version
        ):
            raise ServiceError("Job version conflict", 409, "version_conflict")
        cleanup_target = staged_zip_path_to_cleanup or current.staged_zip_path
        next_status = value.status or current.status
        clear_staged = value.clear_staged_zip_path or next_status in {
            "completed",
            "failed",
        }
        updated = current.model_copy(
            update={
                "status": next_status,
                "staged_zip_path": None if clear_staged else current.staged_zip_path,
                "progress": value.progress.model_copy(deep=True)
                if value.progress is not None
                else current.progress,
                "checkpoint": json.loads(json.dumps(value.checkpoint))
                if value.checkpoint is not None
                else current.checkpoint,
                "summary": value.summary.model_copy(deep=True)
                if value.summary is not None
                else current.summary,
                "error": value.error if value.error is not None else current.error,
                "completed_at": value.completed_at
                if value.completed_at is not None
                else current.completed_at,
                "version": current.version + 1,
                "updated_at": NOW,
            }
        )
        self.backend.jobs[job_id] = updated
        self.update_history.append(updated)
        if updated.status in {"completed", "failed"}:
            self.staging.cleanup_staged_path(cleanup_target)
        return updated

    async def list_ledger(
        self,
        agent_key: str,
        *,
        source_type: str | None = None,
        source_id: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[ChatGptImportLedgerEntry]:
        entries = [
            e
            for e in self.backend.ledger.values()
            if e.agent_key == agent_key
            and (source_type is None or e.source_type == source_type)
            and (source_id is None or e.source_id == source_id)
        ]
        return entries[offset : offset + limit]

    async def lookup_ledger_map(
        self, agent_key: str, source_type: str, source_ids: list[str]
    ) -> dict[str, ChatGptImportLedgerEntry]:
        out: dict[str, ChatGptImportLedgerEntry] = {}
        for sid in source_ids:
            entry = self.backend.ledger.get((source_type, sid))
            if entry is not None and entry.agent_key == agent_key:
                out[sid] = entry
        return out

    async def lookup_ledger(
        self,
        agent_key: str,
        *,
        items: list[ChatGptImportLedgerKey] | None = None,
        source_type: str | None = None,
        source_ids: list[str] | None = None,
    ) -> ChatGptImportLedgerLookupResponse:
        keys = list(items or [])
        if source_type and source_ids:
            keys.extend(
                ChatGptImportLedgerKey(source_type=source_type, source_id=sid)
                for sid in source_ids
            )
        found: list[ChatGptImportLedgerEntry] = []
        missing: list[ChatGptImportLedgerKey] = []
        for k in keys:
            entry = self.backend.ledger.get((k.source_type, k.source_id))
            if entry is not None:
                found.append(entry)
            else:
                missing.append(k)
        return ChatGptImportLedgerLookupResponse(entries=found, missing=missing)

    async def upsert_ledger(
        self, agent_key: str, entries: list[ChatGptImportLedgerEntryInput]
    ) -> ChatGptImportLedgerBulkUpsertResponse:
        inserted = 0
        updated = 0
        saved: list[ChatGptImportLedgerEntry] = []
        for item in entries:
            key = (item.source_type, item.source_id)
            if key in self.backend.ledger:
                updated += 1
            else:
                inserted += 1
            entry = ChatGptImportLedgerEntry(
                agent_key=agent_key,
                source_type=item.source_type,
                source_id=item.source_id,
                kadan_id=item.kadan_id,
                source_updated_at=item.source_updated_at,
                metadata=dict(item.metadata),
                created_at=NOW,
                updated_at=NOW,
            )
            self.backend.ledger[key] = entry
            saved.append(entry)
        return ChatGptImportLedgerBulkUpsertResponse(
            entries=saved, inserted=inserted, updated=updated
        )


class _FakeConversationsClient:
    def __init__(self, backend: FakeRunnerServices) -> None:
        self.backend = backend

    def path(self, key: str, resource_id: UUID | None = None) -> str:
        base = f"/api/agents/{key}/resources"
        return base if resource_id is None else f"{base}/{resource_id}"

    async def all(self, key: str, kind: ResourceKind) -> list[Resource]:
        assert key == self.backend.agent_key and kind == ResourceKind.CONVERSATION
        return [self.backend.primary_conversation]

    async def conversation(
        self, key: str, conversation_id: UUID
    ) -> tuple[Resource, dict[str, Any]]:
        assert key == self.backend.agent_key
        assert conversation_id == self.backend.primary_conversation.id
        conv = self.backend.primary_conversation
        return conv, conv.model_dump(mode="json")

    async def create(self, key: str, title: str) -> Resource:
        return self.backend.primary_conversation


class _FakeSpaceClient:
    def __init__(self, backend: FakeRunnerServices) -> None:
        self.backend = backend

    async def create_folder(
        self, key: str, title: str, parent_id: UUID | None
    ) -> SpaceItem:
        item = SpaceItem(
            id=uuid4(),
            type="folder",
            title=title,
            parent_id=parent_id,
            pinned=False,
            filename=None,
            media_type=None,
            size_bytes=None,
            version=1,
            created_at=NOW,
            updated_at=NOW,
            deleted_at=None,
        )
        self.backend.folders[item.id] = item
        return item

    async def create_page(
        self,
        key: str,
        title: str,
        markdown: str,
        parent_id: UUID | None,
        *,
        attachment_ids: list[UUID] | None = None,
    ) -> SpaceItem:
        res_id = uuid4()
        res = Resource(
            id=res_id,
            agent_key=key,
            kind=ResourceKind.SPACE,
            title=title,
            markdown=markdown,
            parent_id=parent_id,
            attachment_ids=list(attachment_ids or []),
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.backend.space_resources[res_id] = res
        return SpaceItem(
            id=res_id,
            type="page",
            title=title,
            parent_id=parent_id,
            pinned=False,
            filename=None,
            media_type=None,
            size_bytes=None,
            version=1,
            created_at=NOW,
            updated_at=NOW,
            deleted_at=None,
        )

    async def create_slides(
        self,
        key: str,
        title: str,
        slides: list[Slide],
        parent_id: UUID | None = None,
        *,
        attachment_ids: list[UUID] | None = None,
    ) -> SpaceItem:
        res_id = uuid4()
        deck = Deck(schema_version=1, width=1920, height=1080, slides=slides)
        res = Resource(
            id=res_id,
            agent_key=key,
            kind=ResourceKind.DECK,
            title=title,
            deck=deck,
            parent_id=parent_id,
            attachment_ids=list(attachment_ids or []),
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )
        self.backend.space_resources[res_id] = res
        return SpaceItem(
            id=res_id,
            type="slides",
            title=title,
            parent_id=parent_id,
            pinned=False,
            filename=None,
            media_type=None,
            size_bytes=None,
            version=1,
            created_at=NOW,
            updated_at=NOW,
            deleted_at=None,
        )

    async def update_page(
        self,
        key: str,
        page_id: UUID,
        title: str,
        markdown: str,
        expected_version: int,
        *,
        attachment_ids: list[UUID] | None = None,
    ) -> SpaceItem:
        res = self.backend.space_resources[page_id]
        updated = res.model_copy(
            update={
                "title": title,
                "markdown": markdown,
                "version": res.version + 1,
            }
        )
        self.backend.space_resources[page_id] = updated
        return SpaceItem(
            id=page_id,
            type="page",
            title=title,
            parent_id=updated.parent_id,
            pinned=False,
            filename=None,
            media_type=None,
            size_bytes=None,
            version=updated.version,
            created_at=NOW,
            updated_at=NOW,
            deleted_at=None,
        )

    async def find(
        self, key: str, item_id: UUID, *, trashed: bool | None = False
    ) -> tuple[Resource, dict[str, Any]]:
        res = self.backend.space_resources.get(item_id)
        if res is None:
            raise ServiceError("Not found", 404, "not_found")
        return res, res.model_dump(mode="json")


class _FakeRegularChatClient:
    def __init__(self, backend: FakeRunnerServices) -> None:
        self.backend = backend

    async def create_thread(
        self, agent_key: str, value: RegularChatThreadCreate
    ) -> RegularChatThreadWriteResult:
        tid = uuid4()
        thread = RegularChatThread(
            id=tid,
            agent_key=agent_key,
            title=value.title or "New chat",
            external_source=value.external_source,
            external_id=value.external_id,
            message_count=0,
            memory_cursor=None,
            memory_cursor_seq=0,
            version=1,
            created_at=value.created_at or NOW,
            updated_at=value.updated_at or NOW,
        )
        self.backend.threads[tid] = thread
        self.backend.messages_by_thread[tid] = []
        return RegularChatThreadWriteResult(thread=thread, created=True)

    async def get_thread(self, agent_key: str, thread_id: UUID) -> RegularChatThread:
        thread = self.backend.threads.get(thread_id)
        if thread is None:
            raise ServiceError("Thread not found", 404, "not_found")
        return thread

    async def import_messages(
        self,
        agent_key: str,
        thread_id: UUID,
        value: RegularChatMessageImportRequest,
    ) -> RegularChatMessageImportResult:
        thread = self.backend.threads[thread_id]
        bucket = self.backend.messages_by_thread[thread_id]
        saved: list[RegularChatMessage] = []
        for item in value.messages:
            seq = len(bucket) + 1
            msg = RegularChatMessage(
                id=uuid4(),
                thread_id=thread_id,
                agent_key=agent_key,
                seq=seq,
                role=item.role,
                content=item.content,
                attachment_ids=list(item.attachment_ids),
                external_id=item.external_id,
                created_at=item.created_at or NOW,
            )
            bucket.append(msg)
            saved.append(msg)
        updated = thread.model_copy(
            update={
                "message_count": len(bucket),
                "last_message_at": bucket[-1].created_at if bucket else None,
                "version": thread.version + 1,
            }
        )
        self.backend.threads[thread_id] = updated
        return RegularChatMessageImportResult(
            thread=updated,
            messages=saved,
            created_count=len(saved),
            existing_count=0,
        )

    async def list_messages(
        self,
        agent_key: str,
        thread_id: UUID,
        *,
        after_seq: int | None = None,
        limit: int = 100,
    ) -> RegularChatMessagesPage:
        thread = self.backend.threads[thread_id]
        all_msgs = self.backend.messages_by_thread[thread_id]
        filtered = (
            [m for m in all_msgs if m.seq > after_seq]
            if after_seq is not None
            else list(all_msgs)
        )
        page = filtered[:limit]
        return RegularChatMessagesPage(
            thread=thread,
            messages=page,
            total=len(all_msgs),
            latest_seq=all_msgs[-1].seq if all_msgs else 0,
            has_more=len(filtered) > len(page),
        )

    async def update_memory_cursor(
        self,
        agent_key: str,
        thread_id: UUID,
        value: RegularChatMemoryCursorUpdate,
    ) -> RegularChatThread:
        thread = self.backend.threads[thread_id]
        msgs = self.backend.messages_by_thread[thread_id]
        target = next((m for m in msgs if m.id == value.memory_cursor), None)
        assert target is not None
        updated = thread.model_copy(
            update={
                "memory_cursor": target.id,
                "memory_cursor_seq": max(thread.memory_cursor_seq, target.seq),
                "version": thread.version + 1,
            }
        )
        self.backend.threads[thread_id] = updated
        return updated


class _FakeSitesClient:
    def __init__(self, backend: FakeRunnerServices) -> None:
        self.backend = backend

    async def create_site(self, agent_key: str, value: SiteCreate) -> Site:
        site_id = uuid4()
        ver_id = uuid4()
        file_map: dict[str, bytes] = {}
        for f in value.files:
            if f.content is not None:
                file_map[f.path] = f.content.encode("utf-8")
            elif f.content_base64 is not None:
                import base64

                file_map[f.path] = base64.b64decode(f.content_base64)
        site = Site(
            id=site_id,
            agent_key=agent_key,
            slug=value.slug,
            title=value.title,
            description=value.description,
            current_version_id=ver_id,
            created_at=NOW,
            updated_at=NOW,
            current_version=SiteVersion(
                id=ver_id,
                site_id=site_id,
                version_number=1,
                summary=value.summary,
                source=value.source,
                entry_file=value.entry_file,
                file_count=len(file_map),
                total_bytes=sum(len(v) for v in file_map.values()),
                created_at=NOW,
            ),
        )
        self.backend.sites_by_id[site_id] = (site, file_map)
        return site

    async def get_site(self, site_id: UUID, *, agent_key: str | None = None) -> Site:
        found = self.backend.sites_by_id.get(site_id)
        if found is None:
            raise ServiceError("Site not found", 404, "not_found")
        return found[0]

    async def list_current_files(
        self, site_id: UUID, *, agent_key: str | None = None
    ) -> list[SiteFileEntry]:
        _, file_map = self.backend.sites_by_id[site_id]
        return [
            SiteFileEntry(
                path=path,
                size_bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                media_type="text/html" if path.endswith(".html") else "text/plain",
            )
            for path, data in sorted(file_map.items())
        ]

    async def read_file(
        self,
        site_id: UUID,
        file_path: str,
        *,
        version_id: UUID | None = None,
        agent_key: str | None = None,
    ) -> tuple[bytes, str]:
        _, file_map = self.backend.sites_by_id[site_id]
        if file_path not in file_map:
            raise ServiceError("File not found", 404, "not_found")
        return file_map[file_path], "text/plain"


# ── 1. Symmetric-Debiased Log-Odds Attribution Math Tests ─────────────────────


def test_symmetric_debiased_log_odds_cancels_first_option_bias_exactly():
    # Suppose true underlying log-odds strongly favor "assistant" (L = -1.2),
    # but the model has a huge additive +2.4 logit bias toward whichever option is listed FIRST.
    # Naive forward [user, assistant] gets log-odds = -1.2 + 2.4 = +1.2 (WRONG: predicts user!).
    # Reverse [assistant, user] gets log-odds for user = -1.2 - 2.4 = -3.6.
    # Averaging log-odds cancels +2.4 and -2.4 EXACTLY -> recovers L = -1.2 (assistant!).
    true_ll = -1.2
    pos_bias = 2.4

    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    p_u_fwd = _sigmoid(true_ll + pos_bias)
    p_u_rev = _sigmoid(true_ll - pos_bias)
    assert p_u_fwd > 0.75  # Forward ordering alone is fooled into predicting 'user'!

    role, debiased_ll, p_user = symmetric_debiased_log_odds(
        {"user": p_u_fwd, "assistant": 1.0 - p_u_fwd},
        {"user": p_u_rev, "assistant": 1.0 - p_u_rev},
    )
    assert role == "assistant"
    assert math.isclose(debiased_ll, true_ll, abs_tol=1e-6)
    assert math.isclose(p_user, _sigmoid(true_ll), abs_tol=1e-6)


def test_symmetric_debiased_log_odds_cancels_bias_for_user_and_clamps_extremes():
    # Opposite case: true L = +0.8 (user), negative first-option bias = -1.5.
    true_ll = 0.8
    pos_bias = -1.5
    p_u_fwd = 1.0 / (1.0 + math.exp(-(true_ll + pos_bias)))
    p_u_rev = 1.0 / (1.0 + math.exp(-(true_ll - pos_bias)))
    assert p_u_fwd < 0.4  # Forward ordering alone predicts assistant!

    role, debiased_ll, _ = symmetric_debiased_log_odds(
        {"user": p_u_fwd, "assistant": 1.0 - p_u_fwd},
        {"user": p_u_rev, "assistant": 1.0 - p_u_rev},
    )
    assert role == "user"
    assert math.isclose(debiased_ll, true_ll, abs_tol=1e-6)

    # Extreme 0.0 / 1.0 probabilities must never blow up with log(0).
    role_ext, ll_ext, p_ext = symmetric_debiased_log_odds(
        {"user": 1.0, "assistant": 0.0},
        {"user": 0.0, "assistant": 1.0},
    )
    assert math.isclose(ll_ext, 0.0, abs_tol=1e-6)
    assert math.isclose(p_ext, 0.5, abs_tol=1e-6)
    assert role_ext == "user"


def test_attribute_dot_message_uses_both_orderings_and_zero_identity_hints():
    async def scenario():
        msgs = [
            RawDotMessage(
                "r:1", "r", "Hey can you draft a weekend packing list?", NOW, 0
            ),
            RawDotMessage(
                "r:2",
                "r",
                "Sure! Here is a quick packing list for a two-day trip.",
                NOW + timedelta(seconds=10),
                1,
            ),
            RawDotMessage(
                "r:3",
                "r",
                "Add a rain jacket too please.",
                NOW + timedelta(seconds=20),
                2,
            ),
        ]
        inf = FakeInference()

        def _biased_handler(state: str, questions: list[dict[str, Any]]):
            # Verify prompt has zero identity hints (no agent/user/product names).
            lower_state = state.lower()
            for forbidden in ("chatgpt", "dot", "kadan", "andrew", "persona"):
                assert forbidden not in lower_state
            assert "[TARGET]: Sure! Here is a quick packing list" in state
            assert len(questions) == 2
            assert [o["key"] for o in questions[0]["options"]] == ["user", "assistant"]
            assert [o["key"] for o in questions[1]["options"]] == ["assistant", "user"]
            # Apply strong first-option bias (+1.8) on top of true assistant log-odds (-0.9).
            return [
                {
                    "key": questions[0]["key"],
                    "type": "Choice",
                    "value": "user",
                    "confidence": 0.7109495,
                    "probabilities": {"user": 0.7109495, "assistant": 0.2890505},
                },
                {
                    "key": questions[1]["key"],
                    "type": "Choice",
                    "value": "assistant",
                    "confidence": 0.9370266,
                    "probabilities": {"user": 0.0629734, "assistant": 0.9370266},
                },
            ]

        inf.decision_handler = _biased_handler
        result = await attribute_dot_message(inf, msgs, 1)
        assert result.role == "assistant"
        assert math.isclose(result.log_odds, -0.9, abs_tol=1e-4)
        assert result.confidence > 0.7

    asyncio.run(scenario())


# ── 2. Chunked Post-Pass Audit & Dot Room Selection Tests ─────────────────────


def test_parse_audit_flips_and_chunked_post_pass_audit():
    # Defensive JSON parsing: drops out-of-range, bool, invalid role, duplicates.
    raw = """```json
    {
      "flips": [
        {"index": 1, "role": "assistant", "reason": "Answers turn 0"},
        {"index": 1, "role": "user", "reason": "Duplicate index ignored"},
        {"index": 99, "role": "user", "reason": "Out of range"},
        {"index": true, "role": "user", "reason": "Bool rejected"},
        {"index": 2, "role": "system", "reason": "Invalid role"}
      ]
    }
    ```"""
    flips = parse_audit_flips_json(raw, chunk_len=4)
    assert len(flips) == 1
    assert flips[0].index == 1
    assert flips[0].role == "assistant"

    async def scenario():
        msgs = [
            RawDotMessage("r:0", "r", "What time is our flight tomorrow?", NOW, 0),
            RawDotMessage(
                "r:1",
                "r",
                "Your flight boards at 7:45 AM from Terminal B.",
                NOW + timedelta(seconds=5),
                1,
            ),
        ]
        prev = [
            (
                "user",
                RawDotMessage(
                    "r:prev",
                    "r",
                    "Planning the Boston trip.",
                    NOW - timedelta(minutes=1),
                    0,
                ),
            )
        ]
        inf = FakeInference()
        inf.complete_handler = lambda sys, usr, kw: json.dumps(
            {
                "flips": [
                    {
                        "index": 1,
                        "role": "assistant",
                        "reason": "Direct answer to user's flight question",
                    }
                ]
            }
        )
        chunk_flips = await audit_dot_attributions_chunk(
            inf,
            msgs,
            ["user", "user"],
            [0.92, 0.53],
            context_before=prev,
            model_id="inkling-2-mini-iq4-nl",
        )
        assert len(chunk_flips) == 1
        assert chunk_flips[0].index == 1
        assert chunk_flips[0].role == "assistant"
        assert "[Context] (user): Planning the Boston trip." in inf.complete_calls[0][1]

    asyncio.run(scenario())


def test_extract_dot_room_messages_selects_only_dot_room_and_ignores_others():
    raw_groups = [
        {
            "id": "room-dot",
            "title": "Dot",
            "messages": [
                {"id": "m2", "text": "Second message", "create_time": 1700000200},
                {
                    "id": "m1",
                    "text": "First message\ue200cite\ue201",
                    "create_time": 1700000100,
                },
            ],
        },
        {
            "id": "room-family",
            "title": "Family Trip",
            "messages": [
                {
                    "id": "f1",
                    "text": "Do NOT import this room",
                    "create_time": 1700000300,
                }
            ],
        },
    ]
    # >1 room without selection must fail rather than guessing.
    with pytest.raises(ServiceError) as exc:
        extract_dot_room_messages(raw_groups, selected_dot_room_id=None)
    assert exc.value.code == "dot_room_required"

    # Selecting `room-dot` extracts ONLY `room-dot` in chronological order.
    room_id, msgs = extract_dot_room_messages(
        raw_groups, selected_dot_room_id="room-dot"
    )
    assert room_id == "room-dot"
    assert [m.source_id for m in msgs] == ["room-dot:m1", "room-dot:m2"]
    assert msgs[0].content == "First message"
    assert msgs[1].content == "Second message"

    # Single room auto-selects when `selected_dot_room_id=None`.
    single_id, single_msgs = extract_dot_room_messages(
        [raw_groups[0]], selected_dot_room_id=None
    )
    assert single_id == "room-dot"
    assert len(single_msgs) == 2


# ── 3. LLM Folder Namer Sanitization & Fallback Tests ─────────────────────────


def test_folder_namer_sanitization_and_fallback():
    files = ["cover_art_01.png", "cover_art_02.png", "vinyl_mockup.jpg"]
    assert (
        sanitize_folder_name('Folder: "Album Artwork".', "dir-99", files)
        == "Album Artwork"
    )
    assert (
        sanitize_folder_name("- **Design/Assets**\nExtra explanation", "dir-99", files)
        == "Design Assets"
    )
    # Rejects raw directory IDs, UUIDs, and generic filler -> falls back cleanly.
    assert sanitize_folder_name("dir-99", "dir-99", files) == "Images"
    assert (
        sanitize_folder_name("550e8400-e29b-41d4-a716-446655440000", "dir-99", files)
        == "Images"
    )
    assert sanitize_folder_name("Untitled", "dir-99", files) == "Images"

    async def scenario():
        inf = FakeInference()
        inf.complete_handler = lambda *_: "  Project Diagrams!  "
        namer = make_llm_folder_namer(inf, model_id="inkling-2-mini-iq4-nl")
        assert (
            await namer("dir-arch", ["arch_v1.png", "arch_v2.png"])
            == "Project Diagrams"
        )

        # Error fallback never crashes import.
        def _boom(*_):
            raise ServiceError("Hikari busy", 503)

        inf.complete_handler = _boom
        fallback = await name_library_folder(
            inf, "dir-err", ["tax_2025.pdf", "lease_agreement.pdf"]
        )
        assert fallback == "Documents"

    asyncio.run(scenario())


# ── 4. Chronological Interleaving & Onboarding Gap-Filling Tests ──────────────


def test_chronological_interleaving_is_idempotent():
    t1 = NOW - timedelta(days=30)
    t2 = NOW - timedelta(days=15)
    t3 = NOW - timedelta(days=10)
    t4 = NOW - timedelta(days=1)

    existing = [
        Message(
            id=dot_message_uuid("kadan", "r:1"),
            role="user",
            content="Month 1 hi",
            created_at=t1,
        ),
        Message(id=uuid4(), role="user", content="Live Kadan chat", created_at=t3),
    ]
    incoming = [
        Message(
            id=dot_message_uuid("kadan", "r:1"),
            role="user",
            content="Month 1 hi",
            created_at=t1,
        ),
        Message(
            id=dot_message_uuid("kadan", "r:2"),
            role="assistant",
            content="Month 1.5 reply",
            created_at=t2,
        ),
        Message(
            id=dot_message_uuid("kadan", "r:3"),
            role="user",
            content="Month 2 update",
            created_at=t4,
        ),
    ]
    merged, added = merge_messages_chronologically(existing, incoming)
    assert [m.content for m in merged] == [
        "Month 1 hi",
        "Month 1.5 reply",
        "Live Kadan chat",
        "Month 2 update",
    ]
    assert [m.content for m in added] == ["Month 1.5 reply", "Month 2 update"]

    # Re-merging is strictly a no-op.
    merged_again, added_again = merge_messages_chronologically(merged, incoming)
    assert added_again == []
    assert [m.id for m in merged_again] == [m.id for m in merged]


def test_persona_gap_inspection_and_natural_onboarding_seeding():
    partial_persona = """# Identity
- **Name:** Nova
- **User's Name:** Sam
- **Vibe & Tone:** Warm, witty, and grounded
- **Role:** TODO (discover naturally)
- **Communication Style:** Short, direct messages
- **Appearance:** TODO"""

    missing = inspect_persona_gaps(partial_persona)
    assert missing == ["Role", "Appearance"]

    seeded, remaining = seed_persona_gap_onboarding(partial_persona)
    assert remaining == ["Role", "Appearance"]
    assert "# Onboarding" in seeded
    assert "Role, Appearance" in seeded
    assert "never run a survey" in seeded.lower()
    # Calling again is idempotent (no duplicate # Onboarding section).
    seeded_twice, _ = seed_persona_gap_onboarding(seeded)
    assert seeded_twice == seeded

    complete_persona = """# Identity
- **Name:** Nova
- **User's Name:** Sam
- **Vibe & Tone:** Warm, witty, and grounded
- **Role:** Creative partner and everyday companion
- **Communication Style:** Short, direct messages
- **Appearance:** Silver fox with cobalt scarf

# Onboarding (remove this section once done)
Old onboarding notes."""
    assert inspect_persona_gaps(complete_persona) == []
    cleaned, none_missing = seed_persona_gap_onboarding(complete_persona)
    assert none_missing == []
    assert "# Onboarding" not in cleaned
    assert "**Name:** Nova" in cleaned


# ── 5. Full-Corpus Pipeline + Progressive Persona + Monthly Re-Import Tests ───


def _build_full_corpus_zip(
    zip_path: Path,
    *,
    extra_dot_messages: list[dict[str, Any]] | None = None,
) -> Path:
    t0 = datetime(2026, 9, 1, 10, 0, tzinfo=UTC).timestamp()
    dot_msgs = [
        {
            "id": "d1",
            "text": "Hey! Let's call you Nova, and I'm Sam.",
            "create_time": t0,
        },
        {"id": "d2", "text": "Got it, Sam! Happy to be Nova.", "create_time": t0 + 15},
        {
            "id": "d3",
            "text": "Keep replies punchy and dry-humored when we brainstorm.",
            "create_time": t0 + 86400,
        },
        {
            "id": "d4",
            "text": "Sure! Short, sharp, dry humor locked in.",
            "create_time": t0 + 86415,
        },
    ]
    if extra_dot_messages:
        dot_msgs.extend(extra_dot_messages)

    group_chats = [
        {"id": "room-dot", "title": "Dot", "messages": dot_msgs},
        {
            "id": "room-other",
            "title": "Team Standup",
            "messages": [
                {"id": "o1", "text": "Ignore multi-person room", "create_time": t0}
            ],
        },
    ]

    conversations = [
        {
            "id": "conv-rust",
            "title": "Rust Async Notes",
            "create_time": t0,
            "update_time": t0 + 60,
            "current_node": "n2",
            "mapping": {
                "n1": {
                    "id": "n1",
                    "parent": None,
                    "children": ["n2"],
                    "message": {
                        "id": "n1",
                        "author": {"role": "user"},
                        "create_time": t0,
                        "content": {
                            "content_type": "text",
                            "parts": [
                                "I am building a Rust audio synth called WaveForge on Arch Linux."
                            ],
                        },
                    },
                },
                "n2": {
                    "id": "n2",
                    "parent": "n1",
                    "children": [],
                    "message": {
                        "id": "n2",
                        "author": {"role": "assistant"},
                        "create_time": t0 + 20,
                        "content": {
                            "content_type": "text",
                            "parts": [
                                "WaveForge sounds awesome! Let's plan its DSP graph."
                            ],
                        },
                    },
                },
            },
        }
    ]

    deck_state = {
        "presentationState": {
            "slideOrder": ["s1", "s2"],
            "slidesById": {
                "s1": {
                    "title": "WaveForge Roadmap",
                    "body": "Q4 DSP architecture goals.",
                },
                "s2": {
                    "title": "Audio Graph",
                    "body": "Zero-allocation lock-free ring buffer.",
                },
            },
        }
    }
    yjs_bytes = encode_yjs_map_update(
        "presentation",
        {"presentationState": deck_state["presentationState"]},
    )
    yjs_b64 = base64.b64encode(yjs_bytes).decode("ascii")

    files: dict[str, bytes | str] = {
        "group_chats.json": json.dumps(group_chats),
        "conversations-000.json": json.dumps(conversations),
        "library_files.json": json.dumps(
            [
                {
                    "id": "file-art-1",
                    "file_name": "album_cover_v1.png",
                    "mime_type": "image/png",
                    "directory_id": "dir-unnamed-art",
                },
                {
                    "id": "file-art-2",
                    "file_name": "album_cover_v2.png",
                    "mime_type": "image/png",
                    "directory_id": "dir-unnamed-art",
                },
            ]
        ),
        "file-art-1.dat": TINY_PNG,
        "file-art-2.dat": TINY_PNG,
        "spaces/sp-1/metadata.json": json.dumps(
            {"id": "sp-1", "title": "Studio Notes", "root_page_id": "page-1"}
        ),
        "pages/page-1/metadata.json": json.dumps(
            {
                "id": "page-1",
                "title": "Studio Notes",
                "document_type": "page",
                "space_id": "sp-1",
            }
        ),
        "pages/page-1/content/current.json": json.dumps(
            {
                "projection": {
                    "title": "Studio Notes",
                    "markdown": "Primary studio runs a Focusrite Scarlett 4i4 and Moog Subsequent 37.",
                }
            }
        ),
        "pages/deck-1/metadata.json": json.dumps(
            {
                "id": "deck-1",
                "title": "WaveForge Deck",
                "document_type": "granola_presentation",
                "space_id": "sp-1",
            }
        ),
        "pages/deck-1/content/checkpoints/001.json": json.dumps(
            {"yjs_state_update": yjs_b64}
        ),
        "sites/recipe-box/project.json": json.dumps(
            {
                "id": "site-recipe",
                "slug": "recipe-box",
                "title": "Recipe Box",
                "description": "Personal dinner recipe tracker",
            }
        ),
        "sites/recipe-box/index.html": "<html><body><h1>Recipe Box</h1><p>Track weekly meals.</p></body></html>",
        "sites/recipe-box/app.js": "console.log('recipe box');",
    }
    return _write_zip(zip_path, files)


def test_full_corpus_import_progressive_persona_and_idempotent_monthly_reimport(
    tmp_path: Path,
):
    async def scenario():
        staging_dir = tmp_path / "staging"
        zip1 = _build_full_corpus_zip(staging_dir / "kadan" / f"{uuid4()}.zip")
        backend = FakeRunnerServices(staging_dir)
        inf = FakeInference()

        folder_namer_calls = 0
        persona_evolution_step = 0
        regular_chat_persona_gates: list[bool] = []
        space_docs_seen: list[str] = []
        site_docs_seen: list[str] = []

        orig_decisions = inf.decision_answers

        def _decision_handler(state: str, questions: list[dict[str, Any]]):
            # Record whether Regular Chat learning ever passes include_persona_gate=True.
            if "WaveForge" in state:
                regular_chat_persona_gates.append(
                    any(q["key"] == "should_update_persona" for q in questions)
                )

        async def _custom_decisions(state: str, questions: list[dict[str, Any]]):
            _decision_handler(state, questions)
            return await orig_decisions(state, questions)

        inf.decision_answers = _custom_decisions  # type: ignore[method-assign]

        def _complete_handler(
            sys_text: str, user_text: str, kwargs: dict[str, Any]
        ) -> str:
            nonlocal folder_namer_calls, persona_evolution_step
            low_sys = sys_text.lower()
            if "name folders" in low_sys:
                folder_namer_calls += 1
                return "Album Artwork"
            if "audit tentative speaker role labels" in low_sys:
                return json.dumps({"flips": []})
            if "progressively evolve an ai companion" in low_sys:
                persona_evolution_step += 1
                if persona_evolution_step == 1:
                    return json.dumps(
                        {
                            "persona_markdown": (
                                "# Identity\n"
                                "- **Name:** Nova\n"
                                "- **User's Name:** Sam\n"
                                "- **Vibe & Tone:** Warm and sharp\n"
                                "- **Role:** TODO\n"
                                "- **Communication Style:** Punchy with dry humor\n"
                                "- **Appearance:** TODO"
                            ),
                            "agent_name": "Nova",
                        }
                    )
                return json.dumps({"persona_markdown": None, "agent_name": None})
            if "imported user document" in low_sys:
                space_docs_seen.append(user_text)
                title = (
                    "WaveForge Deck Knowledge"
                    if "slide deck" in user_text.lower()
                    else "Studio Gear Setup"
                )
                return json.dumps(
                    {
                        "episode": None,
                        "episode_entities": [],
                        "candidates": [
                            {
                                "kind": "fact",
                                "memory_type": "project",
                                "profile_slot": None,
                                "title": title,
                                "markdown": f"Distilled from Space: {title}.",
                                "entities": ["WaveForge"],
                                "cues": ["studio audio setup"],
                                "tags": ["space-import"],
                                "confidence": 0.85,
                            }
                        ],
                    }
                )
            if "summarize an imported interactive web site" in low_sys:
                site_docs_seen.append(user_text)
                return json.dumps(
                    {
                        "episode": "Imported Recipe Box site.",
                        "episode_entities": ["Recipe Box", "recipe-box"],
                        "candidates": [
                            {
                                "kind": "fact",
                                "memory_type": "project",
                                "profile_slot": None,
                                "title": "Site: Recipe Box",
                                "markdown": "Site 'Recipe Box' (slug `recipe-box`) tracks personal weekly dinner meals via index.html and app.js.",
                                "entities": ["Recipe Box", "recipe-box"],
                                "cues": ["recipe box site", "dinner tracker site"],
                                "tags": ["site", "chatgpt-import"],
                                "confidence": 0.9,
                            }
                        ],
                    }
                )
            if "reconcile newly extracted memory candidates" in low_sys:
                return json.dumps(
                    {"decisions": [{"candidate_index": 0, "operation": "add"}]}
                )
            # Conversation memory extraction (Dot Chat + Regular Chat)
            if "WaveForge" in user_text:
                return json.dumps(
                    {
                        "episode": "2026-09-01 Discussed WaveForge Rust synth.",
                        "episode_entities": ["WaveForge", "Rust"],
                        "candidates": [
                            {
                                "kind": "fact",
                                "memory_type": "project",
                                "profile_slot": "projects",
                                "title": "WaveForge Rust Synth",
                                "markdown": "Sam is building WaveForge, a Rust audio synth on Arch Linux.",
                                "entities": ["Sam", "WaveForge", "Rust"],
                                "cues": ["rust audio synth", "waveforge project"],
                                "tags": ["rust"],
                                "confidence": 0.9,
                            }
                        ],
                    }
                )
            return json.dumps(
                {
                    "episode": "2026-09-01 Sam named assistant Nova.",
                    "episode_entities": ["Sam", "Nova"],
                    "candidates": [
                        {
                            "kind": "fact",
                            "memory_type": "identity",
                            "profile_slot": "identity",
                            "title": "User Identity",
                            "markdown": "The user is Sam and calls the assistant Nova.",
                            "entities": ["Sam", "Nova"],
                            "cues": ["user name sam", "assistant name nova"],
                            "tags": ["identity"],
                            "confidence": 0.92,
                        }
                    ],
                }
            )

        inf.complete_handler = _complete_handler
        dream_calls = 0

        class _CountingDreamer(MemoryDreamer):
            async def dream_agent(self, agent_key, *, model_id=None, now=None):
                nonlocal dream_calls
                dream_calls += 1
                return True

        dreamer = _CountingDreamer(backend, inference=inf)
        worker = ChatGptImportWorker(
            backend,
            inference=inf,
            memory_queue=MemoryQueue(backend, inference=inf),
            memory_dreamer=dreamer,
            dream_every_dot_slices=1,
            yield_seconds=0.0,
        )

        # ── Month 1 Full Import ──────────────────────────────────────────────
        job1 = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=[
                    "images_library",
                    "spaces_pages",
                    "regular_chat",
                    "sites",
                    "dot_chat",
                ],
                selected_dot_room_id="room-dot",
                staged_zip_path=str(zip1),
                source_filename="month1.zip",
            ),
        )
        done1 = await worker.process_job(job1)
        assert done1.status == "completed"
        assert done1.staged_zip_path is None
        assert not zip1.exists()  # Staged zip cleaned up on completion!
        assert done1.summary.memories_learned >= 4
        assert done1.summary.headline

        # LLM folder naming created "Album Artwork" and cached in ledger.
        assert folder_namer_calls == 1
        assert any(f.title == "Album Artwork" for f in backend.folders.values())
        assert (LEDGER_LIBRARY_DIRECTORY, "dir-unnamed-art") in backend.ledger

        # Dot Chat: 4 messages imported chronologically; ignored room never imported.
        assert len(backend.primary_conversation.messages) == 4
        assert all(
            "Ignore multi-person room" not in m.content
            for m in backend.primary_conversation.messages
        )
        assert [m.role for m in backend.primary_conversation.messages] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]

        # Progressive persona evolved + renamed default agent + natural gap-filling onboarding for Role & Appearance.
        assert backend.agent_record.name == "Nova"
        assert backend.persona_resource is not None
        assert "**Name:** Nova" in backend.persona_resource.markdown
        assert "**User's Name:** Sam" in backend.persona_resource.markdown
        assert "# Onboarding" in backend.persona_resource.markdown
        assert "Role, Appearance" in backend.persona_resource.markdown
        assert dream_calls >= 1

        # Regular Chat learned strictly with include_persona_gate=False and advanced memory_cursor.
        assert regular_chat_persona_gates and all(
            not g for g in regular_chat_persona_gates
        )
        rc_thread = next(iter(backend.threads.values()))
        assert rc_thread.memory_cursor_seq == rc_thread.message_count == 2

        # Space page + decoded Yjs slide deck both distilled into Memory v2 (packed cleanly in wave).
        assert 1 <= len(space_docs_seen) <= 2
        assert any(
            "Studio Notes" in doc and "Scarlett 4i4" in doc for doc in space_docs_seen
        )
        assert any(
            "WaveForge Roadmap" in doc and "lock-free ring buffer" in doc
            for doc in space_docs_seen
        )

        # Site summarized with title, slug, purpose, and structure.
        assert len(site_docs_seen) == 1
        assert "Recipe Box" in site_docs_seen[0]
        assert "recipe-box" in site_docs_seen[0]
        assert any("recipe-box" in m.markdown for m in backend.memories.values())

        # ── Month 2 Re-Import (Idempotent Delta) ─────────────────────────────
        # Add a live Kadan message between Month 1 and Month 2 to verify chronological interleaving!
        live_ts = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
        live_msg = Message(
            id=uuid4(),
            role="user",
            content="Live Kadan chat message in mid-September",
            created_at=live_ts,
        )
        backend.primary_conversation = backend.primary_conversation.model_copy(
            update={
                "messages": [*backend.primary_conversation.messages, live_msg],
                "version": backend.primary_conversation.version + 1,
            }
        )

        # Month 2 export has the 4 old Dot messages + 2 new Dot messages (one before live_msg, one after).
        t_mid = datetime(2026, 9, 10, 12, 0, tzinfo=UTC).timestamp()
        t_new = datetime(2026, 10, 1, 12, 0, tzinfo=UTC).timestamp()
        zip2 = _build_full_corpus_zip(
            staging_dir / "kadan" / f"{uuid4()}.zip",
            extra_dot_messages=[
                {"id": "d5", "text": "Early September note", "create_time": t_mid},
                {
                    "id": "d6",
                    "text": "Here's an October follow-up!",
                    "create_time": t_new,
                },
            ],
        )

        decisions_before_m2 = len(inf.decision_calls)
        folder_calls_before_m2 = folder_namer_calls
        space_before_m2 = len(space_docs_seen)
        site_before_m2 = len(site_docs_seen)

        job2 = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=[
                    "images_library",
                    "spaces_pages",
                    "regular_chat",
                    "sites",
                    "dot_chat",
                ],
                selected_dot_room_id="room-dot",
                staged_zip_path=str(zip2),
                source_filename="month2.zip",
            ),
        )
        done2 = await worker.process_job(job2)
        assert done2.status == "completed"
        assert not zip2.exists()

        # Folder namer was NOT called again (ledger reused existing Album Artwork folder).
        assert folder_namer_calls == folder_calls_before_m2
        # Space and Sites were already imported -> skipped, not re-learned!
        assert len(space_docs_seen) == space_before_m2
        assert len(site_docs_seen) == site_before_m2

        # Dot Chat skipped 4 existing messages and ONLY attributed + interleaved the 2 new messages!
        assert done2.summary.categories["dot_chat"].skipped == 4
        assert done2.summary.categories["dot_chat"].imported == 2
        # Batched attribution targeted ONLY the 2 new messages (Pass 1 + Pass 2 over 2 targets, not 6!).
        dot_attr_calls_m2 = [
            c
            for c in inf.decision_calls[decisions_before_m2:]
            if any(
                q["key"] == "speaker_user_first" or q["key"].startswith("target_")
                for q in c[1]
            )
        ]
        assert len(dot_attr_calls_m2) == 2
        assert all(len(c[1]) == 2 for c in dot_attr_calls_m2)
        assert "[M0]: Early September note" in dot_attr_calls_m2[0][0]
        assert "[M1]: Here's an October follow-up!" in dot_attr_calls_m2[0][0]

        # Chronological interleave placed d5 BEFORE live_msg and d6 AFTER live_msg!
        contents = [m.content for m in backend.primary_conversation.messages]
        assert len(contents) == 7
        assert contents.index("Early September note") < contents.index(
            "Live Kadan chat message in mid-September"
        )
        assert contents.index(
            "Live Kadan chat message in mid-September"
        ) < contents.index("Here's an October follow-up!")

    asyncio.run(scenario())


# ── 6. Crash-Resumable Checkpoint Recovery Tests ──────────────────────────────


def test_crash_resumable_checkpoint_recovery_across_attribution_and_space_learning(
    tmp_path: Path,
):
    async def scenario():
        staging_dir = tmp_path / "staging"
        zip_path = _build_full_corpus_zip(staging_dir / "kadan" / f"{uuid4()}.zip")
        backend = FakeRunnerServices(staging_dir)
        inf = FakeInference()

        # Simulate a crash during Space learning after 1 of 2 items has been learned!
        space_calls = 0
        fail_once = True

        def _crashing_complete(
            sys_text: str, user_text: str, kwargs: dict[str, Any]
        ) -> str:
            nonlocal space_calls, fail_once
            if "imported user document" in sys_text.lower():
                space_calls += 1
                if space_calls == 2 and fail_once:
                    fail_once = False
                    raise ServiceError(
                        "Hikari restarting", 503, "inference_unavailable"
                    )
                return json.dumps(
                    {
                        "episode": None,
                        "episode_entities": [],
                        "candidates": [
                            {
                                "kind": "fact",
                                "memory_type": "fact",
                                "profile_slot": None,
                                "title": f"Space Doc {space_calls}",
                                "markdown": "Learned Space content.",
                                "entities": ["Studio"],
                                "cues": ["studio space"],
                                "tags": ["space-import"],
                                "confidence": 0.85,
                            }
                        ],
                    }
                )
            if "audit tentative speaker role labels" in sys_text.lower():
                return json.dumps({"flips": []})
            if "progressively evolve an ai companion" in sys_text.lower():
                return json.dumps({"persona_markdown": None, "agent_name": None})
            return json.dumps(
                {"episode": None, "episode_entities": [], "candidates": []}
            )

        inf.complete_handler = _crashing_complete
        worker1 = ChatGptImportWorker(
            backend, inference=inf, yield_seconds=0.0, space_wave_size=1
        )

        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["spaces_pages", "dot_chat"],
                selected_dot_room_id="room-dot",
                staged_zip_path=str(zip_path),
                source_filename="crash-test.zip",
            ),
        )

        # First attempt crashes on 2nd Space item (503 transient -> job stays running with checkpoint!).
        with pytest.raises(ServiceError) as exc:
            await worker1.process_job(job)
        assert exc.value.status == 503

        mid_job = await backend.chatgpt_imports.get_job("kadan", job.id)
        assert mid_job.status == "running"
        assert zip_path.exists()  # Zip preserved while still resumable!
        assert "spaces_pages" in mid_job.checkpoint["completed_deterministic"]
        assert mid_job.checkpoint["dot_chat"]["merged"] is True
        assert len(mid_job.checkpoint["learned_space_ids"]) == 1

        # Fresh worker restarts and resumes via `poll_once()`!
        attr_calls_before_resume = sum(
            1
            for _, qs in inf.decision_calls
            if any(
                q["key"] == "speaker_user_first" or q["key"].startswith("target_")
                for q in qs
            )
        )
        assert attr_calls_before_resume > 0
        worker2 = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        processed = await worker2.poll_once()
        assert processed == 1

        final_job = await backend.chatgpt_imports.get_job("kadan", job.id)
        assert final_job.status == "completed"
        assert not zip_path.exists()  # Cleaned up once completed!
        assert len(final_job.checkpoint["learned_space_ids"]) == 2
        # Dot attribution was NOT re-run on resume!
        attr_calls_after_resume = sum(
            1
            for _, qs in inf.decision_calls
            if any(
                q["key"] == "speaker_user_first" or q["key"].startswith("target_")
                for q in qs
            )
        )
        assert attr_calls_after_resume == attr_calls_before_resume
        # Space learning ran item 1 once, failed item 2 once, retried ONLY item 2 once -> 3 calls total (not 4).
        assert space_calls == 3

    asyncio.run(scenario())


def test_fatal_missing_zip_marks_job_failed_cleanly(tmp_path: Path):
    async def scenario():
        staging_dir = tmp_path / "staging"
        backend = FakeRunnerServices(staging_dir)
        worker = ChatGptImportWorker(
            backend, inference=FakeInference(), yield_seconds=0.0
        )
        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["dot_chat"],
                staged_zip_path=str(staging_dir / "kadan" / "missing.zip"),
                source_filename="missing.zip",
            ),
        )
        failed = await worker.process_job(job)
        assert failed.status == "failed"
        assert failed.staged_zip_path is None
        assert failed.error and "missing" in failed.error.lower()

    asyncio.run(scenario())


# ── 7. Interactive Priority Yielding & RunnerServices Wiring Tests ────────────


def test_interactive_priority_yielding_and_preemption(tmp_path: Path):
    async def scenario():
        staging_dir = tmp_path / "staging"
        zip_path = _build_full_corpus_zip(staging_dir / "kadan" / f"{uuid4()}.zip")
        backend = FakeRunnerServices(staging_dir)
        inf = FakeInference()
        worker = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.005)

        # Simulate interactive Dot chat run active on first 2 checks, then idle.
        checks = 0
        live_run = AgentRun(
            id=uuid4(),
            agent_key="kadan",
            conversation_id=backend.primary_conversation.id,
            status="running",
            owner_id=uuid4(),
            lease_expires_at=NOW + timedelta(seconds=60),
            version=1,
            created_at=NOW,
            updated_at=NOW,
        )

        async def _flapping_interactive() -> bool:
            nonlocal checks
            checks += 1
            if checks <= 2:
                backend.active_runs = [live_run]
                return True
            backend.active_runs = []
            return False

        worker._has_interactive_work = _flapping_interactive  # type: ignore[method-assign]

        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["sites"],
                staged_zip_path=str(zip_path),
                source_filename="yield.zip",
            ),
        )
        done = await worker.process_job(job)
        assert done.status == "completed"
        assert worker.yield_count >= 2

        # Test preempt() mid-flight during poll_once(): leaves job running (never failed) for resume!
        zip_path2 = _build_full_corpus_zip(staging_dir / "kadan" / f"{uuid4()}.zip")
        job2 = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["sites"],
                staged_zip_path=str(zip_path2),
                source_filename="preempt.zip",
            ),
        )
        started = asyncio.Event()
        gate = asyncio.Event()

        async def _slow_process(j, **kw):
            started.set()
            await gate.wait()
            return j

        worker2 = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        worker2.process_job = _slow_process  # type: ignore[method-assign]
        poll_task = asyncio.create_task(worker2.poll_once())
        await started.wait()
        assert worker2.has_active_jobs()
        assert worker2.active_agent_keys() == {"kadan"}
        assert worker2.preempt() is True
        result = await poll_task
        assert result == 0
        assert not worker2.has_active_jobs()
        # Job stays queued/running and zip is still intact for resume.
        assert (
            await backend.chatgpt_imports.get_job("kadan", job2.id)
        ).status == "queued"
        assert zip_path2.exists()

    asyncio.run(scenario())


def test_runner_services_and_agent_runner_wiring():
    async def scenario():
        client = httpx.AsyncClient()
        try:
            settings = Settings(
                tsuchi_url="http://tsuchi.local",
                hikari_url="http://hikari.local",
            )
            services = RunnerServices(client, settings, uuid4(), runner_id="runner-1")
            assert isinstance(services.chatgpt_importer, ChatGptImportWorker)
            assert (
                services.chatgpt_importer._resolve_memory_queue()
                is services.memory_queue
            )
            assert (
                services.chatgpt_importer._resolve_memory_dreamer()
                is services.memory_dreamer
            )

            # RegularChatRunner._preempt_background_work() preempts chatgpt_importer.
            preempted = []
            services.chatgpt_importer.preempt = lambda: preempted.append("rc") or True  # type: ignore[method-assign]
            services.regular_chat_runner._preempt_background_work()
            assert preempted == ["rc"]

            # AgentRunner.reconcile() preempts chatgpt_importer when live runs are active.
            run = AgentRun(
                id=uuid4(),
                agent_key="kadan",
                conversation_id=uuid4(),
                status="queued",
                version=1,
                created_at=NOW,
                updated_at=NOW,
            )

            class _Boundary:
                def __init__(self) -> None:
                    self.owner = uuid4()
                    self.runs = SimpleNamespace(
                        owner=self.owner, process=self._noop_process
                    )
                    self.chatgpt_importer = SimpleNamespace(
                        preempt=lambda: preempted.append("dot")
                    )

                async def _noop_process(self, _run):
                    await asyncio.sleep(10)

                async def json_request(self, service, method, path, **kwargs):
                    if path == "/api/agent-runs":
                        return [run.model_dump(mode="json")]
                    return Runner(
                        runner_id="runner-1",
                        worker_id=self.owner,
                        capacity=5,
                        lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
                        agent_keys=["kadan"],
                    ).model_dump(mode="json")

            runner = AgentRunner(_Boundary(), RunnerSettings(_env_file=None))
            try:
                await runner.reconcile()
                assert "dot" in preempted
            finally:
                await runner.close()
        finally:
            await client.aclose()

    asyncio.run(scenario())


def test_space_and_site_memory_formatting_and_chunking():
    page = Resource(
        id=uuid4(),
        agent_key="kadan",
        kind=ResourceKind.SPACE,
        title="Home Lab",
        markdown="Paragraph one.\n\n" + ("Detail sentence. " * 40),
        version=1,
        created_at=NOW,
        updated_at=NOW,
    )
    page_text = format_space_resource_for_memory(page)
    assert "Imported Space page: Home Lab" in page_text
    chunks = chunk_document_text(page_text, max_chars=200, max_chunks=3)
    assert 2 <= len(chunks) <= 3
    assert all(len(c) <= 200 for c in chunks)

    deck = Resource(
        id=uuid4(),
        agent_key="kadan",
        kind=ResourceKind.DECK,
        title="Q4 Plan",
        deck=Deck(
            schema_version=1,
            width=1920,
            height=1080,
            slides=[
                Slide(
                    id=uuid4(),
                    layout="title",
                    title="Intro",
                    body="Key objectives",
                    notes="Mention timeline",
                    image_asset_id=None,
                )
            ],
        ),
        version=1,
        created_at=NOW,
        updated_at=NOW,
    )
    deck_text = format_space_resource_for_memory(deck)
    assert "Imported Space slide deck: Q4 Plan" in deck_text
    assert "Key objectives" in deck_text
    assert "Mention timeline" in deck_text

    site_id = uuid4()
    ver_id = uuid4()
    site = Site(
        id=site_id,
        agent_key="kadan",
        slug="budget-tracker",
        title="Budget Tracker",
        description="Monthly household budget",
        current_version_id=ver_id,
        current_version=SiteVersion(
            id=ver_id,
            site_id=site_id,
            version_number=1,
            summary="Imported from ChatGPT",
            entry_file="index.html",
            file_count=1,
            total_bytes=100,
            source="import",
            created_at=NOW,
        ),
        created_at=NOW,
        updated_at=NOW,
    )
    dossier = format_site_for_memory(
        site,
        [
            SiteFileEntry(
                path="index.html",
                size_bytes=100,
                sha256="a" * 64,
                media_type="text/html",
            )
        ],
        {"index.html": "Budget Tracker monthly expenses"},
    )
    assert "Budget Tracker" in dossier
    assert "budget-tracker" in dossier
    assert "index.html" in dossier


def test_progressive_multi_slice_persona_evolution_and_mid_dot_crash_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    async def scenario():
        import kadan.runner.chatgpt_import as runner_mod

        # Force batches of 2 attribution messages (checkpointed after each batch) and 2 messages per replay slice
        # so we exercise multi-slice progressive persona evolution AND mid-attribution/mid-replay recovery!
        monkeypatch.setattr(runner_mod, "ATTRIBUTION_BATCH_SIZE", 2)
        orig_select = runner_mod.select_turn_slice
        monkeypatch.setattr(
            runner_mod,
            "select_turn_slice",
            lambda msgs: orig_select(msgs, max_messages=2),
        )

        t0 = datetime(2026, 8, 1, 9, 0, tzinfo=UTC).timestamp()
        group_chats = [
            {
                "id": "dot-solo",
                "title": "Dot",
                "messages": [
                    {
                        "id": "m1",
                        "text": "Call yourself Echo and I'm Maya.",
                        "create_time": t0,
                    },
                    {
                        "id": "m2",
                        "text": "Got it, Maya! I'm Echo.",
                        "create_time": t0 + 10,
                    },
                    {
                        "id": "m3",
                        "text": "I love a calm, reflective tone and short replies.",
                        "create_time": t0 + 86400,
                    },
                    {
                        "id": "m4",
                        "text": "Sure! Calm and concise it is.",
                        "create_time": t0 + 86410,
                    },
                    {
                        "id": "m5",
                        "text": "Picture yourself as a blue heron, my writing partner.",
                        "create_time": t0 + 172800,
                    },
                    {
                        "id": "m6",
                        "text": "Here's to writing together as a blue heron!",
                        "create_time": t0 + 172810,
                    },
                ],
            }
        ]
        staging_dir = tmp_path / "staging"
        zip_path = _write_zip(
            staging_dir / "kadan" / f"{uuid4()}.zip",
            {"group_chats.json": json.dumps(group_chats)},
        )
        backend = FakeRunnerServices(staging_dir)
        inf = FakeInference()

        # Crash once during attribution on the 2nd batch (after checkpointing first 2 messages!),
        # and once during replay on the 2nd slice!
        attr_batch_states: list[str] = []
        crashed_attr = False
        persona_slices_seen: list[str] = []
        crashed_replay = False

        orig_decisions = inf.decision_answers

        async def _crashing_decisions(state: str, questions: list[dict[str, Any]]):
            nonlocal crashed_attr
            is_pass1 = bool(
                questions
                and questions[0]["key"] == "target_0"
                and questions[0]["options"][0]["key"] == "user"
            )
            if is_pass1:
                attr_batch_states.append(state)
                if len(attr_batch_states) == 2 and not crashed_attr:
                    crashed_attr = True
                    raise ServiceError("Temporary Hikari pause", 503)
            return await orig_decisions(state, questions)

        inf.decision_answers = _crashing_decisions  # type: ignore[method-assign]

        def _evolving_complete(
            sys_text: str, user_text: str, kwargs: dict[str, Any]
        ) -> str:
            nonlocal crashed_replay
            low = sys_text.lower()
            if "audit tentative speaker role labels" in low:
                return json.dumps({"flips": []})
            if "progressively evolve an ai companion" in low:
                persona_slices_seen.append(user_text)
                step = len(persona_slices_seen)
                if step == 1:
                    return json.dumps(
                        {
                            "persona_markdown": (
                                "# Identity\n"
                                "- **Name:** Echo\n"
                                "- **User's Name:** Maya\n"
                                "- **Vibe & Tone:** TODO\n"
                                "- **Role:** TODO\n"
                                "- **Communication Style:** TODO\n"
                                "- **Appearance:** TODO"
                            ),
                            "agent_name": "Echo",
                        }
                    )
                if step == 2 and not crashed_replay:
                    crashed_replay = True
                    raise ServiceError("Transient restart mid-replay", 503)
                episode_part = user_text.split("Chronological chat episode:", 1)[-1]
                if "calm" in episode_part.lower():
                    # Verify step 2 sees the evolved persona from step 1!
                    assert "**Name:** Echo" in user_text
                    return json.dumps(
                        {
                            "persona_markdown": (
                                "# Identity\n"
                                "- **Name:** Echo\n"
                                "- **User's Name:** Maya\n"
                                "- **Vibe & Tone:** Calm and reflective\n"
                                "- **Role:** TODO\n"
                                "- **Communication Style:** Short, thoughtful replies\n"
                                "- **Appearance:** TODO"
                            ),
                            "agent_name": None,
                        }
                    )
                # Final slice fills remaining Role & Appearance -> complete persona!
                assert "Calm and reflective" in user_text
                return json.dumps(
                    {
                        "persona_markdown": (
                            "# Identity\n"
                            "- **Name:** Echo\n"
                            "- **User's Name:** Maya\n"
                            "- **Vibe & Tone:** Calm and reflective\n"
                            "- **Role:** Writing partner\n"
                            "- **Communication Style:** Short, thoughtful replies\n"
                            "- **Appearance:** Blue heron"
                        ),
                        "agent_name": None,
                    }
                )
            return json.dumps(
                {"episode": None, "episode_entities": [], "candidates": []}
            )

        inf.complete_handler = _evolving_complete

        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["dot_chat"],
                selected_dot_room_id=None,  # Auto-selects single Dot room!
                staged_zip_path=str(zip_path),
                source_filename="dot-only.zip",
            ),
        )

        # Crash 1: mid-attribution after 2 messages checkpointed.
        worker1 = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        with pytest.raises(ServiceError) as exc1:
            await worker1.process_job(job)
        assert exc1.value.status == 503
        mid1 = await backend.chatgpt_imports.get_job("kadan", job.id)
        assert len(mid1.checkpoint["dot_chat"]["attributed_roles"]) == 2
        assert mid1.checkpoint["dot_chat"]["merged"] is False

        # Crash 2: resumes attribution from message 3 (no re-attribution of 1-2!), merges all 6,
        # replays slice 1 (evolves Name+User), then crashes on slice 2!
        worker2 = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        with pytest.raises(ServiceError) as exc2:
            await worker2.process_job(mid1)
        assert exc2.value.status == 503
        mid2 = await backend.chatgpt_imports.get_job("kadan", job.id)
        assert mid2.checkpoint["dot_chat"]["merged"] is True
        assert mid2.checkpoint["dot_chat"]["replay_index"] == 2
        assert backend.agent_record.name == "Echo"

        # Resume 3: finishes slices 2 and 3 -> all 6 persona fields filled -> # Onboarding cleanly removed!
        worker3 = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        done = await worker3.process_job(mid2)
        assert done.status == "completed"
        assert not zip_path.exists()
        # Total Pass-1 attribution batch attempts: batch1 (m1-m2) + failed batch2 (m3-m4) + resumed batch2 (m3-m4) + batch3 (m5-m6) = 4 (never re-attributed m1-m2!).
        assert len(attr_batch_states) == 4
        assert (
            sum(1 for st in attr_batch_states if "[M0]: Call yourself Echo" in st) == 1
        )
        assert backend.persona_resource is not None
        assert "**Name:** Echo" in backend.persona_resource.markdown
        assert "**Role:** Writing partner" in backend.persona_resource.markdown
        assert "**Appearance:** Blue heron" in backend.persona_resource.markdown
        assert "# Onboarding" not in backend.persona_resource.markdown

    asyncio.run(scenario())


def test_site_minimal_fallback_memory_when_llm_returns_empty_candidates(tmp_path: Path):
    async def scenario():
        staging_dir = tmp_path / "staging"
        zip_path = _write_zip(
            staging_dir / "kadan" / f"{uuid4()}.zip",
            {
                "sites/minimal-app/project.json": json.dumps(
                    {
                        "id": "site-min",
                        "slug": "minimal-app",
                        "title": "Minimal App",
                        "description": "Quick prototype",
                    }
                ),
                "sites/minimal-app/index.html": "<html><body>Hi</body></html>",
            },
        )
        backend = FakeRunnerServices(staging_dir)
        inf = FakeInference()
        inf.complete_handler = lambda *_: json.dumps(
            {"episode": None, "episode_entities": [], "candidates": []}
        )
        worker = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["sites"],
                staged_zip_path=str(zip_path),
                source_filename="min-site.zip",
            ),
        )
        done = await worker.process_job(job)
        assert done.status == "completed"
        assert done.summary.categories["sites"].memories_learned == 1
        saved = list(backend.memories.values())
        assert len(saved) == 1
        assert saved[0].title == "Site: Minimal App"
        assert "minimal-app" in saved[0].markdown
        assert saved[0].profile_slot is None

    asyncio.run(scenario())


# ── 8. Batched KV-Cached Dot Attribution & Selective Post-Pass Audit Tests ────


def test_attribute_dot_batch_packs_24_turns_alternates_orderings_and_debias_borderline_only():
    async def scenario():
        # 30 messages total; attribute indices 3..26 (24 consecutive targets) with 3 before + 2 after context.
        msgs = [
            RawDotMessage(
                f"r:{i}",
                "r",
                (
                    f"User turn number {i} asking about topic {i}."
                    if i % 2 == 0
                    else f"Assistant reply number {i} explaining topic {i}."
                ),
                NOW + timedelta(seconds=i * 10),
                i,
            )
            for i in range(30)
        ]

        def _sigmoid(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-x))

        # Apply strong additive first-option bias (+1.8) on two borderline targets:
        # - local_i = 4 (even): Pass 1 is [user, assistant], true log-odds = -0.9 (assistant)
        # - local_i = 7 (odd):  Pass 1 is [assistant, user], true log-odds = +0.6 (user)
        # All other 22 targets are rock-solid (>= 0.97) in Pass 1 and must NOT enter Pass 2!
        pos_bias = 1.8
        borderline_true_ll = {4: -0.9, 7: 0.6}
        calls: list[tuple[str, list[dict[str, Any]]]] = []

        inf = FakeInference()

        def _handler(state: str, questions: list[dict[str, Any]]):
            calls.append((state, [dict(q) for q in questions]))
            # Verify strictly neutral formatting with zero identity hints.
            lower_state = state.lower()
            for forbidden in ("chatgpt", "dot", "kadan", "andrew", "persona"):
                assert forbidden not in lower_state
            assert len(state) <= ATTRIBUTION_BATCH_MAX_STATE_CHARS

            answers: list[dict[str, Any]] = []
            for q in questions:
                local_i = int(q["key"].removeprefix("target_"))
                assert f"[M{local_i}]" in q["instructions"]
                first_opt = q["options"][0]["key"]
                if local_i in borderline_true_ll:
                    true_ll = borderline_true_ll[local_i]
                    signed_bias = pos_bias if first_opt == "user" else -pos_bias
                    p_u = _sigmoid(true_ll + signed_bias)
                    p_a = 1.0 - p_u
                else:
                    # Global index = 3 + local_i: even global -> user (0.99), odd global -> assistant (0.985)
                    global_i = 3 + local_i
                    if global_i % 2 == 0:
                        p_u, p_a = 0.99, 0.01
                    else:
                        p_u, p_a = 0.015, 0.985
                winner = "user" if p_u >= p_a else "assistant"
                answers.append(
                    {
                        "key": q["key"],
                        "type": "Choice",
                        "value": winner,
                        "confidence": max(p_u, p_a),
                        "probabilities": {"user": p_u, "assistant": p_a},
                    }
                )
            return answers

        inf.decision_handler = _handler
        results = await attribute_dot_batch(inf, msgs, list(range(3, 27)))
        assert len(results) == ATTRIBUTION_BATCH_SIZE == 24
        assert [r.source_id for r in results] == [f"r:{i}" for i in range(3, 27)]

        # Exactly 2 decision calls: Pass 1 (all 24 targets) + Pass 2 (only borderline 4 & 7).
        assert len(calls) == 2
        pass1_state, pass1_qs = calls[0]
        pass2_state, pass2_qs = calls[1]

        # Pass 2 MUST reuse the exact identical `state` string for Inkling GPU KV prefix cache hit!
        assert pass2_state == pass1_state
        for ctx_label in (
            "[Context -3]:",
            "[Context -2]:",
            "[Context -1]:",
            "[Context +1]:",
            "[Context +2]:",
        ):
            assert ctx_label in pass1_state
        for local_i in range(24):
            assert f"[M{local_i}]:" in pass1_state

        # Pass 1 alternates [user, assistant] on even indices and [assistant, user] on odd indices.
        assert [q["key"] for q in pass1_qs] == [f"target_{i}" for i in range(24)]
        for i, q in enumerate(pass1_qs):
            expected_opts = (
                ["user", "assistant"] if i % 2 == 0 else ["assistant", "user"]
            )
            assert [o["key"] for o in q["options"]] == expected_opts

        # Pass 2 asks ONLY the borderline targets (< 0.97) with reversed option orderings!
        assert [q["key"] for q in pass2_qs] == ["target_4", "target_7"]
        assert [o["key"] for o in pass2_qs[0]["options"]] == ["assistant", "user"]
        assert [o["key"] for o in pass2_qs[1]["options"]] == ["user", "assistant"]

        # Verify exact symmetric_debiased_log_odds on both borderline targets (bias cancelled!).
        assert results[4].role == "assistant"
        assert math.isclose(results[4].log_odds, -0.9, abs_tol=1e-5)
        assert math.isclose(results[4].p_user, _sigmoid(-0.9), abs_tol=1e-5)

        assert results[7].role == "user"
        assert math.isclose(results[7].log_odds, 0.6, abs_tol=1e-5)
        assert math.isclose(results[7].p_user, _sigmoid(0.6), abs_tol=1e-5)

        # Verify rock-solid targets (>= 0.97) accepted Pass 1 directly with exact log-odds.
        assert results[0].role == "assistant"  # global idx 3 (odd)
        assert math.isclose(results[0].log_odds, math.log(0.015 / 0.985), abs_tol=1e-6)
        assert results[1].role == "user"  # global idx 4 (even)
        assert math.isclose(results[1].log_odds, math.log(0.99 / 0.01), abs_tol=1e-6)
        assert results[1].confidence >= ATTRIBUTION_SYMMETRIC_CONF_THRESHOLD

        # When every target has Pass 1 conf >= 0.97, Pass 2 is skipped completely (1 call total).
        calls.clear()
        borderline_true_ll.clear()
        rock_solid = await attribute_dot_batch(inf, msgs, list(range(3, 15)))
        assert len(rock_solid) == 12
        assert len(calls) == 1

    asyncio.run(scenario())


def test_attribute_dot_batch_respects_5200_char_budget_and_allows_single_long_message():
    async def scenario():
        # 24 long messages (700 chars each, truncated to 450 per target / 300 per context).
        long_msgs = [
            RawDotMessage(
                f"r:{i}",
                "r",
                f"Turn {i} " + ("alpha beta gamma delta " * 32),
                NOW + timedelta(seconds=i),
                i,
            )
            for i in range(24)
        ]

        # Verify plan_attribution_batches splits into multiple batches all <= 5,200 chars.
        planned = plan_attribution_batches(long_msgs, list(range(24)))
        assert len(planned) > 1
        assert [idx for batch in planned for idx in batch] == list(range(24))
        for batch in planned:
            assert 1 <= len(batch) <= ATTRIBUTION_BATCH_SIZE
            state = build_attribution_batch_window(long_msgs, batch)
            assert len(state) <= ATTRIBUTION_BATCH_MAX_STATE_CHARS

        inf = FakeInference()
        seen_states: list[str] = []

        def _solid_handler(state: str, questions: list[dict[str, Any]]):
            seen_states.append(state)
            return [
                {
                    "key": q["key"],
                    "type": "Choice",
                    "value": "user",
                    "confidence": 0.99,
                    "probabilities": {"user": 0.99, "assistant": 0.01},
                }
                for q in questions
            ]

        inf.decision_handler = _solid_handler
        results = await attribute_dot_batch(inf, long_msgs, list(range(24)))
        assert len(results) == 24
        assert [r.source_id for r in results] == [f"r:{i}" for i in range(24)]
        assert len(seen_states) == len(planned)
        assert all(len(s) <= ATTRIBUTION_BATCH_MAX_STATE_CHARS for s in seen_states)

        # Even if a single message exceeds a tiny custom budget, always allow at least 1 target!
        tiny_planned = plan_attribution_batches(long_msgs, [0, 1], max_state_chars=120)
        assert tiny_planned == [[0], [1]]

        # Non-contiguous target indices never merge across gaps (zero index-drift risk).
        gapped = plan_attribution_batches(long_msgs[:10], [0, 1, 5, 6, 7])
        assert gapped == [[0, 1], [5, 6, 7]]

    asyncio.run(scenario())


def test_attribute_dot_batch_422_recursive_halving_and_single_message_fallback():
    async def scenario():
        msgs = [
            RawDotMessage(
                f"r:{i}",
                "r",
                f"Message {i}: {'Sure! Here is help.' if i % 2 else 'Can you help me?'}",
                NOW + timedelta(seconds=i),
                i,
            )
            for i in range(12)
        ]

        # Case A: Older worker rejects > 4 questions with HTTP 422 -> recursively splits 12 -> 6 -> 3.
        inf_cap = FakeInference()
        seen_q_counts: list[int] = []

        def _cap_handler(state: str, questions: list[dict[str, Any]]):
            seen_q_counts.append(len(questions))
            if len(questions) > 4:
                raise ServiceError("Too many questions", 422, "decision_error")
            out: list[dict[str, Any]] = []
            for q in questions:
                local_i = int(q["key"].removeprefix("target_"))
                marker = f"[M{local_i}]:"
                line = next(ln for ln in state.splitlines() if ln.startswith(marker))
                is_assistant = "sure!" in line.lower()
                probs = (
                    {"user": 0.01, "assistant": 0.99}
                    if is_assistant
                    else {"user": 0.99, "assistant": 0.01}
                )
                out.append(
                    {
                        "key": q["key"],
                        "type": "Choice",
                        "value": "assistant" if is_assistant else "user",
                        "confidence": 0.99,
                        "probabilities": probs,
                    }
                )
            return out

        inf_cap.decision_handler = _cap_handler
        results_cap = await attribute_dot_batch(inf_cap, msgs, list(range(12)))
        assert [r.source_id for r in results_cap] == [f"r:{i}" for i in range(12)]
        assert [r.role for r in results_cap] == [
            "assistant" if i % 2 else "user" for i in range(12)
        ]
        # Saw 12 (422), halved to 6 (422), halved to 3 (succeeded 4 times).
        assert 12 in seen_q_counts
        assert 6 in seen_q_counts
        assert seen_q_counts.count(3) == 4

        # Case B: Batch format rejected even for size 1 with 422 -> falls back to `attribute_dot_message()`.
        inf_fallback = FakeInference()
        single_fallback_calls = 0

        def _fallback_handler(state: str, questions: list[dict[str, Any]]):
            nonlocal single_fallback_calls
            if any(q["key"].startswith("target_") for q in questions):
                raise ServiceError("Batch unsupported", 422, "decision_error")
            single_fallback_calls += 1
            assert [q["key"] for q in questions] == [
                "speaker_user_first",
                "speaker_assistant_first",
            ]
            target_line = next(
                ln for ln in state.splitlines() if ln.startswith("[TARGET]:")
            )
            is_assistant = "sure!" in target_line.lower()
            probs = (
                {"user": 0.1, "assistant": 0.9}
                if is_assistant
                else {"user": 0.9, "assistant": 0.1}
            )
            return [
                {
                    "key": q["key"],
                    "type": "Choice",
                    "value": "assistant" if is_assistant else "user",
                    "confidence": 0.9,
                    "probabilities": probs,
                }
                for q in questions
            ]

        inf_fallback.decision_handler = _fallback_handler
        results_fb = await attribute_dot_batch(inf_fallback, msgs, [0, 1, 2])
        assert single_fallback_calls == 3
        assert [r.source_id for r in results_fb] == ["r:0", "r:1", "r:2"]
        assert [r.role for r in results_fb] == ["user", "assistant", "user"]

    asyncio.run(scenario())


def test_chunk_needs_audit_rules_and_boundary_handling():
    # Empty chunk never needs audit.
    assert chunk_needs_audit([], []) is False

    # Clean high-confidence alternating chunk -> skip audit!
    assert (
        chunk_needs_audit(
            ["user", "assistant", "user", "assistant"],
            [0.88, 0.91, 0.85, 0.90],
            prev_role="assistant",
        )
        is False
    )

    # High-confidence 2-message burst (>= 0.95 on both turns) -> skip audit!
    assert (
        chunk_needs_audit(
            ["user", "user", "assistant"],
            [0.95, 0.98, 0.88],
            prev_role="assistant",
        )
        is False
    )

    # High-confidence 2-message burst across boundary (prev_role == chunk_roles[0], conf >= 0.95) -> skip audit!
    assert (
        chunk_needs_audit(
            ["user", "assistant", "user"],
            [0.95, 0.89, 0.92],
            prev_role="user",
        )
        is False
    )

    # Trigger 1: Any message below low_conf_threshold (0.85) triggers audit.
    assert (
        chunk_needs_audit(
            ["user", "assistant", "user"],
            [0.99, 0.84, 0.99],
            prev_role="assistant",
        )
        is True
    )

    # Trigger 2a: >= 3 consecutive identical roles inside chunk triggers audit even at 0.99 confidence.
    assert (
        chunk_needs_audit(
            ["assistant", "assistant", "assistant"],
            [0.99, 0.99, 0.99],
            prev_role="user",
        )
        is True
    )

    # Trigger 2b: >= 3 consecutive identical roles counting prev_role at chunk boundary triggers audit!
    assert (
        chunk_needs_audit(
            ["user", "user", "assistant"],
            [0.99, 0.99, 0.99],
            prev_role="user",
        )
        is True
    )

    # Trigger 3a: 2-turn same-speaker pair inside chunk where either turn has conf < 0.95 triggers audit.
    assert (
        chunk_needs_audit(
            ["user", "user", "assistant"],
            [0.94, 0.99, 0.99],
            prev_role="assistant",
        )
        is True
    )
    assert (
        chunk_needs_audit(
            ["user", "user", "assistant"],
            [0.99, 0.94, 0.99],
            prev_role="assistant",
        )
        is True
    )

    # Trigger 3b: 2-turn same-speaker pair across prev_role boundary with chunk_roles[0] < 0.95 triggers audit.
    assert (
        chunk_needs_audit(
            ["assistant", "user"],
            [0.94, 0.99],
            prev_role="assistant",
        )
        is True
    )


def test_dot_chat_pipeline_resumes_from_partial_checkpoint_and_skips_clean_audit_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    async def scenario():
        import kadan.runner.chatgpt_import as runner_mod

        monkeypatch.setattr(runner_mod, "DOT_AUDIT_CHUNK_SIZE", 4)
        t0 = datetime(2026, 9, 1, 10, 0, tzinfo=UTC).timestamp()

        # 8 alternating messages; m0..m3 already attributed in existing Tsuchi checkpoint!
        dot_msgs = [
            {
                "id": f"m{i}",
                "text": (
                    f"Question {i} from user."
                    if i % 2 == 0
                    else f"Sure! Answer {i} from assistant."
                ),
                "create_time": t0 + i * 30,
            }
            for i in range(8)
        ]
        staging_dir = tmp_path / "staging"
        zip_path = _write_zip(
            staging_dir / "kadan" / f"{uuid4()}.zip",
            {
                "group_chats.json": json.dumps(
                    [{"id": "room-dot", "title": "Dot", "messages": dot_msgs}]
                )
            },
        )
        backend = FakeRunnerServices(staging_dir)
        inf = FakeInference()

        def _high_conf_decisions(state: str, questions: list[dict[str, Any]]):
            answers: list[dict[str, Any]] = []
            for q in questions:
                if q["type"] != "Choice":
                    answers.append({"key": q["key"], "type": "Noul", "value": 0.1})
                    continue
                local_i = int(q["key"].removeprefix("target_"))
                marker = f"[M{local_i}]:"
                line = next(ln for ln in state.splitlines() if ln.startswith(marker))
                is_assistant = "sure!" in line.lower()
                # Make m6 borderline low-conf (0.78) to verify selective audit runs ONLY on chunk 2 (m4..m7),
                # while chunk 1 (m0..m3, all >= 0.98 alternating) skips the audit LLM call!
                if "Question 6" in line:
                    probs = {"user": 0.78, "assistant": 0.22}
                elif is_assistant:
                    probs = {"user": 0.01, "assistant": 0.99}
                else:
                    probs = {"user": 0.99, "assistant": 0.01}
                winner = "user" if probs["user"] >= probs["assistant"] else "assistant"
                answers.append(
                    {
                        "key": q["key"],
                        "type": "Choice",
                        "value": winner,
                        "confidence": max(probs.values()),
                        "probabilities": probs,
                    }
                )
            return answers

        inf.decision_handler = _high_conf_decisions

        audit_chunks_seen: list[str] = []

        def _audit_complete(
            sys_text: str, user_text: str, kwargs: dict[str, Any]
        ) -> str:
            if "audit tentative speaker role labels" in sys_text.lower():
                audit_chunks_seen.append(user_text)
                return json.dumps({"flips": []})
            return json.dumps({"persona_markdown": None, "agent_name": None})

        inf.complete_handler = _audit_complete

        # Simulate resuming from an existing Tsuchi checkpoint with m0..m3 already attributed!
        pre_attributed_roles = {
            f"room-dot:m{i}": ("assistant" if i % 2 else "user") for i in range(4)
        }
        pre_attributed_confs = {f"room-dot:m{i}": 0.99 for i in range(4)}

        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["dot_chat"],
                selected_dot_room_id="room-dot",
                staged_zip_path=str(zip_path),
                source_filename="resume-dot.zip",
                checkpoint={
                    "dot_chat": {
                        "room_id": "room-dot",
                        "attributed_roles": pre_attributed_roles,
                        "attributed_confidences": pre_attributed_confs,
                        "audit_completed_through": 0,
                        "merged": False,
                    }
                },
            ),
        )

        worker = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        done = await worker.process_job(job)
        assert done.status == "completed"

        # Attribution ran ONLY on m4..m7 (Pass 1 for 4 targets, Pass 2 for borderline m6 only)!
        attr_calls = [
            (st, qs)
            for st, qs in inf.decision_calls
            if any(q["key"].startswith("target_") for q in qs)
        ]
        assert len(attr_calls) == 2
        assert [q["key"] for q in attr_calls[0][1]] == [
            "target_0",
            "target_1",
            "target_2",
            "target_3",
        ]
        # Context before includes m1..m3 from the already-attributed prefix!
        assert "[Context -3]: Sure! Answer 1 from assistant." in attr_calls[0][0]
        assert "[Context -1]: Sure! Answer 3 from assistant." in attr_calls[0][0]
        assert "[M0]: Question 4 from user." in attr_calls[0][0]
        assert "[M3]: Sure! Answer 7 from assistant." in attr_calls[0][0]
        # Pass 2 re-evaluates ONLY target_2 (m6, conf=0.78 < 0.97) with identical state!
        assert attr_calls[1][0] == attr_calls[0][0]
        assert [q["key"] for q in attr_calls[1][1]] == ["target_2"]

        # Progress detail reported updated attribution total.
        assert any(
            (u.progress.categories.get("dot_chat").detail or "")
            == "Attributed 8 of 8 new messages"
            for u in backend.chatgpt_imports.update_history
            if u.progress.categories.get("dot_chat") is not None
        )

        # Selective audit: chunk 1 (m0..m3, clean alternating 0.99) SKIPPED LLM call;
        # chunk 2 (m4..m7, contains m6 conf 0.78 < 0.85) RAN LLM call!
        assert len(audit_chunks_seen) == 1
        assert "Question 4 from user." in audit_chunks_seen[0]
        assert "Question 0 from user." not in audit_chunks_seen[0]

        # Both chunks still advanced audit_completed_through cleanly to 8.
        assert done.checkpoint["dot_chat"]["audit_completed_through"] == 8
        assert len(backend.primary_conversation.messages) == 8
        assert [m.role for m in backend.primary_conversation.messages] == [
            "assistant" if i % 2 else "user" for i in range(8)
        ]

    asyncio.run(scenario())


def test_attribute_dot_batch_handles_legacy_503_eight_question_worker_cap():
    async def scenario():
        msgs = [
            RawDotMessage(
                f"r:{i}",
                "r",
                f"Turn {i} content.",
                NOW + timedelta(seconds=i * 5),
                i,
            )
            for i in range(18)
        ]
        inf = FakeInference()
        seen_batch_sizes: list[int] = []

        def _legacy_worker_decisions(state: str, questions: list[dict[str, Any]]):
            seen_batch_sizes.append(len(questions))
            if len(questions) > 8:
                raise ServiceError(
                    "Decisions require one to eight questions.",
                    503,
                    "worker_error",
                )
            return [
                {
                    "key": q["key"],
                    "type": "Choice",
                    "value": "assistant" if int(q["key"].split("_")[1]) % 2 else "user",
                    "confidence": 0.99,
                    "probabilities": (
                        {"user": 0.01, "assistant": 0.99}
                        if int(q["key"].split("_")[1]) % 2
                        else {"user": 0.99, "assistant": 0.01}
                    ),
                }
                for q in questions
            ]

        inf.decision_handler = _legacy_worker_decisions
        cap = [24]
        results = await attribute_dot_batch(
            inf, msgs, list(range(18)), batch_cap_out=cap
        )
        assert len(results) == 18
        assert cap[0] == 8
        # First call attempts 18 -> 503 legacy cap -> splits directly into 8 + 8 + 2!
        assert seen_batch_sizes == [18, 8, 8, 2]

    asyncio.run(scenario())


def test_select_dot_replay_slice_packs_sessions_and_snaps_on_gaps():
    from kadan.runner.chatgpt_import import select_dot_replay_slice

    base = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    # 16 rapid messages (1 min apart), then a 2-hour gap, then 10 more messages.
    msgs = [
        Message(
            id=uuid4(),
            role="user" if i % 2 == 0 else "assistant",
            content=f"Session 1 message {i}",
            created_at=base + timedelta(minutes=i),
        )
        for i in range(16)
    ] + [
        Message(
            id=uuid4(),
            role="user" if i % 2 == 0 else "assistant",
            content=f"Session 2 message {i}",
            created_at=base + timedelta(hours=3, minutes=i),
        )
        for i in range(10)
    ]

    first = select_dot_replay_slice(msgs)
    assert len(first) == 16
    assert first[-1].content == "Session 1 message 15"
    second = select_dot_replay_slice(msgs[len(first) :])
    assert len(second) == 10
    assert second[0].content == "Session 2 message 0"


def test_dot_replay_wave_batches_kv_extract_honors_gate_and_survives_502(
    tmp_path: Path,
):
    from kadan.runner.chatgpt_import import (
        BULK_EXTRACT_CONVERSATION_KEY,
        BULK_EXTRACT_REASONING_TOKENS,
        BULK_RECONCILE_CONVERSATION_KEY,
    )

    async def scenario():
        # Start with a complete persona so wave-batching (wave_size > 1) activates immediately.
        full_persona = (
            "# Identity\n"
            "- **Name:** Echo\n"
            "- **User's Name:** Andrew\n"
            "- **Vibe & Tone:** Direct and warm\n"
            "- **Role:** Companion\n"
            "- **Communication Style:** Concise\n"
            "- **Appearance:** Blue heron"
        )
        t0 = datetime(2026, 10, 1, 9, 0, tzinfo=UTC).timestamp()
        # 3 distinct sessions separated by 2-hour gaps (each 12 messages -> 3 slices in one wave):
        # Session 1: low decision score (0.05) -> MUST be skipped even though >=4 user messages!
        # Session 2: high decision score (0.90) -> extracts & reconciles cleanly!
        # Session 3: high decision score (0.90) -> reconcile throws 502 twice -> falls back & advances!
        raw_msgs = []
        for s_idx, tag in enumerate(("CHITCHAT", "PREFERENCE", "FAILRECON")):
            for m_idx in range(12):
                raw_msgs.append(
                    {
                        "id": f"s{s_idx}-m{m_idx}",
                        "text": f"{tag} turn {m_idx}: concrete details here for session {s_idx}.",
                        "create_time": t0 + s_idx * 7200 + m_idx * 30,
                    }
                )
        staging_dir = tmp_path / "staging"
        zip_path = _write_zip(
            staging_dir / "kadan" / f"{uuid4()}.zip",
            {
                "group_chats.json": json.dumps(
                    [{"id": "dot", "title": "Dot", "messages": raw_msgs}]
                )
            },
        )
        backend = FakeRunnerServices(staging_dir, initial_persona=full_persona)
        inf = FakeInference()

        orig_decisions = inf.decision_answers

        async def _gated_decisions(state: str, questions: list[dict[str, Any]]):
            if questions and questions[0].get("key") == "should_save_memory":
                low_gate = "CHITCHAT" in state
                return [
                    {
                        "key": q["key"],
                        "type": "Noul",
                        "value": 0.05
                        if low_gate
                        else (0.90 if q["key"] != "should_update_persona" else 0.10),
                    }
                    for q in questions
                ]
            return await orig_decisions(state, questions)

        inf.decision_answers = _gated_decisions  # type: ignore[method-assign]

        call_order: list[tuple[str, str | None, bool, int | None]] = []

        def _wave_complete(
            sys_text: str, user_text: str, kwargs: dict[str, Any]
        ) -> str:
            low = sys_text.lower()
            if "audit tentative speaker role labels" in low:
                return json.dumps({"flips": []})
            if "reconcile newly extracted memory candidates" in low:
                call_order.append(
                    (
                        "reconcile",
                        kwargs.get("conversation_key"),
                        bool(kwargs.get("reuse_prefix")),
                        kwargs.get("reasoning_tokens"),
                    )
                )
                if "FailRecon Fact" in user_text:
                    raise ServiceError(
                        "Hikari inference error: chat_unexpected_control_token",
                        502,
                        "invalid_stream",
                    )
                return json.dumps(
                    {"decisions": [{"candidate_index": 0, "operation": "add"}]}
                )
            call_order.append(
                (
                    "extract",
                    kwargs.get("conversation_key"),
                    bool(kwargs.get("reuse_prefix")),
                    kwargs.get("reasoning_tokens"),
                )
            )
            if "PREFERENCE" in user_text:
                return json.dumps(
                    {
                        "episode": "2026-10-01 Andrew confirmed morning call preference.",
                        "episode_entities": ["Andrew"],
                        "candidates": [
                            {
                                "kind": "fact",
                                "memory_type": "preference",
                                "profile_slot": "preferences",
                                "title": "Morning Call Preference",
                                "markdown": "Andrew prefers morning voice calls for planning.",
                                "entities": ["Andrew"],
                                "cues": ["morning calls"],
                                "tags": ["preference"],
                                "confidence": 0.9,
                            }
                        ],
                    }
                )
            return json.dumps(
                {
                    "episode": None,
                    "episode_entities": [],
                    "candidates": [
                        {
                            "kind": "fact",
                            "memory_type": "preference",
                            "profile_slot": "preferences",
                            "title": "FailRecon Fact",
                            "markdown": "Fallback fact that should still save after 502 reconcile.",
                            "entities": ["Andrew"],
                            "cues": ["fallback fact"],
                            "tags": ["preference"],
                            "confidence": 0.85,
                        }
                    ],
                }
            )

        # Capture conversation_key inside complete_calls by wrapping complete_text.
        async def _recording_complete(
            messages: list[Any],
            model_id: str | None,
            conversation_key: str | None = None,
            **kwargs: Any,
        ) -> str:
            kwargs_with_key = {**kwargs, "conversation_key": conversation_key}
            sys_text = str(messages[0].content) if messages else ""
            user_text = str(messages[-1].content) if len(messages) > 1 else ""
            inf.complete_calls.append((sys_text, user_text, kwargs_with_key))
            return _wave_complete(sys_text, user_text, kwargs_with_key)

        inf.complete_text = _recording_complete  # type: ignore[method-assign]

        # Seed one existing preference so reconcile runs for both sessions.
        await backend.json_request(
            "Tsuchi",
            "POST",
            "/api/agents/kadan/resources",
            json={
                "kind": "memory",
                "title": "Existing Preference",
                "markdown": "Andrew likes concise messages.",
                "memory_type": "preference",
                "profile_slot": "preferences",
                "entities": ["Andrew"],
                "cues": ["concise messages"],
                "tags": ["preference"],
            },
        )

        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["dot_chat"],
                staged_zip_path=str(zip_path),
                source_filename="wave.zip",
            ),
        )
        worker = ChatGptImportWorker(
            backend,
            inference=inf,
            yield_seconds=0.0,
            dream_every_dot_messages=1000,
        )
        done = await worker.process_job(job, model_id="qwen4-35b-q4-engram-q8")

        assert done.status == "completed"
        assert done.checkpoint["dot_chat"]["replay_index"] == 36
        # Session 1 (CHITCHAT) was skipped -> only 2 extract calls, BOTH ran BEFORE reconcile!
        extracts = [c for c in call_order if c[0] == "extract"]
        reconciles = [c for c in call_order if c[0] == "reconcile"]
        assert len(extracts) == 2
        assert all(
            ck == BULK_EXTRACT_CONVERSATION_KEY
            and rp is True
            and rt == BULK_EXTRACT_REASONING_TOKENS
            for _, ck, rp, rt in extracts
        )
        # Wave order: both extracts ran before the first reconcile!
        assert [c[0] for c in call_order[:2]] == ["extract", "extract"]
        assert reconciles[0][1] == BULK_RECONCILE_CONVERSATION_KEY
        assert reconciles[0][2] is True
        # FailRecon retried once with reuse_prefix=False then saved via direct fallback instead of deadlocking!
        assert any(rp is False for _, _, rp, _ in reconciles)
        assert any(
            m.title == "Morning Call Preference" for m in backend.memories.values()
        )
        assert any(m.title == "FailRecon Fact" for m in backend.memories.values())
        assert any("Reconciliation fallback" in w for w in done.summary.warnings)

    asyncio.run(scenario())


def test_import_completion_clears_frozen_core_memories_snapshot(tmp_path: Path):
    async def scenario():
        backend = FakeRunnerServices(tmp_path)
        backend.primary_conversation = backend.primary_conversation.model_copy(
            update={
                "core_memories_snapshot": "",
                "core_memories_refreshed_at": NOW,
            }
        )

        async def _all_conversations(_agent_key: str, _kind: Any) -> list[Any]:
            return [backend.primary_conversation]

        backend.conversations.all = _all_conversations
        worker = ChatGptImportWorker(backend, inference=FakeInference())
        await worker._clear_conversation_memory_snapshots(backend.agent_key)
        assert backend.primary_conversation.core_memories_snapshot is None
        assert backend.primary_conversation.core_memories_refreshed_at is None

    asyncio.run(scenario())


def test_pack_space_document_chunks_and_decision_excerpt():
    long_doc = "HEADER " + ("alpha " * 600) + " TAIL_END"
    excerpt = format_document_decision_excerpt(long_doc, max_chars=400)
    assert len(excerpt) <= 400
    assert excerpt.startswith("HEADER")
    assert excerpt.endswith("TAIL_END")

    id1, id2, id3, id4 = uuid4(), uuid4(), uuid4(), uuid4()
    items = [
        (id1, "Doc 1", NOW, "a" * 300),
        (id2, "Doc 2", NOW, "b" * 300),
        (id3, "Doc 3", NOW, "c" * 300),
        (id4, "Doc 4", NOW, "d" * 1200),
    ]
    bundles = pack_space_document_chunks(items, max_chars=900, max_docs=2)
    assert [len(b) for b in bundles] == [2, 1, 1]
    assert "=== Document 1 of 2: Doc 1 ===" in format_packed_space_documents(bundles[0])
    assert "=== Document 2 of 2: Doc 2 ===" in format_packed_space_documents(bundles[0])
    assert format_packed_space_documents(bundles[2]) == "d" * 1200


def test_regular_chat_learning_wave_batches_decisions_extracts_and_reconciles(
    tmp_path: Path,
):
    from kadan.runner.chatgpt_import import (
        BULK_EXTRACT_CONVERSATION_KEY,
        BULK_RECONCILE_CONVERSATION_KEY,
    )

    async def scenario():
        backend = FakeRunnerServices(tmp_path)
        inf = FakeInference()
        call_order: list[tuple[str, str | None, bool]] = []

        t_skip = (
            await backend.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title="Throwaway")
            )
        ).thread
        await backend.regular_chat.import_messages(
            "kadan",
            t_skip.id,
            RegularChatMessageImportRequest(
                messages=[
                    {
                        "role": "user",
                        "content": "SKIPME hello there",
                        "created_at": NOW,
                    },
                    {
                        "role": "assistant",
                        "content": "Hi!",
                        "created_at": NOW + timedelta(seconds=5),
                    },
                ]
            ),
        )

        t_a = (
            await backend.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title="Tea Prefs")
            )
        ).thread
        await backend.regular_chat.import_messages(
            "kadan",
            t_a.id,
            RegularChatMessageImportRequest(
                messages=[
                    {
                        "role": "user",
                        "content": "KEEP_A I drink roasted oolong tea every morning.",
                        "created_at": NOW,
                    },
                    {
                        "role": "assistant",
                        "content": "Noted!",
                        "created_at": NOW + timedelta(seconds=5),
                    },
                ]
            ),
        )

        t_b = (
            await backend.regular_chat.create_thread(
                "kadan", RegularChatThreadCreate(title="Desk Setup")
            )
        ).thread
        await backend.regular_chat.import_messages(
            "kadan",
            t_b.id,
            RegularChatMessageImportRequest(
                messages=[
                    {
                        "role": "user",
                        "content": "KEEP_B My main workstation runs Arch Linux with an RTX 5090.",
                        "created_at": NOW,
                    },
                    {
                        "role": "assistant",
                        "content": "Got it!",
                        "created_at": NOW + timedelta(seconds=5),
                    },
                ]
            ),
        )

        # Seed a neighbor so Stage 2 reconcile actually invokes the LLM on both chats.
        await backend.json_request(
            "Tsuchi",
            "POST",
            "/api/agents/kadan/resources",
            json={
                "kind": "memory",
                "title": "Roasted Oolong Tea Workstation Setup",
                "markdown": "Previous note about roasted oolong tea and Arch Linux RTX workstation.",
                "memory_type": "preference",
                "profile_slot": "preferences",
                "entities": ["Andrew", "Arch Linux"],
                "cues": ["roasted oolong tea", "Arch Linux workstation"],
                "tags": ["preference"],
            },
        )

        def dec_handler(state: str, questions: list[dict[str, Any]]):
            call_order.append(("decision", None, False))
            # Regular Chat must never ask for persona updates.
            assert all(q["key"] != "should_update_persona" for q in questions)
            val = 0.05 if "SKIPME" in state else 0.92
            return [{"key": q["key"], "type": "Noul", "value": val} for q in questions]

        def comp_handler(sys_text: str, user_text: str, kwargs: dict[str, Any]):
            ck = kwargs.get("conversation_key")
            rp = bool(kwargs.get("reuse_prefix"))
            if (
                "reconcile" in sys_text.lower()
                or "existing memories" in sys_text.lower()
            ):
                call_order.append(("reconcile", ck, rp))
                return json.dumps(
                    {"decisions": [{"candidate_index": 0, "operation": "add"}]}
                )
            call_order.append(("extract", ck, rp))
            if "KEEP_A" in user_text:
                return json.dumps(
                    {
                        "episode": None,
                        "episode_entities": [],
                        "candidates": [
                            {
                                "kind": "fact",
                                "memory_type": "preference",
                                "profile_slot": "preferences",
                                "title": "Roasted Oolong Tea",
                                "markdown": "Andrew drinks roasted oolong tea every morning.",
                                "entities": ["Andrew"],
                                "cues": ["roasted oolong tea"],
                                "tags": ["preference"],
                                "confidence": 0.9,
                            }
                        ],
                    }
                )
            return json.dumps(
                {
                    "episode": None,
                    "episode_entities": [],
                    "candidates": [
                        {
                            "kind": "fact",
                            "memory_type": "preference",
                            "profile_slot": "preferences",
                            "title": "Arch Linux Workstation",
                            "markdown": "Main workstation runs Arch Linux with an RTX 5090.",
                            "entities": ["Arch Linux"],
                            "cues": ["Arch Linux workstation"],
                            "tags": ["hardware"],
                            "confidence": 0.9,
                        }
                    ],
                }
            )

        inf.decision_handler = dec_handler
        inf.complete_handler = comp_handler

        worker = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        memory_queue = MemoryQueue(backend, inference=inf)
        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["regular_chat"],
                staged_zip_path=str(tmp_path / "dummy.zip"),
                source_filename="dummy.zip",
            ),
        )
        state = {
            "pending_memory_regular_chat": [str(t_skip.id), str(t_a.id), str(t_b.id)],
            "learned_regular_chat_ids": [],
            "category_stats": {"regular_chat": {"memories_learned": 0}},
            "warnings": [],
        }
        progress = ChatGptImportProgress(
            categories={
                "regular_chat": ChatGptImportCategoryProgress(
                    status="running", total_items=3, processed_items=3
                )
            }
        )

        async def _persist(**_kw: Any) -> ChatGptImportJob:
            return job

        await worker._learn_regular_chats(
            agent_key="kadan",
            state=state,
            progress=progress,
            memory_queue=memory_queue,
            model_id="qwen4-35b-q4-engram-q8",
            persist=_persist,
        )

        # Wave order: all 3 decisions first, then both KV-cached extracts, then both KV-cached reconciles!
        kinds = [c[0] for c in call_order]
        assert kinds[:3] == ["decision", "decision", "decision"]
        assert kinds[3:5] == ["extract", "extract"]
        assert kinds[5:] == ["reconcile", "reconcile"]
        assert all(
            ck == BULK_EXTRACT_CONVERSATION_KEY and rp is True
            for kind, ck, rp in call_order
            if kind == "extract"
        )
        assert all(
            ck == BULK_RECONCILE_CONVERSATION_KEY and rp is True
            for kind, ck, rp in call_order
            if kind == "reconcile"
        )
        assert len(state["learned_regular_chat_ids"]) == 3
        for tid in (t_skip.id, t_a.id, t_b.id):
            updated = await backend.regular_chat.get_thread("kadan", tid)
            assert updated.memory_cursor_seq == 2
        assert any(m.title == "Roasted Oolong Tea" for m in backend.memories.values())
        assert any(
            m.title == "Arch Linux Workstation" for m in backend.memories.values()
        )

    asyncio.run(scenario())


def test_space_learning_wave_gates_packs_and_falls_back_per_doc_on_bundle_error(
    tmp_path: Path,
):
    from kadan.runner.chatgpt_import import (
        BULK_DOC_CONVERSATION_KEY,
        BULK_RECONCILE_CONVERSATION_KEY,
    )

    async def scenario():
        backend = FakeRunnerServices(tmp_path)
        inf = FakeInference()

        # Create 3 Space pages: 1 boilerplate (gated out) + 2 compact passing pages (packed into 1 bundle).
        p_skip = await backend.space.create_page(
            "kadan",
            "PR Scratchpad",
            "BOILERPLATE raw build log output.",
            None,
        )
        p_a = await backend.space.create_page(
            "kadan",
            "Home Lab",
            "SPACE_A Home server runs Debian on 192.168.0.19 with 128 GB RAM.",
            None,
        )
        p_b = await backend.space.create_page(
            "kadan",
            "Garden Plan",
            "SPACE_B Spring raised beds will grow heirloom tomatoes and basil.",
            None,
        )

        # Seed a neighbor so reconciliation triggers LLM call and verifies BULK_RECONCILE key.
        await backend.json_request(
            "Tsuchi",
            "POST",
            "/api/agents/kadan/resources",
            json={
                "kind": "memory",
                "title": "Debian Home Server Garden Plan",
                "markdown": "Old note about Debian server 192.168.0.19 and heirloom tomatoes.",
                "memory_type": "project",
                "profile_slot": "projects",
                "entities": ["Debian", "192.168.0.19"],
                "cues": ["Debian home server", "heirloom tomatoes garden"],
                "tags": ["space-import"],
            },
        )

        events: list[tuple[str, str | None, bool, int]] = []
        bundle_failed_once = False

        def dec_handler(state: str, questions: list[dict[str, Any]]):
            events.append(("decision", None, False, len(state)))
            val = 0.05 if "BOILERPLATE" in state else 0.90
            return [{"key": q["key"], "type": "Noul", "value": val} for q in questions]

        def comp_handler(sys_text: str, user_text: str, kwargs: dict[str, Any]):
            nonlocal bundle_failed_once
            ck = kwargs.get("conversation_key")
            rp = bool(kwargs.get("reuse_prefix"))
            if (
                "reconcile" in sys_text.lower()
                or "existing memories" in sys_text.lower()
            ):
                events.append(("reconcile", ck, rp, len(user_text)))
                return json.dumps(
                    {"decisions": [{"candidate_index": 0, "operation": "add"}]}
                )
            events.append(("doc_extract", ck, rp, len(user_text)))
            if "=== Document 1 of 2:" in user_text and not bundle_failed_once:
                bundle_failed_once = True
                raise ServiceError(
                    "Transient bundle parse error", 502, "invalid_stream"
                )
            if "SPACE_A" in user_text:
                return json.dumps(
                    {
                        "episode": None,
                        "episode_entities": [],
                        "candidates": [
                            {
                                "kind": "fact",
                                "memory_type": "project",
                                "profile_slot": "projects",
                                "title": "Debian Home Server",
                                "markdown": "Home server runs Debian on 192.168.0.19 with 128 GB RAM.",
                                "entities": ["Debian", "192.168.0.19"],
                                "cues": ["Debian home server"],
                                "tags": ["space-import"],
                                "confidence": 0.9,
                            }
                        ],
                    }
                )
            return json.dumps(
                {
                    "episode": None,
                    "episode_entities": [],
                    "candidates": [
                        {
                            "kind": "fact",
                            "memory_type": "project",
                            "profile_slot": "projects",
                            "title": "Spring Garden Plan",
                            "markdown": "Spring raised beds will grow heirloom tomatoes and basil.",
                            "entities": ["Andrew"],
                            "cues": ["heirloom tomatoes garden"],
                            "tags": ["space-import"],
                            "confidence": 0.85,
                        }
                    ],
                }
            )

        inf.decision_handler = dec_handler
        inf.complete_handler = comp_handler

        worker = ChatGptImportWorker(backend, inference=inf, yield_seconds=0.0)
        memory_queue = MemoryQueue(backend, inference=inf)
        job = await backend.chatgpt_imports.create_job(
            "kadan",
            ChatGptImportJobCreate(
                selected_categories=["spaces_pages"],
                staged_zip_path=str(tmp_path / "dummy.zip"),
                source_filename="dummy.zip",
            ),
        )
        state = {
            "pending_memory_space_ids": [str(p_skip.id), str(p_a.id), str(p_b.id)],
            "learned_space_ids": [],
            "category_stats": {"spaces_pages": {"memories_learned": 0}},
            "warnings": [],
        }
        progress = ChatGptImportProgress(
            categories={
                "spaces_pages": ChatGptImportCategoryProgress(
                    status="running", total_items=3, processed_items=3
                )
            }
        )

        async def _persist(**_kw: Any) -> ChatGptImportJob:
            return job

        await worker._learn_space_items(
            agent_key="kadan",
            state=state,
            progress=progress,
            memory_queue=memory_queue,
            model_id="qwen4-35b-q4-engram-q8",
            persist=_persist,
        )

        kinds = [e[0] for e in events]
        # All 3 Decisions first, then packed extract (which triggers fallback into 2 solo extracts),
        # then both KV-cached reconciles!
        assert kinds[:3] == ["decision", "decision", "decision"]
        assert kinds[3:6] == ["doc_extract", "doc_extract", "doc_extract"]
        assert kinds[6:] == ["reconcile", "reconcile"]
        assert bundle_failed_once is True
        assert all(
            ck == BULK_DOC_CONVERSATION_KEY
            for kind, ck, _rp, _ln in events
            if kind == "doc_extract"
        )
        assert all(
            ck == BULK_RECONCILE_CONVERSATION_KEY and rp is True
            for kind, ck, rp, _ln in events
            if kind == "reconcile"
        )
        assert len(state["learned_space_ids"]) == 3
        assert state["warnings"] == []
        assert any(m.title == "Debian Home Server" for m in backend.memories.values())
        assert any(m.title == "Spring Garden Plan" for m in backend.memories.values())

    asyncio.run(scenario())

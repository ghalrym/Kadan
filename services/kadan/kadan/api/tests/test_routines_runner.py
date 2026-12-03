"""Unit tests for routine scheduling, isolated execution, primary-chat bridge, and autonomous handoffs."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs
from uuid import UUID, uuid4, uuid5

import httpx
from PIL import Image

from kadan.api.config import ServiceError, Settings
from kadan.api.pydantic_models.agent_runs import AgentRun, RunCall, ToolCommand
from kadan.api.pydantic_models.mcp import McpServerRecord, McpToolInfo, T3ThreadWatch
from kadan.api.pydantic_models.resources import Message
from kadan.api.pydantic_models.routines import (
    ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
    AgentRoutine,
    AgentRoutineInput,
    AgentRoutineUpdate,
    OnceExactSchedule,
    OnceTimerSchedule,
    RecurringFixedSchedule,
    RecurringFuzzySchedule,
    RoutineMessageEntry,
    RoutineObservationEntry,
    RoutineRun,
    RoutineRunCreate,
    RoutineRunEvent,
    RoutineRunEventInput,
    RoutineRunUpdate,
    RoutineTriggerInput,
    RoutineTriggerResult,
)
from kadan.api.pydantic_models.work import (
    WorkPendingRequest,
    WorkProject,
    WorkProjectCreate,
    WorkRun,
    WorkSettings,
    WorkSettingsUpdate,
    WorkThread,
    WorkThreadCreate,
)
from kadan.api.routine_schedules import (
    auto_routine_title,
    compute_next_run_at,
    format_lateness_trigger_reason,
    format_schedule_summary,
    local_timezone_name,
    recurring_grace_window,
)
from kadan.runner.agent_runs import MAX_COMMANDS
from kadan.runner.mcp_runtime import McpOrigin, execute_mcp_tool
from kadan.runner.service import RunnerServices
from kadan.runner.t3_events import T3ThreadEvents
from kadan.runner.tools import (
    ALL_TOOLS,
    ROUTINE_ONLY_TOOLS_BY_NAME,
    ROUTINE_SHARED_TOOLS_BY_NAME,
)
from kadan.work.runner import WorkRunner

KADAN_ROOT = Path(__file__).resolve().parents[3]
AGENT_MD_PATH = KADAN_ROOT / "AGENT.md"


class _ScriptedInference:
    """Deterministic fake AgentInference recording every call without running inference."""

    def __init__(self, *steps):
        self._steps = list(steps)
        self.calls: list[dict] = []

    async def call_step(
        self,
        messages,
        model_id,
        conversation_key,
        tools,
        **kwargs,
    ) -> tuple[RunCall | None, str]:
        self.calls.append(
            {
                "messages": list(messages),
                "model_id": model_id,
                "conversation_key": conversation_key,
                "tools": [t.name for t in tools],
                "kwargs": dict(kwargs),
            }
        )
        if not self._steps:
            return None, ""
        step = self._steps.pop(0)
        if callable(step):
            step = step(self.calls[-1])
        if isinstance(step, Exception):
            raise step
        if isinstance(step, RunCall):
            return step, ""
        if isinstance(step, tuple):
            return step
        return None, str(step)

    async def call(
        self,
        messages,
        model_id,
        conversation_key,
        tools,
        **kwargs,
    ) -> RunCall:
        call, plain = await self.call_step(
            messages, model_id, conversation_key, tools, **kwargs
        )
        if call is not None:
            return call
        if plain.strip() and any(t.name == "send_message" for t in tools):
            return RunCall(
                command=ToolCommand(
                    tool="send_message",
                    arguments={"content": plain, "end_run": True},
                )
            )
        return RunCall(command=ToolCommand(tool="finish"))


def _cmd(tool: str, **arguments) -> RunCall:
    return RunCall(command=ToolCommand(tool=tool, arguments=arguments))


def _tiny_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), color=(40, 120, 200)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _MockTsuchi:
    """In-memory Tsuchi HTTP simulator matching Tsuchi's exact routine & work contracts."""

    def __init__(self, *, runner_id: str, worker_id: UUID, agent_key: str):
        self.runner_id = runner_id
        self.worker_id = worker_id
        self.agent_key = agent_key
        now = datetime.now(UTC)
        self.agents: dict[str, dict[str, Any]] = {
            agent_key: {
                "key": agent_key,
                "name": "Nova",
                "created_at": now.isoformat(),
            }
        }
        self.personas: dict[str, dict[str, Any]] = {}
        self.resources: dict[UUID, dict[str, Any]] = {}
        self.agent_runs: dict[UUID, AgentRun] = {}
        self.active_image_jobs: list[dict[str, Any]] = []
        self.routines: dict[UUID, AgentRoutine] = {}
        self.routine_runs: dict[UUID, RoutineRun] = {}
        self.work_settings = WorkSettings(default_permission_mode="full_auto")
        self.work_projects: dict[UUID, WorkProject] = {}
        self.work_threads: dict[UUID, WorkThread] = {}
        self.work_runs: dict[UUID, WorkRun] = {}
        self.t3_watches: dict[UUID, T3ThreadWatch] = {}
        self.assets: dict[UUID, dict[str, Any]] = {}

        # Default primary conversation
        conv_id = uuid4()
        self.conversation_id = conv_id
        self.resources[conv_id] = {
            "id": str(conv_id),
            "agent_key": agent_key,
            "kind": "conversation",
            "title": "Chat",
            "markdown": "",
            "tags": [],
            "messages": [],
            "version": 1,
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "deleted_at": None,
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        method = request.method
        path = request.url.path
        params = parse_qs(request.url.query.decode("utf-8"))
        body = (
            json.loads(request.content.decode("utf-8"))
            if request.content
            and request.headers.get("content-type", "").startswith("application/json")
            else None
        )
        now = datetime.now(UTC)

        # Agent & persona
        if path == f"/api/agents/{self.agent_key}" and method == "GET":
            return httpx.Response(200, json=self.agents[self.agent_key])
        if path == f"/api/agents/{self.agent_key}/persona":
            if method == "GET":
                persona = self.personas.get(self.agent_key)
                if persona is None:
                    return httpx.Response(
                        200,
                        content=b"null",
                        headers={"content-type": "application/json"},
                    )
                return httpx.Response(200, json=persona)
            if method == "PUT":
                existing = self.personas.get(self.agent_key)
                ver = (existing["version"] + 1) if existing else 1
                pid = existing["id"] if existing else str(uuid4())
                saved = {
                    "id": pid,
                    "agent_key": self.agent_key,
                    "kind": "persona",
                    "title": body["title"],
                    "markdown": body["markdown"],
                    "tags": [],
                    "messages": [],
                    "version": ver,
                    "created_at": existing["created_at"]
                    if existing
                    else now.isoformat(),
                    "updated_at": now.isoformat(),
                    "deleted_at": None,
                }
                self.personas[self.agent_key] = saved
                return httpx.Response(200, json=saved)

        # Resources & primary chat
        if path == f"/api/agents/{self.agent_key}/resources" and method == "GET":
            kinds = set(params.get("kinds", []))
            items = [
                r
                for r in self.resources.values()
                if r["agent_key"] == self.agent_key
                and r["deleted_at"] is None
                and (not kinds or r["kind"] in kinds)
            ]
            return httpx.Response(200, json=items)

        if path == f"/api/agents/{self.agent_key}/resources" and method == "POST":
            rid = uuid4()
            rec = {
                "id": str(rid),
                "agent_key": self.agent_key,
                "kind": body["kind"],
                "title": body.get("title", "Untitled"),
                "markdown": body.get("markdown", ""),
                "tags": body.get("tags", []),
                "messages": [],
                "version": 1,
                "created_at": now.isoformat(),
                "updated_at": now.isoformat(),
                "deleted_at": None,
            }
            self.resources[rid] = rec
            return httpx.Response(201, json=rec)

        if path.startswith(f"/api/agents/{self.agent_key}/resources/"):
            rest = path.removeprefix(f"/api/agents/{self.agent_key}/resources/")
            parts = rest.split("/")
            rid = UUID(parts[0])
            res = self.resources.get(rid)
            if res is None:
                return httpx.Response(404, json={"detail": "Not found"})
            if len(parts) == 1 and method == "GET":
                return httpx.Response(200, json=res)
            if len(parts) == 2 and parts[1] == "messages" and method == "POST":
                if body["expected_version"] != res["version"]:
                    return httpx.Response(409, json={"detail": "Version conflict"})
                msg = body["message"]
                if any(m["id"] == msg["id"] for m in res["messages"]):
                    return httpx.Response(
                        409, json={"detail": "This message ID already exists"}
                    )
                res["messages"].append(msg)
                res["version"] += 1
                res["updated_at"] = now.isoformat()
                return httpx.Response(200, json=res)
            if len(parts) == 2 and parts[1] == "runs" and method == "POST":
                msg = body["message"]
                res["messages"].append(msg)
                res["version"] += 1
                run = AgentRun(
                    id=UUID(msg["id"]),
                    agent_key=self.agent_key,
                    conversation_id=rid,
                    trigger_message_id=UUID(msg["id"]),
                    status="queued",
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self.agent_runs[run.id] = run
                return httpx.Response(201, json=run.model_dump(mode="json"))
            if len(parts) == 2 and parts[1] == "runs" and method == "GET":
                return httpx.Response(
                    200,
                    json=[
                        r.model_dump(mode="json")
                        for r in self.agent_runs.values()
                        if r.conversation_id == rid
                    ],
                )
            if len(parts) == 2 and parts[1] == "event-runs" and method == "POST":
                ev_id = UUID(body["id"])
                run = AgentRun(
                    id=ev_id,
                    agent_key=self.agent_key,
                    conversation_id=rid,
                    trigger_event=body["event"],
                    status="queued",
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self.agent_runs[run.id] = run
                return httpx.Response(201, json=run.model_dump(mode="json"))
            if len(parts) == 2 and parts[1] == "memory-state" and method == "PUT":
                res["core_memories_snapshot"] = body.get("core_memories_snapshot")
                res["version"] += 1
                return httpx.Response(200, json=res)

        # Agent runs (primary chat)
        if path == "/api/agent-runs" and method == "GET":
            return httpx.Response(
                200,
                json=[r.model_dump(mode="json") for r in self.agent_runs.values()],
            )

        if path == "/api/image-jobs" and method == "GET":
            return httpx.Response(200, json=list(self.active_image_jobs))
        if path == "/api/plugin-jobs" and method == "GET":
            return httpx.Response(
                200, json=list(getattr(self, "active_plugin_jobs", []))
            )
        if path == "/api/builtin-plugins" and method == "GET":
            return httpx.Response(200, json=list(getattr(self, "builtin_plugins", [])))

        if path.startswith(f"/api/agents/{self.agent_key}/runs/"):
            rest = path.removeprefix(f"/api/agents/{self.agent_key}/runs/")
            parts = rest.split("/")
            run_id = UUID(parts[0])
            run = self.agent_runs.get(run_id)
            if run is None:
                return httpx.Response(404, json={"detail": "Run not found"})
            if len(parts) == 1 and method == "GET":
                return httpx.Response(200, json=run.model_dump(mode="json"))
            if len(parts) == 1 and method == "PUT":
                if body["expected_version"] != run.version:
                    return httpx.Response(409, json={"detail": "Version conflict"})
                updated = AgentRun.model_validate(
                    {
                        **run.model_dump(mode="json"),
                        "status": body["status"],
                        "transcript": body["transcript"],
                        "owner_id": body["owner_id"],
                        "lease_expires_at": body["lease_expires_at"],
                        "read_at": body.get("read_at"),
                        "error": body.get("error"),
                        "version": run.version + 1,
                        "updated_at": now.isoformat(),
                    }
                )
                self.agent_runs[run_id] = updated
                return httpx.Response(200, json=updated.model_dump(mode="json"))
            if len(parts) == 2 and parts[1] == "messages" and method == "POST":
                conv = self.resources[run.conversation_id]
                msg = body["message"]
                if not any(m["id"] == msg["id"] for m in conv["messages"]):
                    conv["messages"].append(msg)
                    conv["version"] += 1
                msg_uuid = UUID(msg["id"])
                if msg_uuid not in run.delivered_message_ids:
                    self.agent_runs[run_id] = run.model_copy(
                        update={
                            "delivered_message_ids": [
                                *run.delivered_message_ids,
                                msg_uuid,
                            ],
                            "version": run.version + 1,
                        }
                    )
                return httpx.Response(200, json=conv)
            if len(parts) == 2 and parts[1] == "draft" and method == "PUT":
                return httpx.Response(200, json={"ok": True})

        # Assets (for routine image uploads)
        if path == f"/api/agents/{self.agent_key}/assets" and method == "POST":
            # Parse asset_id and raw PNG bytes from multipart body
            raw_bytes = request.content
            png_start = raw_bytes.find(b"\x89PNG\r\n\x1a\n")
            png_end = raw_bytes.find(b"IEND\xaeB`\x82", png_start) + 8
            png_data = raw_bytes[png_start:png_end]
            marker = b'name="asset_id"\r\n\r\n'
            idx = raw_bytes.find(marker)
            aid_str = (
                raw_bytes[
                    idx + len(marker) : raw_bytes.find(b"\r\n", idx + len(marker))
                ]
                .decode("utf-8")
                .strip()
            )
            aid = UUID(aid_str)
            asset = {
                "id": str(aid),
                "agent_key": self.agent_key,
                "media_type": "image/png",
                "sha256": hashlib.sha256(png_data).hexdigest(),
                "deleted_at": None,
            }
            self.assets[aid] = asset
            return httpx.Response(201, json=asset)

        if path.startswith(f"/api/agents/{self.agent_key}/assets/") and method == "GET":
            aid = UUID(path.removeprefix(f"/api/agents/{self.agent_key}/assets/"))
            asset = self.assets.get(aid)
            if asset is None:
                return httpx.Response(404, json={"detail": "Asset not found"})
            return httpx.Response(200, json=asset)

        # Routines & Runner due-routines / claim
        if path == f"/api/runners/{self.runner_id}/due-routines" and method == "GET":
            cutoff = (
                datetime.fromisoformat(params["due_before"][0]).astimezone(UTC)
                if "due_before" in params
                else now
            )
            due = sorted(
                [r for r in self.routines.values() if r.next_run_at <= cutoff],
                key=lambda r: (r.next_run_at, str(r.id)),
            )
            return httpx.Response(200, json=[r.model_dump(mode="json") for r in due])

        if (
            path == f"/api/runners/{self.runner_id}/routine-runs/claim"
            and method == "POST"
        ):
            wid = UUID(body["worker_id"])
            lease_s = body.get("lease_seconds", 60)
            active_runs = sorted(
                [
                    r
                    for r in self.routine_runs.values()
                    if r.status in {"queued", "running"}
                ],
                key=lambda r: (r.created_at, str(r.id)),
            )
            live_routine_ids = {
                r.routine_id
                for r in active_runs
                if r.status == "running"
                and r.routine_id is not None
                and r.lease_expires_at is not None
                and r.lease_expires_at > now
            }
            candidate = None
            for item in active_runs:
                if item.routine_id is not None and item.routine_id in live_routine_ids:
                    continue
                if item.status == "running" and (
                    item.lease_expires_at is not None and item.lease_expires_at > now
                ):
                    continue
                candidate = item
                break
            if candidate is None:
                return httpx.Response(
                    200, content=b"null", headers={"content-type": "application/json"}
                )
            claimed = candidate.model_copy(
                update={
                    "status": "running",
                    "runner_id": self.runner_id,
                    "worker_id": wid,
                    "lease_expires_at": now + timedelta(seconds=lease_s),
                    "started_at": candidate.started_at or now,
                    "finished_at": None,
                    "version": candidate.version + 1,
                    "updated_at": now,
                }
            )
            self.routine_runs[claimed.id] = claimed
            return httpx.Response(200, json=claimed.model_dump(mode="json"))

        if path == f"/api/agents/{self.agent_key}/routines":
            if method == "GET":
                q = params.get("q", [""])[0].strip().casefold()
                items = sorted(
                    self.routines.values(),
                    key=lambda r: (r.next_run_at, str(r.id)),
                )
                if q:
                    items = [
                        r
                        for r in items
                        if q in r.title.casefold() or q in r.instructions.casefold()
                    ]
                return httpx.Response(
                    200, json=[r.model_dump(mode="json") for r in items]
                )
            if method == "POST":
                inp = AgentRoutineInput.model_validate(body)
                rid = inp.id or uuid4()
                if rid in self.routines:
                    return httpx.Response(
                        409, json={"detail": "This routine ID is already in use"}
                    )
                next_at = inp.next_run_at or compute_next_run_at(inp.schedule, now=now)
                routine = AgentRoutine(
                    id=rid,
                    agent_key=self.agent_key,
                    title=inp.title,
                    instructions=inp.instructions,
                    schedule=inp.schedule,
                    only_when_idle=inp.only_when_idle,
                    next_run_at=next_at,
                    last_run_at=None,
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self.routines[rid] = routine
                return httpx.Response(201, json=routine.model_dump(mode="json"))

        if path.startswith(f"/api/agents/{self.agent_key}/routines/"):
            rest = path.removeprefix(f"/api/agents/{self.agent_key}/routines/")
            parts = rest.split("/")
            rid = UUID(parts[0])
            routine = self.routines.get(rid)
            if len(parts) == 1:
                if routine is None:
                    return httpx.Response(404, json={"detail": "Routine not found"})
                if method == "GET":
                    return httpx.Response(200, json=routine.model_dump(mode="json"))
                if method == "PUT":
                    upd = AgentRoutineUpdate.model_validate(body)
                    if upd.expected_version != routine.version:
                        return httpx.Response(409, json={"detail": "Version conflict"})
                    next_at = (
                        upd.next_run_at
                        if upd.next_run_at is not None
                        else (
                            compute_next_run_at(upd.schedule, now=now)
                            if upd.schedule != routine.schedule
                            else routine.next_run_at
                        )
                    )
                    updated = routine.model_copy(
                        update={
                            "title": upd.title,
                            "instructions": upd.instructions,
                            "schedule": upd.schedule,
                            "only_when_idle": upd.only_when_idle,
                            "next_run_at": next_at,
                            "version": routine.version + 1,
                            "updated_at": now,
                        }
                    )
                    self.routines[rid] = updated
                    return httpx.Response(200, json=updated.model_dump(mode="json"))
                if method == "DELETE":
                    del self.routines[rid]
                    return httpx.Response(204)
            if len(parts) == 2 and parts[1] == "trigger" and method == "POST":
                req = RoutineTriggerInput.model_validate(body or {})
                if routine is None:
                    return httpx.Response(404, json={"detail": "Routine not found"})
                if (
                    req.expected_version is not None
                    and req.expected_version != routine.version
                ):
                    return httpx.Response(409, json={"detail": "Version conflict"})
                if req.only_if_due and routine.next_run_at > now:
                    return httpx.Response(
                        200,
                        json=RoutineTriggerResult(
                            triggered=False,
                            skipped_reason="not_due",
                            routine=routine,
                            run=None,
                        ).model_dump(mode="json"),
                    )
                active_same = next(
                    (
                        r
                        for r in self.routine_runs.values()
                        if r.routine_id == rid and r.status in {"queued", "running"}
                    ),
                    None,
                )
                if active_same is not None:
                    upd_r = routine
                    if req.advance_on_skip and routine.schedule.kind in {
                        "recurring_fixed",
                        "recurring_fuzzy",
                    }:
                        next_at = req.next_run_at or compute_next_run_at(
                            routine.schedule,
                            now=now,
                            previous_scheduled_for=routine.next_run_at,
                        )
                        upd_r = routine.model_copy(
                            update={
                                "next_run_at": next_at,
                                "version": routine.version + 1,
                                "updated_at": now,
                            }
                        )
                        self.routines[rid] = upd_r
                    return httpx.Response(
                        200,
                        json=RoutineTriggerResult(
                            triggered=False,
                            skipped_reason="already_running",
                            routine=upd_r,
                            run=active_same,
                        ).model_dump(mode="json"),
                    )
                run = RoutineRun(
                    id=req.run_id or uuid4(),
                    agent_key=self.agent_key,
                    source="routine",
                    routine_id=rid,
                    idempotency_key=req.idempotency_key,
                    routine_title_snapshot=routine.title,
                    trigger_reason=req.trigger_reason,
                    scheduled_for=req.scheduled_for or routine.next_run_at,
                    instructions_snapshot=routine.instructions,
                    status="queued",
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self.routine_runs[run.id] = run
                if routine.schedule.kind in {"once_exact", "once_timer"}:
                    del self.routines[rid]
                    return httpx.Response(
                        200,
                        json=RoutineTriggerResult(
                            triggered=True, routine=None, run=run
                        ).model_dump(mode="json"),
                    )
                next_at = req.next_run_at or compute_next_run_at(
                    routine.schedule,
                    now=now,
                    previous_scheduled_for=routine.next_run_at,
                )
                upd_r = routine.model_copy(
                    update={
                        "next_run_at": next_at,
                        "last_run_at": now,
                        "version": routine.version + 1,
                        "updated_at": now,
                    }
                )
                self.routines[rid] = upd_r
                return httpx.Response(
                    200,
                    json=RoutineTriggerResult(
                        triggered=True, routine=upd_r, run=run
                    ).model_dump(mode="json"),
                )

        # Routine runs endpoints
        if path == f"/api/agents/{self.agent_key}/routine-runs":
            if method == "GET":
                bucket = params.get("bucket", [None])[0]
                routine_id_f = params.get("routine_id", [None])[0]
                items = list(self.routine_runs.values())
                if bucket == "running":
                    items = [r for r in items if r.status in {"queued", "running"}]
                elif bucket == "settled":
                    items = [
                        r
                        for r in items
                        if r.status in {"completed", "failed", "cancelled"}
                    ]
                if routine_id_f:
                    items = [r for r in items if str(r.routine_id) == routine_id_f]
                return httpx.Response(
                    200,
                    json={
                        "items": [r.model_dump(mode="json") for r in items],
                        "total": len(items),
                        "has_more": False,
                        "next_cursor": None,
                        "unread_failed_count": sum(
                            1
                            for r in self.routine_runs.values()
                            if r.status == "failed" and r.error_seen_at is None
                        ),
                    },
                )
            if method == "POST":
                inp = RoutineRunCreate.model_validate(body)
                run = RoutineRun(
                    id=inp.id or uuid4(),
                    agent_key=self.agent_key,
                    source=inp.source,
                    routine_id=inp.routine_id,
                    idempotency_key=inp.idempotency_key,
                    routine_title_snapshot=inp.routine_title_snapshot,
                    trigger_reason=inp.trigger_reason,
                    scheduled_for=inp.scheduled_for,
                    instructions_snapshot=inp.instructions_snapshot,
                    status="queued",
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self.routine_runs[run.id] = run
                return httpx.Response(201, json=run.model_dump(mode="json"))

        if path.startswith(f"/api/agents/{self.agent_key}/routine-runs/"):
            rest = path.removeprefix(f"/api/agents/{self.agent_key}/routine-runs/")
            parts = rest.split("/")
            run_id = UUID(parts[0])
            run = self.routine_runs.get(run_id)
            if run is None:
                return httpx.Response(404, json={"detail": "Routine run not found"})
            if len(parts) == 1:
                if method == "GET":
                    return httpx.Response(200, json=run.model_dump(mode="json"))
                if method == "PUT":
                    upd = RoutineRunUpdate.model_validate(body)
                    if upd.expected_version != run.version:
                        return httpx.Response(409, json={"detail": "Version conflict"})
                    if run.status in {"completed", "failed", "cancelled"}:
                        return httpx.Response(
                            409, json={"detail": "Routine run is already finished"}
                        )
                    next_transcript = (
                        upd.transcript
                        if upd.transcript is not None
                        else (
                            [*run.transcript, *upd.append_transcript]
                            if upd.append_transcript
                            else list(run.transcript)
                        )
                    )
                    consumed = set(upd.consume_event_ids)
                    next_events = [
                        ev.model_copy(update={"consumed_at": now})
                        if ev.id in consumed and ev.consumed_at is None
                        else ev
                        for ev in run.events
                    ]
                    has_unconsumed = any(ev.consumed_at is None for ev in next_events)
                    eff_status = (
                        "queued"
                        if upd.status == "completed" and has_unconsumed
                        else upd.status
                    )
                    is_running = eff_status == "running"
                    is_terminal = eff_status in {"completed", "failed", "cancelled"}
                    next_error = (
                        upd.error if "error" in upd.model_fields_set else run.error
                    )
                    updated = run.model_copy(
                        update={
                            "status": eff_status,
                            "transcript": next_transcript,
                            "events": next_events,
                            "error": next_error,
                            "runner_id": self.runner_id if is_running else None,
                            "worker_id": upd.worker_id if is_running else None,
                            "lease_expires_at": upd.lease_expires_at
                            if is_running
                            else None,
                            "finished_at": now if is_terminal else None,
                            "version": run.version + 1,
                            "updated_at": now,
                        }
                    )
                    self.routine_runs[run_id] = updated
                    return httpx.Response(200, json=updated.model_dump(mode="json"))
            if (
                len(parts) == 2
                and parts[1] == "primary-chat-deliveries"
                and method == "POST"
            ):
                mid = UUID(body["message_id"])
                if mid in run.primary_chat_message_ids:
                    return httpx.Response(200, json=run.model_dump(mode="json"))
                if run.status != "running" or str(run.worker_id) != body["worker_id"]:
                    return httpx.Response(409, json={"detail": "Not owned"})
                updated = run.model_copy(
                    update={
                        "posted_to_primary_chat": True,
                        "primary_chat_message_ids": [
                            *run.primary_chat_message_ids,
                            mid,
                        ],
                        "version": run.version + 1,
                        "updated_at": now,
                    }
                )
                self.routine_runs[run_id] = updated
                return httpx.Response(200, json=updated.model_dump(mode="json"))
            if len(parts) == 2 and parts[1] == "stop" and method == "POST":
                updated = run.model_copy(
                    update={
                        "status": "cancelled",
                        "runner_id": None,
                        "worker_id": None,
                        "lease_expires_at": None,
                        "finished_at": now,
                        "version": run.version + 1,
                        "updated_at": now,
                    }
                )
                self.routine_runs[run_id] = updated
                return httpx.Response(200, json=updated.model_dump(mode="json"))
            if len(parts) == 2 and parts[1] == "events" and method == "POST":
                ev_in = RoutineRunEventInput.model_validate(body)
                if run.status in {"cancelled", "failed"}:
                    return httpx.Response(409, json={"detail": "Run is terminal"})
                for existing in run.events:
                    if (ev_in.id and existing.id == ev_in.id) or (
                        ev_in.idempotency_key
                        and existing.idempotency_key == ev_in.idempotency_key
                    ):
                        return httpx.Response(200, json=run.model_dump(mode="json"))
                ev = RoutineRunEvent(
                    id=ev_in.id or uuid4(),
                    idempotency_key=ev_in.idempotency_key,
                    kind=ev_in.kind,
                    content=ev_in.content,
                    data=ev_in.data,
                    created_at=now,
                    consumed_at=None,
                )
                entry = RoutineObservationEntry(
                    role="event",
                    name=f"{ev.kind}_event",
                    data={
                        "event_id": str(ev.id),
                        "content": ev.content,
                        "data": ev.data,
                    },
                    created_at=now,
                )
                waking = run.status == "completed"
                updated = run.model_copy(
                    update={
                        "status": "queued" if waking else run.status,
                        "runner_id": None if waking else run.runner_id,
                        "worker_id": None if waking else run.worker_id,
                        "lease_expires_at": None if waking else run.lease_expires_at,
                        "finished_at": None if waking else run.finished_at,
                        "events": [*run.events, ev],
                        "transcript": [*run.transcript, entry],
                        "version": run.version + 1,
                        "updated_at": now,
                    }
                )
                self.routine_runs[run_id] = updated
                return httpx.Response(200, json=updated.model_dump(mode="json"))

        # Work endpoints
        if path == "/api/work/settings":
            if method == "GET":
                return httpx.Response(
                    200, json=self.work_settings.model_dump(mode="json")
                )
            if method == "PUT":
                self.work_settings = WorkSettings(
                    default_permission_mode=body["default_permission_mode"],
                    updated_at=now,
                )
                return httpx.Response(
                    200, json=self.work_settings.model_dump(mode="json")
                )

        if path == "/api/work/projects" and method == "POST":
            proj = WorkProject(
                id=uuid4(),
                title=body["title"],
                root_path=body["root_path"],
                version=1,
                created_at=now,
                updated_at=now,
            )
            self.work_projects[proj.id] = proj
            return httpx.Response(201, json=proj.model_dump(mode="json"))

        if path.startswith("/api/work/projects/") and method == "GET":
            pid = UUID(path.removeprefix("/api/work/projects/"))
            proj = self.work_projects.get(pid)
            if proj is None:
                return httpx.Response(404, json={"detail": "Project not found"})
            return httpx.Response(200, json=proj.model_dump(mode="json"))

        if path == "/api/work/threads":
            if method == "GET":
                return httpx.Response(
                    200,
                    json=[
                        t.model_dump(mode="json") for t in self.work_threads.values()
                    ],
                )
            if method == "POST":
                tid = uuid4()
                thread = WorkThread(
                    id=tid,
                    client_request_id=body.get("client_request_id"),
                    project_id=UUID(body["project_id"]),
                    title=body["title"],
                    harness=body["harness"],
                    model=body.get("model"),
                    model_options=body.get("model_options", {}),
                    origin_agent_key=body.get("origin_agent_key"),
                    origin_conversation_id=(
                        UUID(body["origin_conversation_id"])
                        if body.get("origin_conversation_id")
                        else None
                    ),
                    origin_run_id=(
                        UUID(body["origin_run_id"])
                        if body.get("origin_run_id")
                        else None
                    ),
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self.work_threads[tid] = thread
                return httpx.Response(201, json=thread.model_dump(mode="json"))

        if path == "/api/work/runs" and method == "GET":
            active_only = params.get("active_only", ["false"])[0] == "true"
            runs = list(self.work_runs.values())
            if active_only:
                runs = [
                    r
                    for r in runs
                    if r.status in {"queued", "preparing", "running", "waiting"}
                ]
            return httpx.Response(200, json=[r.model_dump(mode="json") for r in runs])

        if (
            path.startswith("/api/work/runs/")
            and path.endswith("/cancel")
            and method == "POST"
        ):
            wrid = UUID(path.removeprefix("/api/work/runs/").removesuffix("/cancel"))
            wr = self.work_runs[wrid]
            wr = wr.model_copy(
                update={"status": "cancelled", "version": wr.version + 1}
            )
            self.work_runs[wrid] = wr
            return httpx.Response(200, json=wr.model_dump(mode="json"))

        if path.startswith("/api/work/threads/"):
            rest = path.removeprefix("/api/work/threads/")
            parts = rest.split("/")
            tid = UUID(parts[0])
            thread = self.work_threads.get(tid)
            if thread is None:
                return httpx.Response(404, json={"detail": "Work thread not found"})
            if len(parts) == 1 and method == "GET":
                return httpx.Response(200, json=thread.model_dump(mode="json"))
            if len(parts) == 2 and parts[1] == "runs":
                if method == "GET":
                    return httpx.Response(
                        200,
                        json=[
                            r.model_dump(mode="json")
                            for r in self.work_runs.values()
                            if r.thread_id == tid
                        ],
                    )
                if method == "POST":
                    wrun = WorkRun(
                        id=uuid4(),
                        thread_id=tid,
                        ordinal=sum(
                            1 for r in self.work_runs.values() if r.thread_id == tid
                        )
                        + 1,
                        client_request_id=body.get("client_request_id"),
                        mode=body.get("mode", "send"),
                        prompt=body["prompt"],
                        status="queued",
                        version=1,
                        created_at=now,
                        updated_at=now,
                    )
                    self.work_runs[wrun.id] = wrun
                    return httpx.Response(201, json=wrun.model_dump(mode="json"))
            if len(parts) == 2 and parts[1] == "pending-requests" and method == "POST":
                req = WorkPendingRequest(
                    id=body["id"],
                    kind=body["kind"],
                    title=body.get("title", ""),
                    prompt=body["prompt"],
                    options=body.get("options", []),
                    status="pending",
                    created_at=now,
                )
                thread = thread.model_copy(
                    update={
                        "pending_requests": [*thread.pending_requests, req],
                        "run_status": "waiting",
                        "version": thread.version + 1,
                    }
                )
                self.work_threads[tid] = thread
                return httpx.Response(200, json=thread.model_dump(mode="json"))
            if (
                len(parts) == 4
                and parts[1] == "pending-requests"
                and parts[3] == "respond"
                and method == "POST"
            ):
                req_id = parts[2]
                updated_reqs = [
                    r.model_copy(
                        update={
                            "status": "answered",
                            "response": body["response"],
                            "resolved_at": now,
                        }
                    )
                    if r.id == req_id
                    else r
                    for r in thread.pending_requests
                ]
                thread = thread.model_copy(
                    update={
                        "pending_requests": updated_reqs,
                        "run_status": "running",
                        "version": thread.version + 1,
                    }
                )
                self.work_threads[tid] = thread
                return httpx.Response(200, json=thread.model_dump(mode="json"))

        # T3 watches
        if path == "/api/t3-watches":
            if method == "GET":
                status_f = params.get("status", [None])[0]
                watches = list(self.t3_watches.values())
                if status_f:
                    watches = [w for w in watches if w.status == status_f]
                return httpx.Response(
                    200, json=[w.model_dump(mode="json") for w in watches]
                )
            if method == "POST":
                wid = UUID(body["id"])
                watch = T3ThreadWatch(
                    id=wid,
                    server_id=UUID(body["server_id"]),
                    thread_id=body["thread_id"],
                    run_id=body.get("run_id"),
                    environment_id=body.get("environment_id"),
                    thread_link=body.get("thread_link"),
                    thread_title=body.get("thread_title"),
                    origin_agent_key=body["origin_agent_key"],
                    origin_conversation_id=UUID(body["origin_conversation_id"]),
                    origin_run_id=UUID(body["origin_run_id"]),
                    status="watching",
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self.t3_watches[wid] = watch
                return httpx.Response(201, json=watch.model_dump(mode="json"))

        if path.startswith("/api/t3-watches/") and method == "PUT":
            wid = UUID(path.removeprefix("/api/t3-watches/"))
            w = self.t3_watches[wid]
            w = w.model_copy(
                update={
                    "status": body["status"],
                    "last_pending_request_id": body.get("last_pending_request_id"),
                    "version": w.version + 1,
                }
            )
            self.t3_watches[wid] = w
            return httpx.Response(200, json=w.model_dump(mode="json"))

        if path == "/api/mcp/servers" and method == "GET":
            return httpx.Response(200, json=[])

        return httpx.Response(404, json={"detail": f"Unhandled {method} {path}"})


@asynccontextmanager
async def _tsuchi_harness(
    tmp_path: Path,
    *,
    hikari_handler=None,
    runner_id: str = "runner-1",
    agent_key: str = "kadan",
):
    worker_id = uuid4()
    tsuchi = _MockTsuchi(runner_id=runner_id, worker_id=worker_id, agent_key=agent_key)

    def default_hikari(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        },
                        {
                            "id": "flux.2-klein-4b",
                            "kind": "image",
                            "status": "complete",
                            "inference_available": True,
                        },
                    ],
                },
            )
        return httpx.Response(404, json={"detail": "Not mocked"})

    hikari_fn = hikari_handler or default_hikari

    def router(request: httpx.Request) -> httpx.Response:
        if request.url.host == "tsuchi.test":
            return tsuchi.handle(request)
        return hikari_fn(request)

    settings = Settings(
        tsuchi_url="http://tsuchi.test",
        hikari_url="http://hikari.test",
        agent_instruction_file=str(AGENT_MD_PATH),
        _env_file=None,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(router)) as client:
        services = RunnerServices(client, settings, worker_id, runner_id=runner_id)
        conversation, _ = await services.conversations.conversation(
            agent_key, tsuchi.conversation_id
        )
        yield SimpleNamespace(
            services=services,
            tsuchi=tsuchi,
            worker_id=worker_id,
            runner_id=runner_id,
            agent_key=agent_key,
            conversation=conversation,
            client=client,
            settings=settings,
        )


# ── Schedule & Timezone Parity Tests ─────────────────────────────────────────


def test_local_timezone_resolution_and_windows_mapping(monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    assert local_timezone_name() == "America/New_York"

    monkeypatch.setenv("TZ", ":Europe/Berlin")
    assert local_timezone_name() == "Europe/Berlin"

    monkeypatch.delenv("TZ", raising=False)
    resolved = local_timezone_name()
    assert isinstance(resolved, str) and len(resolved) > 0

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "kadan.api.routine_schedules._windows_local_iana_zone",
        lambda: "America/Los_Angeles",
    )
    assert local_timezone_name() == "America/Los_Angeles"


def test_schedule_helpers_grace_windows_lateness_and_fuzzy_jitter():
    daily = RecurringFixedSchedule(cadence="daily", time_of_day="09:00", timezone="UTC")
    assert recurring_grace_window(daily) == timedelta(hours=2)

    interval_30 = RecurringFixedSchedule(cadence="interval", interval_minutes=30)
    assert recurring_grace_window(interval_30) == timedelta(minutes=15)

    # Long intervals (> 4 hours) must be capped at 2 hours so stale runs do not fire late.
    interval_12h = RecurringFixedSchedule(cadence="interval", interval_minutes=720)
    assert recurring_grace_window(interval_12h) == timedelta(hours=2)

    assert format_lateness_trigger_reason(timedelta(seconds=30)) == "scheduled"
    assert format_lateness_trigger_reason(timedelta(seconds=119)) == "scheduled"
    assert format_lateness_trigger_reason(timedelta(seconds=120)) == "late_catchup:2m"
    assert format_lateness_trigger_reason(timedelta(minutes=47)) == "late_catchup:47m"

    class _FixedRng:
        def __init__(self, val: int):
            self.val = val

        def randint(self, a: int, b: int) -> int:
            assert a <= self.val <= b
            return self.val

    fuzzy = RecurringFuzzySchedule(
        cadence="daily", time_of_day="09:00", timezone="UTC", jitter_minutes=10
    )
    base_now = datetime(2026, 12, 1, 8, 55, tzinfo=UTC)
    next_run = compute_next_run_at(
        fuzzy,
        now=base_now,
        previous_scheduled_for=base_now,
        rng=_FixedRng(-300),
    )
    assert next_run == datetime(2026, 12, 2, 8, 55, tzinfo=UTC)

    assert "Daily at 9:00 AM" in format_schedule_summary(daily)
    assert "±10m" in format_schedule_summary(fuzzy)
    assert auto_routine_title("# Check updates\nMore details") == "Check updates"


# ── Routine Scheduler Tests ──────────────────────────────────────────────────


def test_scheduler_one_time_late_catchup_fires_once_with_lateness(tmp_path):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            scheduled = datetime(2026, 11, 29, 10, 0, tzinfo=UTC)
            routine = await env.services.routines.create_routine(
                env.agent_key,
                AgentRoutineInput(
                    title="Move the turkey",
                    instructions="Remind the user to move the turkey.",
                    schedule=OnceExactSchedule(
                        local_datetime="2026-11-29T10:00", timezone="UTC"
                    ),
                    next_run_at=scheduled,
                ),
            )
            wake_time = scheduled + timedelta(minutes=45)
            triggered = await env.services.routine_scheduler.tick(now=wake_time)
            assert triggered == 1

            remaining = await env.services.routines.list_routines(env.agent_key)
            assert remaining == []

            runs = await env.services.routines.list_routine_runs(env.agent_key)
            assert len(runs.items) == 1
            run = runs.items[0]
            assert run.routine_id == routine.id
            assert run.trigger_reason == "late_catchup:45m"
            assert run.status == "queued"

    asyncio.run(scenario())


def test_scheduler_recurring_grace_window_vs_stale_skip(tmp_path):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            base = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
            within_grace = await env.services.routines.create_routine(
                env.agent_key,
                AgentRoutineInput(
                    title="Morning check",
                    instructions="Do morning check.",
                    schedule=RecurringFixedSchedule(
                        cadence="daily", time_of_day="09:00", timezone="UTC"
                    ),
                    next_run_at=base,
                ),
            )
            stale_daily = await env.services.routines.create_routine(
                env.agent_key,
                AgentRoutineInput(
                    title="Stale daily",
                    instructions="Should skip.",
                    schedule=RecurringFixedSchedule(
                        cadence="daily", time_of_day="05:30", timezone="UTC"
                    ),
                    next_run_at=base - timedelta(hours=3, minutes=30),
                ),
            )
            stale_interval = await env.services.routines.create_routine(
                env.agent_key,
                AgentRoutineInput(
                    title="Stale interval",
                    instructions="Should skip interval.",
                    schedule=RecurringFixedSchedule(
                        cadence="interval", interval_minutes=30
                    ),
                    next_run_at=base + timedelta(minutes=70),
                ),
            )

            wake_time = base + timedelta(minutes=90)
            triggered = await env.services.routine_scheduler.tick(now=wake_time)
            assert triggered == 1

            runs = await env.services.routines.list_routine_runs(env.agent_key)
            assert len(runs.items) == 1
            assert runs.items[0].routine_id == within_grace.id
            assert runs.items[0].trigger_reason == "late_catchup:90m"

            updated_grace = await env.services.routines.get_routine(
                env.agent_key, within_grace.id
            )
            assert updated_grace.next_run_at == datetime(2026, 11, 30, 9, 0, tzinfo=UTC)

            updated_stale = await env.services.routines.get_routine(
                env.agent_key, stale_daily.id
            )
            assert updated_stale.next_run_at == datetime(
                2026, 11, 30, 5, 30, tzinfo=UTC
            )

            updated_interval = await env.services.routines.get_routine(
                env.agent_key, stale_interval.id
            )
            assert updated_interval.next_run_at == wake_time + timedelta(minutes=30)

    asyncio.run(scenario())


def test_scheduler_only_when_idle_guard_and_anti_overlap(tmp_path):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            due = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
            idle_recurring = await env.services.routines.create_routine(
                env.agent_key,
                AgentRoutineInput(
                    title="Idle maintenance",
                    instructions="Check updates when idle.",
                    schedule=RecurringFixedSchedule(
                        cadence="interval", interval_minutes=60
                    ),
                    only_when_idle=True,
                    next_run_at=due,
                ),
            )
            idle_once = await env.services.routines.create_routine(
                env.agent_key,
                AgentRoutineInput(
                    title="Idle one-time",
                    instructions="Run once when idle.",
                    schedule=OnceTimerSchedule(duration_seconds=60, run_at=due),
                    only_when_idle=True,
                    next_run_at=due,
                ),
            )

            project_dir = tmp_path / "proj"
            project_dir.mkdir()
            project = await env.services.work.create_project(
                WorkProjectCreate(title="Repo", root_path=str(project_dir))
            )
            work_thread, work_run = await env.services.work.create_thread(
                WorkThreadCreate(
                    project_id=project.id,
                    title="Active coding",
                    harness="inkling",
                    prompt="Do work",
                ),
                origin_agent_key=env.agent_key,
            )
            assert work_run is not None

            # Busy due to active Work run -> skip; recurring advances, one-time waits.
            triggered = await env.services.routine_scheduler.tick(now=due)
            assert triggered == 0
            runs = await env.services.routines.list_routine_runs(env.agent_key)
            assert runs.items == []
            refreshed_rec = await env.services.routines.get_routine(
                env.agent_key, idle_recurring.id
            )
            assert refreshed_rec.next_run_at > due
            refreshed_once = await env.services.routines.get_routine(
                env.agent_key, idle_once.id
            )
            assert refreshed_once.next_run_at == due

            # Also verify active primary-chat run blocks only_when_idle.
            await env.services.work.interrupt_thread(work_thread.id)
            chat_run = AgentRun(
                id=uuid4(),
                agent_key=env.agent_key,
                conversation_id=env.conversation.id,
                status="running",
                owner_id=env.worker_id,
                lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
                version=1,
                created_at=due,
                updated_at=due,
            )
            env.tsuchi.agent_runs[chat_run.id] = chat_run
            assert (
                await env.services.routine_scheduler.tick(
                    now=due + timedelta(seconds=5)
                )
                == 0
            )
            del env.tsuchi.agent_runs[chat_run.id]

            # Active image job also blocks only_when_idle.
            env.tsuchi.active_image_jobs = [{"id": str(uuid4()), "status": "running"}]
            assert (
                await env.services.routine_scheduler.tick(
                    now=due + timedelta(seconds=7)
                )
                == 0
            )
            env.tsuchi.active_image_jobs = []

            # Now idle -> one-time fires!
            triggered_after = await env.services.routine_scheduler.tick(
                now=due + timedelta(seconds=10)
            )
            assert triggered_after == 1

            # Anti-overlap: recurring routine with an active run skips & advances cleanly.
            overlap = await env.services.routines.create_routine(
                env.agent_key,
                AgentRoutineInput(
                    title="No overlap",
                    instructions="Check status.",
                    schedule=RecurringFixedSchedule(
                        cadence="interval", interval_minutes=15
                    ),
                    next_run_at=due,
                ),
            )
            assert await env.services.routine_scheduler.tick(now=due) == 1
            current = await env.services.routines.get_routine(env.agent_key, overlap.id)
            await env.services.routines.update_routine(
                env.agent_key,
                overlap.id,
                AgentRoutineUpdate(
                    title=current.title,
                    instructions=current.instructions,
                    schedule=current.schedule,
                    only_when_idle=current.only_when_idle,
                    next_run_at=due + timedelta(minutes=1),
                    expected_version=current.version,
                ),
            )
            assert (
                await env.services.routine_scheduler.tick(
                    now=due + timedelta(minutes=2)
                )
                == 0
            )
            overlap_runs = await env.services.routines.list_routine_runs(
                env.agent_key, routine_id=overlap.id
            )
            assert len(overlap_runs.items) == 1

    asyncio.run(scenario())


# ── Isolated Routine Run Executor & Primary-Chat Bridge Tests ────────────────


def test_isolated_routine_run_background_priority_quiet_by_default_and_heartbeat_source(
    tmp_path,
):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            await env.services.save_agent_persona(
                env.agent_key,
                markdown="# Identity\n- Name: Nova\n- Vibe: Dry and concise",
                expected_version=None,
                title="Nova",
            )
            await env.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{env.agent_key}/resources",
                json={
                    "kind": "memory",
                    "title": "User preference",
                    "markdown": "Andrew prefers concise morning summaries.",
                    "tags": ["core"],
                },
            )
            await env.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{env.agent_key}/resources",
                json={
                    "kind": "memory",
                    "title": "Turkey recipe note",
                    "markdown": "Move the turkey to the fridge two days early.",
                    "tags": ["cooking"],
                },
            )

            queued = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Turkey check",
                    trigger_reason="late_catchup:15m",
                    scheduled_for=datetime.now(UTC) - timedelta(minutes=15),
                    instructions_snapshot="Check turkey prep status silently.",
                ),
            )
            fake_inf = _ScriptedInference(
                "Everything looks fine; no need to bother the user."
            )
            env.services.routine_runs.inference = fake_inf

            claimed = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed is not None and claimed.id == queued.id
            await env.services.routine_runs.process(claimed)

            assert len(fake_inf.calls) == 1
            call = fake_inf.calls[0]
            assert call["kwargs"]["priority"] == "background"
            assert (
                call["conversation_key"] == f"kadan:routine:{env.agent_key}:{queued.id}"
            )
            assert "send_to_primary_chat" in call["tools"]
            assert "read_primary_chat_recent" in call["tools"]
            assert "send_message" not in call["tools"]
            system_text = call["messages"][0].content
            assert "Autonomous routine run mode" in system_text
            assert "Dry and concise" in system_text
            assert "Andrew prefers concise morning summaries." in system_text
            user_text = call["messages"][1].content
            assert "15 minutes late" in user_text

            settled = await env.services.routines.get_routine_run(
                env.agent_key, queued.id
            )
            assert settled.status == "completed"
            assert settled.posted_to_primary_chat is False
            assert settled.primary_chat_message_ids == []
            assert any(
                isinstance(e, RoutineMessageEntry)
                and e.role == "assistant"
                and "Everything looks fine" in e.content
                for e in settled.transcript
            )
            primary, _ = await env.services.conversations.conversation(
                env.agent_key, env.conversation.id
            )
            assert primary.messages == []

            # Heartbeat source runs through the exact same executor.
            hb_run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="heartbeat",
                    routine_title_snapshot="Heartbeat check-in",
                    trigger_reason="heartbeat_wake",
                    instructions_snapshot="Evaluate whether anything needs attention.",
                ),
            )
            env.services.routine_runs.inference = _ScriptedInference(_cmd("finish"))
            claimed_hb = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed_hb is not None and claimed_hb.id == hb_run.id
            await env.services.routine_runs.process(claimed_hb)
            settled_hb = await env.services.routines.get_routine_run(
                env.agent_key, hb_run.id
            )
            assert settled_hb.status == "completed"
            assert settled_hb.source == "heartbeat"

    asyncio.run(scenario())


def test_send_to_primary_chat_idempotency_and_primary_chat_read_search_tools(tmp_path):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            conv = env.conversation
            conv = await env.services.append(
                env.agent_key,
                conv.id,
                conv.version,
                Message(
                    role="user", content="We picked up the turkey from the market."
                ),
            )
            conv = await env.services.append(
                env.agent_key,
                conv.id,
                conv.version,
                Message(role="assistant", content="Got it, I will remind you Tuesday."),
            )

            run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Turkey reminder",
                    trigger_reason="scheduled",
                    instructions_snapshot="Check primary chat and remind the user.",
                ),
            )
            env.services.routine_runs.inference = _ScriptedInference(
                _cmd("read_primary_chat_recent", limit=5),
                _cmd("search_primary_chat_history", query="turkey"),
                _cmd("read_primary_chat_history", limit=5),
                _cmd(
                    "send_to_primary_chat",
                    content="Time to move the turkey to the fridge!",
                    end_run=True,
                ),
            )
            claimed = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed is not None
            await env.services.routine_runs.process(claimed)

            settled = await env.services.routines.get_routine_run(env.agent_key, run.id)
            assert settled.status == "completed"
            assert settled.posted_to_primary_chat is True
            assert len(settled.primary_chat_message_ids) == 1

            results = [e.data for e in settled.transcript if e.role == "result"]
            assert results[0]["tool"] == "read_primary_chat_recent"
            assert len(results[0]["messages"]) == 2
            assert "turkey from the market" in results[1]["messages"][0]["content"]
            assert len(results[2]["messages"]) == 2
            assert results[3]["delivered"] is True

            primary, _ = await env.services.conversations.conversation(
                env.agent_key, env.conversation.id
            )
            assert len(primary.messages) == 3
            assert (
                primary.messages[-1].content == "Time to move the turkey to the fridge!"
            )

            # Direct idempotent replay of deliver_to_primary_chat never duplicates!
            run2 = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Idempotency test",
                    trigger_reason="scheduled",
                    instructions_snapshot="Deliver once.",
                ),
            )
            claimed2 = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed2 is not None
            fixed_msg_id = uuid5(run2.id, "primary-chat:replay-test")
            updated2, _ = await env.services.routine_runs.deliver_to_primary_chat(
                claimed2, message_id=fixed_msg_id, content="Hello once"
            )
            await env.services.routine_runs.deliver_to_primary_chat(
                updated2, message_id=fixed_msg_id, content="Hello once"
            )
            primary_after, _ = await env.services.conversations.conversation(
                env.agent_key, env.conversation.id
            )
            assert sum(m.id == fixed_msg_id for m in primary_after.messages) == 1

    asyncio.run(scenario())


def test_shared_routine_crud_and_settled_audit_tools_in_primary_chat_and_routine(
    tmp_path,
):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            assert set(ROUTINE_SHARED_TOOLS_BY_NAME) == {
                "list_routines",
                "create_routine",
                "update_routine",
                "cancel_routine",
                "list_routine_runs",
                "read_routine_run",
            }
            assert set(ROUTINE_ONLY_TOOLS_BY_NAME) == {
                "send_to_primary_chat",
                "read_primary_chat_recent",
                "read_primary_chat_history",
                "search_primary_chat_history",
            }
            all_names = {t.name for t in ALL_TOOLS}
            assert set(ROUTINE_SHARED_TOOLS_BY_NAME) <= all_names
            assert not (set(ROUTINE_ONLY_TOOLS_BY_NAME) & all_names)

            settled_run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Prior backup",
                    trigger_reason="scheduled",
                    instructions_snapshot="Verify backups.",
                ),
            )
            claimed_prior = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed_prior is not None
            env.services.routine_runs.inference = _ScriptedInference(
                "Backups verified cleanly."
            )
            await env.services.routine_runs.process(claimed_prior)

            msg_id = uuid4()
            primary_run = await env.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{env.agent_key}/resources/{env.conversation.id}/runs",
                json={
                    "message": Message(
                        id=msg_id,
                        role="user",
                        content="Set up a fuzzy daily check and show my past runs.",
                    ).model_dump(mode="json"),
                    "expected_version": env.conversation.version,
                    "references": [],
                    "persona_id": None,
                },
            )
            agent_run = AgentRun.model_validate(primary_run)
            created_id_holder: list[str] = []

            def _update_step(call_info):
                for msg in reversed(call_info["messages"]):
                    if getattr(msg, "name", None) == "create_routine":
                        parsed = json.loads(msg.content)
                        created_id_holder.append(parsed["routine"]["id"])
                        break
                return _cmd(
                    "update_routine",
                    routine_id=created_id_holder[0],
                    title="Daily Fuzzy Maintenance",
                    only_when_idle=True,
                )

            def _cancel_step(_call_info):
                return _cmd("cancel_routine", routine_id=created_id_holder[0])

            env.services.runs.inference = _ScriptedInference(
                _cmd(
                    "create_routine",
                    instructions="Check if system packages need updates.",
                    schedule={
                        "kind": "recurring_fuzzy",
                        "cadence": "daily",
                        "time_of_day": "09:00",
                    },
                ),
                _cmd("list_routines"),
                _update_step,
                _cmd("list_routine_runs", bucket="settled"),
                _cmd("read_routine_run", run_id=str(settled_run.id)),
                _cancel_step,
                _cmd(
                    "send_message",
                    content="All set and cleaned up.",
                    end_run=True,
                ),
            )
            await env.services.runs.process(agent_run)

            finished_chat = await env.services.runs.get(env.agent_key, agent_run.id)
            assert finished_chat.status == "completed"
            tool_results = [
                e.data for e in finished_chat.transcript if e.role == "result"
            ]
            created_routine = tool_results[0]["routine"]
            assert created_routine["title"] == "Check if system packages need updates."
            assert created_routine["schedule"]["jitter_minutes"] == 10
            assert created_routine["schedule"]["timezone"]
            assert len(tool_results[1]["routines"]) == 1
            assert tool_results[2]["routine"]["title"] == "Daily Fuzzy Maintenance"
            assert tool_results[2]["routine"]["only_when_idle"] is True
            assert tool_results[3]["total"] == 1
            assert any(
                entry.get("role") == "assistant"
                and "Backups verified cleanly." in entry.get("content", "")
                for entry in tool_results[4]["transcript"]
            )
            assert tool_results[5]["cancelled"] is True
            assert await env.services.routines.list_routines(env.agent_key) == []
            still_settled = await env.services.routines.list_routine_runs(
                env.agent_key, bucket="settled"
            )
            assert still_settled.total == 1

    asyncio.run(scenario())


# ── Autonomous Async Handoffs (Work, T3 Code, Image) Tests ───────────────────


def test_autonomous_work_handoff_full_access_and_pending_question_routed_to_routine(
    tmp_path,
):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            await env.services.work.update_settings(
                WorkSettingsUpdate(default_permission_mode="ask")
            )
            project_dir = tmp_path / "repo"
            project_dir.mkdir()
            project = await env.services.work.create_project(
                WorkProjectCreate(title="MyRepo", root_path=str(project_dir))
            )

            run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Keep dependencies updated",
                    trigger_reason="scheduled",
                    instructions_snapshot="Launch Work in MyRepo to check updates.",
                ),
            )
            env.services.routine_runs.inference = _ScriptedInference(
                _cmd(
                    "work_thread_launch",
                    project_id=str(project.id),
                    title="Update deps",
                    prompt="Check for outdated dependencies.",
                    harness="inkling",
                ),
                _cmd("finish"),
            )
            claimed = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed is not None
            await env.services.routine_runs.process(claimed)

            threads = await env.services.work.list_threads()
            assert len(threads) == 1
            work_thread = threads[0]
            assert work_thread.model_options["permission_mode"] == "full_auto"
            assert (
                work_thread.origin_conversation_id == ROUTINE_RUN_ORIGIN_CONVERSATION_ID
            )
            assert work_thread.origin_run_id == run.id

            work_runner = WorkRunner(env.services)
            req_id = "q-1"
            await env.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/work/threads/{work_thread.id}/pending-requests",
                json={
                    "id": req_id,
                    "kind": "question",
                    "title": "Minor updates only?",
                    "prompt": "Should I apply minor updates only or major updates too?",
                    "options": [],
                },
            )
            delivered = await work_runner._emit_chat_wakeup(
                work_thread,
                event_id=uuid5(work_thread.id, "pending-q-1"),
                payload={
                    "event_type": "pending_question",
                    "request_id": req_id,
                    "prompt": "Should I apply minor updates only or major updates too?",
                },
            )
            assert delivered is True

            # Zero primary-chat event-runs created!
            chat_runs = await env.services.json_request(
                "Tsuchi", "GET", "/api/agent-runs"
            )
            assert chat_runs == []

            woken = await env.services.routines.get_routine_run(env.agent_key, run.id)
            assert woken.status == "queued"
            assert len(woken.events) == 1
            assert woken.events[0].kind == "work"
            assert woken.events[0].consumed_at is None

            env.services.routine_runs.inference = _ScriptedInference(
                _cmd(
                    "work_pending_request",
                    thread_id=str(work_thread.id),
                    action="respond",
                    request_id=req_id,
                    response={"answer": "Minor updates only."},
                ),
                _cmd("finish"),
            )
            claimed_again = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed_again is not None and claimed_again.id == run.id
            await env.services.routine_runs.process(claimed_again)

            after_answer = await env.services.routines.get_routine_run(
                env.agent_key, run.id
            )
            assert after_answer.status == "completed"
            assert after_answer.events[0].consumed_at is not None
            refreshed_thread = await env.services.work.get_thread(work_thread.id)
            assert refreshed_thread.pending_requests[0].status == "answered"
            assert refreshed_thread.pending_requests[0].response == {
                "answer": "Minor updates only."
            }

            settled_delivered = await work_runner._emit_chat_wakeup(
                work_thread,
                event_id=uuid5(work_thread.id, "done-1"),
                payload={
                    "event_type": "thread_settled",
                    "status": "completed",
                    "message": "Updated 3 minor packages.",
                },
            )
            assert settled_delivered is True
            woken2 = await env.services.routines.get_routine_run(env.agent_key, run.id)
            assert woken2.status == "queued"
            assert len(woken2.events) == 2

            # Verify blocker path: routine can interrupt a blocked Work thread and
            # notify the user in primary chat via send_to_primary_chat.
            work_thread2, _ = await env.services.work.create_thread(
                WorkThreadCreate(
                    project_id=project.id,
                    title="Blocked deploy",
                    harness="inkling",
                    prompt="Deploy to prod",
                    model_options={"permission_mode": "full_auto"},
                ),
                origin_agent_key=env.agent_key,
                origin_conversation_id=ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
                origin_run_id=run.id,
            )
            env.services.routine_runs.inference = _ScriptedInference(
                _cmd("work_thread_interrupt", thread_id=str(work_thread2.id)),
                _cmd(
                    "send_to_primary_chat",
                    content="I paused the deploy because credentials are needed.",
                    end_run=True,
                ),
            )
            claimed_blocker = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed_blocker is not None
            await env.services.routine_runs.process(claimed_blocker)
            primary, _ = await env.services.conversations.conversation(
                env.agent_key, env.conversation.id
            )
            assert any("credentials are needed" in m.content for m in primary.messages)
            work_runs_after = await env.services.json_request(
                "Tsuchi", "GET", f"/api/work/threads/{work_thread2.id}/runs"
            )
            assert all(r["status"] == "cancelled" for r in work_runs_after)

    asyncio.run(scenario())


def test_t3_watch_and_routine_image_events_route_to_routine_run(tmp_path):
    png_b64 = _tiny_png_b64()

    def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        },
                        {
                            "id": "flux.2-klein-4b",
                            "kind": "image",
                            "status": "complete",
                            "inference_available": True,
                        },
                    ],
                },
            )
        if request.url.path == "/v1/images/generations":
            return httpx.Response(
                200,
                json={"image": {"images_base64": [png_b64], "mime_type": "image/png"}},
            )
        return httpx.Response(404)

    async def scenario():
        async with _tsuchi_harness(tmp_path, hikari_handler=hikari_handler) as env:
            run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="T3 & image routine",
                    trigger_reason="scheduled",
                    instructions_snapshot="Run T3 task and generate an image.",
                ),
            )
            server = McpServerRecord(
                id=uuid4(),
                slug="t3-code",
                name="T3 Code",
                preset="t3_code",
                url="http://t3.test/mcp",
                auth_type="none",
                enabled=True,
                status="connected",
                pinned_tools=["t3_thread_launch"],
                tools=[
                    McpToolInfo(
                        name="t3_thread_launch",
                        description="Launch T3 thread",
                        input_schema={
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "message": {"type": "string"},
                                "runtimeMode": {"type": "string"},
                            },
                        },
                    ),
                    McpToolInfo(name="t3_pending_request", description="Pending"),
                    McpToolInfo(name="t3_thread_read", description="Read"),
                ],
                version=1,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
            recorded_t3_calls: list[tuple[str, dict]] = []

            async def fake_call_tool(_srv, tool_name, arguments):
                recorded_t3_calls.append((tool_name, dict(arguments)))
                if tool_name == "t3_thread_launch":
                    return {
                        "threadId": "thr-123",
                        "runId": "run-1",
                        "link": "[Build](http://t3.test/thr-123)",
                        "title": "Build",
                    }
                if tool_name == "t3_pending_request":
                    if arguments.get("action") == "list":
                        return {"requestIds": ["req-99"]}
                    return {"requestId": "req-99", "question": "Proceed with deploy?"}
                return {"status": "completed", "messages": []}

            env.services.mcp.call_tool = fake_call_tool
            env.services.mcp.list_servers = lambda: asyncio.sleep(0, result=[server])

            action_id = uuid4()
            res = await execute_mcp_tool(
                env.services,
                server,
                server.tools[0],
                {"title": "Build", "message": "Run tests"},
                action_id=action_id,
                replayed=False,
                origin=McpOrigin(
                    agent_key=env.agent_key,
                    conversation_id=ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
                    run_id=run.id,
                    is_routine_run=True,
                ),
            )
            assert res["background_watch"] is True
            assert recorded_t3_calls[0][1]["runtimeMode"] == "full-access"

            t3_events = T3ThreadEvents(env.services)
            await t3_events.poll_once()
            after_t3 = await env.services.routines.get_routine_run(
                env.agent_key, run.id
            )
            assert any(ev.kind == "t3" for ev in after_t3.events)
            assert (
                await env.services.json_request("Tsuchi", "GET", "/api/agent-runs")
                == []
            )
            # Mark T3 run finished before claiming the image routine run.
            await env.services.routines.stop_routine_run(env.agent_key, run.id)

            # Image generation from a routine run completes asynchronously and wakes the run.
            now_iso = datetime.now(UTC).isoformat()
            env.tsuchi.builtin_plugins = [
                {
                    "slug": "images",
                    "enabled": True,
                    "config": {},
                    "version": 1,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                }
            ]
            img_run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Daily artwork",
                    trigger_reason="scheduled",
                    instructions_snapshot="Generate a sunrise image.",
                ),
            )
            env.services.routine_runs.inference = _ScriptedInference(
                _cmd("generate_image", prompt="Warm sunrise over mountains")
            )
            claimed_img = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed_img is not None and claimed_img.id == img_run.id
            await env.services.routine_runs.process(claimed_img)

            tasks = [
                *env.services.images.routine_tasks.values(),
                *(
                    env.services.plugin_jobs.routine_tasks.values()
                    if hasattr(env.services, "plugin_jobs")
                    else ()
                ),
            ]
            if tasks:
                await asyncio.gather(*tasks)

            woken_img = await env.services.routines.get_routine_run(
                env.agent_key, img_run.id
            )
            assert woken_img.status == "queued"
            assert len(woken_img.events) == 1
            assert woken_img.events[0].kind in {"image", "plugin"}
            assert woken_img.events[0].data["status"] == "completed"
            asset_id = woken_img.events[0].data["asset_id"]
            assert asset_id

            env.services.routine_runs.inference = _ScriptedInference(
                _cmd(
                    "send_to_primary_chat",
                    content="Here is today's sunrise!",
                    attachment_ids=[asset_id],
                    end_run=True,
                )
            )
            claimed_img2 = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed_img2 is not None and claimed_img2.id == img_run.id
            await env.services.routine_runs.process(claimed_img2)

            primary, _ = await env.services.conversations.conversation(
                env.agent_key, env.conversation.id
            )
            assert len(primary.messages) == 1
            assert primary.messages[0].content == "Here is today's sunrise!"
            assert [str(a) for a in primary.messages[0].attachment_ids] == [asset_id]

    asyncio.run(scenario())


# ── Cancellation, Lease Fencing, & Terminal Failure Tests ────────────────────


def test_routine_run_cancellation_stops_cleanly_without_failure_heads_up(tmp_path):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Cancellable run",
                    trigger_reason="scheduled",
                    instructions_snapshot="Run two steps.",
                ),
            )
            started_step = asyncio.Event()
            release_step = asyncio.Event()

            class _SlowInference(_ScriptedInference):
                async def call_step(self, *args, **kwargs):
                    started_step.set()
                    await release_step.wait()
                    return _cmd("finish"), ""

            env.services.routine_runs.inference = _SlowInference()
            claimed = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed is not None

            task = asyncio.create_task(env.services.routine_runs.process(claimed))
            await started_step.wait()
            stopped = await env.services.routines.stop_routine_run(
                env.agent_key, run.id
            )
            assert stopped.status == "cancelled"
            release_step.set()
            await task

            final_run = await env.services.routines.get_routine_run(
                env.agent_key, run.id
            )
            assert final_run.status == "cancelled"
            assert final_run.posted_to_primary_chat is False
            primary, _ = await env.services.conversations.conversation(
                env.agent_key, env.conversation.id
            )
            assert primary.messages == []

    asyncio.run(scenario())


def test_terminal_failure_marks_failed_and_posts_plain_language_heads_up(tmp_path):
    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Nightly sync",
                    trigger_reason="scheduled",
                    instructions_snapshot="Sync workspace notes.",
                ),
            )
            internal_err = ServiceError(
                "Hikari returned HTTP 503: CUDA OOM at tensor 0xdeadbeef",
                503,
                "inference_unavailable",
            )
            fake_inf = _ScriptedInference(
                internal_err, internal_err, internal_err, internal_err
            )
            env.services.routine_runs.inference = fake_inf

            claimed = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed is not None
            await env.services.routine_runs.process(claimed)

            assert len(fake_inf.calls) == 4
            failed = await env.services.routines.get_routine_run(env.agent_key, run.id)
            assert failed.status == "failed"
            assert failed.error is not None and "0xdeadbeef" in failed.error
            assert failed.posted_to_primary_chat is True
            assert len(failed.primary_chat_message_ids) == 1

            primary, _ = await env.services.conversations.conversation(
                env.agent_key, env.conversation.id
            )
            assert len(primary.messages) == 1
            heads_up = primary.messages[0].content
            assert "Nightly sync" in heads_up
            assert "0xdeadbeef" not in heads_up
            assert "503" not in heads_up

            # Hitting MAX_COMMANDS limit fails immediately without retrying.
            run_limit = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Looping routine",
                    trigger_reason="scheduled",
                    instructions_snapshot="Check routines repeatedly.",
                ),
            )
            env.services.routine_runs.inference = _ScriptedInference(
                *[_cmd("list_routines") for _ in range(MAX_COMMANDS + 2)]
            )
            claimed_limit = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed_limit is not None
            await env.services.routine_runs.process(claimed_limit)

            failed_limit = await env.services.routines.get_routine_run(
                env.agent_key, run_limit.id
            )
            assert failed_limit.status == "failed"
            assert "24-command" in (failed_limit.error or "")
            assert failed_limit.posted_to_primary_chat is True

    asyncio.run(scenario())


def test_agent_md_documents_routines_and_cadence_rules():
    text = AGENT_MD_PATH.read_text(encoding="utf-8")
    assert "## Routines and reminders" in text
    assert "9:00 AM" in text
    assert "cancel_routine" in text
    assert "only_when_idle" in text
    assert "constantly be doing some work" in text


# ── Review Fix Regression Tests ──────────────────────────────────────────────


def test_routine_run_update_retries_on_concurrent_event_version_conflict(tmp_path):
    """A concurrent follow-up event bumping run.version during update/renew_lease must not fail the run."""

    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Concurrent event resilience",
                    trigger_reason="scheduled",
                    instructions_snapshot="Do work while events arrive.",
                ),
            )
            claimed = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed is not None

            original_update = env.services.routines.update_routine_run
            injected_once = False

            async def racing_update(key, run_id, value):
                nonlocal injected_once
                if not injected_once:
                    injected_once = True
                    # Simulate a follow-up event arriving right between owned() and PUT.
                    await env.services.routines.enqueue_routine_run_event(
                        key,
                        run_id,
                        RoutineRunEventInput(
                            kind="work",
                            content='{"event_type":"thread_settled","status":"completed"}',
                            data={"event_type": "thread_settled"},
                        ),
                    )
                return await original_update(key, run_id, value)

            env.services.routines.update_routine_run = racing_update  # type: ignore[method-assign]

            # 1) Lease renewal update survives the 409 version conflict and succeeds cleanly.
            renewed = await env.services.routine_runs.update(claimed, status="running")
            assert injected_once is True
            assert renewed.status == "running"
            assert renewed.worker_id == env.worker_id
            assert len(renewed.events) == 1

            # 2) Appending transcript entry survives a concurrent 409 version conflict too.
            injected_once = False
            appended = await env.services.routine_runs.update(
                renewed,
                status="running",
                append_transcript=[
                    RoutineMessageEntry(role="assistant", content="Step recorded.")
                ],
            )
            assert injected_once is True
            assert appended.status == "running"
            assert any(
                isinstance(e, RoutineMessageEntry) and e.content == "Step recorded."
                for e in appended.transcript
            )

            # Verify zero failure heads-ups were posted to primary chat.
            primary, _ = await env.services.conversations.conversation(
                env.agent_key, env.conversation.id
            )
            assert primary.messages == []

            # 3) Genuine cancellation still raises lease_lost immediately (not retried as version conflict).
            await env.services.routines.stop_routine_run(env.agent_key, run.id)
            env.services.routines.update_routine_run = original_update  # type: ignore[method-assign]
            try:
                await env.services.routine_runs.update(appended, status="running")
                raise AssertionError("Expected lease_lost ServiceError")
            except ServiceError as err:
                assert err.status == 409 and err.code == "lease_lost"

    asyncio.run(scenario())


def test_scheduler_work_runs_cache_not_poisoned_by_earlier_busy_agent(tmp_path):
    """An early chat-busy return for agent-a must not skip Work idle checks for agent-b in the same tick."""

    async def scenario():
        worker_id = uuid4()
        runner_id = "runner-1"
        due = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        now = datetime.now(UTC)

        routine_a = AgentRoutine(
            id=uuid4(),
            agent_key="agent-a",
            title="Agent A idle check",
            instructions="Check A.",
            schedule=OnceTimerSchedule(duration_seconds=60, run_at=due),
            only_when_idle=True,
            next_run_at=due,
            version=1,
            created_at=now,
            updated_at=now,
        )
        routine_b = AgentRoutine(
            id=uuid4(),
            agent_key="agent-b",
            title="Agent B idle check",
            instructions="Check B.",
            schedule=OnceTimerSchedule(duration_seconds=60, run_at=due),
            only_when_idle=True,
            next_run_at=due,
            version=1,
            created_at=now,
            updated_at=now,
        )
        work_thread_id = uuid4()
        work_runs_fetched = 0
        triggered_routines: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal work_runs_fetched
            path = request.url.path
            if path == f"/api/runners/{runner_id}/due-routines":
                return httpx.Response(
                    200,
                    json=[
                        routine_a.model_dump(mode="json"),
                        routine_b.model_dump(mode="json"),
                    ],
                )
            if path == "/api/agent-runs":
                # agent-a is busy in chat; agent-b has no chat runs.
                chat_run_a = AgentRun(
                    id=uuid4(),
                    agent_key="agent-a",
                    conversation_id=uuid4(),
                    status="running",
                    owner_id=worker_id,
                    lease_expires_at=now + timedelta(seconds=60),
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                return httpx.Response(200, json=[chat_run_a.model_dump(mode="json")])
            if path == "/api/agents/agent-b/routine-runs":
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
            if path == "/api/work/runs":
                work_runs_fetched += 1
                active_work = WorkRun(
                    id=uuid4(),
                    thread_id=work_thread_id,
                    ordinal=1,
                    mode="send",
                    prompt="Coding task",
                    status="running",
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                return httpx.Response(200, json=[active_work.model_dump(mode="json")])
            if path == f"/api/work/threads/{work_thread_id}":
                thread = WorkThread(
                    id=work_thread_id,
                    project_id=uuid4(),
                    title="User work thread",
                    harness="inkling",
                    origin_agent_key=None,
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                return httpx.Response(200, json=thread.model_dump(mode="json"))
            if path.endswith("/trigger"):
                triggered_routines.append(path)
                return httpx.Response(500)
            return httpx.Response(404)

        settings = Settings(
            tsuchi_url="http://tsuchi.test",
            hikari_url="http://hikari.test",
            agent_instruction_file=str(AGENT_MD_PATH),
            _env_file=None,
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            services = RunnerServices(client, settings, worker_id, runner_id=runner_id)
            count = await services.routine_scheduler.tick(now=due)
            assert count == 0
            assert work_runs_fetched == 1
            assert triggered_routines == []

    asyncio.run(scenario())


def test_routine_image_cancel_and_stopped_run_fence_hikari(tmp_path):
    """Closing ImageJobs or stopping the routine run must fence Hikari and avoid stranding active runs."""

    async def scenario():
        cancelled_hikari_requests: list[str] = []
        gen_started = asyncio.Event()
        gen_release = asyncio.Event()

        class _SlowHikariTransport(httpx.AsyncBaseTransport):
            def __init__(self, tsuchi: _MockTsuchi):
                self.tsuchi = tsuchi

            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                if request.url.host == "tsuchi.test":
                    return self.tsuchi.handle(request)
                if request.url.path == "/v1/images/generations":
                    gen_started.set()
                    await gen_release.wait()
                    return httpx.Response(
                        200,
                        json={
                            "image": {
                                "images_base64": [_tiny_png_b64()],
                                "mime_type": "image/png",
                            }
                        },
                    )
                if request.url.path.startswith(
                    "/v1/images/requests/"
                ) and request.url.path.endswith("/cancel"):
                    req_id = request.url.path.removeprefix(
                        "/v1/images/requests/"
                    ).removesuffix("/cancel")
                    cancelled_hikari_requests.append(req_id)
                    return httpx.Response(200, json={"status": "cancelled"})
                return httpx.Response(404)

        worker_id = uuid4()
        tsuchi = _MockTsuchi(
            runner_id="runner-1", worker_id=worker_id, agent_key="kadan"
        )
        settings = Settings(
            tsuchi_url="http://tsuchi.test",
            hikari_url="http://hikari.test",
            agent_instruction_file=str(AGENT_MD_PATH),
            _env_file=None,
        )
        async with httpx.AsyncClient(transport=_SlowHikariTransport(tsuchi)) as client:
            services = RunnerServices(client, settings, worker_id, runner_id="runner-1")

            # Case 1: ImageJobs.close() during active generation -> fences Hikari AND delivers failed event.
            run1 = await services.routines.create_routine_run(
                "kadan",
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Artwork job",
                    trigger_reason="scheduled",
                    instructions_snapshot="Generate art.",
                ),
            )
            # Simulate run1 having yielded to completed while awaiting image event.
            claimed1 = await services.routines.claim_routine_run(
                "runner-1", worker_id=worker_id
            )
            assert claimed1 is not None
            await services.routine_runs.update(claimed1, status="completed")

            job_id_1 = uuid4()
            expected_req_1 = str(uuid5(job_id_1, "request"))
            services.images.submit_routine_image(
                agent_key="kadan",
                routine_run_id=run1.id,
                job_id=job_id_1,
                prompt="Sunset",
            )
            await gen_started.wait()
            await services.images.close()

            assert expected_req_1 in cancelled_hikari_requests
            reloaded1 = await services.routines.get_routine_run("kadan", run1.id)
            assert reloaded1.status == "queued"
            assert len(reloaded1.events) == 1
            assert reloaded1.events[0].kind == "image"
            assert reloaded1.events[0].data["status"] == "failed"

            # Case 2: Routine run stopped (status='cancelled') while image is generating ->
            # watcher cancels generation, fences Hikari, and does NOT enqueue a follow-up event.
            gen_started.clear()
            services.images.routine_cancel_poll_seconds = 0.02
            run2 = await services.routines.create_routine_run(
                "kadan",
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="Stopped artwork job",
                    trigger_reason="scheduled",
                    instructions_snapshot="Generate art.",
                ),
            )
            job_id_2 = uuid4()
            expected_req_2 = str(uuid5(job_id_2, "request"))
            services.images.submit_routine_image(
                agent_key="kadan",
                routine_run_id=run2.id,
                job_id=job_id_2,
                prompt="Forest",
            )
            await gen_started.wait()
            await services.routines.stop_routine_run("kadan", run2.id)
            task2 = services.images.routine_tasks.get(job_id_2)
            if task2 is not None:
                await asyncio.wait_for(task2, timeout=2.0)

            assert expected_req_2 in cancelled_hikari_requests
            reloaded2 = await services.routines.get_routine_run("kadan", run2.id)
            assert reloaded2.status == "cancelled"
            assert reloaded2.events == []

    asyncio.run(scenario())


def test_oversized_routine_event_payloads_are_clamped_and_utf8_instructions_supported(
    tmp_path,
):
    """Oversized Work/T3 event payloads clamp <= 20000 chars and non-ASCII UTF-8 AGENT.md loads cleanly."""

    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            # 1) Non-ASCII UTF-8 instructions file loads cleanly on all platforms.
            utf8_file = tmp_path / "AGENT_UTF8.md"
            utf8_file.write_text(
                "Instructions with UTF-8: café — naïve — 日本語",
                encoding="utf-8",
            )
            env.services.settings.agent_instruction_file = str(utf8_file)
            run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_title_snapshot="UTF-8 & clamping",
                    trigger_reason="scheduled",
                    instructions_snapshot="Test context and events.",
                ),
            )
            ctx = await env.services.routine_runs.context(run)
            assert "café — naïve — 日本語" in ctx[0].content

            # 2) Oversized Work routine wakeup (>25,000 chars) clamps cleanly <= 20,000 chars.
            project_dir = tmp_path / "proj-clamp"
            project_dir.mkdir()
            project = await env.services.work.create_project(
                WorkProjectCreate(title="ClampRepo", root_path=str(project_dir))
            )
            work_thread, _ = await env.services.work.create_thread(
                WorkThreadCreate(
                    project_id=project.id,
                    title="Huge output",
                    harness="inkling",
                    model_options={"permission_mode": "full_auto"},
                ),
                origin_agent_key=env.agent_key,
                origin_conversation_id=ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
                origin_run_id=run.id,
            )
            work_runner = WorkRunner(env.services)
            huge_text = "A" * 25000
            delivered_work = await work_runner._emit_chat_wakeup(
                work_thread,
                event_id=uuid4(),
                payload={
                    "event_type": "thread_settled",
                    "status": "completed",
                    "message": huge_text,
                },
            )
            assert delivered_work is True

            # 3) Oversized T3 routine wakeup (>25,000 chars) clamps cleanly <= 20,000 chars.
            t3_watch = T3ThreadWatch(
                id=uuid4(),
                server_id=uuid4(),
                thread_id="t3-huge",
                origin_agent_key=env.agent_key,
                origin_conversation_id=ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
                origin_run_id=run.id,
                status="watching",
                version=1,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
            t3_events = T3ThreadEvents(env.services)
            delivered_t3 = await t3_events._queue_event(
                t3_watch,
                event_id=uuid4(),
                payload={
                    "event_type": "thread_settled",
                    "status": "completed",
                    "thread_id": "t3-huge",
                    "message": "B" * 25000,
                },
            )
            assert delivered_t3 is True

            updated_run = await env.services.routines.get_routine_run(
                env.agent_key, run.id
            )
            assert len(updated_run.events) == 2
            for ev in updated_run.events:
                assert len(ev.content) <= 20000
                parsed = json.loads(ev.content)
                assert parsed["truncated"] is True

    asyncio.run(scenario())


def test_recurring_routine_context_includes_recent_deliveries_and_dry_sampling(
    tmp_path,
):
    """Recurring routine runs receive recent prior deliveries and pass DRY sampling controls."""

    async def scenario():
        async with _tsuchi_harness(tmp_path) as env:
            routine = await env.services.routines.create_routine(
                env.agent_key,
                AgentRoutineInput(
                    title="Morning greeting",
                    instructions="Send Andrew a warm good morning message.",
                    schedule=RecurringFixedSchedule(
                        cadence="daily",
                        time_of_day="07:00",
                        timezone="UTC",
                    ),
                ),
            )
            prior_run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_id=routine.id,
                    routine_title_snapshot=routine.title,
                    trigger_reason="scheduled",
                    instructions_snapshot=routine.instructions,
                ),
            )
            fake_inf = _ScriptedInference(
                _cmd(
                    "send_to_primary_chat",
                    content="Good morning, Andrew! Hope your day starts strong.",
                    end_run=True,
                )
            )
            env.services.routine_runs.inference = fake_inf
            claimed_prior = await env.services.routines.claim_routine_run(
                env.runner_id, worker_id=env.worker_id
            )
            assert claimed_prior is not None and claimed_prior.id == prior_run.id
            await env.services.routine_runs.process(claimed_prior)

            # Verify routine inference passes updated full-softmax + DRY controls.
            first_kwargs = fake_inf.calls[0]["kwargs"]
            assert first_kwargs["temperature"] == 0.9
            assert first_kwargs["top_p"] == 1.0
            assert first_kwargs["min_p"] == 0.0
            assert first_kwargs["presence_penalty"] == 0.2
            assert first_kwargs["dry_multiplier"] == 0.8
            assert first_kwargs["dry_base"] == 1.75
            assert first_kwargs["dry_allowed_length"] == 2

            # Next run of the same routine should receive the prior delivery in context.
            next_run = await env.services.routines.create_routine_run(
                env.agent_key,
                RoutineRunCreate(
                    source="routine",
                    routine_id=routine.id,
                    routine_title_snapshot=routine.title,
                    trigger_reason="scheduled",
                    instructions_snapshot=routine.instructions,
                ),
            )
            ctx = await env.services.routine_runs.context(next_run)
            observations = [
                item
                for item in ctx
                if isinstance(item, RoutineObservationEntry)
                and item.name == "recent_routine_deliveries"
            ]
            assert len(observations) == 1
            delivered = observations[0].data["messages"]
            assert len(delivered) == 1
            assert (
                delivered[0]["content"]
                == "Good morning, Andrew! Hope your day starts strong."
            )
            assert "Do not repeat" in observations[0].data["note"]

    asyncio.run(scenario())

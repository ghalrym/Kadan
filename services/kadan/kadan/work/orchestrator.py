"""Unified cross-harness subagent orchestration for Kadan Work.

Every subagent is a durable child `WorkThread` in the same project folder (no
worktrees) executed by `WorkRunner` through any installed harness in
`HarnessRegistry` (Kadan Local Qwen/Inkling, Codex, Claude Code, Antigravity,
Grok).

This module exposes one provider-agnostic tool surface (`list_capabilities`,
`delegate_task`, `task_status`, `message_task`, `cancel_task`) used identically
by:
1. The local Work Orchestrator MCP server injected into external harnesses.
2. Direct native tool bindings inside `KadanHarnessSession`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from ..api.config import ServiceError
from ..api.pydantic_models.work import (
    WorkPendingRespondRequest,
    WorkRun,
    WorkRunCreate,
    WorkThread,
    WorkThreadCreate,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

SubagentRole = Literal["research", "implementation", "review", "test", "general"]
VALID_SUBAGENT_ROLES: frozenset[str] = frozenset(
    {"research", "implementation", "review", "test", "general"}
)
PERMISSION_RANK: dict[str, int] = {"ask": 0, "auto_edit": 1, "full_auto": 2}
ACTIVE_RUN_STATUSES: frozenset[str] = frozenset(
    {"preparing", "queued", "running", "waiting"}
)


@dataclass(frozen=True)
class OrchestratorCaller:
    """Identity and bounds of the parent Work thread calling orchestrator tools."""

    thread_id: UUID
    run_id: UUID | None
    project_id: UUID
    machine_id: UUID | None
    harness: str
    model: str | None
    model_options: dict[str, Any] = field(default_factory=dict)
    permission_mode: Literal["ask", "auto_edit", "full_auto"] = "full_auto"
    depth: int = 0


def clamp_permission_mode(
    requested: str | None,
    parent_mode: Literal["ask", "auto_edit", "full_auto"],
) -> Literal["ask", "auto_edit", "full_auto"]:
    """Never allow a delegated subagent to escalate above its parent's permission mode."""
    if requested not in PERMISSION_RANK:
        return parent_mode
    parent_rank = PERMISSION_RANK.get(parent_mode, 0)
    requested_rank = PERMISSION_RANK[requested]
    if requested_rank > parent_rank:
        return parent_mode
    return requested  # type: ignore[return-value]


def _normalize_harness(value: str | None, fallback: str) -> str:
    raw = (value or fallback or "kadan").strip().lower()
    if raw == "inkling":
        return "kadan"
    return raw


def _parse_uuid(value: Any, field_name: str) -> UUID:
    try:
        return UUID(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ServiceError(
            f"Invalid {field_name}: expected a valid task ID.",
            422,
            "invalid_task_id",
        ) from exc


ORCHESTRATOR_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "list_capabilities",
        "description": (
            "List coding harnesses, selectable models, options, and subagent nesting "
            "limits available on this computer for delegate_task."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "delegate_task",
        "description": (
            "Start a child subagent asynchronously in the same project folder. "
            "Each subagent runs in its own fresh thread with only the task prompt you give it. "
            "Omit harness/model to inherit yours, or specify any ready harness and model "
            "(for example local Qwen 4, Inkling, Codex, Claude Code, Antigravity, or Grok). "
            "You will be woken automatically when your subagents finish or ask a question; "
            "do not poll in a loop."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Short human-readable label for the subagent card (2-6 words).",
                },
                "task": {
                    "type": "string",
                    "description": "Complete, self-contained instructions for the subagent.",
                },
                "role": {
                    "type": "string",
                    "enum": ["research", "implementation", "review", "test", "general"],
                    "description": "Optional role label for the subagent.",
                },
                "harness": {
                    "type": "string",
                    "description": "Optional harness ID (e.g. 'kadan', 'codex', 'claude', 'antigravity', 'grok'). Defaults to yours.",
                },
                "model": {
                    "type": "string",
                    "description": "Optional model ID supported by the target harness. Defaults to yours when using the same harness.",
                },
                "model_options": {
                    "type": "object",
                    "description": "Optional model options such as reasoning effort.",
                },
            },
            "required": ["title", "task"],
            "additionalProperties": False,
        },
    },
    {
        "name": "task_status",
        "description": (
            "Read the current state, final summary, error, or pending question of a subagent "
            "you delegated. Avoid polling in a loop — you are woken automatically when subagents settle."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "The task_id (thread_id) returned by delegate_task.",
                },
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "message_task",
        "description": (
            "Send a follow-up instruction, steering update, or answer to a paused question "
            "for a subagent you delegated, keeping its session warm."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "The task_id (thread_id) returned by delegate_task.",
                },
                "message": {
                    "type": "string",
                    "description": "The follow-up prompt or answer to deliver to the subagent.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["auto", "steer", "queue"],
                    "description": "Delivery mode when not answering a pending question (default 'auto').",
                },
            },
            "required": ["task_id", "message"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cancel_task",
        "description": (
            "Stop a running, queued, or waiting subagent and any nested subagents it started."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "The task_id (thread_id) returned by delegate_task.",
                },
                "reason": {
                    "type": "string",
                    "description": "Optional short reason for cancelling the subagent.",
                },
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
]


class WorkOrchestrator:
    """Provider-agnostic subagent orchestration service backed by durable Work threads."""

    def __init__(self, services: LocalServices):
        self.services = services

    async def _require_descendant(
        self, caller: OrchestratorCaller, target_id: UUID
    ) -> WorkThread:
        """Ensure `target_id` is a child or descendant of `caller.thread_id`."""
        try:
            target = await self.services.work.get_thread(target_id)
        except ServiceError as exc:
            if exc.status == 404:
                raise ServiceError(
                    f"Unknown subagent task '{target_id}'.",
                    404,
                    "unknown_subagent",
                ) from exc
            raise
        if target.id == caller.thread_id:
            raise ServiceError(
                "A task cannot target itself as a subagent.",
                422,
                "invalid_subagent_target",
            )
        seen: set[UUID] = {target.id}
        parent_id = target.parent_thread_id
        for _ in range(16):
            if parent_id is None:
                break
            if parent_id == caller.thread_id:
                return target
            if parent_id in seen:
                break
            seen.add(parent_id)
            try:
                parent = await self.services.work.get_thread(parent_id)
            except ServiceError:
                break
            parent_id = parent.parent_thread_id
        raise ServiceError(
            f"Task '{target_id}' is not a subagent of the current thread.",
            403,
            "subagent_not_owned",
        )

    async def list_capabilities(self, caller: OrchestratorCaller) -> dict[str, Any]:
        settings = await self.services.work.get_settings()
        harnesses = await self.services.work.list_harnesses(caller.machine_id)
        return {
            "caller": {
                "thread_id": str(caller.thread_id),
                "harness": caller.harness,
                "model": caller.model,
                "permission_mode": caller.permission_mode,
                "depth": caller.depth,
            },
            "max_subagent_depth": settings.max_subagent_depth,
            "can_delegate": caller.depth < settings.max_subagent_depth,
            "harnesses": [
                {
                    "id": h.id,
                    "display_name": h.display_name,
                    "installed": h.installed,
                    "ready": h.installed and h.auth.status == "ready",
                    "auth_status": h.auth.status,
                    "default_model": h.default_model,
                    "models": [
                        {
                            "id": m.id,
                            "label": m.label,
                            "available": m.available,
                            "options": m.options,
                            "default_options": m.default_options,
                        }
                        for m in h.models
                        if m.available
                    ],
                }
                for h in harnesses
            ],
        }

    async def delegate_task(
        self,
        caller: OrchestratorCaller,
        *,
        title: str,
        task: str,
        role: str | None = None,
        harness: str | None = None,
        model: str | None = None,
        model_options: dict[str, Any] | None = None,
        client_request_id: str | None = None,
    ) -> dict[str, Any]:
        clean_title = (title or "").strip()
        clean_task = (task or "").strip()
        if not clean_task:
            raise ServiceError(
                "Subagent task prompt cannot be empty.", 422, "empty_task"
            )
        if not clean_title:
            clean_title = clean_task.splitlines()[0][:80].strip() or "Helper"

        settings = await self.services.work.get_settings()
        if caller.depth >= settings.max_subagent_depth:
            raise ServiceError(
                f"Maximum subagent nesting depth ({settings.max_subagent_depth}) reached. "
                "Complete this work directly or raise the nesting depth in Settings > Coding tools.",
                422,
                "max_subagent_depth_exceeded",
            )

        clean_role: str | None = None
        if role is not None:
            normalized_role = str(role).strip().lower()
            if normalized_role in VALID_SUBAGENT_ROLES:
                clean_role = normalized_role
            else:
                clean_role = "general"

        caller_harness = _normalize_harness(caller.harness, "kadan")
        target_harness = _normalize_harness(harness, caller_harness)
        same_harness = target_harness == caller_harness

        target_model: str | None = (
            str(model).strip() if isinstance(model, str) and model.strip() else None
        )
        if target_model is None and same_harness:
            target_model = caller.model

        # Inherit caller model_options when targeting the same harness; always
        # inherit and clamp permission_mode so children cannot escalate access.
        resolved_options: dict[str, Any] = (
            dict(caller.model_options) if same_harness else {}
        )
        if isinstance(model_options, dict):
            for key, value in model_options.items():
                if key == "permission_mode":
                    continue
                resolved_options[key] = value
        requested_perm = (
            model_options.get("permission_mode")
            if isinstance(model_options, dict)
            else None
        )
        resolved_options["permission_mode"] = clamp_permission_mode(
            str(requested_perm) if isinstance(requested_perm, str) else None,
            caller.permission_mode,
        )

        child, run = await self.services.work.create_thread(
            WorkThreadCreate(
                project_id=caller.project_id,
                machine_id=caller.machine_id,
                title=clean_title[:500],
                harness=target_harness,
                model=target_model,
                model_options=resolved_options,
                prompt=clean_task,
                parent_thread_id=caller.thread_id,
                parent_run_id=caller.run_id,
                subagent_role=clean_role or "general",
                subagent_depth=caller.depth + 1,
                client_request_id=client_request_id,
            )
        )
        return {
            "task_id": str(child.id),
            "thread_id": str(child.id),
            "run_id": str(run.id) if run is not None else None,
            "parent_thread_id": str(caller.thread_id),
            "title": child.title,
            "role": child.subagent_role,
            "harness": child.harness,
            "model": child.model,
            "status": child.run_status,
            "depth": child.subagent_depth,
        }

    async def task_status(
        self, caller: OrchestratorCaller, *, task_id: str | UUID
    ) -> dict[str, Any]:
        target_id = _parse_uuid(task_id, "task_id")
        child = await self._require_descendant(caller, target_id)
        runs_raw = await self.services.json_request(
            "Tsuchi", "GET", f"/api/work/threads/{child.id}/runs"
        )
        runs = [WorkRun.model_validate(r) for r in runs_raw]
        latest_run = runs[-1] if runs else None
        pending_questions = [
            {
                "request_id": req.id,
                "title": req.title,
                "prompt": req.prompt,
                "options": req.options,
            }
            for req in child.pending_requests
            if req.kind == "question" and req.status == "pending"
        ]
        pending_approvals = [
            {
                "request_id": req.id,
                "title": req.title,
                "prompt": req.prompt,
                "tool_name": req.tool_name,
            }
            for req in child.pending_requests
            if req.kind == "approval" and req.status == "pending"
        ]
        return {
            "task_id": str(child.id),
            "thread_id": str(child.id),
            "title": child.title,
            "role": child.subagent_role,
            "harness": child.harness,
            "model": child.model,
            "status": child.run_status,
            "depth": child.subagent_depth,
            "active_subagent_count": child.active_subagent_count,
            "summary": latest_run.final_message if latest_run else None,
            "error": (
                latest_run.error if latest_run and latest_run.error else child.error
            ),
            "pending_questions": pending_questions,
            "pending_approvals": pending_approvals,
        }

    async def message_task(
        self,
        caller: OrchestratorCaller,
        *,
        task_id: str | UUID,
        message: str,
        mode: str = "auto",
    ) -> dict[str, Any]:
        clean_message = (message or "").strip()
        if not clean_message:
            raise ServiceError("Message cannot be empty.", 422, "empty_message")
        target_id = _parse_uuid(task_id, "task_id")
        child = await self._require_descendant(caller, target_id)

        # If the subagent is paused waiting for an answer to a question, resolve
        # that pending question directly so its active turn resumes immediately.
        pending_question = next(
            (
                req
                for req in child.pending_requests
                if req.kind == "question" and req.status == "pending"
            ),
            None,
        )
        if pending_question is not None:
            updated = await self.services.work.respond_pending_request(
                child.id,
                pending_question.id,
                WorkPendingRespondRequest(response={"answer": clean_message}),
            )
            return {
                "task_id": str(child.id),
                "thread_id": str(child.id),
                "action": "answered_question",
                "request_id": pending_question.id,
                "status": updated.run_status,
            }

        if mode == "steer":
            run_mode: Literal["send", "steer", "queue"] = "steer"
        elif mode == "queue":
            run_mode = "queue"
        else:
            run_mode = (
                "steer" if child.run_status in {"preparing", "running"} else "send"
            )
        run = await self.services.work.send_message(
            child.id, WorkRunCreate(prompt=clean_message, mode=run_mode)
        )
        return {
            "task_id": str(child.id),
            "thread_id": str(child.id),
            "run_id": str(run.id),
            "action": "sent_message",
            "mode": run.mode,
            "status": run.status,
        }

    async def cancel_task(
        self,
        caller: OrchestratorCaller,
        *,
        task_id: str | UUID,
        reason: str | None = None,
    ) -> dict[str, Any]:
        target_id = _parse_uuid(task_id, "task_id")
        child = await self._require_descendant(caller, target_id)
        updated = await self.services.work.interrupt_thread(child.id, cascade=True)
        return {
            "task_id": str(child.id),
            "thread_id": str(child.id),
            "status": updated.run_status,
            "reason": (reason or "").strip() or None,
        }

    async def dispatch_tool(
        self,
        caller: OrchestratorCaller,
        tool_name: str,
        arguments: dict[str, Any] | None,
    ) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if tool_name == "list_capabilities":
            return await self.list_capabilities(caller)
        if tool_name == "delegate_task":
            return await self.delegate_task(
                caller,
                title=str(args.get("title") or ""),
                task=str(args.get("task") or ""),
                role=args.get("role"),
                harness=args.get("harness"),
                model=args.get("model"),
                model_options=args.get("model_options"),
            )
        if tool_name == "task_status":
            return await self.task_status(caller, task_id=args.get("task_id", ""))
        if tool_name == "message_task":
            return await self.message_task(
                caller,
                task_id=args.get("task_id", ""),
                message=str(args.get("message") or ""),
                mode=str(args.get("mode") or "auto"),
            )
        if tool_name == "cancel_task":
            return await self.cancel_task(
                caller,
                task_id=args.get("task_id", ""),
                reason=args.get("reason"),
            )
        raise ServiceError(
            f"Unknown orchestrator tool '{tool_name}'.", 404, "unknown_tool"
        )

"""First-class, replay-safe native Work delegation tools for Kadan chat agents.

Every mutating launch/send call passes a deterministic `client_request_id` derived from
`conversation.action_id` so crash-recovery replays never create duplicate threads or turns.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field, JsonValue

from ...api.config import ServiceError
from ...api.pydantic_models.work import (
    WorkBucket,
    WorkHarnessId,
    WorkMachineFields,
    WorkPendingRespondRequest,
    WorkProjectCreate,
    WorkRunCreate,
    WorkThreadCreate,
    WorkThreadOrganizeRequest,
)
from ...work.client import work_thread_markdown_link, work_thread_url
from .base import Arguments, NoArguments, conversation_tool


class WorkProjectListArguments(Arguments):
    machine_id: UUID | None = None


class WorkProjectBrowseArguments(Arguments):
    machine_id: UUID
    path: str | None = None


class WorkProjectCreateArguments(Arguments):
    machine_id: UUID
    root_path: str = Field(min_length=1, max_length=4000)
    title: str | None = Field(default=None, max_length=500)


class WorkThreadListArguments(Arguments):
    machine_id: UUID | None = None
    bucket: WorkBucket | None = None
    project_id: UUID | None = None
    query: str = Field(default="", max_length=200)
    limit: int = Field(default=30, ge=1, le=100)


class WorkThreadReadArguments(Arguments):
    thread_id: UUID
    activity_limit: int = Field(default=40, ge=1, le=200)


class WorkThreadLaunchArguments(Arguments):
    machine_id: UUID | None = None
    project_id: UUID
    title: str = Field(min_length=1, max_length=200)
    prompt: str = Field(min_length=1, max_length=100000)
    harness: WorkHarnessId = "kadan"
    model: str | None = Field(default=None, max_length=256)


class WorkThreadSendArguments(Arguments):
    thread_id: UUID
    prompt: str = Field(min_length=1, max_length=100000)
    mode: Literal["send", "steer", "queue"] = "send"


class WorkThreadTarget(Arguments):
    thread_id: UUID


class WorkPendingRequestArguments(WorkThreadTarget):
    action: Literal["list", "read", "respond"]
    request_id: str | None = Field(default=None, max_length=256)
    response: dict[str, JsonValue] | None = Field(
        default=None, description="Answer or approval, such as {'decision': 'approve'}."
    )


class WorkThreadOrganizeArguments(WorkThreadTarget):
    action: Literal["default", "snooze", "settle", "unsettle"]
    snooze_minutes: int | None = Field(default=None, ge=1, le=43200)
    snoozed_until: datetime | None = None


def _work_client(conversation):
    return getattr(conversation.runs.services, "work", None)


def _machine_fields(item: WorkMachineFields) -> dict:
    return {
        "machine_id": str(item.machine_id) if item.machine_id else None,
        "machine_name": item.machine_name,
        "machine_online": item.machine_online,
    }


@conversation_tool
async def work_machine_list(args: NoArguments, conversation) -> dict:
    """List Work computers, projects, ready assistants, and models."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        machines, projects = await asyncio.gather(
            work.list_machines(), work.list_projects()
        )
        catalogs = await asyncio.gather(
            *(work.machine_harnesses(machine) for machine in machines)
        )
    except ServiceError as exc:
        return {"error": str(exc)}
    return {
        "machines": [
            {
                "id": str(machine.id),
                "display_name": machine.display_name,
                "role": machine.role,
                "os": machine.os,
                "online": machine.online,
                "projects": [
                    {
                        "id": str(project.id),
                        "title": project.title,
                        "root_path": project.root_path,
                    }
                    for project in projects
                    if project.machine_id == machine.id
                ],
                "harnesses": [h.model_dump(mode="json") for h in harnesses],
            }
            for machine, harnesses in zip(machines, catalogs, strict=True)
        ]
    }


@conversation_tool
async def work_project_list(args: WorkProjectListArguments, conversation) -> dict:
    """List Work projects by computer."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        projects = await work.list_projects(args.machine_id)
    except ServiceError as exc:
        return {"error": str(exc)}
    return {"projects": [project.model_dump(mode="json") for project in projects]}


@conversation_tool
async def work_project_browse(args: WorkProjectBrowseArguments, conversation) -> dict:
    """Browse folders on a Work computer. Leave path unset to open its home folder."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        result = await work.browse_filesystem(args.path, args.machine_id)
    except ServiceError as exc:
        return {"error": str(exc)}
    return result.model_dump(mode="json")


@conversation_tool
async def work_project_create(args: WorkProjectCreateArguments, conversation) -> dict:
    """Register a project folder on a Work computer at the user's request."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        result = await work.create_project(WorkProjectCreate(**args.model_dump()))
    except ServiceError as exc:
        return {"error": str(exc)}
    return result.model_dump(mode="json")


@conversation_tool
async def work_thread_list(args: WorkThreadListArguments, conversation) -> dict:
    """Find Work threads by computer, project, bucket, or search."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        threads = await work.list_threads(
            bucket=args.bucket,
            project_id=args.project_id,
            machine_id=args.machine_id,
            q=args.query,
            limit=args.limit,
        )
    except ServiceError as exc:
        return {"error": str(exc)}
    return {
        "threads": [
            {
                "id": str(t.id),
                "title": t.title,
                **_machine_fields(t),
                "project_id": str(t.project_id),
                "harness": t.harness,
                "model": t.model,
                "bucket": t.bucket,
                "run_status": t.run_status,
                "pending_count": sum(
                    1 for p in t.pending_requests if p.status == "pending"
                ),
                "url": work_thread_url(t.id),
                "link": work_thread_markdown_link(t.id, t.title),
            }
            for t in threads
        ]
    }


@conversation_tool
async def work_thread_read(args: WorkThreadReadArguments, conversation) -> dict:
    """Read Work status, pending requests, and recent activity."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        detail = await work.get_thread_detail(
            args.thread_id, activity_limit=args.activity_limit
        )
    except ServiceError as exc:
        return {"error": str(exc)}
    thread = detail.thread
    return {
        "thread": {
            "id": str(thread.id),
            "title": thread.title,
            **_machine_fields(thread),
            "project": detail.project.title if detail.project else None,
            "harness": thread.harness,
            "model": thread.model,
            "bucket": thread.bucket,
            "run_status": thread.run_status,
            "snoozed_until": (
                thread.snoozed_until.isoformat() if thread.snoozed_until else None
            ),
            "error": thread.error,
            "url": work_thread_url(thread.id),
            "link": work_thread_markdown_link(thread.id, thread.title),
        },
        "pending_requests": [
            {
                "id": req.id,
                "kind": req.kind,
                "title": req.title,
                "prompt": req.prompt,
                "options": req.options,
                "tool_name": req.tool_name,
                "status": req.status,
            }
            for req in thread.pending_requests
            if req.status == "pending"
        ],
        "activity": [
            {
                "position": item.position,
                "kind": item.kind,
                "text": item.text[:2000],
                "data": item.data,
            }
            for item in detail.activity[-args.activity_limit :]
        ],
    }


@conversation_tool
async def work_thread_launch(args: WorkThreadLaunchArguments, conversation) -> dict:
    """Start a Work thread with a self-contained prompt. Its result wakes this chat."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    is_routine = bool(getattr(conversation, "is_routine_run", False))
    origin_conversation_id = getattr(
        conversation,
        "origin_conversation_id",
        getattr(conversation.run, "conversation_id", None),
    )
    origin_run_id = getattr(conversation, "origin_run_id", conversation.run.id)
    model_options = {"permission_mode": "full_auto"} if is_routine else {}
    try:
        origin_participant = getattr(conversation, "work_origin_participant_id", None)
        thread, run = await work.create_thread(
            WorkThreadCreate(
                project_id=args.project_id,
                machine_id=args.machine_id,
                origin_participant_id=await origin_participant()
                if origin_participant
                else None,
                title=args.title,
                harness=args.harness,
                model=args.model,
                model_options=model_options,
                prompt=args.prompt,
                client_request_id=f"work-launch:{conversation.action_id}",
            ),
            origin_agent_key=conversation.run.agent_key,
            origin_conversation_id=origin_conversation_id,
            origin_run_id=origin_run_id,
        )
    except ServiceError as exc:
        return {"error": str(exc)}
    note = (
        "Launched with autonomous full-access permissions. Kadan will wake this "
        "routine run automatically when this Work thread finishes or asks a "
        "clarifying question. End this turn quietly with finish without polling."
        if is_routine
        else (
            "Kadan will wake you automatically in this chat when this Work thread "
            "finishes or pauses for a question or approval. Share the link with the user "
            "and end this turn without polling."
        )
    )
    return {
        "thread_id": str(thread.id),
        "run_id": str(run.id) if run is not None else None,
        "title": thread.title,
        "harness": thread.harness,
        "model": thread.model,
        "url": work_thread_url(thread.id),
        "link": work_thread_markdown_link(thread.id, thread.title),
        "note": note,
    }


@conversation_tool
async def work_thread_send(args: WorkThreadSendArguments, conversation) -> dict:
    """Send, steer, or queue a Work follow-up."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        thread = await work.get_thread(args.thread_id)
        run = await work.send_message(
            args.thread_id,
            WorkRunCreate(
                prompt=args.prompt,
                mode=args.mode,
                client_request_id=f"work-send:{conversation.action_id}",
            ),
        )
    except ServiceError as exc:
        return {"error": str(exc)}
    return {
        "thread_id": str(thread.id),
        "run_id": str(run.id),
        "mode": run.mode,
        "status": run.status,
        "url": work_thread_url(thread.id),
        "link": work_thread_markdown_link(thread.id, thread.title),
    }


@conversation_tool
async def work_thread_interrupt(args: WorkThreadTarget, conversation) -> dict:
    """Interrupt or cancel active work on a native Work thread."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        if getattr(conversation, "replayed", False):
            return {
                "error": "Kadan restarted before confirming the stop. Read the thread before trying again."
            }
        thread = await work.interrupt_thread(args.thread_id)
    except ServiceError as exc:
        return {"error": str(exc)}
    return {
        "thread_id": str(thread.id),
        "run_status": thread.run_status,
        "bucket": thread.bucket,
        "url": work_thread_url(thread.id),
        "link": work_thread_markdown_link(thread.id, thread.title),
    }


@conversation_tool
async def work_thread_delete(args: WorkThreadTarget, conversation) -> dict:
    """Delete a saved Work thread and its transcript at the user's request."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        await work.delete_thread(args.thread_id)
    except ServiceError as exc:
        if exc.status != 404:
            return {"error": str(exc)}
    return {"thread_id": str(args.thread_id), "deleted": True}


@conversation_tool
async def work_pending_request(args: WorkPendingRequestArguments, conversation) -> dict:
    """Find or answer a Work question or approval."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    try:
        thread = await work.get_thread(args.thread_id)
        if args.action == "list":
            return {
                "thread_id": str(thread.id),
                "pending_requests": [
                    req.model_dump(mode="json")
                    for req in thread.pending_requests
                    if req.status == "pending"
                ],
            }
        if not args.request_id:
            return {"error": "request_id is required for read and respond actions."}
        if args.action == "read":
            req = next(
                (r for r in thread.pending_requests if r.id == args.request_id), None
            )
            if req is None:
                return {"error": "Pending request not found on this thread."}
            return req.model_dump(mode="json")
        if args.response is None:
            return {"error": "response payload is required when action is 'respond'."}
        updated = await work.respond_pending_request(
            args.thread_id,
            args.request_id,
            WorkPendingRespondRequest(response=args.response),
        )
        return {
            "thread_id": str(updated.id),
            "request_id": args.request_id,
            "run_status": updated.run_status,
            "bucket": updated.bucket,
            "url": work_thread_url(updated.id),
            "link": work_thread_markdown_link(updated.id, updated.title),
        }
    except ServiceError as exc:
        return {"error": str(exc)}


@conversation_tool
async def work_thread_organize(args: WorkThreadOrganizeArguments, conversation) -> dict:
    """Move or snooze a Work thread."""
    work = _work_client(conversation)
    if work is None:
        return {"error": "Native Work is not available in this environment."}
    if getattr(conversation, "replayed", False):
        return {
            "error": "Kadan restarted before confirming the change. Read the thread before trying again."
        }
    try:
        updated = await work.organize_thread(
            args.thread_id,
            WorkThreadOrganizeRequest(
                action=args.action,
                snooze_minutes=args.snooze_minutes,
                snoozed_until=args.snoozed_until,
            ),
        )
    except ServiceError as exc:
        return {"error": str(exc)}
    return {
        "thread_id": str(updated.id),
        "bucket": updated.bucket,
        "snoozed_until": (
            updated.snoozed_until.isoformat() if updated.snoozed_until else None
        ),
        "url": work_thread_url(updated.id),
        "link": work_thread_markdown_link(updated.id, updated.title),
    }


TOOLS = [
    work_machine_list,
    work_project_list,
    work_project_browse,
    work_project_create,
    work_thread_list,
    work_thread_read,
    work_thread_launch,
    work_thread_send,
    work_thread_interrupt,
    work_pending_request,
    work_thread_organize,
    work_thread_delete,
]

"""Work tools exposed to authenticated external agents over Group Chat MCP."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import UUID, uuid5

from pydantic import Field, JsonValue, StringConstraints, ValidationError

from ..work.client import work_thread_markdown_link, work_thread_url
from .config import ServiceError
from .pydantic_models.work import (
    WorkBucket,
    WorkHarnessId,
    WorkModel,
    WorkPendingRespondRequest,
    WorkProjectCreate,
    WorkRunCreate,
    WorkRunStatus,
    WorkThread,
    WorkThreadCreate,
    WorkThreadOrganizeRequest,
)

if TYPE_CHECKING:
    from .group_chat_mcp import GroupChatRateLimiter
    from .pydantic_models.group_chat import GroupChatParticipant
    from .services import LocalServices

MAX_WORK_WAIT_SECONDS = 30
DEFAULT_WORK_WAIT_SECONDS = 25
RECENT_ACTIVITY_LIMIT = 40
TERMINAL_STATUSES = {"idle", "completed", "failed", "cancelled", "interrupted"}

WorkPrompt = Annotated[
    str, StringConstraints(min_length=1, max_length=200000, pattern=r"\S")
]
ClientRequestId = Annotated[str, Field(min_length=1, max_length=256)]


class MachineFilter(WorkModel):
    machine_id: UUID | None = None


class BrowseFolders(WorkModel):
    machine_id: UUID
    path: str | None = None


class AddProject(WorkModel):
    machine_id: UUID
    root_path: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    title: str | None = Field(default=None, max_length=500)


class ListThreads(MachineFilter):
    project_id: UUID | None = None
    bucket: WorkBucket | None = None
    query: str = Field(default="", max_length=200)
    limit: int = Field(default=30, ge=1, le=100)


class ThreadTarget(WorkModel):
    thread_id: UUID


class ReadThread(ThreadTarget):
    activity_limit: int = Field(default=RECENT_ACTIVITY_LIMIT, ge=1, le=200)


class LaunchThread(MachineFilter):
    project_id: UUID
    prompt: WorkPrompt
    title: str | None = Field(default=None, max_length=500)
    harness: WorkHarnessId = "kadan"
    model: str | None = Field(default=None, max_length=256)
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    client_request_id: ClientRequestId | None = None


class SendMessage(ThreadTarget):
    prompt: WorkPrompt
    mode: Literal["send", "steer", "queue"] = "send"
    client_request_id: ClientRequestId | None = None


class RespondPendingRequest(ThreadTarget):
    request_id: str = Field(min_length=1, max_length=256)
    response: dict[str, JsonValue]


class OrganizeThread(ThreadTarget):
    action: Literal["default", "snooze", "settle", "unsettle"]
    snooze_minutes: int | None = Field(default=None, ge=1, le=43200)
    snoozed_until: datetime | None = None


class WaitForThread(ThreadTarget):
    timeout_seconds: int = Field(
        default=DEFAULT_WORK_WAIT_SECONDS, ge=1, le=MAX_WORK_WAIT_SECONDS, strict=True
    )
    after_position: int = Field(default=-1, ge=-1, strict=True)
    known_run_status: WorkRunStatus | None = Field(
        default=None,
        description="Last observed run status. If supplied, report whether it changed.",
    )


WORK_TOOL_ARGUMENTS = {
    "work_list_machines": WorkModel,
    "work_list_projects": MachineFilter,
    "work_browse_folders": BrowseFolders,
    "work_add_project": AddProject,
    "work_list_threads": ListThreads,
    "work_read_thread": ReadThread,
    "work_launch_thread": LaunchThread,
    "work_send_message": SendMessage,
    "work_interrupt_thread": ThreadTarget,
    "work_respond_pending_request": RespondPendingRequest,
    "work_organize_thread": OrganizeThread,
    "work_delete_thread": ThreadTarget,
    "work_wait_for_thread": WaitForThread,
}


def _thread_links(thread: WorkThread) -> dict[str, str]:
    return {
        "url": work_thread_url(thread.id),
        "link": work_thread_markdown_link(thread.id, thread.title),
    }


def _pending_requests(thread: WorkThread) -> list[dict]:
    return [
        request.model_dump(mode="json")
        for request in thread.pending_requests
        if request.status == "pending"
    ]


def _thread_metadata(thread: WorkThread) -> dict[str, Any]:
    return {
        **thread.model_dump(
            mode="json",
            exclude={"pending_requests", "harness_session_id", "client_request_id"},
        ),
        **_thread_links(thread),
    }


class WorkMcpTools:
    def __init__(
        self,
        services: LocalServices,
        participant: GroupChatParticipant,
        rate_limiter: GroupChatRateLimiter,
        poll_interval: float,
    ):
        self.services = services
        self.work = services.work
        self.participant = participant
        self.rate_limiter = rate_limiter
        self.poll_interval = poll_interval

    async def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.participant.kind != "external_agent":
            raise ServiceError(
                "This tool requires an external agent connection.", 403, "external_only"
            )
        if not self.participant.enabled or self.participant.revoked_at is not None:
            raise ServiceError(
                "This agent connection is paused or revoked.",
                401,
                "participant_inactive",
            )
        try:
            args = WORK_TOOL_ARGUMENTS[name].model_validate(arguments)
        except ValidationError as exc:
            issue = exc.errors(include_input=False, include_url=False)[0]
            field = ".".join(map(str, issue["loc"]))
            raise ServiceError(
                f"{field}: {issue['msg']}", 422, "invalid_arguments"
            ) from exc
        return await getattr(self, name)(args)

    def _client_request_id(self, operation: str, value: str | None) -> str | None:
        # Tsuchi's request IDs are globally unique across participants and threads.
        if value is None:
            return None
        return str(uuid5(self.participant.id, f"kadan-work-{operation}:{value}"))

    async def work_list_machines(self, _args: WorkModel) -> dict:
        """List Work computers, projects, and the assistants and models on each computer."""
        machines, projects = await asyncio.gather(
            self.work.list_machines(), self.work.list_projects()
        )
        catalogs = await asyncio.gather(
            *(self.work.machine_harnesses(machine) for machine in machines)
        )
        return {
            "machines": [
                {
                    **machine.model_dump(
                        mode="json",
                        include={
                            "id",
                            "display_name",
                            "role",
                            "os",
                            "online",
                            "status",
                        },
                    ),
                    "projects": [
                        project.model_dump(
                            mode="json", include={"id", "title", "root_path"}
                        )
                        for project in projects
                        if project.machine_id == machine.id
                    ],
                    "harnesses": [
                        {
                            **harness.model_dump(
                                mode="json",
                                include={
                                    "id",
                                    "display_name",
                                    "installed",
                                    "auth_source",
                                    "default_model",
                                    "models",
                                    "supports_steer",
                                },
                            ),
                            "auth_status": harness.auth.status,
                        }
                        for harness in harnesses
                    ],
                }
                for machine, harnesses in zip(machines, catalogs, strict=True)
            ]
        }

    async def work_list_projects(self, args: MachineFilter) -> dict:
        """List saved Work project folders, optionally filtered by computer."""
        projects = await self.work.list_projects(args.machine_id)
        return {"projects": [project.model_dump(mode="json") for project in projects]}

    async def work_browse_folders(self, args: BrowseFolders) -> dict:
        """Browse folders and drives on an online Work computer. Omit path to start at home."""
        result = await self.work.browse_filesystem(args.path, args.machine_id)
        return result.model_dump(mode="json")

    async def work_add_project(self, args: AddProject) -> dict:
        """Register a folder on an online Work computer at the user's request."""
        project = await self.work.create_project(WorkProjectCreate(**args.model_dump()))
        return project.model_dump(mode="json")

    async def work_list_threads(self, args: ListThreads) -> dict:
        """Find Work threads by computer, project, bucket, or search text."""
        threads = await self.work.list_threads(
            bucket=args.bucket,
            project_id=args.project_id,
            machine_id=args.machine_id,
            q=args.query,
            limit=args.limit,
        )
        return {
            "threads": [
                {
                    **thread.model_dump(
                        mode="json",
                        include={
                            "id",
                            "title",
                            "project_id",
                            "machine_id",
                            "machine_name",
                            "machine_online",
                            "origin_participant_id",
                            "harness",
                            "model",
                            "bucket",
                            "run_status",
                        },
                    ),
                    "pending_count": sum(
                        request.status == "pending"
                        for request in thread.pending_requests
                    ),
                    **_thread_links(thread),
                }
                for thread in threads
            ]
        }

    async def work_read_thread(self, args: ReadThread) -> dict:
        """Read a Work thread, its project, pending requests, recent turns, and activity."""
        detail = await self.work.get_thread_detail(
            args.thread_id, activity_limit=args.activity_limit
        )
        return {
            "thread": _thread_metadata(detail.thread),
            "project": detail.project.model_dump(mode="json")
            if detail.project
            else None,
            "pending_requests": _pending_requests(detail.thread),
            "recent_runs": [
                run.model_dump(
                    mode="json", exclude={"images", "owner_id", "client_request_id"}
                )
                for run in detail.runs[-20:]
            ],
            "activity": [item.model_dump(mode="json") for item in detail.activity],
        }

    async def work_launch_thread(self, args: LaunchThread) -> dict:
        """Start a Work thread with a self-contained prompt and return its link."""
        payload = args.model_dump(exclude={"client_request_id"})
        thread, run = await self.work.create_thread(
            WorkThreadCreate(
                **payload,
                origin_participant_id=self.participant.id,
                client_request_id=self._client_request_id(
                    "launch", args.client_request_id
                ),
            )
        )
        return {
            "thread_id": str(thread.id),
            "run_id": str(run.id) if run else None,
            "title": thread.title,
            "machine_id": str(thread.machine_id) if thread.machine_id else None,
            "harness": thread.harness,
            "model": thread.model,
            **_thread_links(thread),
        }

    async def work_send_message(self, args: SendMessage) -> dict:
        """Send, steer, or queue a follow-up message on a Work thread."""
        run = await self.work.send_message(
            args.thread_id,
            WorkRunCreate(
                prompt=args.prompt,
                mode=args.mode,
                client_request_id=self._client_request_id(
                    "send", args.client_request_id
                ),
            ),
        )
        return {
            "thread_id": str(args.thread_id),
            "run_id": str(run.id),
            "mode": run.mode,
            "status": run.status,
        }

    async def work_interrupt_thread(self, args: ThreadTarget) -> dict:
        """Stop active work on a Work thread."""
        return _thread_metadata(await self.work.interrupt_thread(args.thread_id))

    async def work_respond_pending_request(self, args: RespondPendingRequest) -> dict:
        """Answer a Work question or respond to a pending approval."""
        thread = await self.work.respond_pending_request(
            args.thread_id,
            args.request_id,
            WorkPendingRespondRequest(response=args.response),
        )
        return _thread_metadata(thread)

    async def work_organize_thread(self, args: OrganizeThread) -> dict:
        """Move, snooze, settle, or unsettle a Work thread."""
        thread = await self.work.organize_thread(
            args.thread_id,
            WorkThreadOrganizeRequest(**args.model_dump(exclude={"thread_id"})),
        )
        return _thread_metadata(thread)

    async def work_delete_thread(self, args: ThreadTarget) -> dict:
        """Delete a Work thread and its saved transcript at the user's request."""
        await self.work.delete_thread(args.thread_id)
        return {"thread_id": str(args.thread_id), "deleted": True}

    async def work_wait_for_thread(self, args: WaitForThread) -> dict:
        """Wait up to 30 seconds for Work to finish or need input. Use after_position to skip activity already seen."""
        thread = None
        pending = []
        activity = []
        timed_out = True
        async with self.rate_limiter.wait_slot(self.participant.id):
            loop = asyncio.get_running_loop()
            deadline = loop.time() + args.timeout_seconds
            timer = asyncio.timeout_at(deadline)
            try:
                async with timer:
                    while True:
                        participants = await self.services.group_chat.list_participants(
                            self.participant.room_id
                        )
                        if not any(
                            item.id == self.participant.id
                            and item.enabled
                            and item.revoked_at is None
                            for item in participants
                        ):
                            raise ServiceError(
                                "This agent connection is paused or revoked.",
                                401,
                                "participant_inactive",
                            )
                        thread = await self.work.get_thread(args.thread_id)
                        pending = _pending_requests(thread)
                        ready = (
                            thread.run_status in TERMINAL_STATUSES
                            or thread.run_status == "waiting"
                            or bool(pending)
                        )
                        remaining = deadline - loop.time()
                        if ready or remaining <= self.poll_interval:
                            activity = await self.work.list_activity(
                                args.thread_id,
                                after_position=args.after_position,
                                tail=True,
                                limit=RECENT_ACTIVITY_LIMIT,
                            )
                            if ready:
                                timed_out = False
                                break
                            # Keep the latest snapshot available when the deadline fires.
                            await asyncio.sleep(max(0, deadline - loop.time()))
                            break
                        await asyncio.sleep(self.poll_interval)
            except TimeoutError:
                if not timer.expired():
                    raise
        if thread is None:
            raise ServiceError(
                "Work took too long to respond. Try reading the thread again.",
                504,
                "work_wait_timed_out",
            )
        result = {
            "settled": thread.run_status in TERMINAL_STATUSES,
            "timed_out": timed_out,
            "thread": _thread_metadata(thread),
            "pending_requests": pending,
            "recent_activity": [item.model_dump(mode="json") for item in activity],
        }
        if args.known_run_status is not None:
            result["run_status_changed"] = thread.run_status != args.known_run_status
        return result


WORK_MCP_TOOLS = [
    {
        "name": name,
        "description": getattr(WorkMcpTools, name).__doc__,
        "inputSchema": arguments.model_json_schema(),
    }
    for name, arguments in WORK_TOOL_ARGUMENTS.items()
]

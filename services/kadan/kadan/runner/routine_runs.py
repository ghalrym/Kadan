"""Isolated routine-run executor using the Kadan agent loop at background priority."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4, uuid5

from kadan_tracing import traced, traced_job
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import NodeCancelledError
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from ..api.builtin_plugins import IMAGES_PLUGIN_SPEC
from ..api.config import ServiceError
from ..api.conversation_client import DEFAULT_CONVERSATION_TITLE, WRITE_ATTEMPTS
from ..api.memory_context import (
    build_core_memories_snapshot,
    extract_recall_terms,
    fetch_active_memories,
    format_core_memories_section,
    recall_archival_memories,
    select_core_memories,
)
from ..api.pydantic_models.agent_runs import ToolCommand
from ..api.pydantic_models.mcp import McpServerRecord
from ..api.pydantic_models.resources import Message, Resource, ResourceKind
from ..api.pydantic_models.routines import (
    ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
    RoutineCallEntry,
    RoutineMessageEntry,
    RoutineObservationEntry,
    RoutineResultEntry,
    RoutineRun,
    RoutineRunStatus,
    RoutineRunUpdate,
    RoutineTranscriptEntry,
)
from ..api.routine_schedules import (
    format_next_run_local,
    local_timezone_name,
    parse_late_catchup_minutes,
)
from ..api.services import character_persona_section, parse_resource
from .agent_inference import AgentInference, tool_characters
from .agent_runs import (
    CHAT_DRY_ALLOWED_LENGTH,
    CHAT_DRY_BASE,
    CHAT_DRY_MULTIPLIER,
    CHAT_MIN_P,
    CHAT_PRESENCE_PENALTY,
    CHAT_REASONING_EFFORT,
    CHAT_TEMPERATURE,
    CHAT_TOP_P,
    LEASE_SECONDS,
    MAX_ARGUMENT_CORRECTIONS,
    MAX_COMMANDS,
    MAX_CONTEXT,
    MAX_ERROR_RETRIES,
    QWEN4_CHAT_MIN_P,
    QWEN4_CHAT_REASONING_EFFORT,
    QWEN4_CHAT_TEMPERATURE,
    QWEN4_CHAT_TOP_K,
    QWEN4_CHAT_TOP_P,
    ArgumentRejection,
    _is_qwen4_model,
    context_characters,
    is_lease_lost,
    validate,
)
from .conversation_history import (
    ReadHistoryArguments,
    SearchHistoryArguments,
    history_page,
)
from .mcp_runtime import (
    McpOrigin,
    build_mcp_tools,
    execute_mcp_tool,
    find_server_tool,
    search_mcp_tools,
)
from .memories import AgentMemories
from .pet_expressions import PetExpressions
from .tools import (
    ALL_BUILTIN_PLUGIN_TOOLS,
    ALL_TOOLS,
    BUILTIN_PLUGIN_TOOLS,
    CONVERSATION_TOOLS,
    MEMORY_TOOLS,
    PERSONA_TOOLS,
    ROUTINE_ONLY_TOOLS,
    ROUTINE_ONLY_TOOLS_BY_NAME,
    TOOLS_BY_NAME,
)
from .tools.conversation import GenerateImageArguments
from .tools.mcp import MCP_GATEWAY_TOOLS, McpCallArguments, McpSearchArguments
from .tools.persona import RenameSelfArguments, UpdatePersonaArguments
from .tools.routines import (
    ReadPrimaryChatRecentArguments,
    SendToPrimaryChatArguments,
)
from .tools.updates import InstallAppUpdateArguments
from .tools.web import (
    AsyncRateLimiter,
    WebFetchArguments,
    WebSearchArguments,
    WebSearchService,
    execute_daytime_web_fetch,
    execute_daytime_web_search,
    transcript_has_web_content,
)
from .tools.workspace import (
    CreateWorkspaceDocumentArguments,
    ListWorkspaceFilesArguments,
    ReadWorkspaceFileArguments,
)
from .transcript import entry_characters, transcript_messages
from .workspace_files import WorkspaceFiles

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)
CLAIM_POLL_SECONDS = 1.0
MAX_CONCURRENT_ROUTINE_RUNS = 4
EXCLUDED_ROUTINE_TOOL_NAMES = frozenset(
    {
        "send_message",
        "read_conversation_history",
        "search_conversation_history",
        "defer_bedtime_tonight",
        "adjust_sleep_schedule",
    }
)
_UNSET = object()

ROUTINE_FRAMING_INSTRUCTIONS = """## Autonomous routine run mode

You are running inside an isolated background routine run, NOT live interactive chat.

- **Quiet by default:** Ordinary assistant text stays only in this routine run's internal audit transcript and is NOT shown to the user. Only call `send_to_primary_chat` when you intentionally want to send the user a reminder, update, answer, or heads-up in their primary chat. Call `finish` (or reply concisely for your internal log) when no user message is needed.
- **Primary chat context:** Use `read_primary_chat_recent`, `read_primary_chat_history`, or `search_primary_chat_history` whenever you need recent conversation context before deciding what to do or say.
- **Prior routine history:** Use `list_routine_runs` and `read_routine_run` to check prior runs so you avoid duplicating completed work.
- **Autonomous async handoffs (zero "Needs input"):**
  - Native Work threads you launch run with Full access (no human approval prompts).
  - After launching a Work thread, T3 Code thread, or image job, end this turn quietly with `finish` without polling; Kadan wakes this routine run automatically with the result or any clarifying question.
  - If a delegated Work thread or T3 Code thread asks a clarifying question, answer it directly on the user's behalf using your saved persona, core/archival memories, and primary chat context via `work_pending_request` (or `t3_pending_request`).
  - Only if you hit a genuine blocker you cannot responsibly resolve on your own (such as missing credentials/login or an irreversible personal decision), stop the delegated thread cleanly (`work_thread_interrupt` or `t3_thread_interrupt`) and notify the user via `send_to_primary_chat` explaining what you need."""


def _routine_failure_heads_up(run: RoutineRun) -> str:
    if run.source == "heartbeat":
        return (
            "Quick heads-up: I ran into trouble during a background check-in and "
            "couldn't finish it. Let me know if you want me to look into it or want "
            "more details."
        )
    return (
        f'Quick heads-up: I ran into trouble running "{run.routine_title_snapshot}" '
        "and couldn't finish it. Let me know if you want me to try again or want "
        "more details about what happened."
    )


def _format_routine_task_prompt(run: RoutineRun, *, now: datetime) -> str:
    tz_name = local_timezone_name()
    lines = [
        f"Source: {run.source}",
        f"Title: {run.routine_title_snapshot}",
        f"Current local time: {format_next_run_local(now, tz_name)} ({tz_name})",
        f"Trigger reason: {run.trigger_reason}",
    ]
    if run.scheduled_for is not None:
        lines.append(
            f"Scheduled for: {format_next_run_local(run.scheduled_for, tz_name)} ({tz_name})"
        )
    late_minutes = parse_late_catchup_minutes(run.trigger_reason)
    if late_minutes is not None:
        lines.append(
            f"Delay notice: This run is catching up about {late_minutes} minutes late "
            "(for example while the computer was asleep or Kadan was closed). "
            "Naturally acknowledge the delay if you message the user."
        )
    lines.extend(["", "Instructions:", run.instructions_snapshot])
    return "\n".join(lines)


class RoutineRunConversation:
    """Tool execution context for one isolated routine run step."""

    def __init__(
        self,
        runs: RoutineRuns,
        run: RoutineRun,
        replayed: bool = False,
        *,
        call_id: str | None = None,
    ):
        self.runs = runs
        self.run = run
        self.action_id = uuid5(
            run.id,
            f"call:{call_id}" if call_id else f"command:{len(run.transcript)}",
        )
        self.end_run = False
        self.finished = False
        self.replayed = replayed
        self.is_routine_run = True
        self.origin_conversation_id = ROUTINE_RUN_ORIGIN_CONVERSATION_ID
        self.origin_run_id = run.id
        self.post_save_action: Callable[[], Awaitable[None]] | None = None

    async def send_to_primary_chat(self, args: SendToPrimaryChatArguments) -> dict:
        message_id = uuid5(self.run.id, f"primary-chat:{self.action_id}")
        updated_run, conversation = await self.runs.deliver_to_primary_chat(
            self.run,
            message_id=message_id,
            content=args.content,
            attachment_ids=list(args.attachment_ids),
        )
        self.run = updated_run
        self.end_run = args.end_run
        return {
            "tool": "send_to_primary_chat",
            "delivered": True,
            "message_id": str(message_id),
            "conversation_id": str(conversation.id),
        }

    async def read_primary_chat_recent(
        self, args: ReadPrimaryChatRecentArguments
    ) -> dict:
        await self.runs.owned(self.run)
        conversation = await self.runs.primary_conversation(
            self.run.agent_key, create_if_missing=False
        )
        if conversation is None:
            return {
                "tool": "read_primary_chat_recent",
                "conversation_id": None,
                "messages": [],
                "total_messages": 0,
            }
        eligible = [
            msg for msg in conversation.messages if msg.role in {"user", "assistant"}
        ]
        selected: list[dict[str, Any]] = []
        used_chars = 0
        for msg in reversed(eligible[-args.limit :]):
            remaining = args.max_characters - used_chars
            if remaining <= 0:
                break
            content = msg.content
            cut = False
            if len(content) > remaining:
                content = content[-remaining:]
                cut = True
            used_chars += len(content)
            selected.append(
                {
                    "id": str(msg.id),
                    "role": msg.role,
                    "created_at": msg.created_at.isoformat(),
                    "content": content,
                    "attachment_ids": [str(aid) for aid in msg.attachment_ids],
                    "content_cut": cut,
                }
            )
        selected.reverse()
        return {
            "tool": "read_primary_chat_recent",
            "conversation_id": str(conversation.id),
            "source_version": conversation.version,
            "total_messages": len(eligible),
            "compacted_summary": conversation.compacted_summary,
            "messages": selected,
        }

    async def primary_chat_history(
        self, args: ReadHistoryArguments | SearchHistoryArguments
    ) -> dict:
        try:
            await self.runs.owned(self.run)
            conversation = await self.runs.primary_conversation(
                self.run.agent_key, create_if_missing=False
            )
            if conversation is None:
                return {
                    "conversation_id": None,
                    "messages": [],
                    "eligible_messages": 0,
                    "more_available": False,
                    "whole_history_scanned": True,
                }
            return history_page(conversation, args)
        except (ServiceError, ValueError) as error:
            if isinstance(error, ServiceError) and is_lease_lost(error):
                raise
            return {"error": str(error), "history_available": False}

    async def generate_image(self, args: GenerateImageArguments) -> dict:
        await self.runs.owned(self.run)
        enabled = await self.runs.enabled_builtin_plugins()
        if "images" not in enabled:
            return {
                "tool": "generate_image",
                "available": False,
                "status": "plugin_disabled",
                "user_instructions": (
                    "The Images plugin is currently turned off. Open Plugins to turn on "
                    "Images (and make sure the Images model is downloaded in Kadan Server → AI models)."
                ),
            }
        image_status = await self.runs.services.image_inference_status()
        if image_status.state != "ready":
            return {
                "tool": "generate_image",
                "available": False,
                "status": image_status.state,
                "download_state": image_status.download_state,
                "user_instructions": image_status.message,
            }
        plugin_jobs = getattr(self.runs.services, "plugin_jobs", None)
        use_plugin_jobs = plugin_jobs is not None and hasattr(
            plugin_jobs, "submit_routine_job"
        )
        asset_id = uuid5(self.action_id, "asset" if use_plugin_jobs else "image")
        if self.replayed:
            try:
                await self.runs.services.json_request(
                    "Tsuchi",
                    "GET",
                    f"/api/agents/{self.run.agent_key}/assets/{asset_id}",
                )
                return {
                    "tool": "generate_image",
                    "job_id": str(self.action_id),
                    "asset_id": str(asset_id),
                    "status": "completed",
                    "replayed": True,
                }
            except ServiceError as error:
                if error.status != 404:
                    return {"tool": "generate_image", "error": str(error)}

        if use_plugin_jobs:
            plugin_jobs.submit_routine_job(
                plugin_slug=IMAGES_PLUGIN_SPEC.slug,
                job_kind=IMAGES_PLUGIN_SPEC.job_kind,
                label=IMAGES_PLUGIN_SPEC.job_label,
                agent_key=self.run.agent_key,
                routine_run_id=self.run.id,
                job_id=self.action_id,
                prompt=args.prompt,
                input_payload={"aspect": "1:1"},
            )
        else:
            images = getattr(self.runs.services, "images", None)
            if images is None or not hasattr(images, "submit_routine_image"):
                return {
                    "tool": "generate_image",
                    "available": False,
                    "error": "Image generation runner is unavailable.",
                }
            images.submit_routine_image(
                agent_key=self.run.agent_key,
                routine_run_id=self.run.id,
                job_id=self.action_id,
                prompt=args.prompt,
            )
        self.end_run = IMAGES_PLUGIN_SPEC.ends_run_on_submit
        return {
            "tool": "generate_image",
            "plugin": IMAGES_PLUGIN_SPEC.slug,
            "job_id": str(self.action_id),
            "asset_id": str(asset_id),
            "status": "queued",
            "note": (
                "Image generation started in the background. Kadan will wake this "
                "routine run when it finishes or fails. Use send_to_primary_chat with "
                "attachment_ids once completed if you want to share it with the user."
            ),
        }

    async def read_task_status(self, offset: int) -> dict:
        conversation = await self.runs.primary_conversation(
            self.run.agent_key, create_if_missing=False
        )
        if conversation is None:
            result: dict[str, Any] = {"tasks": [], "next_offset": None}
        else:
            result = await self.runs.services.json_request(
                "Tsuchi",
                "GET",
                f"/api/agents/{self.run.agent_key}/resources/{conversation.id}/task-status",
                params={"offset": offset},
            )
        image_status = await self.runs.services.image_inference_status()
        if image_status.state != "ready" and isinstance(result, dict):
            return {
                **result,
                "image_generation": {
                    "available": False,
                    "status": image_status.state,
                    "download_state": image_status.download_state,
                    "user_instructions": image_status.message,
                },
            }
        return result

    async def finish(self) -> None:
        self.finished = True

    async def check_app_update(self) -> dict:
        updates = getattr(self.runs.services, "updates", None)
        if updates is None:
            return {
                "tool": "check_app_update",
                "error": "Update checks are not available in this environment.",
            }
        try:
            result = await updates.check()
        except ServiceError as error:
            return {"tool": "check_app_update", "error": str(error)}
        return {"tool": "check_app_update", **result.model_dump(mode="json")}

    async def install_app_update(self, args: InstallAppUpdateArguments) -> dict:
        if self.replayed:
            return {
                "tool": "install_app_update",
                "updated": False,
                "replayed": True,
                "error": (
                    "Kadan restarted before this update finished reporting back. "
                    "Call check_app_update to see the currently installed version "
                    "before trying again."
                ),
            }
        updates = getattr(self.runs.services, "updates", None)
        if updates is None:
            return {
                "tool": "install_app_update",
                "updated": False,
                "error": "Automatic updates are not available in this environment.",
            }
        try:
            staged = await updates.stage(target_version=args.target_version)
        except ServiceError as error:
            return {
                "tool": "install_app_update",
                "updated": False,
                "error": str(error),
            }
        message_id = uuid5(self.run.id, f"primary-chat:{self.action_id}")
        updated_run, _ = await self.runs.deliver_to_primary_chat(
            self.run,
            message_id=message_id,
            content=args.announcement,
        )
        self.run = updated_run
        self.end_run = True

        async def _apply_after_save() -> None:
            await updates.apply(
                target_version=staged.target_version, include_desktop=True
            )

        self.post_save_action = _apply_after_save
        return {
            "tool": "install_app_update",
            "updated": True,
            "target_version": staged.target_version,
            "server_restarting": staged.server_staged,
            "desktop_update_requested": staged.desktop_update_available,
            "delivered": True,
            "message": staged.message,
        }

    async def search_mcp_tools(self, args: McpSearchArguments) -> dict:
        servers = await self.runs.active_mcp_servers()
        return search_mcp_tools(servers, server_filter=args.server, query=args.query)

    async def call_mcp_tool(self, args: McpCallArguments) -> dict:
        servers = await self.runs.active_mcp_servers()
        match = find_server_tool(servers, args.server, args.tool)
        if match is None:
            return {
                "error": f"Tool '{args.tool}' was not found on connected MCP server '{args.server}'. "
                "Use mcp_search_tools to check available servers and tools."
            }
        server, tool_info = match
        if not self.replayed:
            self.runs.expressions.activity(self.run.agent_key, tool_info.name)
        return await execute_mcp_tool(
            self.runs.services,
            server,
            tool_info,
            args.arguments,
            action_id=self.action_id,
            replayed=self.replayed,
            origin=McpOrigin(
                agent_key=self.run.agent_key,
                conversation_id=ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
                run_id=self.run.id,
                is_routine_run=True,
            ),
        )

    async def read_persona(self) -> dict:
        persona = await self.runs.services.agent_persona(self.run.agent_key)
        return {
            "persona": persona.model_dump(
                mode="json", include={"id", "title", "markdown", "version"}
            )
            if persona
            else None
        }

    async def update_persona(self, args: UpdatePersonaArguments) -> dict:
        await self.runs.owned(self.run)
        expected_version = args.expected_version
        if expected_version is None:
            current = await self.runs.services.agent_persona(self.run.agent_key)
            if current is not None:
                expected_version = current.version
            await self.runs.owned(self.run)
        persona = await self.runs.services.save_agent_persona(
            self.run.agent_key,
            markdown=args.markdown,
            expected_version=expected_version,
            title=args.title,
        )
        return {
            "persona": persona.model_dump(
                mode="json", include={"id", "title", "markdown", "version"}
            )
        }

    async def rename_self(self, args: RenameSelfArguments) -> dict:
        await self.runs.owned(self.run)
        current = await self.runs.services.agent(self.run.agent_key)
        if current.name == args.name:
            return {
                "agent_key": current.key,
                "name": current.name,
                "changed": False,
            }
        await self.runs.owned(self.run)
        updated = await self.runs.services.rename_agent(
            self.run.agent_key,
            name=args.name,
            expected_name=current.name,
        )
        return {
            "agent_key": updated.key,
            "name": updated.name,
            "changed": True,
        }

    async def read_workspace_file(self, args: ReadWorkspaceFileArguments) -> dict:
        await self.runs.owned(self.run)
        try:
            saved = await WorkspaceFiles(self.runs.services, self.run.agent_key).read(
                args.file_id
            )
        except ServiceError as error:
            return {
                "tool": "read_workspace_file",
                "file_id": str(args.file_id),
                "error": str(error),
            }
        return {"tool": "read_workspace_file", **saved}

    async def list_workspace_files(self, args: ListWorkspaceFilesArguments) -> dict:
        result = {"tool": "list_workspace_files"}
        await self.runs.owned(self.run)
        try:
            found = await WorkspaceFiles(self.runs.services, self.run.agent_key).list(
                query=args.query, limit=args.limit, offset=args.offset
            )
        except ServiceError as error:
            return {**result, "error": str(error)}
        return {**result, **found}

    async def create_workspace_document(
        self, args: CreateWorkspaceDocumentArguments
    ) -> dict:
        result = {"tool": "create_workspace_document"}
        if self.replayed:
            return {
                **result,
                "error": "The runner restarted before document creation reported "
                "a result. It may have been saved; check Workspace before retrying.",
            }
        await self.runs.owned(self.run)
        try:
            document = parse_resource(
                await self.runs.services.json_request(
                    "Tsuchi",
                    "POST",
                    f"/api/agents/{self.run.agent_key}/resources",
                    json={"kind": "space", **args.model_dump(mode="json")},
                )
            )
        except ServiceError as error:
            message = str(error)
            if error.status >= 500:
                message += " The document may have been saved; check Workspace before retrying."
            return {**result, "error": message}
        return {
            **result,
            "document_id": str(document.id),
            "title": document.title,
            "parent_id": str(document.parent_id) if document.parent_id else None,
            "version": document.version,
        }

    async def web_search(self, args: WebSearchArguments) -> dict:
        await self.runs.owned(self.run)
        return await execute_daytime_web_search(
            self.runs.get_web_search_service(),
            args,
        )

    async def web_fetch(self, args: WebFetchArguments) -> dict:
        await self.runs.owned(self.run)
        return await execute_daytime_web_fetch(
            self.runs.get_web_search_service(),
            args,
        )


class RoutineGraphState(BaseModel):
    run: RoutineRun
    command: ToolCommand | None = None
    replayed: bool = False


class RoutineRuns:
    """Claims and executes isolated routine and heartbeat runs at background priority."""

    def __init__(
        self,
        services: LocalServices,
        owner: UUID | None = None,
        *,
        runner_id: str = "runner-1",
        poll_seconds: float = CLAIM_POLL_SECONDS,
        max_concurrent: int = MAX_CONCURRENT_ROUTINE_RUNS,
    ):
        self.services = services
        self.owner = owner or uuid4()
        self.runner_id = runner_id
        self.poll_seconds = poll_seconds
        self.max_concurrent = max_concurrent
        self.wakeup = asyncio.Event()
        self._run_locks: dict[UUID, asyncio.Lock] = {}
        self.active: dict[UUID, asyncio.Task[None]] = {}
        self._loop_task: asyncio.Task[None] | None = None
        self._stopping = False
        self.inference = AgentInference(services.client, services.settings.hikari_url)
        self.expressions = PetExpressions(services, self.inference)
        self._web_rate_limiter = AsyncRateLimiter()
        self.web_search_service: WebSearchService | None = None

        graph = StateGraph(RoutineGraphState)
        graph.add_node("prepare", self.prepare)
        graph.add_node("model", self.infer_command)
        graph.add_node("tool", self.invoke_tool)
        graph.add_edge(START, "prepare")
        graph.add_edge("prepare", "model")
        graph.add_conditional_edges("model", self.after_model)
        graph.add_conditional_edges("tool", self.after_tool)
        self.graph = graph.compile()

    def get_web_search_service(self) -> WebSearchService:
        if self.web_search_service is not None:
            return self.web_search_service
        return WebSearchService(
            inference=self.inference,
            services=self.services,
            rate_limiter=self._web_rate_limiter,
        )

    def _lock_for(self, run_id: UUID) -> asyncio.Lock:
        lock = self._run_locks.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            self._run_locks[run_id] = lock
        return lock

    def start(self) -> None:
        if self._loop_task is None:
            self._stopping = False
            self._loop_task = asyncio.create_task(self.run(), name="kadan-routine-runs")

    async def close(self) -> None:
        self._stopping = True
        self.wakeup.set()
        if self._loop_task is not None:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
            self._loop_task = None
        for task in list(self.active.values()):
            task.cancel()
        if self.active:
            await asyncio.gather(*self.active.values(), return_exceptions=True)
            self.active.clear()
        self._run_locks.clear()
        await self.expressions.close()

    async def run(self) -> None:
        while not self._stopping:
            self.wakeup.clear()
            try:
                claimed = await self.claim_available()
                if claimed > 0:
                    self.wakeup.set()
            except asyncio.CancelledError:
                raise
            except ServiceError as error:
                if error.status in {404, 409}:
                    logger.debug("Routine run claim skipped: %s", error)
                else:
                    logger.warning("Routine run claim failed: %s", error)
            except Exception:
                logger.exception("Unexpected error claiming routine runs")
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=self.poll_seconds)
            except TimeoutError:
                pass

    def _reap_finished(self) -> None:
        for run_id, task in list(self.active.items()):
            if task.done():
                try:
                    task.result()
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception("Routine run task ended with error run=%s", run_id)
                self.active.pop(run_id, None)
                self._run_locks.pop(run_id, None)

    async def claim_available(self) -> int:
        """Claim queued/expired routine runs up to concurrency limit and start tasks."""
        self._reap_finished()
        started = 0
        while len(self.active) < self.max_concurrent:
            claimed = await self.services.routines.claim_routine_run(
                self.runner_id,
                worker_id=self.owner,
                lease_seconds=LEASE_SECONDS,
            )
            if claimed is None:
                break
            if claimed.id in self.active:
                break
            task = asyncio.create_task(
                self.process(claimed),
                name=f"routine-run-{claimed.id}",
            )
            self.active[claimed.id] = task
            started += 1
        return started

    async def owned(self, run: RoutineRun) -> RoutineRun:
        current = await self.services.routines.get_routine_run(run.agent_key, run.id)
        if (
            (current.id, current.agent_key) != (run.id, run.agent_key)
            or current.status != "running"
            or current.worker_id != self.owner
            or current.lease_expires_at is None
            or current.lease_expires_at <= datetime.now(UTC)
        ):
            raise ServiceError(
                "This routine run is no longer owned by this worker.",
                409,
                "lease_lost",
            )
        return current

    async def update(
        self,
        run: RoutineRun,
        *,
        status: RoutineRunStatus = "running",
        transcript: list[RoutineTranscriptEntry] | None = None,
        append_transcript: list[RoutineTranscriptEntry] | None = None,
        consume_event_ids: list[UUID] | None = None,
        error: str | None | object = _UNSET,
    ) -> RoutineRun:
        async with self._lock_for(run.id):
            for attempt in range(WRITE_ATTEMPTS):
                current = await self.owned(run)
                lease_expires_at = (
                    datetime.now(UTC) + timedelta(seconds=LEASE_SECONDS)
                    if status == "running"
                    else None
                )
                fields: dict[str, Any] = {
                    "status": status,
                    "worker_id": self.owner,
                    "lease_expires_at": lease_expires_at,
                    "expected_version": current.version,
                }
                if transcript is not None:
                    fields["transcript"] = transcript
                if append_transcript is not None:
                    fields["append_transcript"] = append_transcript
                if consume_event_ids:
                    fields["consume_event_ids"] = consume_event_ids
                if error is not _UNSET:
                    fields["error"] = error
                payload = RoutineRunUpdate(**fields)
                try:
                    return await self.services.routines.update_routine_run(
                        current.agent_key, current.id, payload
                    )
                except ServiceError as update_error:
                    # A concurrent follow-up event (POST .../events) increments `version`
                    # on an active run without revoking ownership. Re-check ownership and
                    # retry with the fresh version; genuine lease loss or cancellation
                    # raises `lease_lost` on the next `self.owned(run)` check.
                    if (
                        update_error.status != 409
                        or is_lease_lost(update_error)
                        or transcript is not None
                        or attempt == WRITE_ATTEMPTS - 1
                    ):
                        raise
            raise ServiceError(
                "Routine run update conflicted repeatedly.", 409, "version_conflict"
            )

    async def renew_lease(self, run: RoutineRun) -> None:
        while True:
            await asyncio.sleep(10)
            await self.update(run, status="running")

    async def primary_conversation(
        self, agent_key: str, *, create_if_missing: bool = True
    ) -> Resource | None:
        existing = await self.services.conversations.all(
            agent_key, ResourceKind.CONVERSATION
        )
        if existing:
            return existing[0]
        if not create_if_missing:
            return None
        return await self.services.conversations.create(
            agent_key, DEFAULT_CONVERSATION_TITLE
        )

    async def deliver_to_primary_chat(
        self,
        run: RoutineRun,
        *,
        message_id: UUID,
        content: str,
        attachment_ids: list[UUID] | None = None,
    ) -> tuple[RoutineRun, Resource]:
        """Idempotently post an assistant message into primary chat and record it on the run."""
        async with self._lock_for(run.id):
            current_run = await self.owned(run)
            conversation = await self.primary_conversation(
                current_run.agent_key, create_if_missing=True
            )
            assert conversation is not None
            message = Message(
                id=message_id,
                role="assistant",
                content=content,
                attachment_ids=list(attachment_ids or ()),
            )
            already_present = any(m.id == message_id for m in conversation.messages)
            if not already_present:
                for attempt in range(WRITE_ATTEMPTS):
                    try:
                        conversation = await self.services.append(
                            current_run.agent_key,
                            conversation.id,
                            conversation.version,
                            message,
                        )
                        break
                    except ServiceError as error:
                        if error.status != 409:
                            raise
                        refreshed = await self.services.resource(
                            current_run.agent_key, conversation.id
                        )
                        conversation = refreshed
                        if any(m.id == message_id for m in conversation.messages):
                            break
                        if attempt == WRITE_ATTEMPTS - 1:
                            raise
            updated_run = await self.services.routines.record_primary_chat_delivery(
                current_run.agent_key,
                current_run.id,
                worker_id=self.owner,
                message_id=message_id,
            )
            return updated_run, conversation

    @traced_job("kadan.routine_runs.process")
    async def process(self, run: RoutineRun) -> None:
        if run.status == "queued" or (
            run.status == "running"
            and (
                run.worker_id != self.owner
                or run.lease_expires_at is None
                or run.lease_expires_at <= datetime.now(UTC)
            )
        ):
            try:
                run = await self.services.routines.update_routine_run(
                    run.agent_key,
                    run.id,
                    RoutineRunUpdate(
                        status="running",
                        worker_id=self.owner,
                        lease_expires_at=datetime.now(UTC)
                        + timedelta(seconds=LEASE_SECONDS),
                        expected_version=run.version,
                    ),
                )
            except ServiceError as error:
                if error.status == 409:
                    return
                raise

        dreaming_runner = getattr(self.services, "dreaming_runner", None)
        if dreaming_runner is not None and hasattr(dreaming_runner, "preempt"):
            dreaming_runner.preempt()

        work = asyncio.create_task(self.advance(run))
        heartbeat = asyncio.create_task(self.renew_lease(run))
        try:
            done, _ = await asyncio.wait(
                {work, heartbeat}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
        except (ServiceError, ValidationError, OSError) as error:
            if is_lease_lost(error):
                logger.info(
                    "Routine run ended after cancellation or loss of ownership: %s",
                    run.id,
                )
            else:
                await self.handle_failure(run, error)
        finally:
            work.cancel()
            heartbeat.cancel()
            await asyncio.gather(work, heartbeat, return_exceptions=True)

    async def handle_failure(self, run: RoutineRun, error: BaseException) -> None:
        error_detail = str(error)[:10000]
        try:
            current = await self.owned(run)
        except ServiceError:
            logger.info(
                "Routine run ended after cancellation or loss of ownership: %s", run.id
            )
            return

        heads_up_id = uuid5(current.id, "routine_failure_heads_up")
        if heads_up_id not in current.primary_chat_message_ids:
            try:
                current, _ = await self.deliver_to_primary_chat(
                    current,
                    message_id=heads_up_id,
                    content=_routine_failure_heads_up(current),
                )
            except ServiceError as deliver_error:
                if is_lease_lost(deliver_error):
                    return
                logger.warning(
                    "Could not deliver routine failure heads-up for run=%s: %s",
                    current.id,
                    deliver_error,
                )

        try:
            await self.update(current, status="failed", error=error_detail)
        except ServiceError:
            logger.info("Routine run ended before failure status saved: %s", current.id)

    async def active_mcp_servers(self) -> list[McpServerRecord]:
        mcp = getattr(self.services, "mcp", None)
        if mcp is None:
            return []
        try:
            servers = await mcp.list_servers()
        except ServiceError:
            return []
        return [
            server
            for server in servers
            if server.enabled and server.status == "connected"
        ]

    async def enabled_builtin_plugins(self) -> set[str]:
        builtin = getattr(self.services, "builtin_plugins", None)
        if builtin is None:
            return set()
        try:
            return await builtin.enabled_slugs()
        except ServiceError:
            return set()

    def bound_tools(
        self,
        mcp_servers: list[McpServerRecord] | None = None,
        enabled_builtin_plugins: set[str] | None = None,
    ) -> list[StructuredTool]:
        enabled_plugins = enabled_builtin_plugins or set()
        plugin_tools: list[StructuredTool] = []
        for slug, tools in BUILTIN_PLUGIN_TOOLS.items():
            if slug in enabled_plugins:
                plugin_tools.extend(tools)
        base = [
            tool
            for tool in [*ALL_TOOLS, *plugin_tools]
            if tool.name not in EXCLUDED_ROUTINE_TOOL_NAMES
        ] + list(ROUTINE_ONLY_TOOLS)
        if mcp_servers:
            mcp_tools, _ = build_mcp_tools(mcp_servers, {t.name for t in base})
            return [*base, *mcp_tools]
        return base

    def transcript_limit(
        self,
        status,
        mcp_servers: list[McpServerRecord] | None = None,
        enabled_builtin_plugins: set[str] | None = None,
    ) -> int:
        limit = context_characters(
            getattr(status, "context_limit", None)
        ) - tool_characters(self.bound_tools(mcp_servers, enabled_builtin_plugins))
        if limit <= 0:
            raise ServiceError(
                "The model context limit leaves no room for routine instructions "
                "after reserving tools and a reply.",
                422,
            )
        return limit

    async def _recent_routine_deliveries_observation(
        self, run: RoutineRun
    ) -> RoutineObservationEntry | None:
        if run.routine_id is None:
            return None
        routines_client = getattr(self.services, "routines", None)
        list_runs = getattr(routines_client, "list_routine_runs", None)
        if not callable(list_runs):
            return None
        try:
            page = await list_runs(
                run.agent_key,
                bucket="settled",
                routine_id=run.routine_id,
                limit=5,
            )
        except ServiceError:
            return None
        target_ids: list[UUID] = []
        seen_ids: set[UUID] = set()
        for prior in page.items:
            if prior.id == run.id or not prior.posted_to_primary_chat:
                continue
            for message_id in reversed(prior.primary_chat_message_ids):
                if message_id in seen_ids:
                    continue
                seen_ids.add(message_id)
                target_ids.append(message_id)
                if len(target_ids) >= 3:
                    break
            if len(target_ids) >= 3:
                break
        if not target_ids:
            return None
        try:
            conversation = await self.primary_conversation(
                run.agent_key, create_if_missing=False
            )
        except ServiceError:
            return None
        if conversation is None:
            return None
        by_id = {
            msg.id: msg for msg in conversation.messages if msg.role == "assistant"
        }
        tz_name = local_timezone_name()
        deliveries: list[dict[str, str]] = []
        for message_id in reversed(target_ids):
            msg = by_id.get(message_id)
            if msg is None or not msg.content.strip():
                continue
            text = msg.content.strip()
            if len(text) > 400:
                text = text[:399].rstrip() + "…"
            deliveries.append(
                {
                    "sent_at": format_next_run_local(msg.created_at, tz_name),
                    "content": text,
                }
            )
        if not deliveries:
            return None
        return RoutineObservationEntry(
            role="observation",
            name="recent_routine_deliveries",
            data={
                "note": (
                    "Recent messages this routine already posted to primary chat. "
                    "Do not repeat the same opener, catchphrase, emoji combo, or wording."
                ),
                "messages": deliveries,
            },
        )

    @traced("kadan.routine_runs.context")
    async def context(
        self,
        run: RoutineRun,
        limit: int | None = None,
    ) -> list[RoutineTranscriptEntry]:
        instruction_file = Path(self.services.settings.agent_instruction_file)
        try:
            instructions = await asyncio.to_thread(
                instruction_file.read_text, encoding="utf-8"
            )
        except UnicodeError as error:
            raise ServiceError(
                f"The shared agent instructions file {instruction_file} could not "
                "be decoded. Check its text encoding."
            ) from error

        agent = await self.services.agent(run.agent_key)
        owned_persona = await self.services.agent_persona(run.agent_key)
        system_base = (
            instructions
            + "\n\n"
            + character_persona_section(
                agent.name, owned_persona.markdown if owned_persona else None
            )
            + "\n\n"
            + ROUTINE_FRAMING_INSTRUCTIONS
        )

        if limit is None:
            mcp_servers = await self.active_mcp_servers()
            enabled_plugins = await self.enabled_builtin_plugins()
            limit = MAX_CONTEXT - tool_characters(
                self.bound_tools(mcp_servers, enabled_plugins)
            )

        task_prompt = _format_routine_task_prompt(run, now=datetime.now(UTC))
        task_entry = RoutineMessageEntry(role="user", content=task_prompt)
        base_budget = (
            limit
            - entry_characters(RoutineMessageEntry(role="system", content=system_base))
            - entry_characters(task_entry)
        )
        if base_budget < 0:
            raise ServiceError(
                "Routine instructions and prompt exceed the context limit.", 422
            )

        core_ids: set[UUID] = set()
        system_content = system_base
        budget = base_budget
        if hasattr(self.services, "list_resource_kinds"):
            core_snapshot, core_ids = await build_core_memories_snapshot(
                self.services, run.agent_key
            )
            core_section = format_core_memories_section(core_snapshot, max(0, budget))
            if core_section:
                system_content += core_section
                budget -= len(core_section)

        recalled_observation: RoutineObservationEntry | None = None
        recall_query = f"{run.routine_title_snapshot}\n{run.instructions_snapshot}"
        if hasattr(self.services, "list_resource_kinds") and extract_recall_terms(
            recall_query
        ):
            if not core_ids:
                active_memories = await fetch_active_memories(
                    self.services, run.agent_key
                )
                core_ids = {item.id for item in select_core_memories(active_memories)}
            recalled = await recall_archival_memories(
                self.services,
                run.agent_key,
                recall_query,
                exclude_ids=core_ids,
            )
            if recalled:
                recalled_observation = RoutineObservationEntry(
                    role="observation",
                    name="recalled_memories",
                    data={
                        "note": "Relevant archival memories recalled for this routine run.",
                        "memories": recalled,
                    },
                )

        entries: list[RoutineTranscriptEntry] = [
            RoutineMessageEntry(role="system", content=system_content),
            task_entry,
        ]
        if (
            recalled_observation is not None
            and entry_characters(recalled_observation) <= budget
        ):
            entries.append(recalled_observation)
            budget -= entry_characters(recalled_observation)
        recent_deliveries_observation = (
            await self._recent_routine_deliveries_observation(run)
        )
        if (
            recent_deliveries_observation is not None
            and entry_characters(recent_deliveries_observation) <= budget
        ):
            entries.append(recent_deliveries_observation)
        return entries

    @traced("kadan.routine_runs.advance")
    async def advance(self, run: RoutineRun) -> None:
        try:
            await self.graph.ainvoke(
                {"run": run}, {"recursion_limit": MAX_COMMANDS * 2 + 8}
            )
        except NodeCancelledError as error:
            raise asyncio.CancelledError() from error

    async def after_tool(self, state: RoutineGraphState) -> str:
        return END if state.run.status != "running" else "model"

    async def after_model(self, state: RoutineGraphState) -> str:
        if state.run.status != "running":
            return END
        return "tool" if state.command is not None else "model"

    async def prepare(self, state: RoutineGraphState) -> dict:
        run = state.run
        if not any(
            isinstance(item, RoutineMessageEntry) and item.role == "system"
            for item in run.transcript
        ):
            for attempt in range(MAX_ERROR_RETRIES + 1):
                if attempt > 0:
                    run = await self.owned(run)
                try:
                    status = await self.services.inference_status()
                    mcp_servers = await self.active_mcp_servers()
                    enabled_plugins = await self.enabled_builtin_plugins()
                    limit = self.transcript_limit(status, mcp_servers, enabled_plugins)
                    initial = await self.context(run, limit)
                    run = await self.update(
                        run,
                        status="running",
                        append_transcript=initial,
                    )
                    break
                except (ServiceError, ValidationError, OSError) as error:
                    if (
                        is_lease_lost(error)
                        or (
                            isinstance(error, ServiceError)
                            and error.status in {409, 422}
                        )
                        or attempt >= MAX_ERROR_RETRIES
                    ):
                        raise
                    logger.warning(
                        "Routine context preparation failed (retry %d/%d) run=%s: %s",
                        attempt + 1,
                        MAX_ERROR_RETRIES,
                        run.id,
                        error,
                    )
        return {"run": run}

    @staticmethod
    def _retry_feedback_messages(
        error: ServiceError, retry_number: int
    ) -> list[BaseMessage]:
        call_id = f"retry_feedback_{retry_number}"
        payload = {
            "error": str(error),
            "retry": retry_number,
            "max_retries": MAX_ERROR_RETRIES,
            "instruction": (
                "Your previous step could not be executed. "
                "Respond with at most one valid tool call using only available tools, "
                "or end the routine quietly."
            ),
        }
        return [
            AIMessage(
                content="",
                tool_calls=[{"name": "step_retry_feedback", "args": {}, "id": call_id}],
            ),
            ToolMessage(
                content=json.dumps(payload, ensure_ascii=False),
                name="step_retry_feedback",
                tool_call_id=call_id,
            ),
        ]

    async def _infer_once(
        self,
        run: RoutineRun,
        messages: list[BaseMessage],
        model_id: str | None,
        tools: list[StructuredTool],
        *,
        task_class: Literal["persona_chat", "harness"] | None = None,
    ) -> tuple[RoutineCallEntry | None, str, ArgumentRejection | None]:
        started = monotonic()
        logger.info(
            "Routine inference started run=%s source=%s at=%s",
            run.id,
            run.source,
            datetime.now(UTC).isoformat(),
        )
        is_qwen4 = _is_qwen4_model(model_id)
        try:
            if is_qwen4:
                call_kwargs: dict[str, Any] = {
                    "priority": "background",
                    "reasoning_effort": QWEN4_CHAT_REASONING_EFFORT,
                    "temperature": QWEN4_CHAT_TEMPERATURE,
                    "top_p": QWEN4_CHAT_TOP_P,
                    "top_k": QWEN4_CHAT_TOP_K,
                    "min_p": QWEN4_CHAT_MIN_P,
                }
            else:
                call_kwargs = {
                    "priority": "background",
                    "reasoning_effort": CHAT_REASONING_EFFORT,
                    "temperature": CHAT_TEMPERATURE,
                    "top_p": CHAT_TOP_P,
                    "min_p": CHAT_MIN_P,
                    "presence_penalty": CHAT_PRESENCE_PENALTY,
                    "dry_multiplier": CHAT_DRY_MULTIPLIER,
                    "dry_base": CHAT_DRY_BASE,
                    "dry_allowed_length": CHAT_DRY_ALLOWED_LENGTH,
                }
            if task_class is not None:
                call_kwargs["task_class"] = task_class
            run_call, plain_text = await self.inference.call_step(
                messages,
                model_id,
                f"kadan:routine:{run.agent_key}:{run.id}",
                tools,
                **call_kwargs,
            )
            if run_call is None:
                return None, plain_text, None
            rejection = validate(run_call.command, tools)
            return (
                RoutineCallEntry(call_id=run_call.call_id, command=run_call.command),
                plain_text,
                rejection,
            )
        finally:
            logger.info(
                "Routine inference ended run=%s at=%s elapsed_seconds=%.3f",
                run.id,
                datetime.now(UTC).isoformat(),
                monotonic() - started,
            )

    @staticmethod
    def _pending_call_entry(
        transcript: list[RoutineTranscriptEntry],
    ) -> RoutineCallEntry | None:
        for item in reversed(transcript):
            if isinstance(item, RoutineObservationEntry) and item.role == "event":
                continue
            return item if isinstance(item, RoutineCallEntry) else None
        return None

    @traced("kadan.routine_runs.infer_command")
    async def infer_command(self, state: RoutineGraphState) -> dict:
        run = await self.owned(state.run)
        pending_call = self._pending_call_entry(run.transcript)
        if pending_call is not None:
            return {
                "run": run,
                "command": pending_call.command,
                "replayed": True,
            }

        rejections = [
            item.data
            for item in run.transcript
            if isinstance(item, RoutineObservationEntry) and item.role == "rejection"
        ]
        if len(rejections) > MAX_ARGUMENT_CORRECTIONS:
            rejection = ArgumentRejection.model_validate(rejections[-1])
            detail = "; ".join(
                f"{problem.field}: {problem.code}" for problem in rejection.problems
            )
            raise ServiceError(
                f"The agent exhausted its {MAX_ARGUMENT_CORRECTIONS} tool-argument "
                f"correction attempts. Invalid {rejection.tool} arguments: {detail}.",
                502,
                "invalid_command",
            )
        if (
            sum(isinstance(item, RoutineCallEntry) for item in run.transcript)
            + len(rejections)
            >= MAX_COMMANDS
        ):
            raise ServiceError(
                f"The routine run reached its {MAX_COMMANDS}-command limit.", 422
            )

        # Snapshot events already present in run.transcript so we consume only
        # the ones actually seen by this inference step.
        seen_event_ids = [ev.id for ev in run.events if ev.consumed_at is None]
        base_messages = transcript_messages(run.transcript)
        retry_messages: list[BaseMessage] = []
        call: RoutineCallEntry | None = None
        plain_text = ""
        rejection: ArgumentRejection | None = None

        for attempt in range(MAX_ERROR_RETRIES + 1):
            if attempt > 0:
                run = await self.owned(run)
            try:
                status = await self.services.inference_status()
                if status.state != "ready":
                    raise ServiceError(status.message, 503)
                mcp_servers = await self.active_mcp_servers()
                enabled_plugins = await self.enabled_builtin_plugins()
                tools = self.bound_tools(mcp_servers, enabled_plugins)
                limit = self.transcript_limit(status, mcp_servers, enabled_plugins)
                if sum(entry_characters(item) for item in run.transcript) > limit:
                    raise ServiceError(
                        "The routine run exceeded its context limit.", 422
                    )
                is_qwen4 = _is_qwen4_model(getattr(status, "model_id", None))
                abliterated_available = (
                    False
                    if is_qwen4
                    else bool(getattr(status, "abliterated_available", False))
                )
                use_base_for_web = (
                    False if is_qwen4 else transcript_has_web_content(run.transcript)
                )
                infer_model_id = (
                    None
                    if (use_base_for_web or abliterated_available)
                    else status.model_id
                )
                infer_task_class: Literal["persona_chat", "harness"] | None = (
                    "harness"
                    if use_base_for_web
                    else ("persona_chat" if abliterated_available else None)
                )
                call, plain_text, rejection = await self._infer_once(
                    run,
                    [*base_messages, *retry_messages],
                    infer_model_id,
                    tools,
                    task_class=infer_task_class,
                )
                break
            except (ServiceError, ValidationError, OSError) as error:
                if (
                    is_lease_lost(error)
                    or (isinstance(error, ServiceError) and error.status == 422)
                    or attempt >= MAX_ERROR_RETRIES
                ):
                    raise
                logger.warning(
                    "Routine inference step failed (retry %d/%d) run=%s: %s",
                    attempt + 1,
                    MAX_ERROR_RETRIES,
                    run.id,
                    error,
                )
                if isinstance(error, ServiceError) and error.code in {
                    "invalid_command",
                    "response_limit",
                    "command_too_large",
                }:
                    retry_messages = self._retry_feedback_messages(error, attempt + 1)
                else:
                    retry_messages = []

        if call is None:
            # Quiet by default: plain assistant replies stay only in the routine's
            # audit transcript and never post to primary chat.
            append_entries: list[RoutineTranscriptEntry] | None = (
                [RoutineMessageEntry(role="assistant", content=plain_text)]
                if plain_text.strip()
                else None
            )
            run = await self.update(
                run,
                status="completed",
                append_transcript=append_entries,
                consume_event_ids=seen_event_ids,
            )
            return {"run": run, "command": None, "replayed": False}

        if rejection is not None:
            run = await self.update(
                run,
                status="running",
                append_transcript=[
                    RoutineObservationEntry(
                        role="rejection",
                        name=call.command.tool,
                        data=rejection.model_dump(mode="json"),
                    )
                ],
                consume_event_ids=seen_event_ids,
            )
            return {"run": run, "command": None, "replayed": False}

        run = await self.update(
            run,
            status="running",
            append_transcript=[call],
            consume_event_ids=seen_event_ids,
        )
        return {"run": run, "command": call.command, "replayed": False}

    @traced("kadan.routine_runs.invoke_tool")
    async def invoke_tool(self, state: RoutineGraphState) -> dict:
        command = state.command
        assert command is not None
        run = await self.owned(state.run)
        pending = self._pending_call_entry(run.transcript)
        if not isinstance(pending, RoutineCallEntry) or pending.command != command:
            raise ServiceError(
                "The selected routine action does not match the saved work.", 409
            )

        tool = ROUTINE_ONLY_TOOLS_BY_NAME.get(command.tool) or TOOLS_BY_NAME.get(
            command.tool
        )
        conversation = RoutineRunConversation(
            self, run, state.replayed, call_id=pending.call_id
        )
        mcp_target: tuple[McpServerRecord, Any] | None = None
        if tool is None:
            mcp_servers = await self.active_mcp_servers()
            gateway_by_name = {t.name: t for t in MCP_GATEWAY_TOOLS}
            if command.tool in gateway_by_name:
                tool = gateway_by_name[command.tool]
            else:
                _, registry = build_mcp_tools(
                    mcp_servers,
                    set(TOOLS_BY_NAME) | set(ROUTINE_ONLY_TOOLS_BY_NAME),
                )
                mcp_target = registry.get(command.tool)

        if not state.replayed and (tool is not None or mcp_target is not None):
            self.expressions.activity(
                run.agent_key,
                mcp_target[1].name if mcp_target else command.tool,
            )

        if mcp_target is not None:
            server, tool_info = mcp_target
            result = await execute_mcp_tool(
                self.services,
                server,
                tool_info,
                command.arguments,
                action_id=conversation.action_id,
                replayed=state.replayed,
                origin=McpOrigin(
                    agent_key=run.agent_key,
                    conversation_id=ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
                    run_id=run.id,
                    is_routine_run=True,
                ),
            )
        elif tool is None:
            result = {"tool": command.tool, "error": "This tool no longer exists."}
        elif tool in ROUTINE_ONLY_TOOLS or tool in MCP_GATEWAY_TOOLS:
            result = await tool.ainvoke(
                command.arguments,
                config={"configurable": {"conversation": conversation}},
            )
        elif tool in PERSONA_TOOLS:
            if state.replayed and command.tool == "update_persona":
                result = {
                    "error": "The runner restarted before this persona save reported "
                    "a result. Read persona before retrying."
                }
            elif state.replayed and command.tool == "rename_self":
                result = {
                    "error": "The runner restarted before this rename reported "
                    "a result. Check before retrying."
                }
            else:
                try:
                    result = await tool.ainvoke(
                        command.arguments,
                        config={"configurable": {"conversation": conversation}},
                    )
                except (ServiceError, ValidationError) as error:
                    if isinstance(error, ServiceError) and is_lease_lost(error):
                        raise
                    result = {"error": str(error)}
        elif tool in MEMORY_TOOLS:
            result = await self.use_memory(tool, command, run, state.replayed)
        elif (
            tool in CONVERSATION_TOOLS or tool in ALL_BUILTIN_PLUGIN_TOOLS
        ) and command.tool not in EXCLUDED_ROUTINE_TOOL_NAMES:
            result = await tool.ainvoke(
                command.arguments,
                config={"configurable": {"conversation": conversation}},
            )
        else:
            result = {"tool": command.tool, "error": "This tool is not available."}

        run = conversation.run
        if conversation.finished:
            run = await self.update(
                run,
                status="completed",
                append_transcript=[
                    RoutineResultEntry(
                        call_id=pending.call_id,
                        data={"tool": "finish", "finished": True},
                    )
                ],
            )
        else:
            run = await self.update(
                run,
                status="completed" if conversation.end_run else "running",
                append_transcript=[
                    RoutineResultEntry(call_id=pending.call_id, data=result)
                ],
            )

        if conversation.post_save_action is not None:
            try:
                await conversation.post_save_action()
            except Exception:
                logger.exception(
                    "Post-save action failed for routine run=%s tool=%s",
                    run.id,
                    command.tool,
                )
        return {"run": run, "command": None, "replayed": False}

    async def use_memory(
        self,
        tool: StructuredTool,
        command: ToolCommand,
        run: RoutineRun,
        replayed: bool,
    ) -> dict:
        if replayed and tool.metadata["method"] != "GET":
            return {
                "error": "The runner restarted before this memory write reported "
                "a result. Read or search memories before retrying."
            }
        try:
            return await tool.ainvoke(
                command.arguments,
                config={
                    "configurable": {
                        "memories": AgentMemories(
                            self.services, run.agent_key, lambda: self.owned(run)
                        )
                    }
                },
            )
        except (ServiceError, ValidationError) as error:
            if isinstance(error, ServiceError) and is_lease_lost(error):
                raise
            return {"error": str(error)}

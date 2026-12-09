"""Durable ownership of logical agents, independent of workload concurrency."""

import asyncio
import logging
import os
import time
from datetime import UTC, datetime
from uuid import uuid4

from ..api.config import ServiceError
from ..api.pydantic_models.agent_runs import AgentRun
from ..api.pydantic_models.runners import Runner
from ..api.services import LocalServices
from ..work.reconciler import WorkCentralReconciler
from ..work.runner import WorkRunner
from .agent_runs import AgentRuns
from .chatgpt_import import ChatGptImportWorker
from .compaction import IdleCompactor
from .config import RunnerSettings
from .group_chat_events import GroupChatWebhookEvents
from .heartbeat import AgentHeartbeat
from .image_jobs import ImageJobs
from .memory_dreamer import MemoryDreamer
from .memory_queue import MemoryQueue
from .network_bridge import NetworkAgentBridge
from .pet_jobs import PetJobs
from .plugin_events import PluginEvents
from .plugin_jobs import PluginJobs
from .regular_chat import RegularChatRunner
from .routine_runs import RoutineRuns
from .routine_scheduler import RoutineScheduler
from .t3_events import T3ThreadEvents

logger = logging.getLogger(__name__)
POLL_SECONDS = 0.15
ASSIGNMENT_REFRESH_SECONDS = 1.0


class RunnerServices(LocalServices):
    def __init__(self, client, settings, owner, *, runner_id: str = "runner-1"):
        super().__init__(client, settings)
        self.runs = AgentRuns(self, owner)
        self.routine_runs = RoutineRuns(self, owner, runner_id=runner_id)
        self.routine_scheduler = RoutineScheduler(
            self,
            runner_id=runner_id,
            worker_id=owner,
            on_triggered=self.routine_runs.wakeup.set,
        )
        self.heartbeat = AgentHeartbeat(
            self,
            on_wake=self.routine_runs.wakeup.set,
        )
        self.images = ImageJobs(self)
        self.plugin_jobs = PluginJobs(self)
        self.pets = PetJobs(self)
        self.t3 = T3ThreadEvents(self)
        self.plugin_events = PluginEvents(self)
        self.group_chat_events = GroupChatWebhookEvents(self)
        self.network_bridge = NetworkAgentBridge(self)
        self.work_runner = WorkRunner(self, resolve_host=True)
        self.work_reconciler = WorkCentralReconciler(self)
        self.compactor = IdleCompactor(self)
        self.memory_queue = MemoryQueue(self)
        self.memory_dreamer = MemoryDreamer(self)
        self.regular_chat_runner = RegularChatRunner(self, owner)
        self.chatgpt_importer = ChatGptImportWorker(
            self,
            memory_queue=self.memory_queue,
            memory_dreamer=self.memory_dreamer,
        )


class AgentRunner:
    def __init__(self, services: RunnerServices, settings: RunnerSettings):
        self.services = services
        self.settings = settings
        self.owner = services.runs.owner
        self.work: dict[str, tuple[AgentRun, asyncio.Task]] = {}
        self.assigned_keys: tuple[str, ...] = ()
        self._has_claimed = False
        self._cached_runner: Runner | None = None
        self._last_assignment_at: float = 0.0

    async def assignments(self) -> Runner:
        path = f"/api/runners/{self.settings.id}"
        # This renews only infrastructure ownership. It never wakes an agent.
        try:
            await self.services.json_request(
                "Tsuchi",
                "PUT",
                path,
                json={"worker_id": str(self.owner), "capacity": self.settings.capacity},
            )
        except ServiceError as error:
            if error.status != 409 or self._has_claimed:
                raise
            # On clean process startup (for instance right after a desktop restart
            # killed the previous local runner with SIGKILL), take over the stale
            # runner lease explicitly via expected_worker_id instead of crash-looping
            # for the full 60-second lease TTL.
            runners = await self.services.json_request("Tsuchi", "GET", "/api/runners")
            existing = next(
                (
                    Runner.model_validate(item)
                    for item in (runners or [])
                    if isinstance(item, dict)
                    and item.get("runner_id") == self.settings.id
                ),
                None,
            )
            if existing is None or existing.worker_id == self.owner:
                raise
            await self.services.json_request(
                "Tsuchi",
                "PUT",
                path,
                json={
                    "worker_id": str(self.owner),
                    "capacity": self.settings.capacity,
                    "expected_worker_id": str(existing.worker_id),
                },
            )
        runner = Runner.model_validate(
            await self.services.json_request(
                "Tsuchi", "POST", path + "/assign", json={"worker_id": str(self.owner)}
            )
        )
        if (
            runner.runner_id != self.settings.id
            or runner.worker_id != self.owner
            or runner.capacity != self.settings.capacity
            or runner.lease_expires_at <= datetime.now(UTC)
        ):
            raise ServiceError(
                "Runner ownership changed.", 409, "runner_ownership_lost"
            )
        self._has_claimed = True
        self._cached_runner = runner
        self._last_assignment_at = time.monotonic()
        return runner

    async def reconcile(self, *, refresh_assignments: bool = True) -> None:
        runner = self._cached_runner
        if (
            refresh_assignments
            or runner is None
            or runner.lease_expires_at <= datetime.now(UTC)
            or (time.monotonic() - self._last_assignment_at)
            >= ASSIGNMENT_REFRESH_SECONDS
        ):
            runner = await self.assignments()
            self.assigned_keys = tuple(runner.agent_keys)
        values = await self.services.json_request("Tsuchi", "GET", "/api/agent-runs")
        runs = [AgentRun.model_validate(value) for value in values]
        # If a queued run arrived for an agent not yet in our cached assignment
        # list (e.g., a newly created agent), refresh assignments right away.
        if not refresh_assignments and any(
            run.status == "queued" and run.agent_key not in runner.agent_keys
            for run in runs
        ):
            runner = await self.assignments()
            self.assigned_keys = tuple(runner.agent_keys)
        if self.work or any(run.status in {"queued", "running"} for run in runs):
            memory_queue = getattr(self.services, "memory_queue", None)
            if memory_queue is not None:
                memory_queue.preempt()
            memory_dreamer = getattr(self.services, "memory_dreamer", None)
            if memory_dreamer is not None:
                memory_dreamer.preempt()
            heartbeat = getattr(self.services, "heartbeat", None)
            if heartbeat is not None:
                heartbeat.preempt()
            chatgpt_importer = getattr(self.services, "chatgpt_importer", None)
            if chatgpt_importer is not None:
                chatgpt_importer.preempt()
        by_id = {run.id: run for run in runs}
        for key, (run, task) in list(self.work.items()):
            current = by_id.get(run.id)
            if (
                key not in runner.agent_keys
                or current is None
                or current.status in {"completed", "failed", "cancelled"}
                or (current.status == "running" and current.owner_id != self.owner)
            ):
                task.cancel()
            if task.done() or task.cancelling():
                result = await asyncio.gather(task, return_exceptions=True)
                if isinstance(result[0], Exception):
                    logger.error("Agent execution ended: %s", result[0])
                del self.work[key]
        # One resumable graph task per assigned logical agent. Idle assignments
        # stay in Tsuchi and consume capacity without allocating a task/thread.
        for run in sorted(runs, key=lambda item: (item.created_at, str(item.id))):
            if run.agent_key not in runner.agent_keys or run.agent_key in self.work:
                continue
            if run.status == "queued" or (
                run.status == "running" and run.lease_expires_at <= datetime.now(UTC)
            ):
                task = asyncio.create_task(
                    self.services.runs.process(run), name=f"agent-{run.agent_key}"
                )
                self.work[run.agent_key] = (run, task)

    async def close(self) -> None:
        for _, task in self.work.values():
            task.cancel()
        await asyncio.gather(
            *(task for _, task in self.work.values()), return_exceptions=True
        )
        self.work.clear()
        self._cached_runner = None
        self._last_assignment_at = 0.0

    async def run(self, stop: asyncio.Event) -> None:
        try:
            while not stop.is_set():
                try:
                    await self.reconcile(refresh_assignments=False)
                except ServiceError as error:
                    await self.close()
                    if error.status == 409:
                        # A fenced process must exit, never take its session back.
                        raise
                    logger.exception("Runner could not reconcile durable work")
                try:
                    await asyncio.wait_for(stop.wait(), timeout=POLL_SECONDS)
                except TimeoutError:
                    pass
        finally:
            await self.close()


async def serve(client, settings, runner_settings: RunnerSettings, stop: asyncio.Event):
    services = RunnerServices(client, settings, uuid4(), runner_id=runner_settings.id)
    runner = AgentRunner(services, runner_settings)
    services.compactor.set_agent_keys_provider(lambda: runner.assigned_keys)
    services.memory_queue.set_agent_keys_provider(lambda: runner.assigned_keys)
    services.memory_dreamer.set_agent_keys_provider(lambda: runner.assigned_keys)
    services.heartbeat.set_agent_keys_provider(lambda: runner.assigned_keys)
    services.regular_chat_runner.set_agent_keys_provider(lambda: runner.assigned_keys)
    services.chatgpt_importer.set_agent_keys_provider(lambda: runner.assigned_keys)
    services.regular_chat_runner.start()
    services.images.start()
    services.plugin_jobs.start()
    services.pets.start()
    services.t3.start()
    services.plugin_events.start()
    services.group_chat_events.start()
    services.network_bridge.start()
    services.routine_scheduler.start()
    services.routine_runs.start()
    services.heartbeat.start()
    run_server_work_runner = os.environ.get(
        "KADAN_SERVER_WORK_RUNNER", ""
    ).strip().lower() in {"1", "true", "yes"}
    services.work_reconciler.start()
    if run_server_work_runner:
        services.work_runner.start()
    services.compactor.start()
    services.memory_queue.start()
    services.memory_dreamer.start()
    services.chatgpt_importer.start()
    crashed = False
    try:
        await runner.run(stop)
    except BaseException:
        crashed = True
        raise
    finally:
        await services.runs.expressions.close()
        await services.chatgpt_importer.close()
        await services.regular_chat_runner.close()
        await services.memory_dreamer.close()
        await services.memory_queue.close()
        await services.compactor.close()
        await services.heartbeat.close()
        await services.work_reconciler.close()
        if run_server_work_runner:
            await services.work_runner.close()
        await services.routine_scheduler.close()
        await services.routine_runs.close()
        await services.images.close()
        await services.plugin_jobs.close()
        await services.pets.close()
        await services.network_bridge.close(notify_offline=not crashed)
        await services.group_chat_events.close()
        await services.plugin_events.close()
        await services.t3.close()

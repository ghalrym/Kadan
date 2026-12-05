"""Up-and-down DAG subagent orchestration for the Kadan local coding harness.

Provides:
- `SubagentExecutionPool`: thread-wide deadlock-free inference slot limiter
  (acquired only during live Hikari HTTP turns, released during tool execution,
  shell commands, `ask_parent` pauses, and `run_subagents` waits), shared
  per-thread `run_command` lock, and configurable depth/concurrency caps.
- `validate_subagent_dag`: topological DAG ordering (`depends_on`), cycle
  detection, wave computation, and wave-aware disjoint `owned_paths` validation.
- `SubagentManager`: manages parallel subagent lifecycles, live event forwarding,
  upward `ask_parent` Q&A pauses, downward `answer_subagents` /
  `message_subagent` warm-KV resumes, and transitive `cancel_subagent` cascades.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .contract import HarnessError, NormalizedEvent
from .inkling_tools import (
    SubagentEffort,
    SubagentRole,
    SubagentTaskSpec,
    is_path_within,
    normalize_owned_path,
    paths_overlap,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_PARALLEL_SUBAGENTS = 3
DEFAULT_MAX_SUBAGENT_DEPTH = 2
DEFAULT_MAX_ACTIVE_SUBAGENTS = 8
MIN_PARALLEL_SUBAGENTS = 1
MAX_PARALLEL_SUBAGENTS = 8
MAX_SUBAGENT_DEPTH = 4

READ_ONLY_SUBAGENT_ROLES: frozenset[str] = frozenset({"researcher", "reviewer"})

SubagentStatus = Literal[
    "queued",
    "running",
    "waiting_for_parent",
    "completed",
    "failed",
    "cancelled",
]


def resolve_subagent_effort(
    requested: SubagentEffort,
    role: SubagentRole,
    *,
    parent_effort: str = "high",
) -> str:
    """Resolve `reasoning_effort='auto'` to an optimal per-role effort level."""
    if requested != "auto":
        return requested
    if role == "researcher":
        return "low"
    if role in ("coder", "reviewer", "lead"):
        return (
            parent_effort
            if parent_effort in ("low", "medium", "high", "xhigh")
            else "high"
        )
    return "high"


class SubagentExecutionPool:
    """Shared thread-wide concurrency pool and shell lock across a nested subagent tree.

    Inference slots are acquired ONLY around live Hikari HTTP requests and released
    immediately during tool execution, shell commands, `ask_parent`, and parent waits,
    making arbitrary nesting depths mathematically deadlock-free.
    """

    def __init__(
        self,
        *,
        max_parallel: int = DEFAULT_MAX_PARALLEL_SUBAGENTS,
        max_depth: int = DEFAULT_MAX_SUBAGENT_DEPTH,
        max_active_subagents: int = DEFAULT_MAX_ACTIVE_SUBAGENTS,
    ):
        self._max_parallel = max(
            MIN_PARALLEL_SUBAGENTS, min(MAX_PARALLEL_SUBAGENTS, int(max_parallel))
        )
        self.max_depth = max(0, min(MAX_SUBAGENT_DEPTH, int(max_depth)))
        self.max_active_subagents = max(1, min(16, int(max_active_subagents)))
        self.command_lock = asyncio.Lock()
        self._cond = asyncio.Condition()
        self._in_flight = 0

    @property
    def max_parallel(self) -> int:
        return self._max_parallel

    @property
    def in_flight(self) -> int:
        return self._in_flight

    async def set_max_parallel(self, value: int) -> None:
        clamped = max(MIN_PARALLEL_SUBAGENTS, min(MAX_PARALLEL_SUBAGENTS, int(value)))
        async with self._cond:
            self._max_parallel = clamped
            self._cond.notify_all()

    @asynccontextmanager
    async def inference_slot(self) -> AsyncIterator[None]:
        async with self._cond:
            await self._cond.wait_for(lambda: self._in_flight < self._max_parallel)
            self._in_flight += 1
        try:
            yield
        finally:
            async with self._cond:
                self._in_flight = max(0, self._in_flight - 1)
                self._cond.notify_all()


@dataclass(frozen=True)
class ValidatedSubagentTask:
    id: str
    role: SubagentRole
    task: str
    depends_on: tuple[str, ...]
    owned_paths: tuple[str, ...]
    reasoning_effort: SubagentEffort
    wave: int
    model: str | None = None


def validate_subagent_dag(
    tasks: list[SubagentTaskSpec],
    *,
    working_dir: Path,
    parent_owned_paths: tuple[str, ...] | None = None,
    existing_completed_ids: set[str] | None = None,
    existing_all_ids: set[str] | None = None,
    id_counter_start: int = 1,
) -> tuple[list[ValidatedSubagentTask] | None, dict[str, Any] | None]:
    """Validate IDs, dependency ordering (DAG), and wave-aware disjoint `owned_paths`."""
    completed_ids = existing_completed_ids or set()
    used_ids = set(existing_all_ids or set())
    counter = id_counter_start

    assigned: list[tuple[str, SubagentTaskSpec, tuple[str, ...]]] = []
    batch_ids: set[str] = set()

    for spec in tasks:
        if spec.id:
            tid = spec.id.strip()
        else:
            while f"sub-{counter}" in used_ids or f"sub-{counter}" in batch_ids:
                counter += 1
            tid = f"sub-{counter}"
            counter += 1

        if not tid:
            return None, {
                "ok": False,
                "error_type": "invalid_subagent_id",
                "message": "Subagent task id must not be blank.",
            }
        if tid in batch_ids or tid in used_ids:
            return None, {
                "ok": False,
                "error_type": "duplicate_subagent_id",
                "id": tid,
                "message": f"Subagent id '{tid}' is already in use.",
                "hint": "Use unique task IDs or omit id to auto-generate one.",
            }
        batch_ids.add(tid)

        # Read-only roles never hold write ownership.
        if spec.role in READ_ONLY_SUBAGENT_ROLES:
            norm_paths: tuple[str, ...] = ()
        else:
            raw_list = spec.owned_paths
            normalized: list[str] = []
            for raw_p in raw_list:
                try:
                    np = normalize_owned_path(working_dir, raw_p)
                except ValueError as exc:
                    return None, {
                        "ok": False,
                        "error_type": "invalid_owned_path",
                        "id": tid,
                        "path": raw_p,
                        "message": str(exc),
                    }
                if parent_owned_paths is not None and not is_path_within(
                    np, parent_owned_paths
                ):
                    return None, {
                        "ok": False,
                        "error_type": "owned_path_exceeds_parent_scope",
                        "id": tid,
                        "path": np,
                        "parent_owned_paths": list(parent_owned_paths),
                        "message": (
                            f"Subagent '{tid}' requested owned_path '{np}', which is "
                            "outside your own owned_paths."
                        ),
                        "hint": "Restrict child owned_paths to subsets of your owned_paths, or call ask_parent.",
                    }
                if np not in normalized:
                    normalized.append(np)
            norm_paths = tuple(normalized)

        assigned.append((tid, spec, norm_paths))

    # Validate depends_on references and check for cycles via Kahn's algorithm.
    known_deps = batch_ids | completed_ids
    deps_map: dict[str, tuple[str, ...]] = {}
    dependents: dict[str, list[str]] = {tid: [] for tid, _, _ in assigned}
    in_degree: dict[str, int] = {tid: 0 for tid, _, _ in assigned}

    for tid, spec, _ in assigned:
        cleaned_deps: list[str] = []
        for dep in spec.depends_on:
            dep_id = dep.strip()
            if dep_id == tid:
                return None, {
                    "ok": False,
                    "error_type": "dependency_cycle",
                    "id": tid,
                    "message": f"Subagent '{tid}' cannot depend on itself.",
                }
            if dep_id not in known_deps:
                return None, {
                    "ok": False,
                    "error_type": "unknown_dependency",
                    "id": tid,
                    "dependency": dep_id,
                    "known_ids": sorted(known_deps),
                    "message": f"Subagent '{tid}' depends on unknown task '{dep_id}'.",
                    "hint": "Reference only task IDs in this batch or already-completed subagents.",
                }
            if dep_id not in cleaned_deps:
                cleaned_deps.append(dep_id)
        deps_map[tid] = tuple(cleaned_deps)
        for dep_id in cleaned_deps:
            if dep_id in batch_ids:
                dependents[dep_id].append(tid)
                in_degree[tid] += 1

    queue: deque[str] = deque(tid for tid, deg in in_degree.items() if deg == 0)
    topo: list[str] = []
    waves: dict[str, int] = {}
    while queue:
        cur = queue.popleft()
        topo.append(cur)
        batch_deps = [d for d in deps_map[cur] if d in batch_ids]
        waves[cur] = 0 if not batch_deps else 1 + max(waves[d] for d in batch_deps)
        for nxt in dependents[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo) != len(assigned):
        return None, {
            "ok": False,
            "error_type": "dependency_cycle",
            "message": "Circular depends_on detected among subagent tasks.",
            "hint": "Break the cycle so depends_on forms a strict directed acyclic graph.",
        }

    # Compute transitive ancestors inside the batch so we only flag overlapping
    # owned_paths between tasks that can actually run concurrently.
    ancestors: dict[str, set[str]] = {tid: set() for tid in topo}
    for tid in topo:
        for dep in deps_map[tid]:
            if dep in batch_ids:
                ancestors[tid].add(dep)
                ancestors[tid].update(ancestors[dep])

    paths_by_id = {tid: paths for tid, _, paths in assigned}
    ordered_ids = [tid for tid, _, _ in assigned]
    for i in range(len(ordered_ids)):
        a = ordered_ids[i]
        paths_a = paths_by_id[a]
        if not paths_a:
            continue
        for j in range(i + 1, len(ordered_ids)):
            b = ordered_ids[j]
            paths_b = paths_by_id[b]
            if not paths_b:
                continue
            if a in ancestors[b] or b in ancestors[a]:
                continue  # Strictly ordered via depends_on; overlap is legal.
            for pa in paths_a:
                for pb in paths_b:
                    if paths_overlap(pa, pb):
                        return None, {
                            "ok": False,
                            "error_type": "overlapping_owned_paths",
                            "tasks": [a, b],
                            "paths": [pa, pb],
                            "message": (
                                f"Concurrent subagents '{a}' ('{pa}') and '{b}' ('{pb}') "
                                "have overlapping owned_paths."
                            ),
                            "hint": (
                                "Assign strictly disjoint owned_paths to concurrent writers, "
                                f"or add depends_on=['{a}'] on '{b}' to run them sequentially."
                            ),
                        }

    spec_by_id = {tid: spec for tid, spec, _ in assigned}
    validated = [
        ValidatedSubagentTask(
            id=tid,
            role=spec_by_id[tid].role,
            task=spec_by_id[tid].task,
            depends_on=deps_map[tid],
            owned_paths=paths_by_id[tid],
            reasoning_effort=spec_by_id[tid].reasoning_effort,
            wave=waves[tid],
            model=(
                spec_by_id[tid].model.strip()
                if spec_by_id[tid].model and spec_by_id[tid].model.strip()
                else None
            ),
        )
        for tid in ordered_ids
    ]
    return validated, None


@dataclass
class ManagedSubagent:
    spec: ValidatedSubagentTask
    depth: int
    parent_id: str | None
    status: SubagentStatus = "queued"
    session: Any = None
    runner_task: asyncio.Task[None] | None = None
    pending_question_id: str | None = None
    pending_title: str | None = None
    pending_question: str | None = None
    pending_options: list[str] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)
    summary: str = ""
    error: str | None = None
    steps_completed: int = 0

    def to_packet(self) -> dict[str, Any]:
        packet: dict[str, Any] = {
            "id": self.spec.id,
            "role": self.spec.role,
            "wave": self.spec.wave,
            "status": self.status,
            "owned_paths": list(self.spec.owned_paths),
            "depends_on": list(self.spec.depends_on),
        }
        effective_model = self.spec.model or getattr(
            self.session, "_active_model_id", None
        )
        if effective_model:
            packet["model"] = effective_model
        if self.files_changed:
            packet["files_changed"] = list(dict.fromkeys(self.files_changed))
        if self.checks_run:
            packet["checks_run"] = list(self.checks_run[-8:])
        if self.status == "waiting_for_parent" and self.pending_question:
            packet["question"] = self.pending_question
            if self.pending_options:
                packet["options"] = list(self.pending_options)
        if self.summary:
            packet["summary"] = self.summary[:3000]
        if self.error:
            packet["error"] = self.error[:1000]
        return packet


SubagentSessionFactory = Callable[[ValidatedSubagentTask, str], Any]
EventSink = Callable[[NormalizedEvent], None]


class SubagentManager:
    """Owns child subagent sessions, DAG scheduling, and up/down Q&A for one parent."""

    def __init__(
        self,
        *,
        working_dir: Path,
        parent_id: str | None,
        parent_depth: int,
        parent_owned_paths: tuple[str, ...] | None,
        pool: SubagentExecutionPool,
        session_factory: SubagentSessionFactory,
        emit_event: EventSink | None = None,
    ):
        self.working_dir = working_dir
        self.parent_id = parent_id
        self.parent_depth = parent_depth
        self.parent_owned_paths = parent_owned_paths
        self.pool = pool
        self._session_factory = session_factory
        self._emit_event = emit_event
        self._agents: dict[str, ManagedSubagent] = {}
        self._next_id_num = 1
        self._state_changed = asyncio.Event()
        self._cancelled = False

    def _emit_subagent_status(
        self,
        agent: ManagedSubagent,
        message: str,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self._emit_event is None:
            return
        payload: dict[str, Any] = {
            "id": agent.spec.id,
            "parent_id": agent.parent_id,
            "depth": agent.depth,
            "role": agent.spec.role,
            "wave": agent.spec.wave,
            "status": agent.status,
            "owned_paths": list(agent.spec.owned_paths),
            "depends_on": list(agent.spec.depends_on),
            "files_changed": list(dict.fromkeys(agent.files_changed)),
        }
        effective_model = agent.spec.model or getattr(
            agent.session, "_active_model_id", None
        )
        if effective_model:
            payload["model"] = effective_model
        if agent.pending_question:
            payload["question"] = agent.pending_question
        if agent.summary:
            payload["summary"] = agent.summary[:1000]
        if agent.error:
            payload["error"] = agent.error[:500]
        if extra:
            payload.update(extra)
        self._emit_event(
            NormalizedEvent(
                kind="status",
                text=message,
                raw={"subagent": payload},
            )
        )

    def _signal(self) -> None:
        self._state_changed.set()

    def active_count(self) -> int:
        return sum(
            1
            for a in self._agents.values()
            if a.status in ("queued", "running", "waiting_for_parent")
        )

    async def run_batch(
        self,
        tasks: list[SubagentTaskSpec],
        *,
        interrupt_event: asyncio.Event,
    ) -> tuple[dict[str, Any], list[tuple[str, Literal["created", "modified"]]]]:
        """Validate, schedule, and await a batch of DAG-ordered subagents."""
        completed_ids = {
            sid for sid, ag in self._agents.items() if ag.status == "completed"
        }
        validated, err = validate_subagent_dag(
            tasks,
            working_dir=self.working_dir,
            parent_owned_paths=self.parent_owned_paths,
            existing_completed_ids=completed_ids,
            existing_all_ids=set(self._agents.keys()),
            id_counter_start=self._next_id_num,
        )
        if err is not None or validated is None:
            return err or {"ok": False, "error_type": "invalid_subagent_dag"}, []

        if self.active_count() + len(validated) > self.pool.max_active_subagents:
            return {
                "ok": False,
                "error_type": "subagent_limit_exceeded",
                "active_subagents": self.active_count(),
                "requested": len(validated),
                "max_active_subagents": self.pool.max_active_subagents,
                "hint": (
                    f"Keep at most {self.pool.max_active_subagents} active subagents at once. "
                    "Wait for or cancel existing subagents before launching more."
                ),
            }, []

        self._next_id_num += len(validated)
        batch_ids: list[str] = []
        file_changes: list[tuple[str, Literal["created", "modified"]]] = []

        for spec in validated:
            agent = ManagedSubagent(
                spec=spec,
                depth=self.parent_depth + 1,
                parent_id=self.parent_id,
            )
            self._agents[spec.id] = agent
            batch_ids.append(spec.id)
            self._emit_subagent_status(
                agent,
                f"Queued {spec.role} subagent '{spec.id}' (wave {spec.wave}).",
            )

        self._schedule_ready(file_changes)
        result = await self._wait_for_milestone(
            batch_ids, interrupt_event=interrupt_event, file_changes=file_changes
        )
        return result, file_changes

    async def answer_batch(
        self,
        answers: list[tuple[str, str]],
        *,
        interrupt_event: asyncio.Event,
    ) -> tuple[dict[str, Any], list[tuple[str, Literal["created", "modified"]]]]:
        """Deliver answers to paused `ask_parent` subagents and await next milestone."""
        missing: list[str] = []
        not_waiting: list[str] = []
        for sid, _ in answers:
            ag = self._agents.get(sid)
            if ag is None:
                missing.append(sid)
            elif ag.status != "waiting_for_parent" or not ag.pending_question_id:
                not_waiting.append(sid)
        if missing or not_waiting:
            return {
                "ok": False,
                "error_type": "invalid_subagent_answer",
                "missing_ids": missing,
                "not_waiting_ids": not_waiting,
                "waiting_ids": [
                    sid
                    for sid, ag in self._agents.items()
                    if ag.status == "waiting_for_parent"
                ],
                "hint": "Only answer subagent IDs currently in waiting_for_parent state.",
            }, []

        file_changes: list[tuple[str, Literal["created", "modified"]]] = []
        for sid, answer_text in answers:
            ag = self._agents[sid]
            req_id = ag.pending_question_id
            assert req_id is not None
            ag.pending_question_id = None
            ag.pending_title = None
            ag.pending_question = None
            ag.pending_options = []
            ag.status = "running"
            self._emit_subagent_status(
                ag,
                f"Answered subagent '{sid}'.",
                extra={"answer": answer_text[:1000]},
            )
            await ag.session.respond_pending(req_id, {"answer": answer_text})

        tracked = [
            sid
            for sid, ag in self._agents.items()
            if ag.status in ("queued", "running", "waiting_for_parent")
            or sid in {item[0] for item in answers}
        ]
        result = await self._wait_for_milestone(
            tracked, interrupt_event=interrupt_event, file_changes=file_changes
        )
        return result, file_changes

    async def message_one(
        self,
        sub_id: str,
        message: str,
        *,
        interrupt_event: asyncio.Event,
    ) -> tuple[dict[str, Any], list[tuple[str, Literal["created", "modified"]]]]:
        """Send a follow-up prompt to an existing subagent, reusing its warm KV session."""
        ag = self._agents.get(sub_id)
        if ag is None:
            return {
                "ok": False,
                "error_type": "unknown_subagent",
                "id": sub_id,
                "known_ids": sorted(self._agents.keys()),
            }, []
        if ag.status == "waiting_for_parent" and ag.pending_question_id:
            return await self.answer_batch(
                [(sub_id, message)], interrupt_event=interrupt_event
            )
        if ag.status == "running" and ag.session is not None:
            steered = await ag.session.steer(message)
            if steered:
                self._emit_subagent_status(
                    ag,
                    f"Sent steering message to running subagent '{sub_id}'.",
                )
                return {
                    "ok": True,
                    "status": "steered",
                    "subagent": ag.to_packet(),
                }, []
            return {
                "ok": False,
                "error_type": "subagent_busy",
                "id": sub_id,
                "message": f"Subagent '{sub_id}' is currently running and could not be steered.",
            }, []
        if ag.status == "queued":
            return {
                "ok": False,
                "error_type": "subagent_queued",
                "id": sub_id,
                "message": f"Subagent '{sub_id}' has not started yet (waiting on depends_on).",
            }, []

        # Completed, failed, or cancelled: start a warm follow-up turn on the same session.
        file_changes: list[tuple[str, Literal["created", "modified"]]] = []
        ag.status = "running"
        ag.error = None
        ag.pending_question = None
        ag.pending_question_id = None
        if ag.session is None:
            ag.session = self._session_factory(ag.spec, ag.spec.id)
        self._emit_subagent_status(ag, f"Resumed subagent '{sub_id}' with follow-up.")
        ag.runner_task = asyncio.create_task(
            self._run_agent_turn(ag, message, file_changes),
            name=f"kadan-subagent-{sub_id}",
        )
        result = await self._wait_for_milestone(
            [sub_id], interrupt_event=interrupt_event, file_changes=file_changes
        )
        return result, file_changes

    async def cancel_one(
        self, sub_id: str, *, reason: str | None = None
    ) -> dict[str, Any]:
        """Cancel a subagent and cascade-cancel any queued tasks that depend on it."""
        ag = self._agents.get(sub_id)
        if ag is None:
            return {
                "ok": False,
                "error_type": "unknown_subagent",
                "id": sub_id,
                "known_ids": sorted(self._agents.keys()),
            }
        cancelled_ids: list[str] = []
        await self._cancel_agent(
            ag, reason=reason or "Cancelled by parent.", out=cancelled_ids
        )
        self._cascade_failed_dependencies(out=cancelled_ids)
        self._signal()
        return {
            "ok": True,
            "cancelled_ids": cancelled_ids,
            "subagent": ag.to_packet(),
        }

    async def cancel_all(self) -> None:
        self._cancelled = True
        cancelled_ids: list[str] = []
        for ag in list(self._agents.values()):
            if ag.status in ("queued", "running", "waiting_for_parent"):
                await self._cancel_agent(
                    ag, reason="Parent turn interrupted.", out=cancelled_ids
                )
        self._signal()

    async def close_all(self) -> None:
        await self.cancel_all()
        for ag in list(self._agents.values()):
            if ag.session is not None:
                try:
                    await ag.session.close()
                except (OSError, RuntimeError, HarnessError) as exc:
                    logger.debug(
                        "Ignoring error closing subagent '%s': %s", ag.spec.id, exc
                    )

    async def _cancel_agent(
        self, ag: ManagedSubagent, *, reason: str, out: list[str]
    ) -> None:
        if ag.status in ("completed", "failed", "cancelled"):
            return
        ag.status = "cancelled"
        ag.error = reason
        ag.pending_question_id = None
        ag.pending_question = None
        out.append(ag.spec.id)
        # Cascade queued dependents synchronously before awaiting task teardown so
        # `out` captures every cascaded ID deterministically.
        self._cascade_failed_dependencies(out=out)
        if ag.session is not None:
            try:
                await ag.session.interrupt()
            except (OSError, RuntimeError, HarnessError) as exc:
                logger.debug(
                    "Ignoring error interrupting subagent '%s': %s", ag.spec.id, exc
                )
        if ag.runner_task is not None and not ag.runner_task.done():
            ag.runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await ag.runner_task
        self._emit_subagent_status(ag, f"Cancelled subagent '{ag.spec.id}': {reason}")

    def _cascade_failed_dependencies(self, *, out: list[str] | None = None) -> None:
        changed = True
        while changed:
            changed = False
            for ag in self._agents.values():
                if ag.status != "queued":
                    continue
                for dep_id in ag.spec.depends_on:
                    dep = self._agents.get(dep_id)
                    if dep is not None and dep.status in ("failed", "cancelled"):
                        ag.status = "cancelled"
                        ag.error = (
                            f"Skipped because dependency '{dep_id}' {dep.status}."
                        )
                        if out is not None:
                            out.append(ag.spec.id)
                        self._emit_subagent_status(ag, ag.error)
                        changed = True
                        break

    def _schedule_ready(
        self, file_changes: list[tuple[str, Literal["created", "modified"]]]
    ) -> None:
        self._cascade_failed_dependencies()
        for ag in self._agents.values():
            if ag.status != "queued":
                continue
            deps_done = all(
                (dep := self._agents.get(dep_id)) is not None
                and dep.status == "completed"
                for dep_id in ag.spec.depends_on
            )
            if not deps_done:
                continue
            ag.status = "running"
            if ag.session is None:
                ag.session = self._session_factory(ag.spec, ag.spec.id)
            prompt = self._build_child_prompt(ag)
            self._emit_subagent_status(
                ag,
                f"Started {ag.spec.role} subagent '{ag.spec.id}' (wave {ag.spec.wave}).",
            )
            ag.runner_task = asyncio.create_task(
                self._run_agent_turn(ag, prompt, file_changes),
                name=f"kadan-subagent-{ag.spec.id}",
            )

    def _build_child_prompt(self, ag: ManagedSubagent) -> str:
        lines: list[str] = [
            f'<subagent_assignment id="{ag.spec.id}" role="{ag.spec.role}" depth="{ag.depth}">'
        ]
        if ag.spec.owned_paths:
            lines.append(f"owned_paths: {', '.join(ag.spec.owned_paths)}")
            lines.append(
                "You may read any file in the project, but only edit or write files inside owned_paths."
            )
        else:
            lines.append("owned_paths: (read-only — do not edit or write files)")
        if ag.spec.depends_on:
            lines.append("completed_dependencies:")
            for dep_id in ag.spec.depends_on:
                dep = self._agents.get(dep_id)
                if dep is None:
                    continue
                changed = (
                    f" [files: {', '.join(dict.fromkeys(dep.files_changed))}]"
                    if dep.files_changed
                    else ""
                )
                brief = (dep.summary or "(no summary)").strip()[:800]
                lines.append(f"- {dep_id} ({dep.spec.role}){changed}: {brief}")
        lines.append("</subagent_assignment>")
        lines.append("")
        lines.append(ag.spec.task.strip())
        return "\n".join(lines)

    async def _run_agent_turn(
        self,
        ag: ManagedSubagent,
        prompt: str,
        file_changes: list[tuple[str, Literal["created", "modified"]]],
    ) -> None:
        try:
            async for event in ag.session.start_turn(prompt):
                if event.kind == "file_change" and event.file_path:
                    change_type: Literal["created", "modified"] = (
                        event.change_type
                        if event.change_type in ("created", "modified")
                        else "modified"
                    )
                    ag.files_changed.append(event.file_path)
                    file_changes.append((event.file_path, change_type))
                    if self._emit_event is not None:
                        self._emit_event(
                            NormalizedEvent(
                                kind="file_change",
                                file_path=event.file_path,
                                change_type=change_type,
                                raw={
                                    "subagent": {
                                        "id": ag.spec.id,
                                        "parent_id": ag.parent_id,
                                        "depth": ag.depth,
                                        "role": ag.spec.role,
                                    }
                                },
                            )
                        )
                elif event.kind == "tool_call":
                    ag.steps_completed += 1
                    if event.tool_name == "run_command" and event.arguments:
                        cmd = str(event.arguments.get("command") or "")[:120]
                        if cmd:
                            ag.checks_run.append(cmd)
                elif event.kind == "pending_question" and event.request_id:
                    ag.status = "waiting_for_parent"
                    ag.pending_question_id = event.request_id
                    ag.pending_title = event.title or "Subagent question"
                    ag.pending_question = event.text or ""
                    ag.pending_options = [
                        str(opt.get("label") or opt.get("value") or "")
                        for opt in event.options
                        if isinstance(opt, dict)
                    ]
                    self._emit_subagent_status(
                        ag,
                        f"Subagent '{ag.spec.id}' asked parent: {ag.pending_question[:160]}",
                    )
                    self._signal()
                elif (
                    event.kind == "status"
                    and isinstance(event.raw, dict)
                    and "subagent" in event.raw
                ):
                    # Bubble nested child events up to the root session stream.
                    if self._emit_event is not None:
                        self._emit_event(event)
                elif event.kind == "turn_completed":
                    if event.text:
                        ag.summary = event.text.strip()
                    if event.terminal_status == "completed":
                        ag.status = "completed"
                        self._emit_subagent_status(
                            ag,
                            f"Completed {ag.spec.role} subagent '{ag.spec.id}'.",
                        )
                    elif event.terminal_status == "interrupted":
                        if ag.status != "cancelled":
                            ag.status = "cancelled"
                            ag.error = ag.error or "Interrupted."
                    else:
                        ag.status = "failed"
                        ag.error = ag.error or event.text or "Subagent failed."
                        self._emit_subagent_status(
                            ag,
                            f"Subagent '{ag.spec.id}' failed: {ag.error[:160]}",
                        )
                elif event.kind == "error":
                    ag.error = event.text or "Subagent error."
        except asyncio.CancelledError:
            if ag.status not in ("completed", "failed", "cancelled"):
                ag.status = "cancelled"
                ag.error = ag.error or "Cancelled."
        except Exception as exc:  # noqa: BLE001 — isolate subagent task failures from siblings
            ag.status = "failed"
            ag.error = str(exc) or exc.__class__.__name__
            self._emit_subagent_status(
                ag, f"Subagent '{ag.spec.id}' failed: {ag.error[:160]}"
            )
        finally:
            if ag.status == "running":
                ag.status = "completed"
            self._schedule_ready(file_changes)
            self._signal()

    async def _wait_for_milestone(
        self,
        tracked_ids: list[str],
        *,
        interrupt_event: asyncio.Event,
        file_changes: list[tuple[str, Literal["created", "modified"]]],
    ) -> dict[str, Any]:
        """Wait until any tracked subagent asks its parent or all tracked subagents finish."""
        while True:
            if interrupt_event.is_set() or self._cancelled:
                await self.cancel_all()
                return {
                    "ok": False,
                    "status": "interrupted",
                    "results": [
                        self._agents[sid].to_packet()
                        for sid in tracked_ids
                        if sid in self._agents
                    ],
                }

            self._schedule_ready(file_changes)
            tracked = [self._agents[sid] for sid in tracked_ids if sid in self._agents]
            waiting = [ag for ag in tracked if ag.status == "waiting_for_parent"]
            if waiting:
                return {
                    "ok": True,
                    "status": "needs_parent_input",
                    "questions": [
                        {
                            "id": ag.spec.id,
                            "role": ag.spec.role,
                            "title": ag.pending_title or "Subagent question",
                            "question": ag.pending_question or "",
                            "options": list(ag.pending_options),
                        }
                        for ag in waiting
                    ],
                    "results": [ag.to_packet() for ag in tracked],
                    "hint": (
                        "Answer paused subagents with answer_subagents (or call ask_user "
                        "first if only the user can decide). Sibling subagents remain running."
                    ),
                }

            active = [ag for ag in tracked if ag.status in ("queued", "running")]
            if not active:
                all_ok = all(ag.status == "completed" for ag in tracked)
                return {
                    "ok": all_ok,
                    "status": "completed" if all_ok else "partial_failure",
                    "results": [ag.to_packet() for ag in tracked],
                }

            self._state_changed.clear()
            # Re-check once after clearing to avoid lost wakeups.
            if any(
                self._agents[sid].status == "waiting_for_parent"
                for sid in tracked_ids
                if sid in self._agents
            ) or all(
                self._agents[sid].status in ("completed", "failed", "cancelled")
                for sid in tracked_ids
                if sid in self._agents
            ):
                continue

            wait_state = asyncio.create_task(self._state_changed.wait())
            wait_int = asyncio.create_task(interrupt_event.wait())
            try:
                _, pending = await asyncio.wait(
                    {wait_state, wait_int}, return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending:
                    p.cancel()
            finally:
                for t in (wait_state, wait_int):
                    if not t.done():
                        t.cancel()

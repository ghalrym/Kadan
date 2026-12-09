"""Always-on 1-minute Decision-powered Heartbeat loop with cooldown and ephemeral pet pulse."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta, tzinfo
from time import monotonic
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from ..api.config import ServiceError
from ..api.memory_context import fetch_core_memories, format_core_memories
from ..api.pydantic_models.agent_runs import AgentRun
from ..api.pydantic_models.resources import Message, Resource, ResourceKind
from ..api.pydantic_models.routines import (
    AgentHeartbeatPulseUpdate,
    AgentHeartbeatState,
    AgentHeartbeatStateUpdate,
    AgentRoutine,
    RoutineRun,
    RoutineRunCreate,
)
from ..api.pydantic_models.work import WorkThread
from ..api.routine_schedules import (
    WEEKDAY_NAMES,
    format_next_run_local,
    format_schedule_summary,
    format_utc_offset,
    host_local_timezone,
    local_timezone_name,
)
from .agent_inference import AgentInference
from .image_jobs import has_active_image_jobs

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_SECONDS = 60.0
HEARTBEAT_COOLDOWN_SECONDS = 900.0
HEARTBEAT_PULSE_TTL_SECONDS = 6
HEARTBEAT_POLL_SECONDS = 10.0
HEARTBEAT_WAKE_THRESHOLD = 0.75
HEARTBEAT_CATEGORY_THRESHOLD = 0.50

MAX_HEARTBEAT_STATE_CHARS = 7000
MAX_HARD_STATE_CHARS = 7500
LATE_NIGHT_START_HOUR = 23
LATE_NIGHT_END_HOUR = 7
LATE_NIGHT_ACTIVE_GRACE = timedelta(minutes=20)
ACTIVE_WORK_STATUSES = frozenset({"queued", "preparing", "running", "waiting"})
LOCAL_WORK_HARNESSES = frozenset({"kadan", "inkling"})

_CORE_MEMORIES_BUDGET = 1350
_COMPACTED_SUMMARY_BUDGET = 900
_RECENT_MESSAGES_BUDGET = 1200
_RECENT_MESSAGES_LIMIT = 6
_MESSAGE_EXCERPT_CHARS = 240
_WORK_THREADS_BUDGET = 900
_WORK_THREADS_LIMIT = 6
_ROUTINES_BUDGET = 900
_ROUTINES_LIMIT = 8
_RECENT_RUNS_BUDGET = 900
_RECENT_RUNS_LIMIT = 6

_CATEGORY_SPECS: dict[str, tuple[str, str]] = {
    "followup": ("heartbeat:followup", "Heartbeat follow-up"),
    "proactive_work": ("heartbeat:proactive_work", "Heartbeat proactive work"),
    "check_in": ("heartbeat:check_in", "Heartbeat check-in"),
}


def _env_positive_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using default %s", name, raw, default)
        return default
    if parsed <= 0:
        logger.warning(
            "Ignoring non-positive %s=%r; using default %s", name, raw, default
        )
        return default
    return parsed


def is_late_night(local_time: datetime) -> bool:
    """Return True during local quiet hours (23:00 through 06:59)."""
    return (
        local_time.hour >= LATE_NIGHT_START_HOUR
        or local_time.hour < LATE_NIGHT_END_HOUR
    )


def format_elapsed(delta: timedelta) -> str:
    """Format a non-negative elapsed duration in plain language."""
    seconds = max(0, int(delta.total_seconds()))
    if seconds < 15:
        return "just now"
    if seconds < 60:
        return f"{seconds} seconds ago"
    minutes = seconds // 60
    if minutes < 60:
        unit = "minute" if minutes == 1 else "minutes"
        return f"{minutes} {unit} ago"
    hours, rem_minutes = divmod(minutes, 60)
    if hours < 24:
        hour_unit = "hour" if hours == 1 else "hours"
        if rem_minutes == 0:
            return f"{hours} {hour_unit} ago"
        min_unit = "minute" if rem_minutes == 1 else "minutes"
        return f"{hours} {hour_unit}, {rem_minutes} {min_unit} ago"
    days, rem_hours = divmod(hours, 24)
    day_unit = "day" if days == 1 else "days"
    if rem_hours == 0:
        return f"{days} {day_unit} ago"
    hour_unit = "hour" if rem_hours == 1 else "hours"
    return f"{days} {day_unit}, {rem_hours} {hour_unit} ago"


def format_until(delta: timedelta) -> str:
    """Format time remaining until an upcoming scheduled routine."""
    seconds = int(delta.total_seconds())
    if seconds <= 0:
        return "due now"
    if seconds < 60:
        return f"in {seconds} seconds"
    minutes = seconds // 60
    if minutes < 60:
        unit = "minute" if minutes == 1 else "minutes"
        return f"in {minutes} {unit}"
    hours, rem_minutes = divmod(minutes, 60)
    if hours < 24:
        hour_unit = "hour" if hours == 1 else "hours"
        if rem_minutes == 0:
            return f"in {hours} {hour_unit}"
        min_unit = "minute" if rem_minutes == 1 else "minutes"
        return f"in {hours} {hour_unit}, {rem_minutes} {min_unit}"
    days, rem_hours = divmod(hours, 24)
    day_unit = "day" if days == 1 else "days"
    if rem_hours == 0:
        return f"in {days} {day_unit}"
    hour_unit = "hour" if rem_hours == 1 else "hours"
    return f"in {days} {day_unit}, {rem_hours} {hour_unit}"


def _collapse(text: str, limit: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(1, limit - 1)].rstrip() + "…"


def _join_bounded_section(
    header: str,
    lines: Sequence[str],
    *,
    max_chars: int,
    empty_text: str,
) -> str:
    if not lines:
        section = f"{header}\n{empty_text}"
        return section[:max_chars] if len(section) > max_chars else section
    out: list[str] = [header]
    used = len(header)
    for line in lines:
        candidate_len = used + 1 + len(line)
        if candidate_len <= max_chars:
            out.append(line)
            used = candidate_len
            continue
        remaining = max_chars - used - 1
        if remaining >= 24:
            out.append(line[: remaining - 1].rstrip() + "…")
        break
    return "\n".join(out)


def _join_bounded_recent_section(
    header: str,
    lines: Sequence[str],
    *,
    max_chars: int,
    empty_text: str,
) -> str:
    """Join lines chronologically while preserving the newest lines within max_chars."""
    if not lines:
        section = f"{header}\n{empty_text}"
        return section[:max_chars] if len(section) > max_chars else section
    selected_reversed: list[str] = []
    used = len(header)
    for line in reversed(lines):
        candidate_len = used + 1 + len(line)
        if candidate_len <= max_chars:
            selected_reversed.append(line)
            used = candidate_len
            continue
        remaining = max_chars - used - 1
        if not selected_reversed and remaining >= 24:
            selected_reversed.append(line[: remaining - 1].rstrip() + "…")
        break
    selected_reversed.reverse()
    return "\n".join([header, *selected_reversed])


def heartbeat_idempotency_key(agent_key: str, now: datetime) -> str:
    """Deterministic per-minute idempotency key so duplicate ticks cannot double-enqueue."""
    minute_bucket = now.astimezone(UTC).strftime("%Y%m%dT%H%MZ")
    return f"heartbeat:{agent_key}:{minute_bucket}"


def build_heartbeat_decision_questions() -> list[dict[str, Any]]:
    """Conservative Noul questions evaluated in a single pass via Hikari /v1/decisions."""
    return [
        {
            "key": "should_wake",
            "type": "Noul",
            "instructions": (
                "Is there a genuine, timely, user-authorized reason for this agent "
                "to wake up and take action right now?"
            ),
            "trueWhen": (
                "There is a clear, timely, user-authorized reason to act right now: "
                "following up on an explicit open commitment or finished/failed background task, "
                "continuing explicitly authorized proactive work with a concrete next step, "
                "or making an appropriate check-in that fits the user's preferences and local hour, "
                "and it is NOT already covered by an upcoming scheduled routine or recent run."
            ),
            "falseWhen": (
                "No action is needed right now, the conversation is settled, an active "
                "background Work thread is already running with no pending requests, an "
                "upcoming scheduled routine or recent run already covers it, waking would "
                "be unrequested busywork or spam, or it is late-night local quiet hours "
                "without recent user chat or explicit urgency."
            ),
        },
        {
            "key": "has_pending_followup",
            "type": "Noul",
            "instructions": (
                "Is there an explicit open commitment, unanswered follow-up, or "
                "finished background Work thread needing the agent's attention right now?"
            ),
            "trueWhen": (
                "Recent chat, summary, or Work threads show a concrete open commitment "
                "from the user or a completed/failed task awaiting follow-up now."
            ),
            "falseWhen": (
                "There is no concrete pending follow-up or open commitment needing action "
                "now, or the referenced Work thread is still actively running without "
                "pending requests."
            ),
        },
        {
            "key": "has_authorized_proactive_work",
            "type": "Noul",
            "instructions": (
                "Do the agent's core memories or recent chat explicitly authorize ongoing "
                "proactive work that has a concrete next step ready right now?"
            ),
            "trueWhen": (
                "Standing clearances or recent chat explicitly authorize proactive work "
                "with a clear next step ready now and no upcoming routine already covers it."
            ),
            "falseWhen": (
                "No standing authorization exists for proactive work, nothing concrete is "
                "ready to do, or an upcoming routine already handles it."
            ),
        },
        {
            "key": "should_check_in",
            "type": "Noul",
            "instructions": (
                "Is this an appropriate, welcome moment for a brief personal check-in "
                "with the user?"
            ),
            "trueWhen": (
                "The user welcomes check-ins, enough time has passed at a reasonable local "
                "time of day, and there is a natural contextual reason to check in."
            ),
            "falseWhen": (
                "It is late at night locally, the user was just chatting or recently checked "
                "in on, or a check-in would feel intrusive or unnecessary."
            ),
        },
    ]


def select_heartbeat_wake_category(scores: dict[str, float]) -> tuple[str, str, str]:
    """Map category Noul scores to (category, trigger_reason, routine_title_snapshot)."""
    candidates = [
        ("followup", scores.get("has_pending_followup", 0.0)),
        ("proactive_work", scores.get("has_authorized_proactive_work", 0.0)),
        ("check_in", scores.get("should_check_in", 0.0)),
    ]
    best_category, best_score = max(candidates, key=lambda pair: pair[1])
    category = (
        best_category if best_score >= HEARTBEAT_CATEGORY_THRESHOLD else "check_in"
    )
    trigger_reason, title = _CATEGORY_SPECS[category]
    return category, trigger_reason, title


def build_heartbeat_wake_instructions(
    *,
    category: str,
    trigger_reason: str,
    local_time_label: str,
) -> str:
    """Build clear, restrained instructions for a woken heartbeat RoutineRun."""
    category_guidance = {
        "followup": (
            "Your heartbeat noticed a likely open commitment, pending follow-up, "
            "or recently updated background Work thread that may need your attention."
        ),
        "proactive_work": (
            "Your heartbeat noticed user-authorized proactive work or an ongoing "
            "project with a concrete next step ready to continue."
        ),
        "check_in": (
            "Your heartbeat judged this may be an appropriate moment for a brief, "
            "contextual check-in with the user."
        ),
    }.get(
        category,
        "Your heartbeat judged this may be a timely moment to check on open context.",
    )
    return (
        f"You woke up from your periodic heartbeat check ({trigger_reason}) at {local_time_label}.\n\n"
        f"{category_guidance}\n\n"
        "Guidelines for this heartbeat wake-up:\n"
        "- Inspect recent primary chat (`read_primary_chat_recent`), active Work threads, "
        "and recent routine runs (`list_routine_runs`) before acting so you never duplicate work.\n"
        "- Stay quiet by default: ordinary assistant text stays only in this run's internal "
        "audit transcript and is NOT shown to the user. Only call `send_to_primary_chat` when "
        "you intentionally want to share something timely, useful, and welcome; otherwise wrap up "
        "quietly with `finish`.\n"
        "- Respect the user's standing clearances, preferences, and local quiet hours. "
        "Do not invent unrequested busywork or spam.\n"
        "- If something needs a recurring or timed schedule going forward, create an explicit "
        "Routine (`create_routine`) instead of relying on Heartbeat."
    )


def build_heartbeat_state_snapshot(
    *,
    now: datetime,
    conversation: Resource | None = None,
    memories: Sequence[Resource] = (),
    work_threads: Sequence[WorkThread] = (),
    routines: Sequence[AgentRoutine] = (),
    recent_runs: Sequence[RoutineRun] = (),
    heartbeat_state: AgentHeartbeatState | None = None,
    tz: tzinfo | None = None,
    tz_name: str | None = None,
    max_chars: int = MAX_HEARTBEAT_STATE_CHARS,
) -> str:
    """Build a compact, strictly bounded state snapshot for Hikari /v1/decisions."""
    hard_limit = max(256, min(max_chars, MAX_HARD_STATE_CHARS))
    now_utc = now.astimezone(UTC)
    resolved_tz = tz if tz is not None else host_local_timezone()
    local_now = now_utc.astimezone(resolved_tz)
    resolved_tz_name = (
        tz_name
        if tz_name is not None
        else (
            local_timezone_name()
            if tz is None
            else str(
                getattr(resolved_tz, "key", None)
                or format_utc_offset(local_now.utcoffset())
            )
        )
    )
    weekday = WEEKDAY_NAMES[local_now.weekday()]

    chat_messages: list[Message] = (
        [msg for msg in conversation.messages if msg.role in {"user", "assistant"}]
        if conversation is not None
        else []
    )
    user_messages = [msg for msg in chat_messages if msg.role == "user"]
    last_user_msg = user_messages[-1] if user_messages else None
    last_user_at = last_user_msg.created_at.astimezone(UTC) if last_user_msg else None

    # 1. Time, quiet-hours cue, and elapsed user-activity header
    header_lines = [
        "## Time & Activity",
        f"- Local time: {weekday}, {local_now.strftime('%Y-%m-%d %H:%M')} ({resolved_tz_name})",
    ]
    if last_user_at is not None:
        elapsed = max(timedelta(0), now_utc - last_user_at)
        last_user_local = last_user_at.astimezone(resolved_tz).strftime(
            "%Y-%m-%d %H:%M"
        )
        header_lines.append(
            f"- Time since last user message: {format_elapsed(elapsed)} ({last_user_local})"
        )
    else:
        header_lines.append(
            "- Time since last user message: never (no user messages yet)"
        )

    if is_late_night(local_now):
        recently_active = (
            last_user_at is not None
            and (now_utc - last_user_at) < LATE_NIGHT_ACTIVE_GRACE
        )
        if recently_active:
            header_lines.append(
                "- Local-hour cue: Late night locally (23:00-06:59), though the user chatted recently."
            )
        else:
            header_lines.append(
                "- Quiet-hours notice: It is late at night locally (23:00-06:59) and the user "
                "has been inactive. Respect quiet hours and avoid waking unless explicitly authorized or urgent."
            )

    if heartbeat_state is not None and heartbeat_state.last_wake_at is not None:
        wake_elapsed = max(
            timedelta(0), now_utc - heartbeat_state.last_wake_at.astimezone(UTC)
        )
        header_lines.append(f"- Last heartbeat wake-up: {format_elapsed(wake_elapsed)}")

    sections: list[str] = ["\n".join(header_lines)]

    # 2. Core memories & standing clearances
    core_block = format_core_memories(memories, max_chars=_CORE_MEMORIES_BUDGET)
    if core_block:
        sections.append("## Core Memories & Standing Clearances\n" + core_block)
    else:
        sections.append("## Core Memories & Standing Clearances\n(none)")

    # 3. Primary chat compacted summary & recent messages
    chat_parts: list[str] = []
    if conversation is not None and conversation.compacted_summary:
        summary_text = conversation.compacted_summary.strip()
        if summary_text:
            chat_parts.append(
                "Compacted summary:\n"
                + _collapse(summary_text, _COMPACTED_SUMMARY_BUDGET)
            )
    recent_msg_lines: list[str] = []
    for msg in chat_messages[-_RECENT_MESSAGES_LIMIT:]:
        stamp = msg.created_at.astimezone(resolved_tz).strftime("%Y-%m-%d %H:%M")
        speaker = "User" if msg.role == "user" else "Assistant"
        excerpt = _collapse(msg.content, _MESSAGE_EXCERPT_CHARS)
        recent_msg_lines.append(f"- [{stamp}] {speaker}: {excerpt or '(empty)'}")
    recent_block = _join_bounded_recent_section(
        "Recent primary chat:",
        recent_msg_lines,
        max_chars=_RECENT_MESSAGES_BUDGET,
        empty_text="(no messages yet)",
    )
    chat_parts.append(recent_block)
    sections.append("## Primary Chat\n" + "\n".join(chat_parts))

    # 4. Active & recently updated Work threads
    sorted_threads = sorted(
        work_threads,
        key=lambda item: (
            0
            if (
                item.run_status in ACTIVE_WORK_STATUSES
                or any(req.status == "pending" for req in item.pending_requests)
            )
            else 1,
            -item.updated_at.astimezone(UTC).timestamp(),
            str(item.id),
        ),
    )
    work_lines: list[str] = []
    for thread in sorted_threads[:_WORK_THREADS_LIMIT]:
        updated_delta = max(timedelta(0), now_utc - thread.updated_at.astimezone(UTC))
        pending_count = sum(
            1 for req in thread.pending_requests if req.status == "pending"
        )
        extras: list[str] = [f"status={thread.run_status}", f"bucket={thread.bucket}"]
        if pending_count:
            extras.append(f"pending_requests={pending_count}")
        if thread.error:
            extras.append(f"error={_collapse(thread.error, 80)}")
        extras.append(f"updated={format_elapsed(updated_delta)}")
        title = _collapse(thread.title, 80)
        work_lines.append(f'- "{title}" ({", ".join(extras)})')
    sections.append(
        _join_bounded_section(
            "## Work Threads",
            work_lines,
            max_chars=_WORK_THREADS_BUDGET,
            empty_text="(none)",
        )
    )

    # 5. Upcoming scheduled routines
    sorted_routines = sorted(
        routines,
        key=lambda item: (item.next_run_at.astimezone(UTC), str(item.id)),
    )
    routine_lines: list[str] = []
    for routine in sorted_routines[:_ROUTINES_LIMIT]:
        next_utc = routine.next_run_at.astimezone(UTC)
        next_local = next_utc.astimezone(resolved_tz).isoformat(timespec="seconds")
        until = format_until(next_utc - now_utc)
        sched = format_schedule_summary(routine.schedule)
        title = _collapse(routine.title, 70)
        routine_lines.append(f'- "{title}" | {sched} | next={next_local} ({until})')
    sections.append(
        _join_bounded_section(
            "## Upcoming Scheduled Routines (do not duplicate)",
            routine_lines,
            max_chars=_ROUTINES_BUDGET,
            empty_text="(none)",
        )
    )

    # 6. Recent settled routine/heartbeat runs
    sorted_runs = sorted(
        recent_runs,
        key=lambda item: (
            -(item.finished_at or item.updated_at).astimezone(UTC).timestamp(),
            str(item.id),
        ),
    )
    run_lines: list[str] = []
    for run in sorted_runs[:_RECENT_RUNS_LIMIT]:
        ts = (run.finished_at or run.updated_at).astimezone(UTC)
        age = format_elapsed(max(timedelta(0), now_utc - ts))
        title = _collapse(run.routine_title_snapshot, 70)
        reason = _collapse(run.trigger_reason, 60)
        posted = "yes" if run.posted_to_primary_chat else "no"
        run_lines.append(
            f'- [{run.source}/{run.status}] "{title}" | reason={reason} | {age} | posted_to_chat={posted}'
        )
    sections.append(
        _join_bounded_section(
            "## Recent Settled Routine & Heartbeat Runs",
            run_lines,
            max_chars=_RECENT_RUNS_BUDGET,
            empty_text="(none)",
        )
    )

    joined = "\n\n".join(sections)
    if len(joined) <= hard_limit:
        return joined
    return joined[: hard_limit - 1].rstrip() + "…"


class AgentHeartbeat:
    """Always-on 1-minute Decision-powered heartbeat loop for runner-owned agents."""

    def __init__(
        self,
        services: LocalServices,
        *,
        agent_keys: Callable[[], Sequence[str]] | None = None,
        inference: AgentInference | None = None,
        on_wake: Callable[[], None] | None = None,
        interval_seconds: float | None = None,
        cooldown_seconds: float | None = None,
        pulse_ttl_seconds: int = HEARTBEAT_PULSE_TTL_SECONDS,
        poll_seconds: float = HEARTBEAT_POLL_SECONDS,
        wake_threshold: float = HEARTBEAT_WAKE_THRESHOLD,
    ):
        self.services = services
        self._agent_keys = agent_keys
        self.inference = inference or AgentInference(
            services.client, services.settings.hikari_url
        )
        self.on_wake = on_wake
        self.interval_seconds = (
            float(interval_seconds)
            if interval_seconds is not None
            else _env_positive_float(
                "KADAN_HEARTBEAT_INTERVAL_SECONDS", HEARTBEAT_INTERVAL_SECONDS
            )
        )
        self.cooldown_seconds = (
            float(cooldown_seconds)
            if cooldown_seconds is not None
            else _env_positive_float(
                "KADAN_HEARTBEAT_COOLDOWN_SECONDS", HEARTBEAT_COOLDOWN_SECONDS
            )
        )
        self.pulse_ttl_seconds = max(1, min(60, int(pulse_ttl_seconds)))
        self.poll_seconds = max(0.05, float(poll_seconds))
        self.wake_threshold = float(wake_threshold)
        self.wakeup = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._active_work: asyncio.Task[bool] | None = None
        self._active_agent_key: str | None = None
        self._pulsed_until: dict[str, float] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._stopping = False
        self._next_wait: float | None = None

    def set_agent_keys_provider(self, provider: Callable[[], Sequence[str]]) -> None:
        self._agent_keys = provider

    def start(self) -> None:
        if self._task is None:
            self._stopping = False
            self._task = asyncio.create_task(self.run(), name="kadan-heartbeat")

    def preempt(self, agent_key: str | None = None) -> bool:
        """Cancel in-flight heartbeat evaluation and clear live pulses for interactive chat."""
        preempted = False
        task = self._active_work
        active_key = self._active_agent_key
        task_active = task is not None and not task.done()
        already_cancelling = task_active and bool(task.cancelling())
        if (
            task_active
            and not already_cancelling
            and (agent_key is None or active_key == agent_key)
        ):
            logger.info(
                "Preempting in-flight heartbeat evaluation (agent=%s)",
                active_key,
            )
            task.cancel()
            preempted = True

        # Clear any still-live ephemeral pulses for idle agents when interactive chat starts.
        now_mono = monotonic()
        live_keys = [
            key
            for key, expiry in list(self._pulsed_until.items())
            if expiry > now_mono and (agent_key is None or key == agent_key)
        ]
        for key in live_keys:
            # If the cancelling active task is already clearing this agent's pulse, don't duplicate.
            if (preempted or already_cancelling) and key == active_key:
                continue
            self._pulsed_until.pop(key, None)
            self._schedule_pulse_clear(key)
        return preempted

    def _schedule_pulse_clear(self, agent_key: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        cleanup = loop.create_task(
            self._clear_pulse_best_effort(agent_key),
            name=f"heartbeat-pulse-clear-{agent_key}",
        )
        self._cleanup_tasks.add(cleanup)
        cleanup.add_done_callback(self._cleanup_tasks.discard)

    async def close(self) -> None:
        self._stopping = True
        self.wakeup.set()
        active = self._active_work
        if active is not None and not active.done() and not active.cancelling():
            active.cancel()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if active is not None and not active.done():
            await asyncio.gather(active, return_exceptions=True)
        if self._cleanup_tasks:
            pending = list(self._cleanup_tasks)
            await asyncio.gather(*pending, return_exceptions=True)
            self._cleanup_tasks.clear()
        self._pulsed_until.clear()

    async def run(self) -> None:
        try:
            await asyncio.wait_for(
                self.wakeup.wait(), timeout=min(2.0, self.poll_seconds)
            )
        except TimeoutError:
            pass
        while not self._stopping:
            self.wakeup.clear()
            self._next_wait = None
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except ServiceError as error:
                if error.status in {404, 409}:
                    logger.debug("Heartbeat skipped tick: %s", error)
                else:
                    logger.warning("Heartbeat tick failed: %s", error)
            except Exception:
                logger.exception("Unexpected error in heartbeat loop")
            timeout = min(self.poll_seconds, self.interval_seconds)
            if self._next_wait is not None:
                timeout = min(timeout, max(0.05, self._next_wait))
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=timeout)
            except TimeoutError:
                pass

    async def _resolve_agent_keys(self) -> list[str]:
        if self._agent_keys is not None:
            return list(self._agent_keys())
        raw_agents = await self.services.json_request("Tsuchi", "GET", "/api/agents")
        if not isinstance(raw_agents, list):
            return []
        return [
            item["key"]
            for item in raw_agents
            if isinstance(item, dict) and isinstance(item.get("key"), str)
        ]

    async def _active_chat_agent_keys(self) -> set[str]:
        raw_runs = await self.services.json_request("Tsuchi", "GET", "/api/agent-runs")
        runs = (
            [AgentRun.model_validate(item) for item in raw_runs]
            if isinstance(raw_runs, list)
            else []
        )
        active = {run.agent_key for run in runs if run.status in {"queued", "running"}}
        regular_chat_runner = getattr(self.services, "regular_chat_runner", None)
        if regular_chat_runner is not None and hasattr(
            regular_chat_runner, "active_agent_keys"
        ):
            active.update(regular_chat_runner.active_agent_keys())
        chatgpt_importer = getattr(self.services, "chatgpt_importer", None)
        if chatgpt_importer is not None and hasattr(
            chatgpt_importer, "active_agent_keys"
        ):
            active.update(chatgpt_importer.active_agent_keys())
        memory_dreamer = getattr(self.services, "memory_dreamer", None)
        if memory_dreamer is not None and hasattr(memory_dreamer, "active_agent_keys"):
            active.update(memory_dreamer.active_agent_keys())
        return active

    async def _has_active_image_jobs(self) -> bool:
        """Return True if any image generation job is queued, running, or cancelling."""
        return await has_active_image_jobs(self.services)

    async def _has_active_local_work(self) -> bool:
        """Return True if a local Inkling Work thread is actively running without waiting on input."""
        work_client = getattr(self.services, "work", None)
        if work_client is None:
            return False
        try:
            threads = await work_client.list_threads(limit=20)
        except ServiceError as error:
            logger.debug("Heartbeat could not check active Work threads: %s", error)
            return False
        return any(
            thread.harness in LOCAL_WORK_HARNESSES
            and thread.run_status in ACTIVE_WORK_STATUSES
            and not any(req.status == "pending" for req in thread.pending_requests)
            for thread in threads
        )

    async def _latest_settled_heartbeat_finished_at(
        self, agent_key: str
    ) -> datetime | None:
        """Return the completion timestamp of the newest settled heartbeat run, if any."""
        try:
            settled = await self.services.routines.list_routine_runs(
                agent_key, bucket="settled", source="heartbeat", limit=1
            )
        except ServiceError as error:
            if error.status != 404:
                logger.debug(
                    "Heartbeat could not read latest settled run for %s: %s",
                    agent_key,
                    error,
                )
            return None
        if not settled.items:
            return None
        latest = settled.items[0]
        if latest.finished_at is None:
            return None
        return latest.finished_at.astimezone(UTC)

    async def _set_pulse_best_effort(self, agent_key: str) -> bool:
        try:
            await self.services.routines.update_heartbeat_pulse(
                agent_key,
                AgentHeartbeatPulseUpdate(
                    pulsing=True, ttl_seconds=self.pulse_ttl_seconds
                ),
            )
            self._pulsed_until[agent_key] = monotonic() + self.pulse_ttl_seconds
            return True
        except ServiceError as error:
            logger.debug("Heartbeat pulse start skipped agent=%s: %s", agent_key, error)
            return False

    async def _clear_pulse_best_effort(self, agent_key: str) -> None:
        self._pulsed_until.pop(agent_key, None)
        try:
            await asyncio.wait_for(
                self.services.routines.update_heartbeat_pulse(
                    agent_key,
                    AgentHeartbeatPulseUpdate(pulsing=False),
                ),
                timeout=2.0,
            )
        except (ServiceError, TimeoutError, ValidationError, OSError) as error:
            logger.debug("Heartbeat pulse clear skipped agent=%s: %s", agent_key, error)

    async def _collect_snapshot(
        self,
        agent_key: str,
        *,
        now: datetime,
        heartbeat_state: AgentHeartbeatState,
    ) -> str:
        conversation: Resource | None = None
        try:
            conversations = await self.services.conversations.all(
                agent_key, ResourceKind.CONVERSATION
            )
            if conversations:
                conversation = conversations[0]
        except ServiceError as error:
            logger.debug(
                "Heartbeat could not load primary conversation for %s: %s",
                agent_key,
                error,
            )

        memories = await fetch_core_memories(self.services, agent_key)

        work_threads: list[WorkThread] = []
        work_client = getattr(self.services, "work", None)
        if work_client is not None:
            try:
                all_threads = await work_client.list_threads(limit=20)
                work_threads = [
                    thread
                    for thread in all_threads
                    if thread.origin_agent_key in {None, agent_key}
                ]
            except ServiceError as error:
                logger.debug(
                    "Heartbeat could not list Work threads for %s: %s", agent_key, error
                )

        routines: list[AgentRoutine] = []
        try:
            routines = await self.services.routines.list_routines(agent_key)
        except ServiceError as error:
            logger.debug(
                "Heartbeat could not list routines for %s: %s", agent_key, error
            )

        recent_runs: list[RoutineRun] = []
        try:
            settled_page = await self.services.routines.list_routine_runs(
                agent_key, bucket="settled", limit=_RECENT_RUNS_LIMIT
            )
            recent_runs = settled_page.items
        except ServiceError as error:
            logger.debug(
                "Heartbeat could not list settled runs for %s: %s", agent_key, error
            )

        return build_heartbeat_state_snapshot(
            now=now,
            conversation=conversation,
            memories=memories,
            work_threads=work_threads,
            routines=routines,
            recent_runs=recent_runs,
            heartbeat_state=heartbeat_state,
        )

    async def _evaluate_agent(
        self,
        agent_key: str,
        *,
        now: datetime,
        heartbeat_state: AgentHeartbeatState,
    ) -> bool:
        pulsed = await self._set_pulse_best_effort(agent_key)
        try:
            snapshot = await self._collect_snapshot(
                agent_key, now=now, heartbeat_state=heartbeat_state
            )
            scores = await self.inference.evaluate_decisions(
                snapshot,
                build_heartbeat_decision_questions(),
            )

            # Re-check interactive chat, active image generation, and local Work
            # activity right before acting so any work that started during
            # evaluation cancels this heartbeat wake-up cleanly.
            active_chat_agents = await self._active_chat_agent_keys()
            if (
                active_chat_agents
                or await self._has_active_image_jobs()
                or await self._has_active_local_work()
            ):
                if pulsed:
                    await self._clear_pulse_best_effort(agent_key)
                logger.info(
                    "Heartbeat skipped wake-up for agent=%s because interactive chat, image generation, or local Work became active",
                    agent_key,
                )
                return False

            should_wake = scores.get("should_wake", 0.0)
            if should_wake < self.wake_threshold:
                await self.services.routines.update_heartbeat_state(
                    agent_key,
                    AgentHeartbeatStateUpdate(
                        last_heartbeat_at=now,
                        last_decision_reason=f"quiet (should_wake={should_wake:.2f})",
                        clear_pulse=False,
                    ),
                )
                logger.debug(
                    "Heartbeat quiet no-op agent=%s should_wake=%.3f",
                    agent_key,
                    should_wake,
                )
                return True

            category, trigger_reason, title = select_heartbeat_wake_category(scores)
            tz_name = local_timezone_name()
            local_time_label = f"{format_next_run_local(now, tz_name)} ({tz_name})"
            instructions = build_heartbeat_wake_instructions(
                category=category,
                trigger_reason=trigger_reason,
                local_time_label=local_time_label,
            )
            idempotency_key = heartbeat_idempotency_key(agent_key, now)
            try:
                await self.services.routines.create_routine_run(
                    agent_key,
                    RoutineRunCreate(
                        idempotency_key=idempotency_key,
                        source="heartbeat",
                        routine_id=None,
                        routine_title_snapshot=title,
                        trigger_reason=trigger_reason,
                        scheduled_for=now,
                        instructions_snapshot=instructions,
                    ),
                )
            except ServiceError as error:
                if error.status != 409:
                    raise
                logger.debug(
                    "Heartbeat run already enqueued for idempotency_key=%s",
                    idempotency_key,
                )

            await self.services.routines.update_heartbeat_state(
                agent_key,
                AgentHeartbeatStateUpdate(
                    last_heartbeat_at=now,
                    last_wake_at=now,
                    last_decision_reason=f"wake:{category} (should_wake={should_wake:.2f})",
                    clear_pulse=False,
                ),
            )
            logger.info(
                "Heartbeat woke agent=%s reason=%s should_wake=%.3f",
                agent_key,
                trigger_reason,
                should_wake,
            )
            if self.on_wake is not None:
                self.on_wake()
            return True
        except asyncio.CancelledError:
            if pulsed:
                await self._clear_pulse_best_effort(agent_key)
            raise
        except Exception:
            if pulsed:
                await self._clear_pulse_best_effort(agent_key)
            raise

    async def tick(self, *, now: datetime | None = None) -> int:
        """Evaluate eligible runner-owned agents once. Returns count evaluated via Decisions."""
        current = (now or datetime.now(UTC)).astimezone(UTC)
        self._next_wait = None

        status = await self.services.inference_status()
        if status.state != "ready":
            return 0
        decisions_fn = getattr(self.services, "decisions_status", None)
        if callable(decisions_fn):
            decision_status = await decisions_fn()
            if decision_status.state != "ready":
                return 0

        agent_keys = await self._resolve_agent_keys()
        if not agent_keys:
            return 0

        active_chat_agents = await self._active_chat_agent_keys()
        if active_chat_agents:
            return 0
        if await self._has_active_image_jobs():
            return 0
        if await self._has_active_local_work():
            return 0
        evaluated_count = 0
        soonest_wait: float | None = None

        for agent_key in agent_keys:
            try:
                hb_state = await self.services.routines.get_heartbeat_state(agent_key)
            except ServiceError as error:
                if error.status == 404:
                    continue
                logger.warning(
                    "Heartbeat could not read state for %s: %s", agent_key, error
                )
                continue

            if hb_state.last_heartbeat_at is not None:
                elapsed = (
                    current - hb_state.last_heartbeat_at.astimezone(UTC)
                ).total_seconds()
                if elapsed < self.interval_seconds:
                    remaining = max(0.05, self.interval_seconds - elapsed)
                    soonest_wait = (
                        remaining
                        if soonest_wait is None
                        else min(soonest_wait, remaining)
                    )
                    continue

            try:
                active_hb_runs = await self.services.routines.list_routine_runs(
                    agent_key, bucket="running", source="heartbeat", limit=1
                )
            except ServiceError as error:
                if error.status == 404:
                    continue
                logger.warning(
                    "Heartbeat could not check running runs for %s: %s",
                    agent_key,
                    error,
                )
                continue
            if active_hb_runs.total > 0 or active_hb_runs.items:
                continue

            if hb_state.last_wake_at is not None:
                cooldown_anchor = hb_state.last_wake_at.astimezone(UTC)
                since_wake = (current - cooldown_anchor).total_seconds()
                if since_wake >= self.cooldown_seconds:
                    latest_finished = await self._latest_settled_heartbeat_finished_at(
                        agent_key
                    )
                    if (
                        latest_finished is not None
                        and latest_finished > cooldown_anchor
                    ):
                        cooldown_anchor = latest_finished
                        since_wake = (current - cooldown_anchor).total_seconds()
                if since_wake < self.cooldown_seconds:
                    try:
                        await self.services.routines.update_heartbeat_state(
                            agent_key,
                            AgentHeartbeatStateUpdate(
                                last_heartbeat_at=current,
                                last_decision_reason="cooldown",
                                clear_pulse=False,
                            ),
                        )
                    except ServiceError as error:
                        if error.status != 404:
                            logger.warning(
                                "Heartbeat cooldown timestamp update failed for %s: %s",
                                agent_key,
                                error,
                            )
                    continue

            if await self._has_active_image_jobs():
                self._next_wait = soonest_wait
                return evaluated_count

            work = asyncio.create_task(
                self._evaluate_agent(
                    agent_key,
                    now=current,
                    heartbeat_state=hb_state,
                ),
                name=f"heartbeat-eval-{agent_key}",
            )
            self._active_work = work
            self._active_agent_key = agent_key
            try:
                did_evaluate = await work
                if did_evaluate:
                    evaluated_count += 1
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    if not work.done():
                        work.cancel()
                        await asyncio.gather(work, return_exceptions=True)
                    raise
                logger.info(
                    "Heartbeat evaluation preempted for agent=%s; will retry when idle",
                    agent_key,
                )
                self._next_wait = soonest_wait
                return evaluated_count
            except (ServiceError, ValidationError, ValueError, OSError) as error:
                if isinstance(error, ServiceError) and error.status in {404, 409}:
                    logger.debug(
                        "Heartbeat evaluation skipped for agent=%s: %s",
                        agent_key,
                        error,
                    )
                else:
                    logger.warning(
                        "Heartbeat evaluation failed for agent=%s: %s",
                        agent_key,
                        error,
                    )
            finally:
                if self._active_work is work:
                    self._active_work = None
                    self._active_agent_key = None

        self._next_wait = soonest_wait
        return evaluated_count

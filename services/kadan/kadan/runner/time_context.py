"""Ambient episode time boundaries and local-time helpers for Kadan agents."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from ..api.config import ServiceError
from ..api.pydantic_models.agent_runs import RunObservation
from ..api.pydantic_models.resources import Message
from ..api.routine_schedules import (
    WEEKDAY_NAMES,
    format_utc_offset,
    local_timezone_name,
    resolve_timezone,
)
from ..api.sleep_schedule import format_local_clock

logger = logging.getLogger(__name__)

EPISODE_GAP_THRESHOLD = timedelta(minutes=45)

WEEKDAY_SHORT_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTH_SHORT_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def local_time_period(local_dt: datetime) -> str:
    """Map a local datetime to a coarse, human time-of-day bucket."""
    hour = local_dt.hour
    if 5 <= hour < 8:
        return "early morning"
    if 8 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "late night"


def format_local_date(local_dt: datetime) -> str:
    """Format a local calendar date cleanly across platforms (e.g. 'Dec 1, 2026')."""
    return f"{MONTH_SHORT_NAMES[local_dt.month - 1]} {local_dt.day}, {local_dt.year}"


def format_local_coarse_stamp(dt: datetime, tz_name: str | None = None) -> str:
    """Format a UTC datetime as a coarse local period label for compaction."""
    tz = resolve_timezone(tz_name)
    local_dt = _as_utc(dt).astimezone(tz)
    weekday = WEEKDAY_SHORT_NAMES[local_dt.weekday()]
    date_label = format_local_date(local_dt)
    period = local_time_period(local_dt)
    return f"{weekday} {date_label} {period}"


def format_elapsed_gap(delta: timedelta) -> str | None:
    """Format a meaningful pause between episodes without exact clock digits."""
    if delta < EPISODE_GAP_THRESHOLD:
        return None
    total_minutes = delta.total_seconds() / 60.0
    if total_minutes < 75.0:
        return "about an hour"
    if total_minutes < 105.0:
        return "about an hour and a half"
    total_hours = total_minutes / 60.0
    if total_hours < 23.5:
        hours = max(2, round(total_hours))
        return f"about {hours} hours"
    total_days = total_hours / 24.0
    if total_days < 1.5:
        return "about a day"
    if total_days < 6.5:
        days = max(2, round(total_days))
        return f"about {days} days"
    if total_days < 10.5:
        return "about a week"
    if total_days < 28.0:
        weeks = max(2, round(total_days / 7.0))
        return f"about {weeks} weeks"
    if total_days < 45.0:
        return "about a month"
    if total_days < 330.0:
        months = max(2, round(total_days / 30.0))
        return f"about {months} months"
    return "over a year"


def format_current_time_payload(
    now: datetime | None = None,
    *,
    tz_name: str | None = None,
) -> dict[str, str]:
    """Build the exact local clock payload returned by the get_current_time tool."""
    resolved_tz_name = tz_name or local_timezone_name()
    tz = resolve_timezone(resolved_tz_name)
    utc_now = _as_utc(now or datetime.now(UTC))
    local_now = utc_now.astimezone(tz)
    return {
        "tool": "get_current_time",
        "local_time": format_local_clock(utc_now, resolved_tz_name),
        "local_time_24h": f"{local_now.hour:02d}:{local_now.minute:02d}",
        "day": WEEKDAY_NAMES[local_now.weekday()],
        "date": local_now.date().isoformat(),
        "date_label": format_local_date(local_now),
        "period": local_time_period(local_now),
        "timezone": resolved_tz_name,
        "utc_offset": format_utc_offset(local_now.utcoffset()),
        "local_iso": local_now.isoformat(timespec="seconds"),
    }


async def resolve_agent_timezone(services: Any, agent_key: str | None) -> str:
    """Resolve the effective local timezone for an agent (sleep setting or host local)."""
    settings = None
    if services is not None and agent_key:
        sleep_manager = getattr(services, "sleep", None)
        if sleep_manager is not None and hasattr(sleep_manager, "get_settings_safe"):
            try:
                settings = await sleep_manager.get_settings_safe(agent_key)
            except (ServiceError, ValidationError, ValueError, TypeError):
                settings = None
        if settings is None:
            dreaming = getattr(services, "dreaming", None)
            if dreaming is not None and hasattr(dreaming, "get_settings"):
                try:
                    settings = await dreaming.get_settings(agent_key)
                except (ServiceError, ValidationError, ValueError, TypeError):
                    settings = None
    configured = getattr(settings, "timezone", None) if settings is not None else None
    if isinstance(configured, str) and configured.strip():
        try:
            resolve_timezone(configured.strip())
            return configured.strip()
        except ValueError:
            logger.debug("Ignoring invalid configured timezone %r", configured)
    return local_timezone_name()


def build_time_context_observation(
    at: datetime,
    *,
    tz_name: str,
    previous_at: datetime | None = None,
    sleep_cue: str | None = None,
) -> RunObservation:
    """Create a coarse, clock-free ambient time_context RunObservation."""
    tz = resolve_timezone(tz_name)
    utc_at = _as_utc(at)
    local_at = utc_at.astimezone(tz)
    data: dict[str, Any] = {
        "day": WEEKDAY_NAMES[local_at.weekday()],
        "date": format_local_date(local_at),
        "period": local_time_period(local_at),
    }
    if previous_at is not None:
        gap = format_elapsed_gap(utc_at - _as_utc(previous_at))
        if gap is not None:
            data["since_last_message"] = gap
    if sleep_cue:
        data["sleep_context"] = sleep_cue
    return RunObservation(name="time_context", data=data)


def _episode_key(dt: datetime, tz_name: str) -> tuple[date, str]:
    local_dt = _as_utc(dt).astimezone(resolve_timezone(tz_name))
    return local_dt.date(), local_time_period(local_dt)


def plan_episode_boundaries(
    messages: Sequence[Message],
    *,
    tz_name: str,
    previous_message: Message | None = None,
    trigger_message_id: UUID | None = None,
    sleep_cue: str | None = None,
    sleep_now: datetime | None = None,
) -> dict[int, RunObservation]:
    """Determine where quiet episode boundaries belong in an oldest-first message window.

    Returns a mapping from message index in ``messages`` to the ``time_context``
    observation that should immediately precede that message.
    """
    if not messages:
        return {}
    boundaries: dict[int, RunObservation] = {}
    last_episode_key: tuple[date, str] | None = None
    prev_at: datetime | None = (
        previous_message.created_at if previous_message is not None else None
    )

    for index, message in enumerate(messages):
        is_sleep_trigger = (
            sleep_cue is not None
            and trigger_message_id is not None
            and message.id == trigger_message_id
        )
        effective_at = message.created_at
        if is_sleep_trigger and sleep_now is not None:
            effective_at = max(_as_utc(message.created_at), _as_utc(sleep_now))

        key = _episode_key(effective_at, tz_name)
        has_gap = (
            prev_at is not None
            and (_as_utc(effective_at) - _as_utc(prev_at)) >= EPISODE_GAP_THRESHOLD
        )

        if index == 0 or is_sleep_trigger:
            emit = True
        elif message.role == "assistant" and not has_gap:
            # Never split a prompt and its immediate reply over a period boundary.
            emit = False
        else:
            emit = has_gap or key != last_episode_key

        if emit:
            boundaries[index] = build_time_context_observation(
                effective_at,
                tz_name=tz_name,
                previous_at=prev_at,
                sleep_cue=sleep_cue if is_sleep_trigger else None,
            )
            last_episode_key = key

        prev_at = effective_at

    return boundaries


def build_event_time_boundary(
    event_at: datetime,
    *,
    included_messages: Sequence[Message],
    previous_message: Message | None,
    tz_name: str,
    boundaries: dict[int, RunObservation],
    sleep_cue: str | None = None,
) -> RunObservation | None:
    """Return a tail time_context boundary for an event-triggered run when time shifted."""
    if not included_messages:
        return build_time_context_observation(
            event_at,
            tz_name=tz_name,
            previous_at=previous_message.created_at if previous_message else None,
            sleep_cue=sleep_cue,
        )

    last_message = included_messages[-1]
    last_at = last_message.created_at
    last_key: tuple[date, str] | None = None
    if boundaries:
        last_boundary_index = max(boundaries)
        last_key = _episode_key(
            included_messages[last_boundary_index].created_at, tz_name
        )
    else:
        last_key = _episode_key(last_at, tz_name)

    event_key = _episode_key(event_at, tz_name)
    has_gap = (_as_utc(event_at) - _as_utc(last_at)) >= EPISODE_GAP_THRESHOLD
    if sleep_cue is not None or has_gap or event_key != last_key:
        return build_time_context_observation(
            event_at,
            tz_name=tz_name,
            previous_at=last_at,
            sleep_cue=sleep_cue,
        )
    return None

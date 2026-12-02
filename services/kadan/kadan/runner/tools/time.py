"""On-demand local clock tool for exact time, date, and timezone lookups."""

from __future__ import annotations

from typing import Any

from ..time_context import format_current_time_payload, resolve_agent_timezone
from .base import NoArguments, conversation_tool


@conversation_tool
async def get_current_time(args: NoArguments, conversation: Any) -> dict[str, str]:
    """Check the exact current local date, clock time, day of the week, and timezone.

    Only call this when exact clock time, minutes, or timezone matters (for example,
    when the user asks what time it is, how long until an event, or when scheduling
    a reminder or routine). For ordinary conversation, rely on ambient time context.
    """
    del args
    runs = getattr(conversation, "runs", None)
    services = getattr(runs, "services", None)
    run = getattr(conversation, "run", None)
    agent_key = getattr(run, "agent_key", None)
    tz_name = await resolve_agent_timezone(services, agent_key)
    return format_current_time_payload(tz_name=tz_name)


TOOLS = [get_current_time]

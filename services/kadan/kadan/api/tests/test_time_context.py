"""Unit tests for ambient episode time boundaries, get_current_time, and local compaction."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from kadan.api.config import Settings
from kadan.api.pydantic_models.agent_runs import (
    AgentRun,
    RunEvent,
    RunMessage,
    RunObservation,
)
from kadan.api.pydantic_models.dreaming import AgentDreamSettings
from kadan.api.pydantic_models.resources import Message, Resource, ResourceKind
from kadan.runner.agent_runs import AgentRuns
from kadan.runner.compaction import (
    COMPACTION_SYSTEM_PROMPT,
    IdleCompactor,
    format_message_for_compaction,
)
from kadan.runner.routine_runs import EXCLUDED_ROUTINE_TOOL_NAMES, RoutineRuns
from kadan.runner.sleep_lifecycle import SleepLifecycleManager
from kadan.runner.time_context import (
    format_current_time_payload,
    format_elapsed_gap,
    local_time_period,
    plan_episode_boundaries,
    resolve_agent_timezone,
)
from kadan.runner.tools import ALL_TOOLS, CONVERSATION_TOOLS, TIME_TOOLS_BY_NAME
from kadan.runner.tools.time import get_current_time
from kadan.runner.transcript import entry_characters

CLOCK_DIGITS_RE = re.compile(r"\b\d{1,2}:\d{2}\b")


def _msg(role: str, content: str, created_at: datetime) -> Message:
    return Message(id=uuid4(), role=role, content=content, created_at=created_at)


def _dream_settings(**overrides) -> AgentDreamSettings:
    ts = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    defaults = {
        "agent_key": "alpha",
        "enabled": False,
        "sleep_time": "23:00",
        "wake_time": "07:00",
        "timezone": None,
        "created_at": ts,
        "updated_at": ts,
    }
    defaults.update(overrides)
    return AgentDreamSettings(**defaults)


class _TimeBoundary:
    def __init__(
        self,
        instruction_file: Path,
        messages: list[Message],
        *,
        sleep_settings: AgentDreamSettings | None = None,
        compacted_summary: str | None = None,
        compacted_through_message_id=None,
        compacted_at: datetime | None = None,
    ):
        now = (
            messages[-1].created_at
            if messages
            else datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
        )
        self.client = None
        self.settings = SimpleNamespace(
            hikari_url="http://unused",
            agent_instruction_file=str(instruction_file),
        )
        self.images = SimpleNamespace(wakeup=asyncio.Event())
        self.conversation = Resource(
            id=uuid4(),
            agent_key="alpha",
            kind=ResourceKind.CONVERSATION,
            title="New chat",
            messages=messages,
            compacted_summary=compacted_summary,
            compacted_through_message_id=compacted_through_message_id,
            compacted_at=compacted_at,
            version=len(messages) or 1,
            created_at=now,
            updated_at=now,
        )
        self.dreaming = SimpleNamespace(
            get_settings=AsyncMock(return_value=sleep_settings)
        )
        self.sleep = SleepLifecycleManager(self) if sleep_settings is not None else None
        self.status = SimpleNamespace(
            state="ready", model_id="inkling-2-mini-iq4-nl", context_limit=32768
        )
        self.conversations = SimpleNamespace(all=self.list_conversations)
        self.compaction_requests: list[dict] = []
        self.controller = AgentRuns(self)

    def make_run(
        self,
        *,
        trigger_message_id=None,
        trigger_event: RunEvent | None = None,
        created_at: datetime | None = None,
    ) -> AgentRun:
        ts = created_at or datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
        return AgentRun(
            id=uuid4(),
            agent_key="alpha",
            conversation_id=self.conversation.id,
            trigger_message_id=trigger_message_id,
            trigger_event=trigger_event,
            version=1,
            created_at=ts,
            updated_at=ts,
        )

    async def list_conversations(self, key, kind):
        assert key == "alpha" and kind == ResourceKind.CONVERSATION
        return [self.conversation]

    async def resource(self, key, conversation_id):
        assert key == "alpha" and conversation_id == self.conversation.id
        return self.conversation

    async def agent(self, key):
        return SimpleNamespace(key=key, name="Alpha")

    async def agent_persona(self, key):
        return None

    async def inference_status(self):
        return self.status

    async def json_request(self, service, method, path, **kwargs):
        assert service == "Tsuchi"
        body = kwargs.get("json", {})
        if path == "/api/agent-runs" and method == "GET":
            return []
        if path == "/api/image-jobs" and method == "GET":
            return []
        if path == "/api/plugin-jobs" and method == "GET":
            return []
        if (
            path == f"/api/agents/alpha/resources/{self.conversation.id}/runs"
            and method == "GET"
        ):
            return []
        if (
            path == f"/api/agents/alpha/resources/{self.conversation.id}/compaction"
            and method == "PUT"
        ):
            self.compaction_requests.append(body)
            self.conversation = self.conversation.model_copy(
                update={
                    "compacted_summary": body["compacted_summary"],
                    "version": self.conversation.version + 1,
                }
            )
            return self.conversation.model_dump(mode="json")
        raise AssertionError(f"Unexpected {method} {path}")


@pytest.mark.parametrize(
    ("hour", "expected"),
    [
        (0, "late night"),
        (4, "late night"),
        (5, "early morning"),
        (7, "early morning"),
        (8, "morning"),
        (11, "morning"),
        (12, "afternoon"),
        (16, "afternoon"),
        (17, "evening"),
        (21, "evening"),
        (22, "late night"),
        (23, "late night"),
    ],
)
def test_local_time_period_buckets(hour, expected):
    assert local_time_period(datetime(2026, 12, 1, hour, 30, tzinfo=UTC)) == expected


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (timedelta(minutes=0), None),
        (timedelta(minutes=44), None),
        (timedelta(minutes=45), "about an hour"),
        (timedelta(minutes=74), "about an hour"),
        (timedelta(minutes=75), "about an hour and a half"),
        (timedelta(hours=2), "about 2 hours"),
        (timedelta(hours=6, minutes=10), "about 6 hours"),
        (timedelta(hours=24), "about a day"),
        (timedelta(days=3), "about 3 days"),
        (timedelta(days=8), "about a week"),
        (timedelta(days=15), "about 2 weeks"),
        (timedelta(days=32), "about a month"),
        (timedelta(days=90), "about 3 months"),
        (timedelta(days=400), "over a year"),
    ],
)
def test_format_elapsed_gap_is_coarse_and_human(delta, expected):
    result = format_elapsed_gap(delta)
    assert result == expected
    if result is not None:
        assert not CLOCK_DIGITS_RE.search(result)


def test_episode_boundaries_emit_only_on_real_transitions_and_never_stamp_clock():
    # America/New_York in December is UTC-5.
    tz_name = "America/New_York"
    m0 = _msg("user", "Hey!", datetime(2026, 12, 1, 19, 0, tzinfo=UTC))  # Tue 2:00 PM
    a0 = _msg("assistant", "Hey, what's up?", datetime(2026, 12, 1, 19, 1, tzinfo=UTC))
    m1 = _msg("user", "Working on Kadan.", datetime(2026, 12, 1, 19, 5, tzinfo=UTC))
    a1 = _msg("assistant", "Nice!", datetime(2026, 12, 1, 19, 6, tzinfo=UTC))
    # 9 hours later -> Tue Dec 1, 11:06 PM (late night)
    m2 = _msg("user", "Still awake?", datetime(2026, 12, 2, 4, 6, tzinfo=UTC))
    a2 = _msg("assistant", "Yeah.", datetime(2026, 12, 2, 4, 7, tzinfo=UTC))
    # 2 minutes later in same late night episode -> no boundary
    m3 = _msg("user", "Cool.", datetime(2026, 12, 2, 4, 9, tzinfo=UTC))

    boundaries = plan_episode_boundaries([m0, a0, m1, a1, m2, a2, m3], tz_name=tz_name)

    assert sorted(boundaries) == [0, 4]
    assert boundaries[0].name == "time_context"
    assert boundaries[0].data == {
        "day": "Tuesday",
        "date": "Dec 1, 2026",
        "period": "afternoon",
    }
    assert boundaries[4].data == {
        "day": "Tuesday",
        "date": "Dec 1, 2026",
        "period": "late night",
        "since_last_message": "about 9 hours",
    }
    # No exact digital clock strings anywhere in ambient observations.
    for obs in boundaries.values():
        assert not CLOCK_DIGITS_RE.search(json.dumps(obs.data))


def test_immediate_assistant_reply_across_period_rollover_does_not_split_turn():
    # 4:59 PM -> 5:00 PM (afternoon -> evening) in America/New_York (UTC-5).
    tz_name = "America/New_York"
    m0 = _msg("user", "Quick question", datetime(2026, 12, 1, 21, 59, tzinfo=UTC))
    a0 = _msg("assistant", "Sure, shoot.", datetime(2026, 12, 1, 22, 0, tzinfo=UTC))
    m1 = _msg("user", "How's dinner looking?", datetime(2026, 12, 1, 22, 1, tzinfo=UTC))

    boundaries = plan_episode_boundaries([m0, a0, m1], tz_name=tz_name)

    assert sorted(boundaries) == [0, 2]
    assert boundaries[0].data["period"] == "afternoon"
    assert boundaries[2].data["period"] == "evening"
    assert "since_last_message" not in boundaries[2].data


def test_context_preserves_user_text_and_kv_prefix_across_active_turns(tmp_path):
    instructions = tmp_path / "AGENT.md"
    instructions.write_text("Base instructions.")
    tz_settings = _dream_settings(enabled=False, timezone="America/New_York")

    m0 = _msg(
        "user", "Hey mi!", datetime(2026, 12, 2, 4, 30, tzinfo=UTC)
    )  # Tue 11:30 PM
    boundary = _TimeBoundary(instructions, [m0], sleep_settings=tz_settings)

    ctx1 = asyncio.run(
        boundary.controller.context(
            boundary.make_run(trigger_message_id=m0.id), limit=20000
        )
    )
    assert ctx1[0].role == "system"
    assert isinstance(ctx1[1], RunObservation)
    assert ctx1[1].name == "time_context"
    assert ctx1[1].data == {
        "day": "Tuesday",
        "date": "Dec 1, 2026",
        "period": "late night",
    }
    assert ctx1[2] == RunMessage(role="user", content="Hey mi!")

    # Turn 2 two minutes later: exact KV prefix reuse, zero new time_context!
    a0 = _msg("assistant", "Hey, what's up?", datetime(2026, 12, 2, 4, 31, tzinfo=UTC))
    m1 = _msg("user", "Just chilling.", datetime(2026, 12, 2, 4, 32, tzinfo=UTC))
    boundary.conversation = boundary.conversation.model_copy(
        update={"messages": [m0, a0, m1]}
    )
    ctx2 = asyncio.run(
        boundary.controller.context(
            boundary.make_run(trigger_message_id=m1.id), limit=20000
        )
    )
    assert ctx2[:3] == ctx1
    assert [
        item
        for item in ctx2
        if isinstance(item, RunObservation) and item.name == "time_context"
    ] == [ctx1[1]]
    assert ctx2[-1] == RunMessage(role="user", content="Just chilling.")


def test_post_compaction_boundary_computes_gap_from_compacted_anchor(tmp_path):
    instructions = tmp_path / "AGENT.md"
    instructions.write_text("Base instructions.")
    tz_settings = _dream_settings(enabled=False, timezone="America/New_York")

    old_msg = _msg("user", "See you tonight!", datetime(2026, 12, 1, 20, 0, tzinfo=UTC))
    new_msg = _msg("user", "Hey I'm back", datetime(2026, 12, 2, 4, 0, tzinfo=UTC))
    boundary = _TimeBoundary(
        instructions,
        [old_msg, new_msg],
        sleep_settings=tz_settings,
        compacted_summary="User said see you tonight on Dec 1 afternoon.",
        compacted_through_message_id=old_msg.id,
        compacted_at=datetime(2026, 12, 1, 21, 0, tzinfo=UTC),
    )

    ctx = asyncio.run(
        boundary.controller.context(
            boundary.make_run(trigger_message_id=new_msg.id), limit=20000
        )
    )
    time_obs = [
        item
        for item in ctx
        if isinstance(item, RunObservation) and item.name == "time_context"
    ]
    assert len(time_obs) == 1
    assert time_obs[0].data == {
        "day": "Tuesday",
        "date": "Dec 1, 2026",
        "period": "late night",
        "since_last_message": "about 8 hours",
    }


def test_sleep_cue_folds_into_time_context_keeping_system_prompt_frozen(
    tmp_path, monkeypatch
):
    instructions = tmp_path / "AGENT.md"
    instructions.write_text("Base instructions.")
    sleep_settings = _dream_settings(
        enabled=True,
        sleep_time="23:00",
        wake_time="07:00",
        timezone="UTC",
    )

    # First turn while wide awake at 21:00 UTC.
    m0 = _msg("user", "Hey!", datetime(2026, 12, 1, 21, 0, tzinfo=UTC))
    boundary = _TimeBoundary(instructions, [m0], sleep_settings=sleep_settings)

    class _FrozenDatetime(datetime):
        current = datetime(2026, 12, 1, 21, 0, tzinfo=UTC)

        @classmethod
        def now(cls, tz=None):
            return cls.current if tz is None else cls.current.astimezone(tz)

    monkeypatch.setattr("kadan.runner.agent_runs.datetime", _FrozenDatetime)

    ctx_awake = asyncio.run(
        boundary.controller.context(
            boundary.make_run(trigger_message_id=m0.id), limit=20000
        )
    )
    awake_system = ctx_awake[0].content

    # Second turn during drowsy window at 22:35 UTC: system prompt stays byte-identical!
    a0 = _msg("assistant", "Hey!", datetime(2026, 12, 1, 21, 1, tzinfo=UTC))
    m1 = _msg("user", "Still around?", datetime(2026, 12, 1, 22, 35, tzinfo=UTC))
    boundary.conversation = boundary.conversation.model_copy(
        update={"messages": [m0, a0, m1]}
    )
    _FrozenDatetime.current = datetime(2026, 12, 1, 22, 35, tzinfo=UTC)
    ctx_drowsy = asyncio.run(
        boundary.controller.context(
            boundary.make_run(trigger_message_id=m1.id), limit=20000
        )
    )
    assert ctx_drowsy[0].content == awake_system
    assert "Sleep wind-down context" not in ctx_drowsy[0].content
    drowsy_obs = ctx_drowsy[-2]
    assert isinstance(drowsy_obs, RunObservation)
    assert drowsy_obs.name == "time_context"
    assert drowsy_obs.data["period"] == "late night"
    assert "Sleep wind-down context" in drowsy_obs.data["sleep_context"]

    # Third turn: overnight queued message sent at 02:00 UTC, waking at 07:01 UTC.
    queued_at = datetime(2026, 12, 2, 2, 0, tzinfo=UTC)
    wake_at = datetime(2026, 12, 2, 7, 1, tzinfo=UTC)
    m2 = _msg("user", "When you wake up, let's plan the day.", queued_at)
    boundary.conversation = boundary.conversation.model_copy(
        update={"messages": [m0, a0, m1, m2]}
    )
    _FrozenDatetime.current = wake_at
    wake_run = boundary.make_run(trigger_message_id=m2.id, created_at=queued_at)
    ctx_wake = asyncio.run(boundary.controller.context(wake_run, limit=20000))
    assert ctx_wake[0].content == awake_system
    wake_obs = ctx_wake[-2]
    assert isinstance(wake_obs, RunObservation)
    assert wake_obs.name == "time_context"
    assert wake_obs.data["day"] == "Wednesday"
    assert wake_obs.data["date"] == "Dec 2, 2026"
    assert wake_obs.data["period"] == "early morning"
    assert "Morning wake-up context" in wake_obs.data["sleep_context"]


def test_event_run_receives_time_context_only_when_empty_or_shifted(tmp_path):
    instructions = tmp_path / "AGENT.md"
    instructions.write_text("Base instructions.")
    tz_settings = _dream_settings(enabled=False, timezone="America/New_York")

    # 1. Empty conversation woken by a Work event -> emits time_context before event.
    boundary = _TimeBoundary(instructions, [], sleep_settings=tz_settings)
    ev = RunEvent(
        kind="work", content=json.dumps({"thread_id": "t1", "status": "done"})
    )
    run = boundary.make_run(
        trigger_event=ev,
        created_at=datetime(2026, 12, 1, 15, 0, tzinfo=UTC),  # Tue 10:00 AM EST
    )
    ctx_empty = asyncio.run(boundary.controller.context(run, limit=20000))
    assert isinstance(ctx_empty[-2], RunObservation)
    assert ctx_empty[-2].name == "time_context"
    assert ctx_empty[-2].data == {
        "day": "Tuesday",
        "date": "Dec 1, 2026",
        "period": "morning",
    }
    assert ctx_empty[-1].name == "work_thread_event"

    # 2. Event 5 minutes after last message in same episode -> no extra tail time_context.
    m0 = _msg("user", "Run the build", datetime(2026, 12, 1, 15, 0, tzinfo=UTC))
    boundary.conversation = boundary.conversation.model_copy(update={"messages": [m0]})
    run_soon = boundary.make_run(
        trigger_event=ev,
        created_at=datetime(2026, 12, 1, 15, 5, tzinfo=UTC),
    )
    ctx_soon = asyncio.run(boundary.controller.context(run_soon, limit=20000))
    time_obs_soon = [
        item
        for item in ctx_soon
        if isinstance(item, RunObservation) and item.name == "time_context"
    ]
    assert len(time_obs_soon) == 1

    # 3. Event 3 hours later -> emits updated time_context before event.
    run_later = boundary.make_run(
        trigger_event=ev,
        created_at=datetime(2026, 12, 1, 18, 0, tzinfo=UTC),  # Tue 1:00 PM EST
    )
    ctx_later = asyncio.run(boundary.controller.context(run_later, limit=20000))
    assert isinstance(ctx_later[-2], RunObservation)
    assert ctx_later[-2].name == "time_context"
    assert ctx_later[-2].data == {
        "day": "Tuesday",
        "date": "Dec 1, 2026",
        "period": "afternoon",
        "since_last_message": "about 3 hours",
    }


def test_get_current_time_tool_payload_and_exposure():
    assert "get_current_time" in TIME_TOOLS_BY_NAME
    assert "get_current_time" in {t.name for t in CONVERSATION_TOOLS}
    assert "get_current_time" in {t.name for t in ALL_TOOLS}
    assert "get_current_time" not in EXCLUDED_ROUTINE_TOOL_NAMES

    with pytest.raises(ValidationError):
        get_current_time.args_schema.model_validate({"unexpected": True})

    fixed_utc = datetime(
        2026, 12, 2, 4, 32, 14, tzinfo=UTC
    )  # Tue Dec 1, 11:32:14 PM EST
    payload = format_current_time_payload(fixed_utc, tz_name="America/New_York")
    assert payload == {
        "tool": "get_current_time",
        "local_time": "11:32 PM",
        "local_time_24h": "23:32",
        "day": "Tuesday",
        "date": "2026-12-01",
        "date_label": "Dec 1, 2026",
        "period": "late night",
        "timezone": "America/New_York",
        "utc_offset": "-05:00",
        "local_iso": "2026-12-01T23:32:14-05:00",
    }

    # Invoke tool with an agent whose sleep settings specify America/New_York.
    sleep_settings = _dream_settings(enabled=True, timezone="America/New_York")
    services = SimpleNamespace(
        dreaming=SimpleNamespace(get_settings=AsyncMock(return_value=sleep_settings))
    )
    conversation = SimpleNamespace(
        runs=SimpleNamespace(services=services),
        run=SimpleNamespace(agent_key="alpha"),
    )
    result = asyncio.run(
        get_current_time.ainvoke(
            {}, config={"configurable": {"conversation": conversation}}
        )
    )
    assert result["tool"] == "get_current_time"
    assert result["timezone"] == "America/New_York"
    assert result["utc_offset"] in {"-05:00", "-04:00"}

    # Bound in Group Chat runs and Routine runs as well as primary chat.
    agent_runs = AgentRuns(
        SimpleNamespace(
            client=None, settings=SimpleNamespace(hikari_url="http://unused")
        )
    )
    gc_run = AgentRun(
        id=uuid4(),
        agent_key="alpha",
        conversation_id=uuid4(),
        trigger_event=RunEvent(kind="group_chat", content="{}"),
        version=1,
        created_at=fixed_utc,
        updated_at=fixed_utc,
    )
    assert "get_current_time" in {t.name for t in agent_runs.bound_tools(gc_run)}
    routine_runs = RoutineRuns(
        SimpleNamespace(
            client=None, settings=SimpleNamespace(hikari_url="http://unused")
        )
    )
    assert "get_current_time" in {t.name for t in routine_runs.bound_tools()}


def test_compaction_uses_coarse_local_time_and_date_anchoring(tmp_path):
    # 2026-12-02 04:32 UTC is Tue Dec 1, 2026 11:32 PM in America/New_York (late night).
    late_msg = _msg(
        "user", "Heading to bed soon.", datetime(2026, 12, 2, 4, 32, tzinfo=UTC)
    )
    formatted = format_message_for_compaction(late_msg, 500, tz_name="America/New_York")
    assert formatted == "[Tue Dec 1, 2026 late night] User: Heading to bed soon."
    assert "UTC" not in formatted
    assert "04:32" not in formatted
    assert "Dec 2" not in formatted

    assert "local calendar dates" in COMPACTION_SYSTEM_PROMPT
    assert "floating relative words" in COMPACTION_SYSTEM_PROMPT

    # IdleCompactor resolves the agent's timezone and passes coarse local stamps to inference.
    instructions = tmp_path / "AGENT.md"
    instructions.write_text("Base instructions.")
    tz_settings = _dream_settings(enabled=False, timezone="America/New_York")
    boundary = _TimeBoundary(instructions, [late_msg], sleep_settings=tz_settings)

    captured_prompts: list[str] = []

    class _FakeInf:
        async def complete_text(self, messages, *args, **kwargs):
            captured_prompts.append(messages[-1].content)
            return "On Dec 1 late night, user mentioned heading to bed soon."

    compactor = IdleCompactor(
        boundary, agent_keys=lambda: ["alpha"], inference=_FakeInf()
    )
    compacted = asyncio.run(
        compactor.poll_once(now=datetime(2026, 12, 2, 6, 0, tzinfo=UTC))
    )
    assert compacted == 1
    assert len(captured_prompts) == 1
    assert (
        "[Tue Dec 1, 2026 late night] User: Heading to bed soon." in captured_prompts[0]
    )
    assert "UTC" not in captured_prompts[0]


def test_resolve_agent_timezone_falls_back_cleanly(monkeypatch):
    monkeypatch.setattr(
        "kadan.runner.time_context.local_timezone_name", lambda: "Europe/Paris"
    )
    bad_settings = SimpleNamespace(timezone="Invalid/Zone")
    services = SimpleNamespace(
        dreaming=SimpleNamespace(get_settings=AsyncMock(return_value=bad_settings))
    )
    assert asyncio.run(resolve_agent_timezone(services, "alpha")) == "Europe/Paris"
    assert asyncio.run(resolve_agent_timezone(None, None)) == "Europe/Paris"


def test_tight_budget_skips_optional_time_context_without_failing(tmp_path):
    instructions = tmp_path / "AGENT.md"
    instructions.write_text("Base instructions.")
    tz_settings = _dream_settings(enabled=False, timezone="America/New_York")
    m0 = _msg("user", "Hey!", datetime(2026, 12, 1, 19, 0, tzinfo=UTC))
    boundary = _TimeBoundary(instructions, [m0], sleep_settings=tz_settings)

    full = asyncio.run(
        boundary.controller.context(
            boundary.make_run(trigger_message_id=m0.id), limit=20000
        )
    )
    tight_limit = entry_characters(full[0]) + entry_characters(full[-1]) + 10
    tight = asyncio.run(
        boundary.controller.context(
            boundary.make_run(trigger_message_id=m0.id), limit=tight_limit
        )
    )
    assert tight[0].role == "system"
    assert tight[-1] == RunMessage(role="user", content="Hey!")
    assert not any(
        isinstance(item, RunObservation) and item.name == "time_context"
        for item in tight
    )


def test_agent_md_documents_time_awareness():
    agent_md = Path(Settings(_env_file=None).agent_instruction_file).read_text()
    assert "## Time awareness" in agent_md
    assert "time_context" in agent_md
    assert "get_current_time" in agent_md
    assert "\u2014" not in agent_md
    assert "\u2013" not in agent_md

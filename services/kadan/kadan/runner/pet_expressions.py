from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any
from uuid import UUID

from ..api.pydantic_models.agent_runs import AgentRun, RunMessage
from ..api.pydantic_models.pet_expression import PetExpressionName, PetExpressionState
from ..api.services import LocalServices
from .agent_inference import AgentInference

logger = logging.getLogger(__name__)
EMOTIONS = (
    "neutral",
    "happy",
    "proud",
    "excited",
    "laughing",
    "flirty",
    "shy",
    "caring",
    "confused",
    "startled",
    "smug",
    "sad",
    "annoyed",
)
INTENSITY_TTL = {1: 2.5, 2: 7.0, 3: 15.0}
QUESTIONS = [
    {
        "key": "emotion",
        "type": "Choice",
        "instructions": "Which emotion does the assistant express in its reply? Choose neutral if none is clear.",
        "options": [{"key": emotion, "description": emotion} for emotion in EMOTIONS],
    },
    {
        "key": "intensity",
        "type": "Score",
        "instructions": "How strongly does the assistant express that emotion?",
        "levels": [
            "Neutral",
            "Brief or subtle reaction",
            "Clear mood",
            "Strong, lingering mood",
        ],
    },
]
READ_TOOLS = frozenset(
    {
        "read_conversation_history",
        "search_conversation_history",
        "read_memory",
        "list_memories",
        "read_workspace_file",
        "list_workspace_files",
        "read_primary_chat_recent",
        "read_primary_chat_history",
        "search_primary_chat_history",
        "read_persona",
        "group_chat_read_messages",
        "web_search",
        "web_fetch",
        "list_sites",
        "get_site",
        "read_site_state",
    }
)
WRITE_TOOLS = frozenset(
    {
        "create_memory",
        "update_memory",
        "forget_memory",
        "update_persona",
        "rename_self",
        "create_workspace_document",
        "save_note",
        "create_site",
        "update_site",
        "publish_site_directory",
        "rollback_site",
        "delete_site",
        "write_site_state",
    }
)


def tool_expression(tool_name: str) -> PetExpressionName | None:
    if tool_name in READ_TOOLS:
        return "reading"
    if tool_name in WRITE_TOOLS:
        return "writing"
    return None


def parse_expression(answers: list[dict[str, Any]]) -> tuple[str, int] | None:
    if len(answers) != 2:
        return None
    by_key = {
        answer["key"]: answer
        for answer in answers
        if isinstance(answer.get("key"), str)
    }
    emotion = by_key.get("emotion", {})
    score = by_key.get("intensity", {})
    state = emotion.get("value")
    value = score.get("value")
    if emotion.get("type") != "Choice" or state not in EMOTIONS or state == "neutral":
        return None
    if (
        score.get("type") != "Score"
        or type(value) not in (int, float)
        or not 0 <= value <= 3
    ):
        return None
    intensity = int(value + 0.5)
    return (state, intensity) if intensity else None


class PetExpressions:
    def __init__(self, services: LocalServices, inference: AgentInference):
        self.services = services
        self.inference = inference
        self.tasks: set[asyncio.Task[None]] = set()
        self.decisions: dict[str, asyncio.Task[None]] = {}

    def _start(self, operation: Callable[[], Awaitable[None]]) -> asyncio.Task[None]:
        task = asyncio.create_task(self._best_effort(operation))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    @staticmethod
    async def _best_effort(operation: Callable[[], Awaitable[None]]) -> None:
        try:
            async with asyncio.timeout(12):
                await operation()
        except Exception:
            logger.debug("Pet expression skipped", exc_info=True)

    def preempt(self, key: str) -> None:
        task = self.decisions.pop(key, None)
        if task is not None:
            task.cancel()

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def after_reply(self, run: AgentRun, reply: str | None) -> None:
        self.preempt(run.agent_key)
        task = self._start(partial(self._evaluate, run, reply))
        self.decisions[run.agent_key] = task

        def forget(done: asyncio.Task) -> None:
            if self.decisions.get(run.agent_key) is done:
                self.decisions.pop(run.agent_key)

        task.add_done_callback(forget)

    async def _evaluate(self, run: AgentRun, reply: str | None) -> None:
        if reply is None:
            conversation = await self.services.resource(
                run.agent_key, run.conversation_id
            )
            delivered = set(run.delivered_message_ids)
            reply = next(
                (
                    message.content
                    for message in reversed(conversation.messages)
                    if message.role == "assistant" and message.id in delivered
                ),
                "",
            )
        if not reply.strip():
            return
        persona = await self.services.agent_persona(run.agent_key)
        user = next(
            (
                entry.content
                for entry in reversed(run.transcript)
                if isinstance(entry, RunMessage) and entry.role == "user"
            ),
            "",
        )
        snippet = (persona.markdown or "")[:600] if persona else ""
        answers = await self.inference.decision_answers(
            f"Persona: {snippet}\nUser: {user[:1000]}\nAssistant: {reply[:1200]}",
            QUESTIONS,
        )
        if self.decisions.get(run.agent_key) is not asyncio.current_task():
            return
        expression = parse_expression(answers)
        if expression is None:
            return
        state, intensity = expression
        now = datetime.now(UTC)
        await self.services.routines.put_pet_expression(
            run.agent_key,
            PetExpressionState(
                state=state,
                intensity=intensity,
                source="decision",
                set_at=now,
                expires_at=now + timedelta(seconds=INTENSITY_TTL[intensity]),
                conversation_id=run.conversation_id,
            ),
            run_id=run.id,
        )

    def activity(
        self, key: str, name: str, conversation_id: UUID | None = None
    ) -> None:
        state = tool_expression(name)
        if state is None:
            return
        now = datetime.now(UTC)
        value = PetExpressionState(
            state=state,
            intensity=1,
            source="activity",
            set_at=now,
            expires_at=now + timedelta(seconds=2.5),
            conversation_id=conversation_id,
        )

        async def publish() -> None:
            await self.services.routines.put_pet_expression(key, value)

        self._start(publish)

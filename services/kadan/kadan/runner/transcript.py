"""Project saved actions, observations and authored turns onto the model protocol."""

import json
from collections.abc import Mapping
from uuid import UUID

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from ..api.config import ServiceError
from ..api.pydantic_models.agent_runs import (
    MigratedMarker,
    RunCall,
    RunMessage,
    RunObservation,
    RunResult,
    TranscriptEntry,
    UnrecoveredRecord,
)
from ..api.pydantic_models.routines import (
    RoutineCallEntry,
    RoutineMessageEntry,
    RoutineObservationEntry,
    RoutineResultEntry,
    RoutineTranscriptEntry,
)
from .chat_images import user_message_content


def entry_characters(item: TranscriptEntry | RoutineTranscriptEntry) -> int:
    if isinstance(item, (RunMessage, RoutineMessageEntry)) and not item.attachment_ids:
        return len(item.content)
    if isinstance(item, (MigratedMarker, UnrecoveredRecord)):
        return 0
    # Allow for the call and result headers when projecting a structured observation.
    return len(item.model_dump_json()) + 96


def transcript_messages(
    transcript: list[TranscriptEntry] | list[RoutineTranscriptEntry],
    *,
    image_data_urls: Mapping[UUID, str] | None = None,
) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    pending: RunCall | RoutineCallEntry | None = None
    deferred_events: list[tuple[int, RoutineObservationEntry]] = []

    def _emit_observation(idx: int, name: str, data: object) -> None:
        call_id = f"observation_{idx}"
        messages.extend(
            (
                AIMessage(
                    content="", tool_calls=[{"name": name, "args": {}, "id": call_id}]
                ),
                ToolMessage(
                    content=json.dumps(data, ensure_ascii=False),
                    name=name,
                    tool_call_id=call_id,
                ),
            )
        )

    for index, item in enumerate(transcript):
        if isinstance(item, (MigratedMarker, UnrecoveredRecord)):
            continue
        if isinstance(item, (RunResult, RoutineResultEntry)):
            if pending is None or pending.call_id != item.call_id:
                raise ServiceError("The saved tool result has no matching action.", 422)
            messages.append(
                ToolMessage(
                    content=json.dumps(item.data, ensure_ascii=False),
                    name=pending.command.tool,
                    tool_call_id=item.call_id,
                )
            )
            pending = None
            for ev_index, ev_item in deferred_events:
                _emit_observation(ev_index, ev_item.name, ev_item.data)
            deferred_events.clear()
            continue
        if pending is not None:
            if isinstance(item, RoutineObservationEntry) and item.role == "event":
                deferred_events.append((index, item))
                continue
            raise ServiceError("A saved action is missing its result.", 422)
        if isinstance(item, (RunMessage, RoutineMessageEntry)):
            author = {
                "user": HumanMessage,
                "assistant": AIMessage,
                "system": SystemMessage,
            }
            content = (
                user_message_content(item.content, item.attachment_ids, image_data_urls)
                if item.role == "user"
                else item.content
            )
            messages.append(author[item.role](content=content))
            if not item.attachment_ids:
                continue
            name = "message_attachments"
            data = {"attachment_ids": [str(asset) for asset in item.attachment_ids]}
        elif isinstance(item, (RunCall, RoutineCallEntry)):
            pending = item
            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": item.command.tool,
                            "args": item.command.arguments,
                            "id": item.call_id,
                        }
                    ],
                )
            )
            continue
        else:
            assert isinstance(item, (RunObservation, RoutineObservationEntry))
            name, data = item.name, item.data
        # The runner obtained this information on the agent's behalf. An atomic
        # call/result pair also represents a failed validation without retaining
        # the rejected arguments.
        _emit_observation(index, name, data)
    return messages

"""Tools that act on the conversation: visible messages, images and the run."""

from typing import Protocol
from uuid import UUID

from pydantic import Field

from .base import Arguments, NoArguments, conversation_tool


class SendMessageArguments(Arguments):
    content: str = Field(
        min_length=1,
        max_length=16000,
        pattern=r"\S",
        description="Text to show the user.",
    )
    image_job_id: UUID | None = Field(
        default=None,
        description="A completed image job to deliver with the message. Only "
        "deliver images whose completion event you received.",
    )
    plugin_job_id: UUID | None = Field(
        default=None,
        description="A completed built-in plugin job (such as an image or 3D asset) "
        "to deliver with the message. Only deliver jobs whose completion event you received.",
    )
    end_run: bool = Field(
        strict=True,
        description="True when this message completes the immediate work; the run "
        "ends without another inference call. False only when you need another "
        "tool now.",
    )


class GenerateImageArguments(Arguments):
    prompt: str = Field(
        min_length=1,
        max_length=8000,
        pattern=r"\S",
        description="Subject, composition and style of the image.",
    )


class TaskStatusArguments(Arguments):
    offset: int = Field(
        default=0, ge=0, description="Use next_offset to read older work."
    )


class Conversation(Protocol):
    """The run a conversation tool acts on; `AgentRuns` provides it."""

    async def send_message(self, args: SendMessageArguments) -> dict: ...

    async def generate_image(self, args: GenerateImageArguments) -> dict: ...

    async def read_task_status(self, offset: int) -> dict: ...

    async def finish(self) -> None: ...


@conversation_tool
async def send_message(args: SendMessageArguments, conversation: Conversation) -> dict:
    """Deliver a message with an attached completed image or send a mid-run update.

    Ordinary replies should be written directly as plain assistant text (which
    is delivered automatically); only call `send_message` to deliver a
    completed `image_job_id` or to send an update before calling another tool.
    """
    return await conversation.send_message(args)


@conversation_tool
async def generate_image(
    args: GenerateImageArguments, conversation: Conversation
) -> dict:
    """Save a background image job and end this run immediately.

    Submission is not delivery; a completion or failure event wakes you later.
    Do not submit the same request again while its job is pending.
    """
    return await conversation.generate_image(args)


@conversation_tool
async def finish(args: NoArguments, conversation: Conversation) -> None:
    """End this run without sending text.

    Pending image jobs continue and their events will wake you.
    """
    await conversation.finish()


@conversation_tool
async def read_task_status(
    args: TaskStatusArguments, conversation: Conversation
) -> dict:
    """Check recorded image work in this conversation before reporting its status or resubmitting it."""
    return await conversation.read_task_status(args.offset)


CORE_TOOLS = [
    send_message,
    finish,
]

IMAGE_PLUGIN_TOOLS = [
    generate_image,
    read_task_status,
]

TOOLS = [
    *CORE_TOOLS,
    *IMAGE_PLUGIN_TOOLS,
]

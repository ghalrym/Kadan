"""Hikari chat with structured tool calls and streamed assistant replies."""

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Literal

import httpx
from kadan_tracing import traced
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, ValidationError, field_validator

from ..api.config import ServiceError
from ..api.pydantic_models.agent_runs import RunCall, ToolCommand

MAX_COMMAND_CHARACTERS = 48000
# Output caps sent to Hikari: reasoning is closed after its budget, and the reply
# budget estimates three characters per token; some valid-size commands may not fit.
REASONING_TOKENS = 16384
REPLY_TOKENS = MAX_COMMAND_CHARACTERS // 3
MAX_EVENT_CHARACTERS = 300000
INFERENCE_TIMEOUT = httpx.Timeout(None, connect=3)
logger = logging.getLogger(__name__)

WeightVariant = Literal["base", "abliterated"]
TaskClass = Literal["persona_chat", "harness"]
AdapterSlotMode = Literal["off", "active", "candidate"]
AdapterDomain = Literal["chat", "harness"]
TASK_CLASS_WEIGHT_VARIANTS: dict[TaskClass, WeightVariant] = {
    "persona_chat": "abliterated",
    "harness": "base",
}


def _apply_adapter_routing_payload(
    payload: dict[str, Any],
    *,
    task_class: TaskClass | None = None,
    adapter_slot: AdapterSlotMode | None = None,
    web_search_mode: bool = False,
    cognitive_adapter_id: str | None = None,
    cognitive_adapter_path: str | None = None,
    domain_adapter_id: str | None = None,
    domain_adapter_path: str | None = None,
    adapter_domain: AdapterDomain | None = None,
) -> None:
    """Attach optional adapter routing fields; web_search_mode forces clean base + adapter_slot='off'."""
    if web_search_mode:
        payload["weight_variant"] = "base"
        payload["web_search_mode"] = True
        payload["adapter_slot"] = "off"
        return
    if task_class is not None:
        payload["task_class"] = task_class
    if adapter_slot is not None:
        payload["adapter_slot"] = adapter_slot
    if adapter_slot == "off":
        return
    if cognitive_adapter_id is not None:
        payload["cognitive_adapter_id"] = cognitive_adapter_id
    if cognitive_adapter_path is not None:
        payload["cognitive_adapter_path"] = cognitive_adapter_path
    if domain_adapter_id is not None:
        payload["domain_adapter_id"] = domain_adapter_id
    if domain_adapter_path is not None:
        payload["domain_adapter_path"] = domain_adapter_path
    if adapter_domain is not None:
        payload["adapter_domain"] = adapter_domain


def resolve_task_weight_variant(
    *,
    task_class: TaskClass | None = None,
    weight_variant: WeightVariant | None = None,
) -> WeightVariant | None:
    """Resolve an optional task class and explicit weight variant into one Hikari variant."""
    mapped = TASK_CLASS_WEIGHT_VARIANTS[task_class] if task_class is not None else None
    if weight_variant is not None and mapped is not None and weight_variant != mapped:
        raise ValueError(
            f"task_class={task_class!r} conflicts with weight_variant={weight_variant!r}"
        )
    return weight_variant if weight_variant is not None else mapped


def unique_fields(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON field")
        value[key] = item
    return value


def tool_characters(tools: Sequence[BaseTool]) -> int:
    """Characters the bound tool definitions add to the prompt budget."""
    serialized = json.dumps(
        [convert_to_openai_tool(tool) for tool in tools],
        separators=(",", ":"),
        sort_keys=True,
    )
    return len(serialized)


def parse_call(value: dict, index: int) -> dict:
    """Hikari emits one complete call per indexed delta after decoding its arguments."""
    try:
        if (
            value["type"] != "function"
            or type(value["index"]) is not int
            or value["index"] != index
            or not isinstance(value["id"], str)
            or not value["id"]
        ):
            raise ValueError("Invalid tool call identity")
        function = value["function"]
        arguments = json.loads(function["arguments"], object_pairs_hook=unique_fields)
        command = ToolCommand(tool=function["name"], arguments=arguments)
        return {"name": command.tool, "args": command.arguments, "id": value["id"]}
    except (KeyError, TypeError, ValueError) as error:
        raise ServiceError(
            "The agent returned an invalid tool command.", 502, "invalid_command"
        ) from error


async def stream_data(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    data: list[str] = []
    size = 0
    async for line in lines:
        if line == "":
            if data:
                yield "\n".join(data)
            data, size = [], 0
        elif line.startswith("data:"):
            value = line[5:].removeprefix(" ")
            size += len(value)
            if size > MAX_EVENT_CHARACTERS:
                raise ServiceError(
                    "Hikari returned an oversized event.", 502, "invalid_stream"
                )
            data.append(value)
    # An unterminated SSE frame is incomplete and must never execute a command.


class HikariChatModel(BaseChatModel):
    """Hikari's structured chat completions API with streamed tool calls."""

    client: httpx.AsyncClient = Field(exclude=True)
    hikari_url: str
    model_id: str | None = None
    weight_variant: WeightVariant | None = None
    task_class: TaskClass | None = None
    adapter_slot: AdapterSlotMode | None = None
    web_search_mode: bool = False
    cognitive_adapter_id: str | None = None
    cognitive_adapter_path: str | None = None
    domain_adapter_id: str | None = None
    domain_adapter_path: str | None = None
    adapter_domain: AdapterDomain | None = None
    conversation_key: str | None = None
    reuse_prefix: bool = True
    priority: Literal["interactive", "background"] = "interactive"
    max_tokens: int | None = Field(default=None, ge=1, strict=True)
    reasoning_tokens: int | None = Field(default=None, ge=1, strict=True)
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=0, strict=True)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    repetition_penalty: float | None = Field(
        default=None, ge=1.0, le=2.0, allow_inf_nan=False
    )
    presence_penalty: float | None = Field(
        default=None, ge=-2.0, le=2.0, allow_inf_nan=False
    )
    dry_multiplier: float | None = Field(
        default=None, ge=0.0, le=4.0, allow_inf_nan=False
    )
    dry_base: float | None = Field(default=None, gt=1.0, le=4.0, allow_inf_nan=False)
    dry_allowed_length: int | None = Field(default=None, ge=1, le=32, strict=True)
    dry_penalty_last_n: int | None = Field(default=None, ge=0, le=65536, strict=True)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    on_text_delta: Callable[[str], Awaitable[None]] | None = Field(
        default=None, exclude=True
    )
    on_stream_open: Callable[[], Awaitable[None]] | None = Field(
        default=None, exclude=True
    )

    @field_validator(
        "temperature",
        "top_p",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "dry_multiplier",
        "dry_base",
        mode="before",
    )
    @classmethod
    def _reject_bool_sampling_floats(cls, value):
        if isinstance(value, bool):
            # Pydantic turns ValueError into a field validation error.
            raise ValueError("Sampling parameters must be numbers, not booleans")  # noqa: TRY004
        return value

    @property
    def _llm_type(self) -> str:
        return "hikari"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return super().bind(
            tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs
        )

    @staticmethod
    def _wire_messages(messages: list[BaseMessage]) -> list[dict]:
        wire = []
        for message in messages:
            if isinstance(message.content, list) and any(
                not isinstance(part, dict)
                or part.get("type") not in {"text", "image_url"}
                for part in message.content
            ):
                raise TypeError("Hikari expects ordered text and image content parts")
            if isinstance(message, ToolMessage):
                wire.append(
                    {
                        "role": "tool",
                        "content": message.content,
                        "tool_call_id": message.tool_call_id,
                        **({"name": message.name} if message.name else {}),
                    }
                )
            elif isinstance(message, AIMessage):
                if message.invalid_tool_calls:
                    raise ValueError("Hikari cannot replay invalid tool calls")
                row: dict[str, Any] = {"role": "assistant", "content": message.content}
                if message.tool_calls:
                    row["tool_calls"] = [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": call["args"],
                            },
                        }
                        for call in message.tool_calls
                    ]
                wire.append(row)
            elif isinstance(message, SystemMessage):
                wire.append({"role": "system", "content": message.content})
            elif isinstance(message, HumanMessage):
                wire.append({"role": "user", "content": message.content})
            else:
                raise TypeError(
                    "Hikari accepts system, user, assistant and tool messages"
                )
        return wire

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError(
            "HikariChatModel supports asynchronous inference only"
        )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.pop("tools", [])
        if stop is not None or kwargs:
            raise ValueError("Hikari does not support stop sequences or model options")
        content: list[str] = []
        calls: list[dict] = []
        length = 0
        finished = False
        done = False
        payload: dict[str, Any] = {
            "messages": self._wire_messages(messages),
            "tools": list(tools),
            "max_tokens": (
                self.max_tokens
                if self.max_tokens is not None
                else REASONING_TOKENS + REPLY_TOKENS
            ),
            "reasoning_tokens": (
                self.reasoning_tokens
                if self.reasoning_tokens is not None
                else REASONING_TOKENS
            ),
            "stream": True,
            "priority": self.priority,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.top_k is not None:
            payload["top_k"] = self.top_k
        if self.min_p is not None:
            payload["min_p"] = self.min_p
        if self.repetition_penalty is not None:
            payload["repetition_penalty"] = self.repetition_penalty
        if self.presence_penalty is not None:
            payload["presence_penalty"] = self.presence_penalty
        if self.dry_multiplier is not None:
            payload["dry_multiplier"] = self.dry_multiplier
        if self.dry_base is not None:
            payload["dry_base"] = self.dry_base
        if self.dry_allowed_length is not None:
            payload["dry_allowed_length"] = self.dry_allowed_length
        if self.dry_penalty_last_n is not None:
            payload["dry_penalty_last_n"] = self.dry_penalty_last_n
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.reuse_prefix and self.conversation_key:
            payload["conversation_id"] = self.conversation_key
        else:
            payload["reuse_prefix"] = False
        if self.model_id is not None:
            payload["model"] = self.model_id
        if self.weight_variant is not None:
            payload["weight_variant"] = self.weight_variant
        _apply_adapter_routing_payload(
            payload,
            task_class=self.task_class,
            adapter_slot=self.adapter_slot,
            web_search_mode=self.web_search_mode,
            cognitive_adapter_id=self.cognitive_adapter_id,
            cognitive_adapter_path=self.cognitive_adapter_path,
            domain_adapter_id=self.domain_adapter_id,
            domain_adapter_path=self.domain_adapter_path,
            adapter_domain=self.adapter_domain,
        )
        try:
            async with self.client.stream(
                "POST",
                self.hikari_url + "/v1/chat/completions",
                json=payload,
                timeout=INFERENCE_TIMEOUT,
            ) as response:
                if not response.is_success:
                    raise ServiceError(
                        f"Hikari returned HTTP {response.status_code}.",
                        response.status_code,
                        "inference_error",
                    )
                if not response.headers.get("content-type", "").startswith(
                    "text/event-stream"
                ):
                    raise ServiceError(
                        "Hikari did not return a chat stream.", 502, "invalid_stream"
                    )
                if self.on_stream_open is not None:
                    await self.on_stream_open()
                async for data in stream_data(response.aiter_lines()):
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        chunk = json.loads(data, object_pairs_hook=unique_fields)
                        if not isinstance(chunk, dict) or "error" in chunk:
                            raise ValueError("Invalid or failed inference event")
                        choices = chunk["choices"]
                        if not isinstance(choices, list) or len(choices) != 1:
                            raise ValueError("Expected one choice")
                        choice = choices[0]
                        delta = choice["delta"]
                        if not isinstance(delta, dict) or set(delta) - {
                            "role",
                            "content",
                            "reasoning_content",
                            "tool_calls",
                        }:
                            raise ValueError("Expected text delta")
                        text = delta.get("content", "")
                        reason = choice.get("finish_reason")
                        if not isinstance(text, str) or finished:
                            raise ValueError("Invalid or post-terminal delta")
                        if "tool_calls" in delta:
                            raw_calls = delta["tool_calls"]
                            if not isinstance(raw_calls, list) or not raw_calls:
                                raise ValueError("Empty tool call delta")
                            for raw_call in raw_calls:
                                length += len(json.dumps(raw_call, ensure_ascii=False))
                                calls.append(parse_call(raw_call, len(calls)))
                        if reason in {"stop", "tool_calls"} and bool(calls) != (
                            reason == "tool_calls"
                        ):
                            raise ValueError("Tool calls do not match terminal reason")
                        if reason not in (None, "stop", "length", "tool_calls"):
                            raise ValueError("Incomplete inference")
                    except (ValueError, KeyError, TypeError) as error:
                        raise ServiceError(
                            "Hikari returned an invalid or incomplete agent response.",
                            502,
                            "invalid_stream",
                        ) from error
                    if reason == "length":
                        raise ServiceError(
                            "Hikari reached the model's output limit before completing the agent response.",
                            502,
                            "response_limit",
                        )
                    length += len(text)
                    if length > MAX_COMMAND_CHARACTERS:
                        raise ServiceError(
                            "The agent command exceeded its size limit.",
                            502,
                            "command_too_large",
                        )
                    content.append(text)
                    if text and not calls and self.on_text_delta is not None:
                        await self.on_text_delta(text)
                    finished = reason in ("stop", "tool_calls")
            if not done or not finished:
                raise ServiceError(
                    "Hikari disconnected before completing the command.",
                    502,
                    "incomplete_stream",
                )
        except httpx.RequestError as error:
            raise ServiceError(
                "Hikari disconnected during the agent run.",
                503,
                "inference_unavailable",
            ) from error
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content="".join(content), tool_calls=calls)
                )
            ]
        )


class AgentInference:
    def __init__(self, client: httpx.AsyncClient, hikari_url: str):
        self.client = client
        self.hikari_url = hikari_url

    @traced("kadan.agent_inference.call_step")
    async def call_step(
        self,
        messages: list[BaseMessage],
        model_id: str | None,
        conversation_key: str,
        tools: Sequence[BaseTool],
        *,
        priority: Literal["interactive", "background"] = "interactive",
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        dry_multiplier: float | None = None,
        dry_base: float | None = None,
        dry_allowed_length: int | None = None,
        dry_penalty_last_n: int | None = None,
        seed: int | None = None,
        weight_variant: WeightVariant | None = None,
        task_class: TaskClass | None = None,
        adapter_slot: AdapterSlotMode | None = None,
        web_search_mode: bool = False,
        cognitive_adapter_id: str | None = None,
        cognitive_adapter_path: str | None = None,
        domain_adapter_id: str | None = None,
        domain_adapter_path: str | None = None,
        adapter_domain: AdapterDomain | None = None,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_stream_open: Callable[[], Awaitable[None]] | None = None,
    ) -> tuple[RunCall | None, str]:
        resolved_variant = (
            "base"
            if web_search_mode
            else resolve_task_weight_variant(
                task_class=task_class, weight_variant=weight_variant
            )
        )
        model = HikariChatModel(
            client=self.client,
            hikari_url=self.hikari_url,
            model_id=model_id,
            weight_variant=resolved_variant,
            task_class=task_class,
            adapter_slot=adapter_slot,
            web_search_mode=web_search_mode,
            cognitive_adapter_id=cognitive_adapter_id,
            cognitive_adapter_path=cognitive_adapter_path,
            domain_adapter_id=domain_adapter_id,
            domain_adapter_path=domain_adapter_path,
            adapter_domain=adapter_domain,
            conversation_key=conversation_key,
            priority=priority,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n,
            seed=seed,
            on_text_delta=on_text_delta,
            on_stream_open=on_stream_open,
        ).bind_tools(tools)
        response = await model.ainvoke(messages)
        plain_text = response.content if isinstance(response.content, str) else ""
        if not response.tool_calls:
            return None, plain_text
        if len(response.tool_calls) != 1:
            raise ServiceError(
                "The agent requested multiple actions in a single step.",
                502,
                "invalid_command",
            )
        call = response.tool_calls[0]
        try:
            return (
                RunCall(
                    call_id=call["id"],
                    command=ToolCommand(tool=call["name"], arguments=call["args"]),
                ),
                plain_text,
            )
        except ValidationError as error:
            raise ServiceError(
                "The agent returned an invalid tool command.", 502, "invalid_command"
            ) from error

    @traced("kadan.agent_inference.call")
    async def call(
        self,
        messages: list[BaseMessage],
        model_id: str | None,
        conversation_key: str,
        tools: Sequence[BaseTool],
        *,
        priority: Literal["interactive", "background"] = "interactive",
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        dry_multiplier: float | None = None,
        dry_base: float | None = None,
        dry_allowed_length: int | None = None,
        dry_penalty_last_n: int | None = None,
        seed: int | None = None,
        weight_variant: WeightVariant | None = None,
        task_class: TaskClass | None = None,
        adapter_slot: AdapterSlotMode | None = None,
        web_search_mode: bool = False,
        cognitive_adapter_id: str | None = None,
        cognitive_adapter_path: str | None = None,
        domain_adapter_id: str | None = None,
        domain_adapter_path: str | None = None,
        adapter_domain: AdapterDomain | None = None,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_stream_open: Callable[[], Awaitable[None]] | None = None,
    ) -> RunCall:
        call, plain_text = await self.call_step(
            messages,
            model_id,
            conversation_key,
            tools,
            priority=priority,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n,
            seed=seed,
            weight_variant=weight_variant,
            task_class=task_class,
            adapter_slot=adapter_slot,
            web_search_mode=web_search_mode,
            cognitive_adapter_id=cognitive_adapter_id,
            cognitive_adapter_path=cognitive_adapter_path,
            domain_adapter_id=domain_adapter_id,
            domain_adapter_path=domain_adapter_path,
            adapter_domain=adapter_domain,
            on_text_delta=on_text_delta,
            on_stream_open=on_stream_open,
        )
        if call is not None:
            return call
        if plain_text.strip() and any(tool.name == "send_message" for tool in tools):
            return RunCall(
                command=ToolCommand(
                    tool="send_message",
                    arguments={"content": plain_text, "end_run": True},
                )
            )
        # Not responding is allowed: an empty reply or unbound plain reply ends the run.
        logger.info("Agent reply had no tool call: %r", plain_text[:2000])
        return RunCall(command=ToolCommand(tool="finish"))

    @traced("kadan.agent_inference.complete_text")
    async def complete_text(
        self,
        messages: list[BaseMessage],
        model_id: str | None,
        conversation_key: str | None = None,
        *,
        priority: Literal["interactive", "background"] = "background",
        reuse_prefix: bool = True,
        max_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        dry_multiplier: float | None = None,
        dry_base: float | None = None,
        dry_allowed_length: int | None = None,
        dry_penalty_last_n: int | None = None,
        seed: int | None = None,
        weight_variant: WeightVariant | None = None,
        task_class: TaskClass | None = None,
        adapter_slot: AdapterSlotMode | None = None,
        web_search_mode: bool = False,
        cognitive_adapter_id: str | None = None,
        cognitive_adapter_path: str | None = None,
        domain_adapter_id: str | None = None,
        domain_adapter_path: str | None = None,
        adapter_domain: AdapterDomain | None = None,
    ) -> str:
        resolved_variant = (
            "base"
            if web_search_mode
            else resolve_task_weight_variant(
                task_class=task_class, weight_variant=weight_variant
            )
        )
        model = HikariChatModel(
            client=self.client,
            hikari_url=self.hikari_url,
            model_id=model_id,
            weight_variant=resolved_variant,
            task_class=task_class,
            adapter_slot=adapter_slot,
            web_search_mode=web_search_mode,
            cognitive_adapter_id=cognitive_adapter_id,
            cognitive_adapter_path=cognitive_adapter_path,
            domain_adapter_id=domain_adapter_id,
            domain_adapter_path=domain_adapter_path,
            adapter_domain=adapter_domain,
            conversation_key=conversation_key,
            reuse_prefix=reuse_prefix,
            priority=priority,
            max_tokens=max_tokens,
            reasoning_tokens=reasoning_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n,
            seed=seed,
        )
        response = await model.ainvoke(messages)
        text = response.content.strip() if isinstance(response.content, str) else ""
        if not text:
            raise ServiceError(
                "Hikari returned an empty completion.", 502, "empty_summary"
            )
        return text

    @traced("kadan.agent_inference.evaluate_decisions")
    async def evaluate_decisions(
        self,
        state: str,
        questions: Sequence[dict[str, Any]],
        *,
        weight_variant: WeightVariant | None = None,
        task_class: TaskClass | None = None,
        adapter_slot: AdapterSlotMode | None = None,
        web_search_mode: bool = False,
        cognitive_adapter_id: str | None = None,
        cognitive_adapter_path: str | None = None,
        domain_adapter_id: str | None = None,
        domain_adapter_path: str | None = None,
        adapter_domain: AdapterDomain | None = None,
    ) -> dict[str, float]:
        """Evaluate Noul (yes/no probability) questions via Hikari Decisions."""
        answers = await self.decision_answers(
            state,
            questions,
            weight_variant=weight_variant,
            task_class=task_class,
            adapter_slot=adapter_slot,
            web_search_mode=web_search_mode,
            cognitive_adapter_id=cognitive_adapter_id,
            cognitive_adapter_path=cognitive_adapter_path,
            domain_adapter_id=domain_adapter_id,
            domain_adapter_path=domain_adapter_path,
            adapter_domain=adapter_domain,
        )
        try:
            return {
                answer["key"]: max(0.0, min(1.0, float(answer["value"])))
                for answer in answers
            }
        except (ValueError, KeyError, TypeError) as error:
            raise ServiceError(
                "Hikari returned an invalid decisions response.",
                502,
                "invalid_response",
            ) from error

    async def decision_answers(
        self,
        state: str,
        questions: Sequence[dict[str, Any]],
        *,
        weight_variant: WeightVariant | None = None,
        task_class: TaskClass | None = None,
        adapter_slot: AdapterSlotMode | None = None,
        web_search_mode: bool = False,
        cognitive_adapter_id: str | None = None,
        cognitive_adapter_path: str | None = None,
        domain_adapter_id: str | None = None,
        domain_adapter_path: str | None = None,
        adapter_domain: AdapterDomain | None = None,
    ) -> list[dict[str, Any]]:
        cleaned_state = state.strip()
        if not cleaned_state or not questions:
            return []
        resolved_variant = (
            "base"
            if web_search_mode
            else resolve_task_weight_variant(
                task_class=task_class, weight_variant=weight_variant
            )
        )
        payload_questions = [dict(q) for q in questions]
        # Hikari /v1/decisions enforces state <= 8000 chars and total JSON <= 16000 chars.
        trimmed_state = cleaned_state[:7500]
        body: dict[str, Any] = {
            "state": trimmed_state,
            "questions": payload_questions,
        }
        if resolved_variant is not None:
            body["weight_variant"] = resolved_variant
        _apply_adapter_routing_payload(
            body,
            task_class=task_class,
            adapter_slot=adapter_slot,
            web_search_mode=web_search_mode,
            cognitive_adapter_id=cognitive_adapter_id,
            cognitive_adapter_path=cognitive_adapter_path,
            domain_adapter_id=domain_adapter_id,
            domain_adapter_path=domain_adapter_path,
            adapter_domain=adapter_domain,
        )
        serialized_len = len(json.dumps(body, ensure_ascii=False))
        if serialized_len > 15800:
            overflow = serialized_len - 15800
            trimmed_state = trimmed_state[
                : max(100, len(trimmed_state) - overflow - 64)
            ].rstrip()
            body["state"] = trimmed_state
        try:
            response = await self.client.post(
                self.hikari_url + "/v1/decisions",
                json=body,
                timeout=INFERENCE_TIMEOUT,
            )
        except httpx.RequestError as error:
            raise ServiceError(
                "Hikari disconnected during decision evaluation.",
                503,
                "inference_unavailable",
            ) from error
        if not response.is_success:
            raise ServiceError(
                f"Hikari decisions returned HTTP {response.status_code}.",
                response.status_code,
                "decision_error",
            )
        try:
            data = response.json()
            answers = data["answers"]
            if not isinstance(answers, list) or not all(
                isinstance(answer, dict) for answer in answers
            ):
                raise ValueError("Expected a list of decision answers")
            return answers
        except (ValueError, KeyError, TypeError) as error:
            raise ServiceError(
                "Hikari returned an invalid decisions response.",
                502,
                "invalid_response",
            ) from error

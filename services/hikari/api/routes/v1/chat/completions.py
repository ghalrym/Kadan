import hashlib
import json
import time
from typing import Literal
from uuid import uuid4

import anyio
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.pydantic_models.chat import ChatMessage, ChatTool
from api.pydantic_models.inference_task import (
    AdapterSlotMode,
    AdapterTaskClass,
    LlmModel,
    PersonalAdapterDomain,
    ReasoningEffort,
    WeightVariant,
    inkling_model_variant,
    normalize_reasoning_effort,
    validate_and_normalize_adapter_routing,
    validate_qwen4_gating,
)
from api.services.inference import inference
from api.services.inference_errors import InferenceFailure
from api.services.inference_http import infer

router = APIRouter(prefix="/v1/chat/completions", tags=["Chat"])


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    messages: list[ChatMessage] = Field(min_length=1)
    tools: list[ChatTool] | None = Field(default=None, max_length=256)
    model: LlmModel | None = None
    weight_variant: WeightVariant | None = Field(
        default=None,
        description="Optional local Inkling 2 Mini weight variant ('base' or 'abliterated') hot-swapped in place without reloading the language worker; omitted uses the configured default.",
    )
    task_class: AdapterTaskClass | None = Field(
        default=None,
        description="Optional adapter routing class ('persona_chat', 'harness', 'web_search', 'judge_eval').",
    )
    adapter_slot: AdapterSlotMode | None = Field(
        default=None,
        description="Optional GPU adapter slot mode ('off', 'active', 'candidate').",
    )
    cognitive_adapter_id: str | None = Field(default=None, max_length=128)
    cognitive_adapter_path: str | None = Field(default=None, max_length=1024)
    domain_adapter_id: str | None = Field(default=None, max_length=128)
    domain_adapter_path: str | None = Field(default=None, max_length=1024)
    domain_adapter_domain: PersonalAdapterDomain | None = Field(default=None)
    web_search_mode: bool = Field(
        default=False,
        description="When true, forces clean 'base' weights with all adapters bypassed.",
    )
    stream: bool = False
    include_reasoning: bool = Field(
        default=False,
        description="Stream and return Inkling 2 Mini reasoning_content separately from visible assistant text.",
    )
    conversation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Client-owned opaque conversation ID; omitted IDs never retain prefix state.",
    )
    reuse_prefix: bool = Field(
        default=True, description="Disable to compare against full prefill."
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description="Cap on generated tokens, including reasoning. Omit to allow the remaining context.",
    )
    reasoning_tokens: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description="Reasoning is closed after this many tokens so the reply keeps its share of max_tokens.",
    )
    reasoning_effort: ReasoningEffort | None = None
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        description="Sampling temperature in [0, 2]; omitted or 0 uses greedy decoding.",
    )
    top_p: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Nucleus sampling cumulative probability cutoff in (0, 1].",
    )
    top_k: int | None = Field(
        default=None,
        ge=0,
        strict=True,
        description="Optional top-k candidate cap (0 disables top-k).",
    )
    min_p: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Minimum probability threshold relative to the top token in [0, 1].",
    )
    repetition_penalty: float | None = Field(
        default=None,
        ge=1.0,
        le=2.0,
        allow_inf_nan=False,
        description="Multiplicative penalty for tokens seen in the recent penalty window in [1, 2].",
    )
    presence_penalty: float | None = Field(
        default=None,
        ge=-2.0,
        le=2.0,
        allow_inf_nan=False,
        description="Additive logit penalty for tokens seen in the recent penalty window in [-2, 2].",
    )
    dry_multiplier: float | None = Field(
        default=None,
        ge=0.0,
        le=4.0,
        allow_inf_nan=False,
        description="DRY n-gram repetition penalty multiplier in [0, 4]; 0 disables DRY.",
    )
    dry_base: float | None = Field(
        default=None,
        gt=1.0,
        le=4.0,
        allow_inf_nan=False,
        description="Exponential growth base for DRY n-gram penalties in (1, 4].",
    )
    dry_allowed_length: int | None = Field(
        default=None,
        ge=1,
        le=32,
        strict=True,
        description="Minimum matched n-gram length in [1, 32] before DRY penalizes the next token.",
    )
    dry_penalty_last_n: int | None = Field(
        default=None,
        ge=0,
        le=65536,
        strict=True,
        description="Recent token window for DRY matching in [0, 65536]; 0 uses the full retained history.",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2**63 - 1,
        strict=True,
        description="Optional RNG seed for reproducible stochastic sampling.",
    )
    priority: Literal["interactive", "background"] = Field(
        default="interactive",
        description="Interactive turns run ahead of queued background turns between requests.",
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
    def reject_bool_sampling_floats(cls, value):
        if isinstance(value, bool):
            raise ValueError("Sampling parameters must be numbers, not booleans")
        return value

    @model_validator(mode="after")
    def validate_weight_variant(self):
        validate_qwen4_gating(
            self.model,
            weight_variant=self.weight_variant,
            adapter_slot=self.adapter_slot,
            cognitive_adapter_id=self.cognitive_adapter_id,
            cognitive_adapter_path=self.cognitive_adapter_path,
            domain_adapter_id=self.domain_adapter_id,
            domain_adapter_path=self.domain_adapter_path,
            domain_adapter_domain=self.domain_adapter_domain,
            web_search_mode=self.web_search_mode,
            task_class=self.task_class,
        )
        if (
            self.weight_variant is not None
            and self.model is not None
            and inkling_model_variant(self.model) != self.weight_variant
        ):
            raise ValueError("Requested model does not match requested weight_variant")
        effective_slot, clear_adapters = validate_and_normalize_adapter_routing(
            weight_variant=self.weight_variant or inkling_model_variant(self.model),
            task_class=self.task_class,
            adapter_slot=self.adapter_slot,
            domain_adapter_domain=self.domain_adapter_domain,
            web_search_mode=self.web_search_mode,
        )
        if clear_adapters:
            self.adapter_slot = effective_slot
            self.cognitive_adapter_id = None
            self.cognitive_adapter_path = None
            self.domain_adapter_id = None
            self.domain_adapter_path = None
            self.domain_adapter_domain = None
        if self.model is not None and self.reasoning_effort is not None:
            self.reasoning_effort = normalize_reasoning_effort(
                self.reasoning_effort, self.model
            )
        return self


class OutputFunction(BaseModel):
    name: str
    arguments: str


class OutputToolCall(BaseModel):
    id: str
    type: Literal["function"]
    function: OutputFunction


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str
    reasoning_content: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    tool_calls: list[OutputToolCall] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class CompletionChoice(BaseModel):
    index: int = 0
    message: AssistantMessage
    finish_reason: Literal["stop", "length", "tool_calls"] = "stop"


class CacheUsage(BaseModel):
    hit: bool
    reused_tokens: int
    stored_tokens: int
    host_bytes: int
    device_bytes: dict[str, int]
    reason: str
    retention_reason: str = "unknown"
    limit_bytes: int = 0


class CompletionOutputMessage(BaseModel):
    role: Literal["assistant"]
    text: str
    meta: str | None = None
    reasoning_content: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    tool_calls: list[OutputToolCall] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class CompletionResponse(BaseModel):
    # Preserve the original Kadan response while adding the standard envelope.
    message: CompletionOutputMessage
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    cache: CacheUsage | None = None


class OwnedStreamResponse(StreamingResponse):
    def __init__(self, content, owner):
        super().__init__(
            content,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self.owner = owner

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette uses cancellation scopes on disconnect. Shield cleanup
            # through the queue/native owner, including a disconnect before iteration.
            with anyio.CancelScope(shield=True):
                await self.owner.aclose()


def event_frame(value):
    return "data: " + json.dumps(value, ensure_ascii=False) + "\n\n"


def observe_generation(measurement, event):
    """Copy numeric native measurements and safe cache metadata; never output text."""
    timing = event.get("timing") or {}
    for key in (
        "generation_ttft_ms",
        "first_token_ms",
        "prefill_ms",
        "image_encode_ms",
        "cache_restore_ms",
        "weight_swap_ms",
        "reasoning_ms",
        "thinking_tokens",
        "decode_tokens_per_second",
        "output_tokens",
        "prefill_tokens",
    ):
        if key in timing:
            measurement[key] = timing[key]
    cache = event.get("cache") or {}
    for source, target in (
        ("hit", "cache_hit"),
        ("reused_tokens", "reused_tokens"),
        ("stored_tokens", "stored_tokens"),
        ("reason", "cache_reason"),
        ("retention_reason", "retention_reason"),
        ("prefix_digest", "cached_prefix_sha256"),
    ):
        if source in cache:
            measurement[target] = cache[source]


async def chunks(
    stream,
    identity,
    measurement=None,
    request_started=None,
    *,
    include_reasoning: bool = False,
):
    measurement = {} if measurement is None else measurement

    def chunk(delta, finish_reason=None, cache=None, timing=None):
        return event_frame(
            {
                **({"cache": cache} if cache is not None else {}),
                **({"timing": timing} if timing is not None else {}),
                **identity,
                "object": "chat.completion.chunk",
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason}
                ],
            }
        )

    yield chunk({"role": "assistant", "content": ""})
    finish = None
    cache = None
    timing = None
    next_call = 0
    try:
        async for event in stream:
            observe_generation(measurement, event)
            if (
                event.get("content")
                and request_started is not None
                and "stream_ttft_ms" not in measurement
            ):
                measurement["stream_ttft_ms"] = (
                    time.monotonic() - request_started
                ) * 1000
            if include_reasoning and event.get("reasoning_delta"):
                yield chunk({"reasoning_content": event["reasoning_delta"]})
            if "content" in event:
                yield chunk({"content": event["content"]})
            if event.get("tool_calls"):
                calls = [
                    {**call, "index": next_call + i}
                    for i, call in enumerate(event["tool_calls"])
                ]
                next_call += len(calls)
                yield chunk({"tool_calls": calls})
            if "cache" in event:
                cache = event["cache"]
            if "timing" in event:
                timing = event["timing"]
            if "finish_reason" in event:
                finish = event["finish_reason"]
        if finish not in ("stop", "length", "tool_calls"):
            raise InferenceFailure("Generation ended without a terminal event.", 502)
        yield chunk({}, finish, cache, timing)
        yield "data: [DONE]\n\n"
    except InferenceFailure as exc:
        yield event_frame(
            {
                "error": {
                    "message": str(exc),
                    "type": "inference_error",
                    "code": exc.status_code,
                }
            }
        )
        yield "data: [DONE]\n\n"


@router.post(
    "",
    operation_id="createCompletion",
    response_model=CompletionResponse,
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def create_completion(body: CompletionRequest, request: Request):
    """Queue JSON or incremental SSE chat; disconnect waits for native cleanup."""
    measurement = request.scope.setdefault("kadan_measurement", {})
    if body.conversation_id:
        measurement["conversation_key"] = hashlib.sha256(
            body.conversation_id.encode()
        ).hexdigest()[:16]
    identity = {
        "id": "chatcmpl-" + uuid4().hex,
        "created": int(time.time()),
        "model": body.model or inference.model_id or "unknown",
    }
    if body.stream:
        stream, model = await infer(request, inference.open_chat_stream(body))
        identity["model"] = model or identity["model"]
        return OwnedStreamResponse(
            chunks(
                stream,
                identity,
                measurement,
                request.scope.get("kadan_request_started", time.monotonic()),
                include_reasoning=body.include_reasoning,
            ),
            stream,
        )
    result = await infer(
        request, inference.submit(body, feature="llm", operation="completion")
    )
    identity["model"] = result["model"]
    observe_generation(measurement, result)
    return completion_response(identity, result)


def completion_response(identity, result):
    text = result["text"]
    reasoning = result.get("reasoning_content") or None
    return CompletionResponse(
        **identity,
        message=CompletionOutputMessage(
            role="assistant",
            text=text,
            reasoning_content=reasoning,
            tool_calls=result.get("tool_calls") or None,
        ),
        choices=[
            CompletionChoice(
                message=AssistantMessage(
                    content=text,
                    reasoning_content=reasoning,
                    tool_calls=result.get("tool_calls") or None,
                ),
                finish_reason=result["finish_reason"],
            )
        ],
        cache=result.get("cache"),
    )

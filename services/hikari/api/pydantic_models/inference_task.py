"""Serializable jobs submitted to the inference worker's FIFO."""

from typing import Annotated, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from api.pydantic_models.chat import ChatMessage, ChatTool
from api.pydantic_models.decisions import DecisionQuestion
from api.pydantic_models.inference import Operation

LlmModel = Literal[
    "inkling-2-mini-iq4-nl",
    "inkling-2-mini-q8-0",
    "qwen4-35b-q2-engram-q4",
    "qwen4-35b-q2-engram-q8",
    "qwen4-35b-q4-engram-q4",
    "qwen4-35b-q4-engram-q8",
    "qwen4-35b-q8-engram-q4",
    "qwen4-35b-q8-engram-q8",
]
LlmFamily = Literal["inkling-2-mini", "qwen4-35b"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

INKLING_LLM_MODELS: frozenset[str] = frozenset(
    {
        "inkling-2-mini-iq4-nl",
        "inkling-2-mini-q8-0",
    }
)
QWEN4_LLM_MODELS: frozenset[str] = frozenset(
    {
        "qwen4-35b-q2-engram-q4",
        "qwen4-35b-q2-engram-q8",
        "qwen4-35b-q4-engram-q4",
        "qwen4-35b-q4-engram-q8",
        "qwen4-35b-q8-engram-q4",
        "qwen4-35b-q8-engram-q8",
    }
)

_QWEN4_REASONING_EFFORT_MAP: dict[ReasoningEffort, ReasoningEffort] = {
    "none": "none",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def is_inkling_model(model_id: str | None) -> bool:
    return isinstance(model_id, str) and model_id in INKLING_LLM_MODELS


def is_qwen4_model(model_id: str | None) -> bool:
    return isinstance(model_id, str) and model_id in QWEN4_LLM_MODELS


def llm_model_family(model_id: str | None) -> LlmFamily | None:
    if is_inkling_model(model_id):
        return "inkling-2-mini"
    if is_qwen4_model(model_id):
        return "qwen4-35b"
    return None


def normalize_reasoning_effort(
    effort: ReasoningEffort | None, model_id: str | None
) -> ReasoningEffort | None:
    """Clamp reasoning effort to Qwen 4's native ladder when a Qwen 4 model is active."""
    if effort is None or not is_qwen4_model(model_id):
        return effort
    return _QWEN4_REASONING_EFFORT_MAP[effort]


# Image inference uses FLUX.2 Klein 4B Distilled.
ImageModel = Literal["flux.2-klein-4b"]


class TaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatTask(TaskInput):
    feature: Literal["llm"] = "llm"
    messages: list[ChatMessage] = Field(default_factory=list)
    tools: list[ChatTool] | None = Field(default=None, max_length=256)
    model: str | None = None
    model_id: str | None = None
    chat_backend: dict | None = None
    context_limit: int | None = None
    stream: bool = False
    include_reasoning: bool = False
    conversation_id: str | None = None
    reuse_prefix: bool = True
    max_tokens: int | None = Field(default=None, ge=1, strict=True)
    reasoning_tokens: int | None = Field(default=None, ge=1, strict=True)
    reasoning_effort: ReasoningEffort | None = None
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
    priority: Literal["interactive", "background"] = "interactive"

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
    def normalize_effort(self):
        explicit_model = self.model_id or self.model
        if explicit_model is not None and self.reasoning_effort is not None:
            self.reasoning_effort = normalize_reasoning_effort(
                self.reasoning_effort, explicit_model
            )
        return self


class ImageTask(TaskInput):
    feature: Literal["image"] = "image"
    model_id: ImageModel | None = None
    prompt: str
    aspect: Literal["1:1", "4:3", "3:4", "16:9"] = "1:1"
    count: Literal[1, 2, 4] = 4
    batch_collection_target: int | None = Field(
        default=None,
        ge=1,
        le=32,
        strict=True,
        description="Expected image count in the submitting cohort. Only shortens collection waiting; queued compatible requests may still share a larger admitted batch.",
    )
    seed: int | None = None
    steps: int = 4
    image: str | None = None
    reference_images: list[str] | None = Field(default=None, min_length=1, max_length=3)
    mask: str | None = None
    strength: float = Field(default=0.65, ge=0, le=1)
    mode: Literal["source", "reference"] = "source"
    width: int | None = Field(default=None, ge=32, le=3072, multiple_of=32)
    height: int | None = Field(default=None, ge=32, le=3072, multiple_of=32)

    @model_validator(mode="after")
    def validate_edit_mode(self):
        if self.mask is not None and self.image is None:
            raise ValueError("An image mask requires a source image")
        if (self.width is None) != (self.height is None):
            raise ValueError(
                "Reference output width and height must be supplied together"
            )
        if self.mode == "reference":
            if self.image is None:
                raise ValueError("Reference editing requires an image")
            if self.mask is not None or "strength" in self.model_fields_set:
                raise ValueError("Reference editing does not accept a mask or strength")
        else:
            if self.width is not None:
                raise ValueError(
                    "Output dimensions can only be set for reference editing"
                )
            if self.reference_images is not None:
                raise ValueError(
                    "Additional reference images can only be set for reference editing"
                )
        if self.width is not None and self.width * self.height > 4_718_592:
            raise ValueError("Reference output may contain at most 4,718,592 pixels")
        return self


class DecisionTask(TaskInput):
    feature: Literal["decisions"] = "decisions"
    state: str
    questions: list[DecisionQuestion]


class SpeechVoice(TaskInput):
    mode: Literal["custom"]
    speaker: str
    instruction: str = ""


class SpeechTask(TaskInput):
    feature: Literal["tts"] = "tts"
    script: str
    model_id: Literal["qwen-tts-1.7b-custom"] = "qwen-tts-1.7b-custom"
    language: str = "Auto"
    voice: SpeechVoice


class TranscriptionTask(TaskInput):
    feature: Literal["stt"] = "stt"
    audio: str = Field(max_length=2 * 1024**2)
    model: Literal["qwen3-asr-1.7b"] | None = None
    language: str | None = None


class DownloadTask(TaskInput):
    feature: Literal["models"] = "models"
    model_id: str


class ModelContextTask(TaskInput):
    feature: Literal["model_context"] = "model_context"
    model_id: str
    context_limit: int | None = Field(ge=1, le=2**31 - 1)


class LlmSelectionTask(TaskInput):
    feature: Literal["llm_selection"] = "llm_selection"
    model_id: LlmModel


InferenceInput = Annotated[
    ChatTask
    | ImageTask
    | DecisionTask
    | SpeechTask
    | TranscriptionTask
    | DownloadTask
    | ModelContextTask
    | LlmSelectionTask,
    Field(discriminator="feature"),
]


class InferenceTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[a-f0-9]{32}$")
    command: Literal["submit"] = "submit"
    operation: Operation = "generate"
    input: InferenceInput

    @field_serializer("input")
    def serialize_input(self, value):
        return {
            **value.model_dump(mode="json", exclude_unset=True),
            "feature": value.feature,
        }

    @property
    def feature(self):
        return self.input.feature

    @model_validator(mode="after")
    def validate_operation(self):
        settings = self.feature in (
            "model_context",
            "llm_selection",
        )
        if settings != (self.operation == "configure"):
            raise ValueError("Model settings require the configure operation")
        if (self.feature == "models") != (self.operation == "download"):
            raise ValueError("Model downloads require the download operation")
        if self.operation in ("load", "unload", "completion") and self.feature != "llm":
            raise ValueError("Only language tasks support this operation")
        if self.operation == "completion" and not self.input.messages:
            raise ValueError("A completion requires messages")
        return self

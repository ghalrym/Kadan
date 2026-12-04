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
    "inkling-2-mini-abliterated-iq4-nl",
    "inkling-2-mini-abliterated-q8-0",
    "qwen4-35b-q2-engram-q4",
    "qwen4-35b-q2-engram-q8",
    "qwen4-35b-q4-engram-q4",
    "qwen4-35b-q4-engram-q8",
    "qwen4-35b-q8-engram-q4",
    "qwen4-35b-q8-engram-q8",
]
LlmFamily = Literal["inkling-2-mini", "qwen4-35b"]
WeightVariant = Literal["base", "abliterated"]
AdapterTaskClass = Literal["persona_chat", "harness", "web_search", "judge_eval"]
AdapterSlotMode = Literal["off", "active", "candidate"]
AdapterDomain = Literal["cognitive", "chat", "harness"]
PersonalAdapterDomain = Literal["chat", "harness"]
AdapterKind = Literal["lora", "residual_ffn", "bundle"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

INKLING_LLM_MODELS: frozenset[str] = frozenset(
    {
        "inkling-2-mini-iq4-nl",
        "inkling-2-mini-q8-0",
        "inkling-2-mini-abliterated-iq4-nl",
        "inkling-2-mini-abliterated-q8-0",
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


def llm_supports_adapters(model_id: str | None) -> bool:
    return is_inkling_model(model_id)


def llm_supports_abliterated(model_id: str | None) -> bool:
    return is_inkling_model(model_id)


def normalize_reasoning_effort(
    effort: ReasoningEffort | None, model_id: str | None
) -> ReasoningEffort | None:
    """Clamp reasoning effort to Qwen 4's native ladder when a Qwen 4 model is active."""
    if effort is None or not is_qwen4_model(model_id):
        return effort
    return _QWEN4_REASONING_EFFORT_MAP[effort]


def has_active_adapter_request(
    *,
    adapter_slot: AdapterSlotMode | None = None,
    cognitive_adapter_id: str | None = None,
    cognitive_adapter_path: str | None = None,
    domain_adapter_id: str | None = None,
    domain_adapter_path: str | None = None,
    domain_adapter_domain: PersonalAdapterDomain | None = None,
) -> bool:
    if adapter_slot == "off":
        return False
    return bool(
        adapter_slot in ("active", "candidate")
        or cognitive_adapter_id
        or cognitive_adapter_path
        or domain_adapter_id
        or domain_adapter_path
        or domain_adapter_domain
    )


def validate_qwen4_gating(
    model_id: str | None,
    *,
    weight_variant: WeightVariant | None = None,
    adapter_slot: AdapterSlotMode | None = None,
    cognitive_adapter_id: str | None = None,
    cognitive_adapter_path: str | None = None,
    domain_adapter_id: str | None = None,
    domain_adapter_path: str | None = None,
    domain_adapter_domain: PersonalAdapterDomain | None = None,
    web_search_mode: bool = False,
    task_class: AdapterTaskClass | None = None,
) -> None:
    """Reject Inkling-only features cleanly when Qwen 4 35B is selected or requested."""
    if not is_qwen4_model(model_id):
        return
    if weight_variant is not None:
        raise ValueError(
            "Unfiltered weight variants are only available with Inkling 2 Mini and are not supported by Qwen 4 35B."
        )
    if (
        not web_search_mode
        and task_class != "web_search"
        and has_active_adapter_request(
            adapter_slot=adapter_slot,
            cognitive_adapter_id=cognitive_adapter_id,
            cognitive_adapter_path=cognitive_adapter_path,
            domain_adapter_id=domain_adapter_id,
            domain_adapter_path=domain_adapter_path,
            domain_adapter_domain=domain_adapter_domain,
        )
    ):
        raise ValueError(
            "Personal adapters are only available with Inkling 2 Mini and cannot be used while Qwen 4 35B is active."
        )


def validate_and_normalize_adapter_routing(
    *,
    weight_variant: WeightVariant | None,
    task_class: AdapterTaskClass | None,
    adapter_slot: AdapterSlotMode | None,
    domain_adapter_domain: PersonalAdapterDomain | None,
    web_search_mode: bool,
) -> tuple[AdapterSlotMode | None, bool]:
    """Validate variant/domain/web-search isolation rules matching kadan-worker.

    Returns `(effective_adapter_slot, clear_adapters)`.
    """
    is_web_search = web_search_mode or task_class == "web_search"
    if is_web_search:
        if weight_variant == "abliterated":
            raise ValueError(
                "Web search requires clean 'base' weights with all adapters bypassed"
            )
        return "off", True
    if adapter_slot == "off":
        return "off", True
    if domain_adapter_domain == "harness":
        if weight_variant == "abliterated":
            raise ValueError(
                "Harness adapters cannot run on 'abliterated' weights; use 'base'"
            )
        if task_class == "persona_chat":
            raise ValueError(
                "Harness adapters are allowed only on 'harness' or 'judge_eval' tasks"
            )
    if domain_adapter_domain == "chat" and task_class == "harness":
        raise ValueError(
            "Chat adapters are allowed only on 'persona_chat' or 'judge_eval' tasks"
        )
    return adapter_slot, False


# Image inference uses FLUX.2 Klein 4B Distilled.
ImageModel = Literal["flux.2-klein-4b"]


def inkling_model_variant(model_id: str | None) -> WeightVariant | None:
    if model_id in ("inkling-2-mini-iq4-nl", "inkling-2-mini-q8-0"):
        return "base"
    if model_id in (
        "inkling-2-mini-abliterated-iq4-nl",
        "inkling-2-mini-abliterated-q8-0",
    ):
        return "abliterated"
    return None


def inkling_model_quant(model_id: str | None) -> Literal["iq4-nl", "q8-0"] | None:
    if model_id in ("inkling-2-mini-iq4-nl", "inkling-2-mini-abliterated-iq4-nl"):
        return "iq4-nl"
    if model_id in ("inkling-2-mini-q8-0", "inkling-2-mini-abliterated-q8-0"):
        return "q8-0"
    return None


def resolve_inkling_variant_model(
    selected_model_id: str, variant: WeightVariant
) -> LlmModel:
    if is_qwen4_model(selected_model_id):
        raise ValueError(
            "Unfiltered weight variants are only available with Inkling 2 Mini and are not supported by Qwen 4 35B."
        )
    q8 = inkling_model_quant(selected_model_id) == "q8-0"
    if variant == "abliterated":
        return (
            "inkling-2-mini-abliterated-q8-0"
            if q8
            else "inkling-2-mini-abliterated-iq4-nl"
        )
    return "inkling-2-mini-q8-0" if q8 else "inkling-2-mini-iq4-nl"


def same_inkling_precision_family(model_a: str | None, model_b: str | None) -> bool:
    quant_a = inkling_model_quant(model_a)
    return quant_a is not None and quant_a == inkling_model_quant(model_b)


class TaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatTask(TaskInput):
    feature: Literal["llm"] = "llm"
    messages: list[ChatMessage] = Field(default_factory=list)
    tools: list[ChatTool] | None = Field(default=None, max_length=256)
    model: LlmModel | None = None
    model_id: LlmModel | None = None
    weight_variant: WeightVariant | None = None
    task_class: AdapterTaskClass | None = None
    adapter_slot: AdapterSlotMode | None = None
    cognitive_adapter_id: str | None = None
    cognitive_adapter_path: str | None = None
    domain_adapter_id: str | None = None
    domain_adapter_path: str | None = None
    domain_adapter_domain: PersonalAdapterDomain | None = None
    web_search_mode: bool = False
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
    def validate_weight_variant(self):
        explicit_model = self.model_id or self.model
        validate_qwen4_gating(
            explicit_model,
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
            and explicit_model is not None
            and inkling_model_variant(explicit_model) != self.weight_variant
        ):
            raise ValueError("Requested model does not match requested weight_variant")
        effective_slot, clear_adapters = validate_and_normalize_adapter_routing(
            weight_variant=self.weight_variant or inkling_model_variant(explicit_model),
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
    weight_variant: WeightVariant | None = None
    task_class: AdapterTaskClass | None = None
    adapter_slot: AdapterSlotMode | None = None
    cognitive_adapter_id: str | None = None
    cognitive_adapter_path: str | None = None
    domain_adapter_id: str | None = None
    domain_adapter_path: str | None = None
    domain_adapter_domain: PersonalAdapterDomain | None = None
    web_search_mode: bool = False

    @model_validator(mode="after")
    def validate_adapter_routing(self):
        effective_slot, clear_adapters = validate_and_normalize_adapter_routing(
            weight_variant=self.weight_variant,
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
        return self


class TrainAdapterExampleTask(TaskInput):
    messages: list[ChatMessage] | None = None
    tokens: list[int] | None = None
    assistant_mask: list[int] | None = None
    advantage_weight: float = Field(default=1.0, ge=0.0, le=10.0)


class TrainAdapterTask(TaskInput):
    feature: Literal["train_adapter"] = "train_adapter"
    model: LlmModel | None = None
    model_id: LlmModel | None = None
    weight_variant: WeightVariant | None = None
    domain: AdapterDomain = "cognitive"
    adapter_kind: AdapterKind = "lora"
    adapter_id: str = ""
    lora_rank: int = Field(default=16, ge=0, le=64)
    lora_alpha: float = Field(default=32.0, gt=0.0, le=1024.0)
    residual_ffn_dim: Literal[0, 128, 256] = 0
    ffn_scale: float = Field(default=1.0, gt=0.0, le=4.0)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=0.1)
    min_learning_rate: float = Field(default=2e-5, ge=0.0, le=0.1)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=100.0)
    loop_grad_clip_norm: float = Field(default=0.5, gt=0.0, le=100.0)
    loop_residual_scale: float = Field(default=0.5, gt=0.0, le=1.0)
    kl_beta: float = Field(default=0.0, ge=0.0, le=10.0)
    grad_accum_steps: int = Field(default=4, ge=1, le=256)
    max_steps: int = Field(default=100, ge=1, le=100000)
    max_steps_this_slice: int = Field(default=25, ge=1, le=100000)
    warmup_steps: int = Field(default=10, ge=0, le=10000)
    max_seq_len: int = Field(default=2048, ge=32, le=32768)
    seed: int = Field(default=42, ge=0)
    resume: bool = False
    staging_checkpoint_path: str = ""
    staging_adapter_path: str = ""
    frozen_cognitive_adapter_path: str | None = None
    examples: list[TrainAdapterExampleTask] = Field(min_length=1)
    priority: Literal["interactive", "background"] = "background"

    @model_validator(mode="after")
    def validate_training_rules(self):
        explicit_model = self.model_id or self.model
        if is_qwen4_model(explicit_model):
            raise ValueError(
                "Overnight adapter training is only available with Inkling 2 Mini and is not supported by Qwen 4 35B."
            )
        if self.domain == "cognitive":
            if self.adapter_kind != "lora" or self.residual_ffn_dim != 0:
                raise ValueError("Cognitive training uses dense LoRA only")
            if self.weight_variant == "abliterated":
                raise ValueError("Cognitive training requires clean 'base' weights")
            if self.weight_variant is None:
                self.weight_variant = "base"
        elif self.domain == "harness":
            if self.weight_variant == "abliterated":
                raise ValueError("Harness training requires clean 'base' weights")
            if self.weight_variant is None:
                self.weight_variant = "base"
        if self.adapter_kind == "lora":
            self.residual_ffn_dim = 0
        elif self.residual_ffn_dim not in (128, 256):
            raise ValueError(
                f"adapter_kind='{self.adapter_kind}' requires residual_ffn_dim 128 or 256"
            )
        self.min_learning_rate = min(self.min_learning_rate, self.learning_rate)
        return self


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
    license_acknowledged: bool = False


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
    | TrainAdapterTask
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

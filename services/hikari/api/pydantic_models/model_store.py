"""Model metadata and status observed from the inference worker."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from api.pydantic_models.inference_task import LlmModel

DownloadStatus = Literal[
    "not_downloaded", "downloading", "cancelling", "cancelled", "failed", "complete"
]
DecisionModel = Literal["qwen3.5-2b-q4-k-m"]
SubscriptionProvider = Literal["claude", "codex", "antigravity", "grok"]
ChatBackendMode = Literal["local", "subscription"]


class SubscriptionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: SubscriptionProvider
    model: str | None = None
    effort: str | None = None


class ChatBackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: ChatBackendMode = "local"
    subscription: SubscriptionConfig | None = None

    @model_validator(mode="after")
    def validate_subscription(self) -> "ChatBackendConfig":
        if self.mode == "subscription" and self.subscription is None:
            raise ValueError("Subscription mode requires a provider selection.")
        return self


class SubscriptionModelInfo(BaseModel):
    id: str
    label: str
    description: str = ""
    options: dict[str, list[str]] = Field(default_factory=dict)


class SubscriptionHarnessInfo(BaseModel):
    harness_id: SubscriptionProvider
    display_name: str
    installed: bool = False
    ready: bool = False
    auth_status: str = "unavailable"
    account_label: str | None = None
    message: str = ""
    models: list[SubscriptionModelInfo] = Field(default_factory=list)
    default_model: str | None = None
    supports_images: bool = False


class SubscriptionWorkerStatus(BaseModel):
    connected: bool = False
    ready: bool = False
    provider: SubscriptionProvider | None = None
    model: str | None = None
    effort: str | None = None
    message: str = ""
    context_limit: int | None = None
    supports_images: bool = False
    harnesses: list[SubscriptionHarnessInfo] = Field(default_factory=list)


class DownloadObservation(BaseModel):
    status: DownloadStatus = "downloading"
    downloaded_bytes: int = 0
    total_bytes: int = 0
    error: str | None = None


class CheckpointStatus(BaseModel):
    status: DownloadStatus
    downloaded_bytes: int
    total_bytes: int
    remaining_download_bytes: int | None = None
    error: str | None
    id: str
    repo_id: str
    revision: str
    license: str
    estimated_bytes: int
    kind: Literal[
        "llm",
        "decision",
        "speech",
        "transcription",
        "image",
    ]
    display_name: str | None
    short_name: str | None = None
    license_url: str | None
    license_notice: str | None
    inference_available: bool
    context_limit: int | None
    architecture_context_limit: int | None


class ModelAssignments(BaseModel):
    """Fixed capability assignments, independent of machine resources."""

    llm: LlmModel = "inkling-2-mini-iq4-nl"
    image: Literal["flux.2-klein-4b"] = "flux.2-klein-4b"
    speech: Literal["qwen-tts-1.7b-custom"] = "qwen-tts-1.7b-custom"
    transcription: Literal["qwen3-asr-1.7b"] = "qwen3-asr-1.7b"
    decisions: LlmModel | DecisionModel = "inkling-2-mini-iq4-nl"


class ModelStoreStatus(BaseModel):
    models: list[CheckpointStatus]
    defaults: ModelAssignments = Field(default_factory=ModelAssignments)
    selected_model_id: LlmModel = "inkling-2-mini-iq4-nl"
    recommended_parallel_slots: int | None = None
    max_concurrent_llm_slots: int | None = None
    chat_backend: ChatBackendConfig = Field(default_factory=ChatBackendConfig)
    subscription_status: SubscriptionWorkerStatus | None = None

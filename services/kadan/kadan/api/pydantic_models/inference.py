from typing import Any, Literal

from pydantic import BaseModel

DownloadState = Literal[
    "not_downloaded", "downloading", "cancelling", "cancelled", "failed", "complete"
]
InferenceStage = Literal["reading", "responding"]


class Checkpoint(BaseModel):
    id: str
    kind: str | None = None
    status: DownloadState
    inference_available: bool
    # Tokens. The configured window, else the checkpoint's own.
    context_limit: int | None = None
    architecture_context_limit: int | None = None
    # Bytes so far and in total while downloading, as Hikari reports them.
    downloaded_bytes: int | None = None
    total_bytes: int | None = None


class HikariModels(BaseModel):
    models: list[Checkpoint]
    selected_model_id: str | None = None
    recommended_parallel_slots: int | None = None
    max_concurrent_llm_slots: int | None = None
    chat_backend: dict[str, Any] | None = None
    subscription_status: dict[str, Any] | None = None


class HikariInferenceProgress(BaseModel):
    workload: str | None = None
    stage: str | None = None


class HikariModelLifecycle(BaseModel):
    state: Literal["unloaded", "loading", "ready", "offloaded", "unloading", "error"]
    model_id: str | None = None
    inference_progress: HikariInferenceProgress | None = None


class CompletionMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

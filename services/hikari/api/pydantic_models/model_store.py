"""Model metadata and status observed from the inference worker."""

from typing import Literal

from pydantic import BaseModel, Field

from api.pydantic_models.inference_task import LlmModel

DownloadStatus = Literal[
    "not_downloaded", "downloading", "cancelling", "cancelled", "failed", "complete"
]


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
    decisions: LlmModel = "inkling-2-mini-iq4-nl"


class ModelStoreStatus(BaseModel):
    models: list[CheckpointStatus]
    defaults: ModelAssignments = Field(default_factory=ModelAssignments)
    selected_model_id: LlmModel = "inkling-2-mini-iq4-nl"
    recommended_parallel_slots: int | None = None
    max_concurrent_llm_slots: int | None = None

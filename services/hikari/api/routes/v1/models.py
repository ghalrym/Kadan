from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.pydantic_models.model_store import (
    ChatBackendConfig,
    CheckpointStatus,
    SubscriptionWorkerStatus,
)
from api.services.inference import inference
from api.services.inference_errors import InferenceFailure

router = APIRouter(prefix="/v1/models", tags=["models"])


class ModelsResponse(BaseModel):
    models: list[CheckpointStatus]
    selected_model_id: str | None
    recommended_parallel_slots: int | None = None
    max_concurrent_llm_slots: int | None = None
    chat_backend: ChatBackendConfig = ChatBackendConfig()
    subscription_status: SubscriptionWorkerStatus | None = None


@router.get("", response_model=ModelsResponse)
def list_models() -> ModelsResponse:
    """Return the worker's latest model snapshot and observed download progress."""
    try:
        snapshot = inference.models_status()
        return ModelsResponse(
            models=snapshot.models,
            selected_model_id=snapshot.selected_model_id,
            recommended_parallel_slots=snapshot.recommended_parallel_slots,
            max_concurrent_llm_slots=snapshot.max_concurrent_llm_slots,
            chat_backend=snapshot.chat_backend,
            subscription_status=snapshot.subscription_status,
        )
    except InferenceFailure as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.post("/{model_id}/download", response_model=ModelsResponse, status_code=202)
async def download_model(model_id: str) -> ModelsResponse:
    """Queue a worker download; poll model status for progress and completion."""
    try:
        await inference.download(model_id)
        return list_models()
    except InferenceFailure as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.delete("/{model_id}/download", response_model=ModelsResponse, status_code=202)
async def cancel_download(model_id: str) -> ModelsResponse:
    try:
        await inference.cancel_download(model_id)
        return list_models()
    except InferenceFailure as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc

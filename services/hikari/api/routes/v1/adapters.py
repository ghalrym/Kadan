"""Internal adapter training and hardware suitability endpoints."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.pydantic_models.inference_task import TrainAdapterTask
from api.services.adapter_training import (
    AdapterTrainingJobStatus,
    HardwareSuitabilityResponse,
    adapter_training,
    detect_hardware_suitability,
)
from api.services.inference_errors import InferenceFailure

router = APIRouter(prefix="/v1/adapters", tags=["Adapters"])


class AdapterTrainingJobList(BaseModel):
    jobs: list[AdapterTrainingJobStatus]


@router.get(
    "/suitability",
    response_model=HardwareSuitabilityResponse,
    operation_id="getAdapterHardwareSuitability",
)
def get_adapter_hardware_suitability() -> HardwareSuitabilityResponse:
    """Report Deep Dreaming hardware suitability and recommended adapter sizing."""
    return detect_hardware_suitability()


@router.get(
    "/train",
    response_model=AdapterTrainingJobList,
    operation_id="listAdapterTrainingJobs",
)
def list_adapter_training_jobs() -> AdapterTrainingJobList:
    """List active and recent staged adapter training jobs."""
    return AdapterTrainingJobList(jobs=adapter_training.list_jobs())


@router.post(
    "/train",
    response_model=AdapterTrainingJobStatus,
    status_code=202,
    operation_id="startAdapterTrainingJob",
)
async def start_adapter_training_job(
    body: TrainAdapterTask,
) -> AdapterTrainingJobStatus:
    """Start or resume a single-adapter staged training job via WorkerHub."""
    try:
        return await adapter_training.start_job(body)
    except InferenceFailure as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


@router.get(
    "/train/{job_id}",
    response_model=AdapterTrainingJobStatus,
    operation_id="getAdapterTrainingJob",
)
def get_adapter_training_job(job_id: str) -> AdapterTrainingJobStatus:
    """Read the latest status of a staged adapter training job."""
    try:
        return adapter_training.get_job(job_id)
    except InferenceFailure as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


@router.post(
    "/train/{job_id}/cancel",
    response_model=AdapterTrainingJobStatus,
    operation_id="cancelAdapterTrainingJob",
)
async def cancel_adapter_training_job(job_id: str) -> AdapterTrainingJobStatus:
    """Preempt and cancel an active staged adapter training job immediately."""
    try:
        return await adapter_training.cancel_job(job_id)
    except InferenceFailure as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc

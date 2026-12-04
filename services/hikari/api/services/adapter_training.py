"""Staged adapter training coordination and hardware suitability evaluation for Hikari."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Literal

from api.pydantic_models.inference_task import (
    AdapterDomain,
    AdapterKind,
    TrainAdapterTask,
    is_qwen4_model,
)
from api.services.inference import inference
from api.services.inference_errors import InferenceFailure
from pydantic import BaseModel, Field

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024

# Inkling 2 Mini canonical geometry (matches C++ InklingGeometry / inkling_trainer.cpp)
_N_PHYS = 24
_N_SLOTS = 48
_N_EMBD = 2304
_N_EMBD_Q = 3072
_N_EMBD_K_GQA = 512
_LOOP_CORE_LEN = 12
_LOOP_CTRL_COUNT = 4
_LOOP_GATE_RANK = 64

# Base non-expert + active resident estimate for IQ4_NL Inkling 2 Mini (~10.5 GiB full,
# or ~6.5 GiB hybrid floor on 12-16 GiB GPUs).
_DEFAULT_IQ4_BASE_VRAM = int(10.5 * _GIB)
_DEFAULT_Q8_BASE_VRAM = int(17.5 * _GIB)


def estimate_lora_params(rank: int) -> int:
    if rank <= 0:
        return 0
    attn_per_layer = (
        (_N_EMBD + _N_EMBD_Q)  # attn_q
        + (_N_EMBD + _N_EMBD_K_GQA)  # attn_k
        + (_N_EMBD + _N_EMBD_K_GQA)  # attn_v
        + (_N_EMBD_Q + _N_EMBD)  # attn_o
        + (_N_EMBD + _N_EMBD_Q)  # attn_gate
    )
    ctrl_per_slot = (
        (2 * _N_EMBD + _LOOP_GATE_RANK)  # loop_ctrl_down
        + (_LOOP_GATE_RANK + _N_EMBD)  # loop_ctrl_gain
        + (_LOOP_GATE_RANK + _N_EMBD)  # loop_ctrl_forget
    )
    total_dims = (
        _N_PHYS * attn_per_layer + _LOOP_CORE_LEN * _LOOP_CTRL_COUNT * ctrl_per_slot
    )
    return total_dims * rank


def estimate_training_vram_bytes(
    *,
    lora_rank: int,
    residual_ffn_dim: int,
    max_seq_len: int,
    frozen_cognitive_rank: int = 0,
) -> int:
    lora_params = estimate_lora_params(lora_rank)
    ffn_params = _N_PHYS * 3 * _N_EMBD * residual_ffn_dim if residual_ffn_dim > 0 else 0
    trainable = lora_params + ffn_params
    # FP32 master weights + grad + AdamW m + AdamW v = 16 bytes/param
    optimizer_bytes = trainable * 16
    # 48 logical slots FP16 checkpoints + 1 physical layer F32 backward scratch
    slot_ckpt = _N_SLOTS * max_seq_len * _N_EMBD * 2
    layer_scratch = (
        max_seq_len * (4 * _N_EMBD + 2 * _N_EMBD_Q + 2 * residual_ffn_dim) * 4
    )
    frozen_cog = estimate_lora_params(frozen_cognitive_rank) * 2
    return optimizer_bytes + slot_ckpt + layer_scratch + frozen_cog


class HardwareSuitabilityResponse(BaseModel):
    deep_dreaming_supported: bool
    recommended_residual_ffn_dim: Literal[0, 128, 256]
    recommended_cognitive_rank: int = Field(ge=0, le=64)
    recommended_domain_rank: int = Field(ge=0, le=64)
    recommended_max_seq_len: int = Field(ge=0)
    estimated_training_vram_bytes: int = Field(ge=0)
    detected_vram_bytes: int | None = None
    plain_language_summary: str


def evaluate_deep_dreaming_suitability(
    *,
    available_vram_bytes: int | None,
    base_model_vram_bytes: int | None = None,
) -> HardwareSuitabilityResponse:
    """Compute Deep Dreaming hardware suitability in plain, non-technical language."""
    if available_vram_bytes is None or available_vram_bytes <= 0:
        return HardwareSuitabilityResponse(
            deep_dreaming_supported=False,
            recommended_residual_ffn_dim=0,
            recommended_cognitive_rank=0,
            recommended_domain_rank=0,
            recommended_max_seq_len=0,
            estimated_training_vram_bytes=estimate_training_vram_bytes(
                lora_rank=8,
                residual_ffn_dim=128,
                max_seq_len=1024,
                frozen_cognitive_rank=16,
            ),
            detected_vram_bytes=available_vram_bytes,
            plain_language_summary=(
                "Light Dreaming is recommended on this computer because a compatible "
                "graphics processor is not currently available."
            ),
        )

    base_bytes = (
        base_model_vram_bytes
        if base_model_vram_bytes is not None
        else _DEFAULT_IQ4_BASE_VRAM
    )
    safety_margin = 512 * _MIB
    headroom = available_vram_bytes - base_bytes - safety_margin

    high_bytes = estimate_training_vram_bytes(
        lora_rank=16,
        residual_ffn_dim=256,
        max_seq_len=2048,
        frozen_cognitive_rank=32,
    )
    if headroom >= high_bytes and available_vram_bytes >= 20 * _GIB:
        return HardwareSuitabilityResponse(
            deep_dreaming_supported=True,
            recommended_residual_ffn_dim=256,
            recommended_cognitive_rank=32,
            recommended_domain_rank=16,
            recommended_max_seq_len=2048,
            estimated_training_vram_bytes=high_bytes,
            detected_vram_bytes=available_vram_bytes,
            plain_language_summary=(
                "This computer has plenty of room for overnight Deep Dreaming."
            ),
        )

    compact_bytes = estimate_training_vram_bytes(
        lora_rank=8,
        residual_ffn_dim=128,
        max_seq_len=1024,
        frozen_cognitive_rank=16,
    )
    if headroom >= compact_bytes:
        return HardwareSuitabilityResponse(
            deep_dreaming_supported=True,
            recommended_residual_ffn_dim=128,
            recommended_cognitive_rank=16,
            recommended_domain_rank=8,
            recommended_max_seq_len=1024,
            estimated_training_vram_bytes=compact_bytes,
            detected_vram_bytes=available_vram_bytes,
            plain_language_summary=(
                "This computer supports overnight Deep Dreaming in a compact profile "
                "designed to keep memory usage light."
            ),
        )

    return HardwareSuitabilityResponse(
        deep_dreaming_supported=False,
        recommended_residual_ffn_dim=0,
        recommended_cognitive_rank=0,
        recommended_domain_rank=0,
        recommended_max_seq_len=0,
        estimated_training_vram_bytes=compact_bytes,
        detected_vram_bytes=available_vram_bytes,
        plain_language_summary=(
            "Light Dreaming is recommended on this computer so everyday chats stay "
            "fast and responsive."
        ),
    )


def detect_hardware_suitability() -> HardwareSuitabilityResponse:
    """Inspect connected WorkerHub hardware without leaking raw CUDA errors."""
    vram_bytes: int | None = None
    memory = getattr(inference.worker, "memory", None)
    if memory is not None:
        capacity = getattr(memory, "capacity", None) or []
        gpu_caps = [int(c) for c in capacity[1:] if int(c) > 0]
        if gpu_caps:
            vram_bytes = max(gpu_caps)

    if vram_bytes is None:
        machines = getattr(inference.worker, "machines", None) or {}
        for machine in machines.values():
            for dev in getattr(machine, "devices", None) or []:
                total = getattr(dev, "vram_total", None) or getattr(dev, "total", None)
                if isinstance(total, int) and total > 0:
                    vram_bytes = max(vram_bytes or 0, total)

    base_vram = _DEFAULT_IQ4_BASE_VRAM
    models = getattr(inference.worker, "models", None)
    selected_id = getattr(models, "selected_model_id", None) if models else None
    if is_qwen4_model(selected_id):
        return HardwareSuitabilityResponse(
            deep_dreaming_supported=False,
            recommended_residual_ffn_dim=0,
            recommended_cognitive_rank=0,
            recommended_domain_rank=0,
            recommended_max_seq_len=0,
            estimated_training_vram_bytes=0,
            detected_vram_bytes=vram_bytes,
            plain_language_summary=(
                "Overnight Deep Dreaming is currently available with Inkling 2 Mini. "
                "Switch to Inkling 2 Mini in Settings to enable it."
            ),
        )
    if isinstance(selected_id, str) and "q8-0" in selected_id:
        base_vram = _DEFAULT_Q8_BASE_VRAM

    return evaluate_deep_dreaming_suitability(
        available_vram_bytes=vram_bytes, base_model_vram_bytes=base_vram
    )


TrainingJobState = Literal[
    "queued",
    "running",
    "completed",
    "paused",
    "preempted",
    "cancelled",
    "failed",
]


class AdapterTrainingJobStatus(BaseModel):
    job_id: str
    domain: AdapterDomain
    adapter_kind: AdapterKind
    adapter_id: str = ""
    status: TrainingJobState
    step: int = 0
    max_steps: int = 0
    steps_completed_in_slice: int = 0
    mean_loss: float | None = None
    staging_checkpoint_path: str = ""
    staging_adapter_path: str = ""
    vram_required_bytes: int | None = None
    error: str | None = None
    started_at: datetime
    updated_at: datetime


class AdapterTrainingManager:
    """Coordinates one-adapter-at-a-time staged training jobs via WorkerHub."""

    def __init__(self) -> None:
        self._jobs: dict[str, AdapterTrainingJobStatus] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    def _active_job(self) -> AdapterTrainingJobStatus | None:
        for job in self._jobs.values():
            if job.status in ("queued", "running"):
                return job
        return None

    def list_jobs(self) -> list[AdapterTrainingJobStatus]:
        return sorted(
            self._jobs.values(), key=lambda item: item.started_at, reverse=True
        )

    def get_job(self, job_id: str) -> AdapterTrainingJobStatus:
        job = self._jobs.get(job_id)
        if job is None:
            raise InferenceFailure("Training job not found.", 404)
        return job

    async def start_job(self, body: TrainAdapterTask) -> AdapterTrainingJobStatus:
        models = getattr(inference.worker, "models", None)
        effective_model = (
            body.model_id
            or body.model
            or (getattr(models, "selected_model_id", None) if models else None)
        )
        if is_qwen4_model(effective_model):
            raise InferenceFailure(
                "Overnight adapter training is only available with Inkling 2 Mini. Switch to Inkling 2 Mini in Settings to train adapters.",
                422,
            )
        active = self._active_job()
        if active is not None:
            raise InferenceFailure(
                f"Another adapter training job ({active.job_id}) is already active.",
                409,
            )

        job_id, completion = await inference._submit(body, "train_adapter", "generate")
        now = datetime.now(UTC)
        status = AdapterTrainingJobStatus(
            job_id=job_id,
            domain=body.domain,
            adapter_kind=body.adapter_kind,
            adapter_id=body.adapter_id,
            status="running",
            step=0,
            max_steps=body.max_steps,
            staging_checkpoint_path=body.staging_checkpoint_path,
            staging_adapter_path=body.staging_adapter_path,
            started_at=now,
            updated_at=now,
        )
        self._jobs[job_id] = status
        self._tasks[job_id] = completion

        def _on_done(task: asyncio.Task) -> None:
            self._tasks.pop(job_id, None)
            current = self._jobs.get(job_id)
            if current is None:
                return
            updated_at = datetime.now(UTC)
            if task.cancelled():
                self._jobs[job_id] = current.model_copy(
                    update={"status": "cancelled", "updated_at": updated_at}
                )
                return
            exc = task.exception()
            if exc is not None:
                self._jobs[job_id] = current.model_copy(
                    update={
                        "status": "failed",
                        "error": str(exc),
                        "updated_at": updated_at,
                    }
                )
                return
            result = task.result()
            if isinstance(result, dict):
                raw_status = str(result.get("status") or "completed")
                mapped: TrainingJobState = (
                    raw_status
                    if raw_status
                    in ("completed", "paused", "preempted", "cancelled", "failed")
                    else "completed"
                )
                self._jobs[job_id] = current.model_copy(
                    update={
                        "status": mapped,
                        "step": int(result.get("step", current.step)),
                        "max_steps": int(result.get("max_steps", current.max_steps)),
                        "steps_completed_in_slice": int(
                            result.get("steps_completed_in_slice", 0)
                        ),
                        "mean_loss": (
                            float(result["mean_loss"])
                            if result.get("mean_loss") is not None
                            else None
                        ),
                        "vram_required_bytes": (
                            int(result["vram_required_bytes"])
                            if result.get("vram_required_bytes") is not None
                            else None
                        ),
                        "error": result.get("error") or None,
                        "updated_at": updated_at,
                    }
                )
            else:
                self._jobs[job_id] = current.model_copy(
                    update={"status": "completed", "updated_at": updated_at}
                )

        completion.add_done_callback(_on_done)
        return status

    async def cancel_job(self, job_id: str) -> AdapterTrainingJobStatus:
        current = self.get_job(job_id)
        if current.status in ("queued", "running"):
            await inference.cancel(job_id)
            current = self._jobs.get(job_id, current)
            if current.status in ("queued", "running"):
                current = current.model_copy(
                    update={"status": "cancelled", "updated_at": datetime.now(UTC)}
                )
                self._jobs[job_id] = current
        return current

    def reset_for_tests(self) -> None:
        self._jobs.clear()
        self._tasks.clear()


adapter_training = AdapterTrainingManager()

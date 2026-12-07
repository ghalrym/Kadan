"""Connected worker containers, job routing, and memory scheduling across them.

Every worker container runs one program for one inference type and connects
here on its own. Workers on the same computer share its RAM and GPUs, so the
hub keeps one ledger per computer (identified by its kernel boot ID) with each
GPU counted once (identified by its UUID). The hub owns every memory decision:
a worker only pulls jobs while the hub has granted it a budget.
"""

import asyncio
import hmac
import json
import logging
import os
import time
from contextlib import suppress
from datetime import UTC, datetime
from uuid import uuid4

from api.pydantic_models.inference_task import ChatTask, InferenceTask
from api.pydantic_models.model_store import (
    ChatBackendConfig,
    ModelStoreStatus,
    SubscriptionWorkerStatus,
)
from api.services.chat_backend import load_chat_backend, save_chat_backend
from api.services.inference_cancellation import await_cleanup
from api.services.inference_errors import InferenceFailure
from api.services.inference_worker import (
    TERMINAL,
    InferenceJob,
    JobState,
    WorkerEvent,
    WorkerMemory,
    encode_request,
)
from api.services.memory_scheduler import (
    GIB,
    GROWTH_DONOR_COOLDOWN_SECONDS,
    PRIORITY,
    TOP_PRIORITY,
    Action,
    MachineLedger,
    Requirement,
    WorkerSlot,
    needs_grant,
    plan_growth,
    plan_load,
    releases,
)
from api.services.tracing import JobTracing
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)

PROTOCOL = 5

# Features served by an inference worker; downloads go to the checkpoint owner.
FEATURE_WORKERS = {
    "llm": "llm",
    "decisions": "llm",
    "tts": "tts",
    "stt": "speech",
    "image": "image",
}

NATIVE_MODEL_STORES = frozenset({"llm", "decision", "tts", "speech", "image"})

# A checkpoint's catalog kind and the worker type that downloads and runs it.
CHECKPOINT_WORKERS = {
    "llm": "llm",
    "decision": "decision",
    "speech": "tts",
    "transcription": "speech",
    "image": "image",
}


# Jobs that have not started executing can move to another worker.
REQUEUEABLE = (JobState.QUEUED, JobState.PREPARING, JobState.WAITING)

# A release the worker never confirms is reread from its status after this.
RELEASE_TIMEOUT = 60

# How long a request waits for a worker of its type to connect.
CONNECT_TIMEOUT = 30


class WorkerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HIKARI_", env_file=".env", extra="ignore"
    )

    model_idle_seconds: int = Field(default=3600, ge=1)
    kv_cache_idle_seconds: int = Field(default=3600, ge=1)


def requirement_key(fields: dict) -> tuple:
    return (fields.get("model"), "context" in fields, fields.get("context"))


def gib(budget: list[int]) -> str:
    return ", ".join(f"{value / GIB:.1f}" for value in budget)


def settings(models: ModelStoreStatus) -> tuple:
    """What a model store snapshot says that can change a memory requirement."""
    return (
        models.selected_model_id,
        tuple(
            sorted(
                (model.id, model.status, model.context_limit) for model in models.models
            )
        ),
    )


def worker_token() -> str:
    return os.getenv("HIKARI_WORKER_TOKEN") or "insecure-api-key"


def authorized(websocket: WebSocket) -> bool:
    token = worker_token()
    supplied = websocket.headers.get("authorization", "")
    return bool(token) and hmac.compare_digest(
        supplied.encode(), f"Bearer {token}".encode()
    )


def target_worker(request: InferenceTask) -> str | None:
    """The worker type for a job; None for store work (settings, downloads)."""
    if request.operation in ("download", "configure"):
        return None
    return FEATURE_WORKERS[request.feature]


def requested_model(
    request: InferenceTask, selected_llm_id: str | None = None
) -> str | None:
    del selected_llm_id
    for field in ("model_id", "model"):
        value = getattr(request.input, field, None)
        if isinstance(value, str):
            return value
    return None


class Computer:
    """One physical computer: its RAM and GPUs, shared by its worker containers."""

    def __init__(self, info: dict):
        self.id: str = info["id"]
        self.name: str = info["name"]
        # Free memory when its first worker connects, before anything loads.
        self.ledger = MachineLedger(
            capacity=[info.get("physical_ram_free", info["ram_free"])],
            workers={},
            unified_memory=bool(info.get("unified_memory", False)),
        )
        self.gpus: dict[str, int] = {}

    def gpu_index(self, device: dict) -> int:
        index = self.gpus.get(device["uuid"])
        if index is None:
            index = self.ledger.add_gpu(device["vram_free"])
            self.gpus[device["uuid"]] = index
        return index


class Worker:
    """One worker container's connection."""

    def __init__(self, websocket: WebSocket, hello: dict, computer: Computer):
        self.id = uuid4().hex
        self.websocket = websocket
        self.kind: str = hello["worker"]
        if self.kind not in PRIORITY:
            raise ValueError(f"Unknown worker type {self.kind!r}")
        self.instance: str = hello["instance"]
        self.name = f"{self.kind}@{self.instance}"
        self.computer = computer
        # The worker's own GPU order mapped onto its computer's ledger.
        self.devices = [
            computer.gpu_index(device) for device in hello["machine"]["devices"]
        ]
        self.models: ModelStoreStatus | None = None
        self.subscription_status: SubscriptionWorkerStatus | None = None
        # A budget grant permits work; only engine observations prove residency.
        self.resident_model: str | None = None
        self.resident_context: dict[str, int | None] = {}
        self.residency_known = True
        self.ready = asyncio.Event()
        self.controls: dict[str, asyncio.Future] = {}
        self.preparing: asyncio.Task | None = None
        self.jobs: set[str] = set()
        self.write_lock = asyncio.Lock()

    @property
    def slot(self) -> WorkerSlot:
        return self.computer.ledger.workers[self.id]

    def local(self, budget: list[int]) -> list[int]:
        """A ledger budget in this worker's own [host, GPU...] order."""
        return [budget[0], *(budget[index] for index in self.devices)]

    def ledger(self, local: list[int]) -> list[int]:
        """This worker's own [host, GPU...] budget in ledger order."""
        budget = [0] * len(self.computer.ledger.capacity)
        budget[0] = local[0]
        for index, value in zip(self.devices, local[1:]):
            budget[index] = value
        return budget

    async def send(
        self, message: dict | bytes | str, *, job: InferenceJob | None = None
    ):
        if isinstance(message, str):
            text = message
        elif isinstance(message, bytes):
            text = message.decode()
        else:
            text = encode_request(message).decode()
        async with self.write_lock:
            if job is not None:
                if job.cancel_requested or job.failure is not None:
                    return
                if self.id not in self.computer.ledger.workers:
                    raise InferenceFailure("Worker disconnected.", 503)
                job.machines.add(self.id)
                self.jobs.add(job.request.id)
                if job.worker is not None:
                    self.slot.pending += 1
                job.sent = True
            # Once entered, a write may have delivered even if its caller leaves.
            write = asyncio.create_task(
                asyncio.wait_for(self.websocket.send_text(text), 10)
            )
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                if job is not None:
                    job.request_cancel()
                with suppress(Exception):
                    await await_cleanup(write)
                raise

    async def control(self, command: str, timeout: float = 30, **fields) -> dict:
        request_id = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.controls[request_id] = future
        try:
            await self.send({"id": request_id, "command": command, **fields})
            return await asyncio.wait_for(future, timeout)
        finally:
            self.controls.pop(request_id, None)

    def free_bytes(self) -> int:
        free = self.computer.ledger.free()
        if self.computer.ledger.unified_memory:
            return free[0]
        return free[0] + max((free[index] for index in self.devices), default=0)


def recommended_llm_parallel_slots(
    selected_model_id: str | None, llm_workers: list[Worker]
) -> tuple[int, int] | tuple[None, None]:
    """Compute optimal background parallel subagent slots and total LLM slots.

    Based on each connected LLM worker's physical GPU VRAM relative to the active
    checkpoint's full-resident vs. hybrid-offload envelope, reserving 1 slot for
    interactive Kadan agent chat.
    """
    if not llm_workers:
        return None, None
    model_id = selected_model_id or "inkling-2-mini-iq4-nl"
    total_bg = 0
    for worker in llm_workers:
        computer = getattr(worker, "computer", None)
        devices = getattr(worker, "devices", ()) or ()
        ledger = getattr(computer, "ledger", None)
        capacity = getattr(ledger, "capacity", None) or ()
        vram_gib = (
            sum(capacity[index] for index in devices if index < len(capacity)) / GIB
        )
        if model_id.startswith("qwen4-"):
            if "-q8-" in model_id:
                per_worker = 3 if vram_gib >= 48 else 2 if vram_gib >= 24 else 1
            elif "-q4-" in model_id:
                per_worker = 3 if vram_gib >= 32 else 2 if vram_gib >= 20 else 1
            else:  # q2 compact
                per_worker = 3 if vram_gib >= 20 else 2 if vram_gib >= 10 else 1
        elif "q8-0" in model_id:
            per_worker = 3 if vram_gib >= 32 else 2 if vram_gib >= 20 else 1
        else:  # inkling iq4-nl
            per_worker = 3 if vram_gib >= 20 else 2 if vram_gib >= 12 else 1
        total_bg += per_worker
    recommended = max(1, min(8, total_bg))
    max_concurrent = max(2, min(8, recommended + 1))
    return recommended, max_concurrent


class WorkerHub:
    """The API's view of every worker container."""

    def __init__(self, on_event=None):
        self.on_event = on_event
        worker_settings = WorkerSettings()
        self.model_idle_seconds = worker_settings.model_idle_seconds
        self.kv_cache_idle_seconds = worker_settings.kv_cache_idle_seconds
        self.growth_donor_cooldown_seconds = GROWTH_DONOR_COOLDOWN_SECONDS
        self.workers: dict[str, Worker] = {}
        self.computers: dict[str, Computer] = {}
        self.jobs: dict[str, InferenceJob] = {}
        self.memory: WorkerMemory | None = None
        self.memory_observed_at: str | None = None
        self.primary: str | None = None
        # The first worker's model store; settings are mirrored to the rest.
        self.models: ModelStoreStatus | None = None
        self.chat_backend: ChatBackendConfig = load_chat_backend()
        self.wake = asyncio.Event()
        self.joined = asyncio.Condition()
        self.scheduler: asyncio.Task | None = None
        self.closing = False

    def _target_worker(self, request: InferenceTask) -> str | None:
        if request.operation in ("download", "configure"):
            return None
        if request.feature == "llm":
            if self.chat_backend.mode == "subscription":
                return "subscription_llm"
            return "llm"
        if request.feature == "decisions":
            if self.chat_backend.mode == "subscription":
                return "decision"
            # In local mode, prefer the resident GPU llm worker when its selected
            # local checkpoint is complete; fall back to CPU decision worker if
            # no local GPU llm checkpoint is ready.
            local_llm_ready = any(
                worker.kind == "llm"
                and worker.ready.is_set()
                and worker.models is not None
                and any(
                    m.id == worker.models.selected_model_id and m.status == "complete"
                    for m in worker.models.models
                )
                for worker in self.workers.values()
            )
            if local_llm_ready:
                return "llm"
            if any(
                worker.kind == "decision" and worker.ready.is_set()
                for worker in self.workers.values()
            ):
                return "decision"
            return "llm"
        return target_worker(request)

    def _compute_subscription_status(self) -> SubscriptionWorkerStatus | None:
        sub_worker = next(
            (
                worker
                for worker in self.workers.values()
                if worker.kind == "subscription_llm"
            ),
            None,
        )
        if sub_worker is None:
            if self.chat_backend.mode != "subscription":
                return None
            cfg = self.chat_backend.subscription
            return SubscriptionWorkerStatus(
                connected=False,
                ready=False,
                provider=cfg.provider if cfg else None,
                model=cfg.model if cfg else None,
                effort=cfg.effort if cfg else None,
                message="Subscription worker isn't connected right now. Check Settings → Advanced.",
                harnesses=[],
            )
        raw = sub_worker.subscription_status
        harnesses = list(raw.harnesses) if raw is not None else []
        cfg = self.chat_backend.subscription
        if cfg is None:
            return SubscriptionWorkerStatus(
                connected=True,
                ready=False,
                message="Choose a subscription provider in Settings → AI models.",
                harnesses=harnesses,
            )
        selected = next((h for h in harnesses if h.harness_id == cfg.provider), None)
        if selected is None:
            return SubscriptionWorkerStatus(
                connected=True,
                ready=False,
                provider=cfg.provider,
                model=cfg.model,
                effort=cfg.effort,
                message=f"{cfg.provider.title()} isn't available on this computer.",
                harnesses=harnesses,
            )
        resolved_model = cfg.model or selected.default_model
        if not selected.installed:
            msg = f"{selected.display_name} isn't installed on this computer."
        elif not selected.ready:
            msg = (
                selected.message
                or f"Sign in to {selected.display_name} in Settings → Coding tools."
            )
        else:
            label = (
                f"{selected.display_name} ({resolved_model})"
                if resolved_model
                else selected.display_name
            )
            msg = f"Powered by {label}."
        return SubscriptionWorkerStatus(
            connected=True,
            ready=selected.ready,
            provider=cfg.provider,
            model=resolved_model,
            effort=cfg.effort,
            message=msg,
            context_limit=(
                raw.context_limit if raw is not None and raw.context_limit else 128000
            ),
            supports_images=selected.supports_images,
            harnesses=harnesses,
        )

    async def set_chat_backend(self, config: ChatBackendConfig) -> ChatBackendConfig:
        saved = save_chat_backend(config)
        self.chat_backend = saved
        self._refresh_models()
        for worker in tuple(self.workers.values()):
            if worker.kind == "subscription_llm":
                with suppress(Exception):
                    await worker.send(
                        {
                            "command": "configure_subscription",
                            "chat_backend": saved.model_dump(mode="json"),
                        }
                    )
        return saved

    def _refresh_models(self):
        """Combine fixed checkpoints from their connected workers."""
        primary = self.workers.get(self.primary or "")
        base = primary.models if primary is not None else None
        snapshot = (
            base.model_copy(deep=True)
            if base is not None
            else ModelStoreStatus(models=[])
        )
        llm_worker = next(
            (
                worker
                for worker in self.workers.values()
                if worker.kind == "llm" and worker.models is not None
            ),
            None,
        )
        decision_worker = next(
            (
                worker
                for worker in self.workers.values()
                if worker.kind == "decision" and worker.models is not None
            ),
            None,
        )
        if llm_worker is not None:
            snapshot.selected_model_id = llm_worker.models.selected_model_id
        snapshot.defaults.llm = snapshot.selected_model_id
        local_llm_complete = llm_worker is not None and any(
            m.id == snapshot.selected_model_id and m.status == "complete"
            for m in llm_worker.models.models
        )
        if self.chat_backend.mode == "subscription" or (
            decision_worker is not None and not local_llm_complete
        ):
            snapshot.defaults.decisions = "qwen3.5-2b-q4-k-m"
        else:
            snapshot.defaults.decisions = snapshot.selected_model_id
        visible = set(snapshot.defaults.model_dump().values())
        if decision_worker is not None:
            visible.add("qwen3.5-2b-q4-k-m")
        snapshot.models = []
        known = set()
        for worker in self.workers.values():
            if worker.models is None:
                continue
            for model in worker.models.models:
                if model.id not in visible or model.id in known:
                    continue
                kind = CHECKPOINT_WORKERS.get(model.kind)
                if kind == worker.kind:
                    snapshot.models.append(model.model_copy(deep=True))
                    known.add(model.id)
        llm_workers = [
            worker
            for worker in self.workers.values()
            if worker.kind == "llm" and worker.models is not None
        ]
        recommended_slots, max_slots = recommended_llm_parallel_slots(
            snapshot.selected_model_id, llm_workers
        )
        snapshot.recommended_parallel_slots = recommended_slots
        snapshot.max_concurrent_llm_slots = max_slots
        snapshot.chat_backend = self.chat_backend.model_copy(deep=True)
        snapshot.subscription_status = self._compute_subscription_status()
        has_any_worker = bool(self.workers)
        self.models = (
            snapshot if base is not None or snapshot.models or has_any_worker else None
        )

    async def start(self):
        self.scheduler = asyncio.create_task(self._schedule_loop())

    async def close(self):
        self.closing = True
        if self.scheduler is not None:
            self.scheduler.cancel()
            with suppress(asyncio.CancelledError):
                await self.scheduler
        for worker in tuple(self.workers.values()):
            with suppress(Exception):
                await worker.websocket.close()

    # Connections

    async def serve(self, websocket: WebSocket):
        """Registers one worker container and relays its messages until it leaves."""
        try:
            hello = json.loads(await asyncio.wait_for(websocket.receive_text(), 30))
            if hello.get("state") != "hello" or hello.get("protocol") != PROTOCOL:
                raise ValueError("Unsupported worker protocol")
            info = hello["machine"]
            computer = self.computers.get(info["id"]) or Computer(info)
            worker = Worker(websocket, hello, computer)
        except (
            TimeoutError,
            ValueError,
            KeyError,
            TypeError,
            InferenceFailure,
        ) as error:
            log.warning("Rejected worker: %s", error)
            await websocket.close(code=1008)
            return
        self.computers[computer.id] = computer
        computer.ledger.workers[worker.id] = WorkerSlot(
            name=worker.id,
            kind=worker.kind,
            devices=worker.devices,
            host_limit=info.get("ram_limit", info["ram_free"]),
            budget=[0] * len(computer.ledger.capacity),
            # A reconnect has no completion history; allow a full idle period.
            last_used=time.monotonic(),
        )
        self.workers[worker.id] = worker
        if self.primary is None and worker.kind in NATIVE_MODEL_STORES:
            self.primary = worker.id
        if worker.kind == "subscription_llm" and isinstance(
            hello.get("subscription"), dict
        ):
            worker.subscription_status = SubscriptionWorkerStatus.model_validate(
                hello["subscription"]
            )
            self._refresh_models()
        log.info("Worker %s connected on %s", worker.name, computer.name)
        try:
            while True:
                text = await websocket.receive_text()
                try:
                    await self._dispatch(worker, json.loads(text))
                except (ValueError, ValidationError, KeyError) as error:
                    log.warning("Invalid message from %s: %s", worker.name, error)
        except WebSocketDisconnect:
            pass
        finally:
            await self._disconnected(worker)

    async def _dispatch(self, worker: Worker, message: dict):
        state = message.get("state")
        if state == "models":
            models = ModelStoreStatus.model_validate(message["models"])
            # Every finished job resends the store; only a change to settings
            # or checkpoints can change what a worker needs.
            if worker.models is None or settings(models) != settings(worker.models):
                worker.slot.requirement = None
                self.wake.set()
            worker.models = models
            self._refresh_models()
            return
        if state == "subscription":
            worker.subscription_status = SubscriptionWorkerStatus.model_validate(
                message["subscription"]
            )
            self._refresh_models()
            return
        if state == "ready":
            # Routable only once its settings match the primary's.
            worker.preparing = asyncio.create_task(self._prepare(worker))
            return
        if state == "worker":
            if message.get("worker") == worker.kind:
                slot = worker.slot
                slot.loaded = message["loaded"]
                slot.budget = worker.ledger(list(message["budget"]))
                slot.releasing = False
                if "model" in message:
                    if worker.resident_model != message["model"]:
                        worker.resident_context = {}
                    worker.resident_model = message["model"]
                    worker.residency_known = True
                log.info(
                    "%s %s; budget %s GiB",
                    worker.name,
                    message.get("event", "updated"),
                    gib(slot.budget),
                )
            self.wake.set()
            return
        future = worker.controls.get(message.get("id", ""))
        if future is not None:
            if future.done():
                return
            if state == "rejected":
                future.set_exception(
                    InferenceFailure(
                        message.get("error") or "Worker command rejected.",
                        message.get("status_code", 502),
                    )
                )
            else:
                future.set_result(message)
            return
        # Tracing metadata is optional and cannot reject a valid job event.
        spans = message.pop("trace_spans", None)
        job = self.jobs.get(message.get("id", ""))
        if (
            state in TERMINAL
            and job is not None
            and worker.id in job.machines
            and job.tracing is not None
            and isinstance(spans, list)
        ):
            for native in spans[:16]:
                job.tracing.native(worker, native)
        self._job_event(worker, WorkerEvent.model_validate(message))

    async def _disconnected(self, worker: Worker):
        self.workers.pop(worker.id, None)
        computer = worker.computer
        computer.ledger.workers.pop(worker.id, None)
        if not computer.ledger.workers:
            self.computers.pop(computer.id, None)
        if self.primary == worker.id:
            self.primary = next(
                (
                    wid
                    for wid, candidate in self.workers.items()
                    if candidate.kind in NATIVE_MODEL_STORES
                ),
                None,
            )
        self._refresh_models()
        for future in worker.controls.values():
            if not future.done():
                future.set_exception(InferenceFailure("Worker disconnected.", 503))
        log.warning("Worker %s disconnected", worker.name)
        for job_id in tuple(worker.jobs):
            job = self.jobs.get(job_id)
            if job is None:
                continue
            job.machines.discard(worker.id)
            if job.cancel_requested or job.failure is not None:
                if not job.machines:
                    self._settle(job)
                continue
            if job.worker is not None and job.state in REQUEUEABLE:
                try:
                    await self._send_job(job)
                    continue
                except InferenceFailure:
                    pass
            failure = InferenceFailure("Worker disconnected.", 503)
            if job.worker is None:
                job.failure = job.failure or failure
                if not job.machines:
                    self._settle(job)
            else:
                self._fail(job, failure)
        self.wake.set()

    # Jobs

    def _ready(self, kind: str | None = None) -> list[Worker]:
        return [
            worker
            for worker in self.workers.values()
            if worker.ready.is_set() and (kind is None or worker.kind == kind)
        ]

    def _route(self, kind: str) -> Worker:
        candidates = self._ready(kind)
        if not candidates:
            raise InferenceFailure(f"No {kind} worker is connected.", 503)
        loaded = [worker for worker in candidates if worker.slot.loaded]
        return max(loaded or candidates, key=Worker.free_bytes)

    def _store_targets(self, request: InferenceTask) -> list[Worker]:
        """Route settings to persistence owners, downloads to checkpoint owners."""
        if request.operation == "configure":
            if request.feature == "llm_selection":
                targets = [
                    worker
                    for worker in self._ready()
                    if worker.kind in NATIVE_MODEL_STORES
                ]
                if not targets:
                    raise InferenceFailure(
                        "No native model store is connected to save settings.",
                        503,
                    )
            else:
                targets = self._ready()
        else:
            kind = None
            for model in self.models.models if self.models is not None else []:
                if model.id == request.input.model_id:
                    kind = CHECKPOINT_WORKERS.get(model.kind)
            targets, computers = [], set()
            for worker in self._ready(kind):
                if worker.computer.id not in computers:
                    computers.add(worker.computer.id)
                    targets.append(worker)
        if not targets:
            raise InferenceFailure("No worker is connected for this model.", 503)
        return targets

    async def _send_job(self, job: InferenceJob):
        if job.result.done():
            return
        if job.cancel_requested or job.failure is not None:
            self._settle(job)
            return
        payload = job.encoded_payload
        if payload is None:
            message = job.request.model_dump(mode="json")
            if job.tracing is not None:
                message.update(job.tracing.parent)
            payload = encode_request(message).decode()
            job.encoded_payload = payload
        targets = (
            self._store_targets(job.request)
            if job.worker is None
            else [self._route(job.worker)]
        )
        # A terminal event can arrive during send, including an overlapping requeue.
        job.submissions += 1
        try:
            for worker in targets:
                if job.cancel_requested or job.failure is not None:
                    break
                if worker.id not in self.workers:
                    job.failure = InferenceFailure("Worker disconnected.", 503)
                    break
                await worker.send(payload, job=job)
        except BaseException as error:
            if isinstance(error, InferenceFailure):
                job.failure = job.failure or error
            job.request_cancel()
            raise
        finally:
            job.submissions -= 1
            self._settle(job)
            self.wake.set()

    async def _wait_for_worker(self, request: InferenceTask):
        """Gives worker containers that are still starting time to connect."""
        kind = self._target_worker(request)
        deadline = time.monotonic() + CONNECT_TIMEOUT
        async with self.joined:
            while not self._ready(kind):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.joined.wait(), remaining)

    async def submit(self, request: InferenceTask, *, streaming=False) -> InferenceJob:
        if self.closing:
            raise InferenceFailure("Inference is stopping.")
        await self._wait_for_worker(request)
        chosen_worker = self._target_worker(request)
        if chosen_worker == "subscription_llm" and isinstance(request.input, ChatTask):
            request = request.model_copy(
                update={
                    "input": request.input.model_copy(
                        update={
                            "chat_backend": self.chat_backend.model_dump(mode="json")
                        }
                    )
                }
            )
        tracing = JobTracing()
        payload_dict = request.model_dump(mode="json")
        payload_dict.update(tracing.parent)
        # Reject oversized input before registering a job that was never queued,
        # and reuse the serialized payload bytes when transmitting to workers.
        try:
            encoded_payload = encode_request(payload_dict).decode()
        except BaseException:
            tracing.end(failed=True)
            raise
        if request.id in self.jobs:
            tracing.end(failed=True)
            raise InferenceFailure("Request is already active.", 409)
        job = InferenceJob(request, streaming)
        job.tracing = tracing
        job.encoded_payload = encoded_payload
        job.worker = chosen_worker
        self.jobs[request.id] = job
        try:
            await self._send_job(job)
            await asyncio.wait_for(asyncio.shield(job.accepted), 10)
        except BaseException:
            if job.sent:
                with suppress(Exception, asyncio.CancelledError):
                    await await_cleanup(asyncio.create_task(self.cancel_and_join(job)))
            for future in (job.accepted, job.result):
                if future.done() and not future.cancelled():
                    future.exception()
            self._release(job)
            self.jobs.pop(request.id, None)
            job.tracing.end(failed=True)
            raise
        return job

    async def offload(self, kind: str):
        """Releases every worker of a type, e.g. after an unload."""
        for worker in tuple(self.workers.values()):
            slot = worker.slot
            if worker.kind != kind or not slot.loaded or slot.releasing:
                continue
            await self._apply(worker.computer, [Action("offload", worker.id)])

    async def cancel(self, job_id: str):
        job = self.jobs.get(job_id)
        if job is None or job.result.done():
            return
        job.request_cancel()
        if not any(worker_id in self.workers for worker_id in job.machines):
            job.machines.clear()
            self._fail(job, InferenceFailure("Inference cancelled.", 499))
            return
        send_error = None
        for worker_id in tuple(job.machines):
            worker = self.workers.get(worker_id)
            if worker is not None:
                try:
                    await worker.send({"id": job_id, "command": "cancel"})
                except (
                    InferenceFailure,
                    RuntimeError,
                    OSError,
                    TimeoutError,
                    WebSocketDisconnect,
                ) as error:
                    send_error = send_error or error
        if send_error is not None:
            raise send_error

    async def cancel_and_join(self, job: InferenceJob):
        job.request_cancel()
        # A job whose workers are all gone has no one left to report its end.
        if not job.result.done() and not any(
            worker_id in self.workers for worker_id in job.machines
        ):
            job.machines.clear()
            self._fail(job, InferenceFailure("Inference cancelled.", 499))
        if not job.result.done():
            try:
                await self.cancel(job.request.id)
            except (
                InferenceFailure,
                RuntimeError,
                OSError,
                TimeoutError,
                WebSocketDisconnect,
            ):
                # A failed send does not confirm cleanup; wait for an end or disconnect.
                pass
        with suppress(Exception):
            await asyncio.shield(job.result)

    def _worker_has_active_job(self, worker: Worker) -> bool:
        for jid in worker.jobs:
            active = self.jobs.get(jid)
            if active is not None and active.state in (
                JobState.PREPARING,
                JobState.LOADING,
                JobState.RUNNING,
            ):
                return True
        return False

    def _release(self, job: InferenceJob, worker_id: str | None = None):
        for current in [worker_id] if worker_id else tuple(job.machines):
            worker = self.workers.get(current)
            if worker is None or job.request.id not in worker.jobs:
                continue
            worker.jobs.discard(job.request.id)
            if job.worker is not None:
                slot = worker.slot
                slot.pending = max(0, slot.pending - 1)
                slot.busy = self._worker_has_active_job(worker)
                slot.last_used = time.monotonic()
        self.wake.set()

    def _fail(self, job: InferenceJob, failure: InferenceFailure):
        job.failure = job.failure or failure
        failure = job.failure
        if job.submissions:
            return
        if job.tracing is not None:
            job.tracing.end(failed=True)
        job.identified.set()
        if not job.accepted.done():
            job.accepted.set_exception(failure)
        if not job.result.done():
            job.result.set_exception(failure)
        self._release(job)
        job.machines.clear()

    def _settle(self, job: InferenceJob):
        if job.submissions or job.machines or job.result.done():
            return
        if job.tracing is not None:
            job.tracing.end(failed=job.failure is not None)
        job.identified.set()
        if not job.accepted.done():
            if job.failure is not None:
                job.accepted.set_exception(job.failure)
            else:
                job.accepted.set_result(None)
        if job.failure is not None:
            job.result.set_exception(job.failure)
        else:
            job.result.set_result(job.outcome)

    def _job_event(self, worker: Worker, event: WorkerEvent):
        job = self.jobs.get(event.id)
        if job is None or worker.id not in job.machines:
            log.debug("Event for unknown job %s from %s", event.id, worker.name)
            return
        if job.tracing is not None:
            job.tracing.event(worker, event)
        if event.memory is not None and worker.kind == "llm":
            self.memory = event.memory
            self.memory_observed_at = datetime.now(UTC).isoformat()
        if event.model is not None:
            job.model = event.model
            job.identified.set()
        if job.request.feature == "llm" and event.context is not None:
            job.context = event.context
        if (
            worker.kind == "llm"
            and job.request.feature == "llm"
            and event.state == "succeeded"
        ):
            worker.resident_model = (
                None if job.request.operation == "unload" else job.model
            )
            worker.resident_context = (
                job.context if worker.resident_model is not None else {}
            )
            worker.residency_known = (
                job.request.operation == "unload" or job.model is not None
            )
        elif (
            worker.kind == "llm"
            and job.request.feature == "llm"
            and event.state in ("failed", "cancelled")
        ):
            # Preparation cancellation can leave an old engine resident, while
            # execution failure can destroy it without a control snapshot.
            worker.residency_known = False
            worker.resident_model = None
            worker.resident_context = {}
        if event.state == "content":
            if job.events is not None and job.stream_error is None:
                try:
                    job.events.put_nowait({"content": event.content})
                except asyncio.QueueFull:
                    asyncio.create_task(self.cancel(event.id))
                    job.stream_error = "Chat stream consumer is too slow."
            return
        if event.state == "reasoning":
            if job.events is not None and job.stream_error is None:
                try:
                    job.events.put_nowait({"reasoning_delta": event.content})
                except asyncio.QueueFull:
                    asyncio.create_task(self.cancel(event.id))
                    job.stream_error = "Chat stream consumer is too slow."
            return
        if event.state == "progress":
            if self.on_event is not None:
                self.on_event(job, event)
            return
        if event.state == "waiting_for_resources" and job.state != JobState.WAITING:
            # The grant may predate a change in what the worker needs.
            if job.worker is not None:
                worker.slot.requirement = None
                self.wake.set()
            log.warning(
                "%s job %s waits for memory: %s",
                worker.name,
                job.request.id,
                event.error or "no reason given",
            )
        job.state = JobState(event.state)
        if job.worker is not None:
            worker.slot.busy = event.state in (
                "preparing",
                "loading",
                "running",
            ) or self._worker_has_active_job(worker)
        # Acceptance is the first queue; downloads may take far longer to finish.
        if event.state == "queued" and not job.accepted.done():
            job.accepted.set_result(None)
        if self.on_event is not None:
            self.on_event(job, event)
        if event.state not in TERMINAL:
            return
        job.machines.discard(worker.id)
        self._release(job, worker.id)
        if event.state == "succeeded":
            if job.outcome is None or worker.id == self.primary:
                job.outcome = event.result
        elif job.failure is None:
            status = (
                (429 if event.error == "queue_full" else 503)
                if event.state == "rejected"
                else 499
                if event.state == "cancelled"
                else event.status_code
            )
            job.failure = InferenceFailure(
                event.error or "Inference cancelled.", status
            )
        if not job.machines:
            self._settle(job)

    # Settings consistency across workers

    async def _synchronize(self, worker: Worker):
        """Bring a newly connected worker's settings in line with the primary."""
        primary = self.workers.get(self.primary or "")
        if (
            worker.kind not in NATIVE_MODEL_STORES
            or primary is None
            or primary is worker
        ):
            return
        source, target = primary.models, worker.models
        if source is None or target is None:
            return
        tasks = []
        if source.selected_model_id != target.selected_model_id:
            tasks.append(
                {"feature": "llm_selection", "model_id": source.selected_model_id}
            )
        limits = {model.id: model.context_limit for model in target.models}
        for model in source.models:
            if (
                model.kind == "llm"
                and model.id in limits
                and limits[model.id] != model.context_limit
            ):
                tasks.append(
                    {
                        "feature": "model_context",
                        "model_id": model.id,
                        "context_limit": model.context_limit,
                    }
                )
        for task in tasks:
            job = InferenceJob(InferenceTask(operation="configure", input=task), False)
            job.machines.add(worker.id)
            self.jobs[job.request.id] = job
            worker.jobs.add(job.request.id)
            try:
                await worker.send(job.request.model_dump(mode="json"))
                await asyncio.wait_for(asyncio.shield(job.result), 60)
            finally:
                worker.jobs.discard(job.request.id)
                self.jobs.pop(job.request.id, None)

    async def _prepare(self, worker: Worker):
        """Synchronizes settings, then makes the worker routable."""
        try:
            await self._synchronize(worker)
        except Exception:
            log.exception("Could not synchronize settings to %s", worker.name)
            await worker.websocket.close(code=1011)
            return
        worker.ready.set()
        async with self.joined:
            self.joined.notify_all()
        self.wake.set()

    # Scheduling

    async def _schedule_loop(self):
        while True:
            with suppress(TimeoutError):
                await asyncio.wait_for(self.wake.wait(), 1)
            self.wake.clear()
            for computer in tuple(self.computers.values()):
                try:
                    await self._schedule(computer)
                except InferenceFailure as error:
                    log.warning("Scheduling on %s failed: %s", computer.name, error)
                except Exception:
                    log.exception("Scheduling on %s failed", computer.name)

    def _head_fields(self, worker: Worker) -> dict:
        """What the oldest queued job asks for that changes the worker's needs."""
        selected_llm = (
            worker.models.selected_model_id
            if worker.models is not None
            else self.models.selected_model_id
            if self.models is not None
            else None
        )
        for job in self.jobs.values():
            if job.worker != worker.kind or worker.id not in job.machines:
                continue
            fields = {"model": requested_model(job.request, selected_llm)}
            # A load's explicit context overrides the saved one, null included.
            if (
                job.request.operation == "load"
                and "context_limit" in job.request.input.model_fields_set
            ):
                fields["context"] = job.request.input.context_limit
            return fields
        return {"model": None}

    async def _requirement(self, worker: Worker) -> Requirement:
        fields = self._head_fields(worker)
        try:
            reply = await worker.control("requirement", **fields)
            requirement = Requirement.parse(reply)
            requirement.key = requirement_key(fields)
            return requirement
        except InferenceFailure as error:
            # Preparation reports the real problem (no download) once
            # the worker runs; a host-only budget lets it get that far.
            log.info("No memory requirement for %s: %s", worker.name, error)
            return Requirement(
                model="", minimum=(0, 0), preferred=(0, 0), key=requirement_key(fields)
            )

    async def _apply(self, computer: Computer, actions: list[Action]) -> bool:
        for action in actions:
            worker = self.workers[action.worker]
            slot = worker.slot
            release = releases(slot, action)
            if release:
                # Mark before sending: the worker may confirm the release before
                # its reply to this command arrives. The old charge stays until
                # its "worker" event updates the ledger and wakes planning. If
                # the command fails, the timeout rereads the worker's state.
                slot.releasing = True
                slot.releasing_since = time.monotonic()
            if action.kind == "offload":
                reply = await worker.control("offload")
            else:
                reply = await worker.control(
                    "load",
                    budget=worker.local(action.budget),
                    kv_cache_idle_seconds=self.kv_cache_idle_seconds,
                )
            if not reply.get("ok"):
                # The worker started a job in the meantime; nothing changed.
                slot.releasing = False
                log.info("%s %s refused: busy", action.kind, worker.name)
                return False
            if release:
                log.info("%s %s requested", action.kind, worker.name)
                return False
            computer.ledger.apply(action)
            log.info("%s %s with %s GiB", action.kind, worker.name, gib(action.budget))
        return True

    async def _refresh_unified_capacity(self, computer: Computer, worker: Worker):
        """Re-probes idle unified-memory capacity so freed host RAM is visible."""
        ledger = computer.ledger
        if not ledger.unified_memory or any(
            slot.loaded or slot.releasing for slot in ledger.workers.values()
        ):
            return
        try:
            reply = await asyncio.wait_for(worker.control("status"), timeout=2)
        except (
            InferenceFailure,
            RuntimeError,
            OSError,
            TimeoutError,
            WebSocketDisconnect,
        ):
            return
        machine = reply.get("machine") if isinstance(reply, dict) else None
        if not isinstance(machine, dict):
            return
        ram_free = machine.get("physical_ram_free", machine.get("ram_free"))
        if isinstance(ram_free, int) and ram_free >= 0:
            ledger.capacity[0] = ram_free
        if (
            machine.get("ram_limit") is None
            and isinstance(ram_free, int)
            and ram_free >= 0
        ):
            for slot in ledger.workers.values():
                slot.host_limit = ram_free
        for device in machine.get("devices") or ():
            if not isinstance(device, dict):
                continue
            uuid = device.get("uuid")
            vram_free = device.get("vram_free")
            if uuid in computer.gpus and isinstance(vram_free, int) and vram_free >= 0:
                ledger.capacity[computer.gpus[uuid]] = vram_free

    async def _reject_unfittable(self, worker: Worker, requirement: Requirement):
        """Fails jobs that need more memory than the worker's computer has."""
        host, device = (value / GIB for value in requirement.minimum)
        capacity = worker.computer.ledger.capacity
        host_capacity = capacity[0]
        if worker.slot.host_limit is not None:
            host_capacity = min(host_capacity, worker.slot.host_limit)
        failure = InferenceFailure(
            f"{requirement.model or worker.kind} needs at least {host:.1f} GiB RAM and "
            f"{device:.1f} GiB of VRAM; {worker.name} has "
            f"{host_capacity / GIB:.1f} GiB RAM and "
            f"{sum(capacity[index] for index in worker.devices) / GIB:.1f} GiB free "
            f"across {len(worker.devices)} GPU(s).",
            507,
        )
        log.warning("%s", failure)
        for job_id in tuple(worker.jobs):
            job = self.jobs.get(job_id)
            if job is not None and job.worker == worker.kind:
                with suppress(InferenceFailure, RuntimeError, OSError, TimeoutError):
                    await worker.send({"id": job_id, "command": "cancel"})
                self._fail(job, failure)

    async def _resynchronize(self, computer: Computer):
        """Rereads workers whose release was never confirmed.

        A worker still cleaning up keeps its old charge. Otherwise it is charged
        the larger of its budget and what its engine still holds, so memory is
        never credited while allocations remain.
        """
        for slot in computer.ledger.workers.values():
            worker = self.workers.get(slot.name)
            if worker is None or not slot.releasing:
                continue
            reply = await worker.control("status")
            for status in reply["workers"]:
                if status["worker"] != worker.kind:
                    continue
                if status.get("releasing"):
                    slot.releasing_since = time.monotonic()
                    continue
                local = [
                    max(budget, used)
                    for budget, used in zip(status["budget"], status.get("used", []))
                ] or list(status["budget"])
                slot.loaded = status["loaded"]
                if "model" in status:
                    if worker.resident_model != status["model"]:
                        worker.resident_context = {}
                    worker.resident_model = status["model"]
                    worker.residency_known = True
                slot.budget = worker.ledger(local)
                slot.releasing = False

    async def _schedule(self, computer: Computer):
        ledger = computer.ledger
        # Nothing is planned on top of memory that is still being released.
        releasing = [slot for slot in ledger.workers.values() if slot.releasing]
        if releasing:
            if any(
                time.monotonic() - slot.releasing_since > RELEASE_TIMEOUT
                for slot in releasing
            ):
                log.warning(
                    "Release on %s was not confirmed; rereading budgets", computer.name
                )
                await self._resynchronize(computer)
            return
        workers = {
            slot.name: self.workers[slot.name]
            for slot in ledger.workers.values()
            if slot.name in self.workers and self.workers[slot.name].ready.is_set()
        }
        slots = [worker.slot for worker in workers.values()]
        # A new head job may ask for another model or context.
        for slot in slots:
            if (
                slot.pending
                and slot.requirement is not None
                and slot.requirement.key is not None
                and slot.requirement.key
                != requirement_key(self._head_fields(workers[slot.name]))
            ):
                slot.requirement = None
        # Resident workers keep current requirements so they can shrink and grow.
        for slot in slots:
            if slot.requirement is None and (slot.loaded or slot.pending):
                slot.requirement = await self._requirement(workers[slot.name])
        waiting = sorted(
            (slot for slot in slots if needs_grant(ledger, slot)),
            key=lambda slot: (slot.priority, slot.last_used),
        )
        for slot in waiting:
            # The unloaded language model keeps room for its minimum.
            for other in slots:
                if (
                    other.requirement is None
                    and not other.loaded
                    and other.priority == TOP_PRIORITY < slot.priority
                ):
                    other.requirement = await self._requirement(workers[other.name])
            if slot.requirement is None:
                slot.requirement = await self._requirement(workers[slot.name])
            if (
                ledger.fit(
                    slot.requirement, ledger.capacity, slot.devices, slot.host_limit
                )
                is None
            ):
                await self._refresh_unified_capacity(computer, workers[slot.name])
                if (
                    ledger.fit(
                        slot.requirement, ledger.capacity, slot.devices, slot.host_limit
                    )
                    is None
                ):
                    await self._reject_unfittable(workers[slot.name], slot.requirement)
                    continue
            actions = plan_load(ledger, slot.name)
            if actions is None:
                continue
            if not await self._apply(computer, actions):
                return
        # Requests take precedence, including queued jobs that already have a
        # budget. Recheck after the requirement and grant RPCs above.
        if not any(slot.pending for slot in ledger.workers.values()):
            now = time.monotonic()
            for slot in slots:
                if (
                    slot.loaded
                    and not slot.busy
                    and not slot.releasing
                    and now - slot.last_used >= self.model_idle_seconds
                ):
                    await self._apply(computer, [Action("offload", slot.name)])
                    return
        await self._apply(
            computer,
            plan_growth(
                ledger,
                now=time.monotonic(),
                donor_cooldown_seconds=self.growth_donor_cooldown_seconds,
            ),
        )

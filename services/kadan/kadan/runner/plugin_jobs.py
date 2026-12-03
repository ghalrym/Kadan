"""Durable background job queue for built-in Hikari plugins (Images, future 3D assets, etc.)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Any, Protocol
from uuid import UUID, uuid4, uuid5

import httpx
from kadan_tracing import job_span, traced
from pydantic import BaseModel

from ..api.config import ServiceError
from ..api.pydantic_models.agent_runs import PluginJob, PluginJobState
from ..api.pydantic_models.resources import AgentKey
from ..api.pydantic_models.routines import serialize_routine_event_content
from .image_jobs import (
    CANCEL_POLL_SECONDS,
    HEARTBEAT_SECONDS,
    LEASE_SECONDS,
    MAX_IMAGE_BYTES,
    TERMINAL,
    GeneratedImage,
    UnusableSavedImage,
    validate_png,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GeneratedArtifact:
    data: bytes
    filename: str
    media_type: str
    title: str
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class SavedPluginAsset(BaseModel):
    id: UUID
    agent_key: AgentKey
    media_type: str
    sha256: str
    deleted_at: datetime | None = None


class PluginJobHandler(Protocol):
    """Per-job-kind execution, validation, and upstream cancel contract."""

    job_kind: str
    plugin_slug: str

    async def execute(
        self,
        services: Any,
        *,
        prompt: str,
        input_payload: dict[str, Any],
        request_id: UUID,
    ) -> GeneratedArtifact: ...

    def validate_saved_bytes(self, data: bytes) -> None: ...

    async def cancel_upstream(
        self, services: Any, request_id: UUID, *, timeout: float = 5.0
    ) -> dict[str, Any] | None: ...


class ImagePluginJobHandler:
    """Built-in Images plugin handler backed by Hikari FLUX.2 Klein 4B."""

    job_kind = "image"
    plugin_slug = "images"

    async def execute(
        self,
        services: Any,
        *,
        prompt: str,
        input_payload: dict[str, Any],
        request_id: UUID,
    ) -> GeneratedArtifact:
        aspect = str(input_payload.get("aspect") or "1:1")
        response = await services.client.post(
            services.settings.hikari_url + "/v1/images/generations",
            json={"prompt": prompt, "count": 1, "aspect": aspect},
            headers={"x-kadan-request-id": str(request_id)},
            timeout=httpx.Timeout(None, connect=3),
        )
        if not response.is_success:
            try:
                detail = response.json().get("detail")
            except (ValueError, AttributeError):
                detail = None
            message = (
                f"Hikari image generation failed (HTTP {response.status_code}): {detail}"
                if isinstance(detail, str) and detail.strip()
                else f"Hikari image generation failed (HTTP {response.status_code})."
            )
            raise ServiceError(message, 502, "image_generation_failed")
        result = GeneratedImage.model_validate(response.json()["image"])
        if len(result.images_base64[0]) > (MAX_IMAGE_BYTES + 2) // 3 * 4:
            raise ServiceError("Generated image is too large.", 502, "invalid_image")
        raw = base64.b64decode(result.images_base64[0], validate=True)
        validate_png(raw)
        return GeneratedArtifact(
            data=raw,
            filename="generated-image.png",
            media_type="image/png",
            title="Generated image",
            tags=("generated-image",),
            metadata={"aspect": aspect},
        )

    def validate_saved_bytes(self, data: bytes) -> None:
        validate_png(data)

    async def cancel_upstream(
        self, services: Any, request_id: UUID, *, timeout: float = 5.0
    ) -> dict[str, Any] | None:
        return await services.json_request(
            "Hikari",
            "POST",
            f"/v1/images/requests/{request_id}/cancel",
            timeout=timeout,
        )


DEFAULT_PLUGIN_JOB_HANDLERS: dict[str, PluginJobHandler] = {
    "image": ImagePluginJobHandler(),
}


async def has_active_plugin_jobs(services: Any) -> bool:
    """Return True if any chat or routine plugin job is queued, running, or cancelling."""
    plugin_jobs = getattr(services, "plugin_jobs", None)
    routine_tasks = getattr(plugin_jobs, "routine_tasks", None)
    if isinstance(routine_tasks, dict) and any(
        not task.done() for task in routine_tasks.values()
    ):
        return True
    try:
        raw_jobs = await services.json_request("Tsuchi", "GET", "/api/plugin-jobs")
    except ServiceError as error:
        if error.status == 404:
            return False
        logger.debug("Could not check active plugin jobs: %s", error)
        return False
    return isinstance(raw_jobs, list) and bool(raw_jobs)


class PluginJobs:
    """Durable async job queue for built-in Hikari plugins with crash recovery and wake-ups."""

    def __init__(
        self,
        services: Any,
        handlers: dict[str, PluginJobHandler] | None = None,
    ):
        self.services = services
        self.handlers: dict[str, PluginJobHandler] = dict(
            DEFAULT_PLUGIN_JOB_HANDLERS if handlers is None else handlers
        )
        self.owner = uuid4()
        self.wakeup = asyncio.Event()
        self.lock = asyncio.Lock()
        self.runner: asyncio.Task | None = None
        self.routine_tasks: dict[UUID, asyncio.Task[None]] = {}
        self.routine_cancel_poll_seconds: float = CANCEL_POLL_SECONDS
        self.stopping = False

    def register_handler(self, handler: PluginJobHandler) -> None:
        self.handlers[handler.job_kind] = handler

    def start(self) -> None:
        if self.runner is None:
            self.stopping = False
            self.runner = asyncio.create_task(self.run(), name="plugin-jobs")

    async def close(self) -> None:
        self.stopping = True
        if self.runner is not None:
            self.runner.cancel()
            await asyncio.gather(self.runner, return_exceptions=True)
            self.runner = None
        tasks = list(self.routine_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            self.routine_tasks.clear()

    def _preempt_background_llm(self) -> None:
        """Yield in-flight background LLM tasks so Hikari media workloads can acquire memory."""
        for attr in ("heartbeat", "memory_queue", "compactor"):
            component = getattr(self.services, attr, None)
            if component is not None and hasattr(component, "preempt"):
                component.preempt()

    async def cancel_upstream_best_effort(
        self, handler: PluginJobHandler, request_id: UUID, *, timeout: float = 5.0
    ) -> None:
        try:
            await asyncio.wait_for(
                handler.cancel_upstream(self.services, request_id, timeout=timeout),
                timeout=timeout,
            )
        except (ServiceError, TimeoutError, httpx.HTTPError, OSError) as exc:
            logger.warning(
                "Could not confirm Hikari cancel for plugin request %s: %s",
                request_id,
                exc,
            )

    async def _deliver_routine_plugin_event(
        self,
        *,
        agent_key: str,
        routine_run_id: UUID,
        job_id: UUID,
        payload: dict[str, Any],
        timeout: float = 5.0,
    ) -> None:
        try:
            await asyncio.wait_for(
                self.services.json_request(
                    "Tsuchi",
                    "POST",
                    f"/api/agents/{agent_key}/routine-runs/{routine_run_id}/events",
                    json={
                        "id": str(uuid5(job_id, "plugin-event")),
                        "idempotency_key": f"plugin:{job_id}",
                        "kind": "plugin",
                        "content": serialize_routine_event_content(payload),
                        "data": payload,
                    },
                    timeout=timeout,
                ),
                timeout=timeout,
            )
            routine_runs = getattr(self.services, "routine_runs", None)
            if routine_runs is not None and hasattr(routine_runs, "wakeup"):
                routine_runs.wakeup.set()
        except (ServiceError, TimeoutError, httpx.HTTPError, OSError) as error:
            logger.info(
                "Routine plugin event for job=%s routine_run=%s dropped: %s",
                job_id,
                routine_run_id,
                error,
            )

    async def _routine_run_is_terminal(
        self, agent_key: str, routine_run_id: UUID, *, timeout: float = 3.0
    ) -> bool:
        try:
            raw = await asyncio.wait_for(
                self.services.json_request(
                    "Tsuchi",
                    "GET",
                    f"/api/agents/{agent_key}/routine-runs/{routine_run_id}",
                    timeout=timeout,
                ),
                timeout=timeout,
            )
            return isinstance(raw, dict) and raw.get("status") in {
                "cancelled",
                "failed",
            }
        except (ServiceError, TimeoutError, httpx.HTTPError, OSError):
            return False

    def submit_routine_job(
        self,
        *,
        plugin_slug: str,
        job_kind: str,
        label: str,
        agent_key: str,
        routine_run_id: UUID,
        job_id: UUID,
        prompt: str,
        input_payload: dict[str, Any] | None = None,
    ) -> UUID:
        """Start an async built-in plugin job whose completion/failure wakes a routine run."""
        asset_id = uuid5(job_id, "asset")
        existing = self.routine_tasks.get(job_id)
        if existing is not None and not existing.done():
            return asset_id
        self._preempt_background_llm()
        task = asyncio.create_task(
            self._run_routine_job(
                plugin_slug=plugin_slug,
                job_kind=job_kind,
                label=label,
                agent_key=agent_key,
                routine_run_id=routine_run_id,
                job_id=job_id,
                asset_id=asset_id,
                prompt=prompt,
                input_payload=dict(input_payload or {}),
            ),
            name=f"routine-plugin-{job_kind}-{job_id}",
        )
        self.routine_tasks[job_id] = task
        task.add_done_callback(lambda _: self.routine_tasks.pop(job_id, None))
        return asset_id

    async def _execute_and_upload_routine_job(
        self,
        *,
        handler: PluginJobHandler,
        plugin_slug: str,
        job_kind: str,
        label: str,
        agent_key: str,
        routine_run_id: UUID,
        job_id: UUID,
        asset_id: UUID,
        request_id: UUID,
        prompt: str,
        input_payload: dict[str, Any],
    ) -> dict[str, Any]:
        artifact = await handler.execute(
            self.services,
            prompt=prompt,
            input_payload=input_payload,
            request_id=request_id,
        )
        value = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/agents/{agent_key}/assets",
            files={"file": (artifact.filename, artifact.data, artifact.media_type)},
            data={
                "title": artifact.title,
                "tags": json.dumps(
                    [
                        *artifact.tags,
                        f"plugin:{plugin_slug}",
                        str(job_id),
                        f"routine-run:{routine_run_id}",
                    ]
                ),
                "asset_id": str(asset_id),
            },
        )
        asset = SavedPluginAsset.model_validate(value)
        if (
            asset.id != asset_id
            or asset.agent_key != agent_key
            or asset.deleted_at
            or asset.sha256 != hashlib.sha256(artifact.data).hexdigest()
        ):
            raise ServiceError(
                f"Tsuchi did not confirm the saved {label}.",
                502,
                "invalid_plugin_asset",
            )
        return {
            "event_type": "job_settled",
            "plugin_slug": plugin_slug,
            "job_kind": job_kind,
            "label": label,
            "job_id": str(job_id),
            "status": "completed",
            "asset_id": str(asset_id),
            "prompt": prompt,
            "result_metadata": artifact.metadata,
            "error": None,
        }

    async def _run_routine_job(
        self,
        *,
        plugin_slug: str,
        job_kind: str,
        label: str,
        agent_key: str,
        routine_run_id: UUID,
        job_id: UUID,
        asset_id: UUID,
        prompt: str,
        input_payload: dict[str, Any],
    ) -> None:
        handler = self.handlers.get(job_kind)
        if handler is None:
            await self._deliver_routine_plugin_event(
                agent_key=agent_key,
                routine_run_id=routine_run_id,
                job_id=job_id,
                payload={
                    "event_type": "job_settled",
                    "plugin_slug": plugin_slug,
                    "job_kind": job_kind,
                    "label": label,
                    "job_id": str(job_id),
                    "status": "failed",
                    "asset_id": None,
                    "prompt": prompt,
                    "error": f"No handler registered for plugin job kind '{job_kind}'.",
                },
            )
            return

        request_id = uuid5(job_id, "request")
        stopped_by_run = False
        gen_task = asyncio.create_task(
            self._execute_and_upload_routine_job(
                handler=handler,
                plugin_slug=plugin_slug,
                job_kind=job_kind,
                label=label,
                agent_key=agent_key,
                routine_run_id=routine_run_id,
                job_id=job_id,
                asset_id=asset_id,
                request_id=request_id,
                prompt=prompt,
                input_payload=input_payload,
            )
        )

        async def _watch_run_stopped() -> None:
            nonlocal stopped_by_run
            while not gen_task.done():
                await asyncio.sleep(self.routine_cancel_poll_seconds)
                if gen_task.done():
                    return
                if await self._routine_run_is_terminal(agent_key, routine_run_id):
                    stopped_by_run = True
                    gen_task.cancel()
                    return

        watcher = asyncio.create_task(_watch_run_stopped())
        payload: dict[str, Any]
        try:
            payload = await gen_task
        except asyncio.CancelledError:
            watcher.cancel()
            gen_task.cancel()
            await asyncio.gather(gen_task, watcher, return_exceptions=True)
            await asyncio.shield(self.cancel_upstream_best_effort(handler, request_id))
            if stopped_by_run:
                return
            if not await self._routine_run_is_terminal(agent_key, routine_run_id):
                interrupted_payload = {
                    "event_type": "job_settled",
                    "plugin_slug": plugin_slug,
                    "job_kind": job_kind,
                    "label": label,
                    "job_id": str(job_id),
                    "status": "failed",
                    "asset_id": None,
                    "prompt": prompt,
                    "error": f"The {label} generation was interrupted before it was saved.",
                }
                await asyncio.shield(
                    self._deliver_routine_plugin_event(
                        agent_key=agent_key,
                        routine_run_id=routine_run_id,
                        job_id=job_id,
                        payload=interrupted_payload,
                    )
                )
            raise
        except Exception as exc:  # noqa: BLE001 - routine must always receive a terminal event.
            logger.warning(
                "Routine plugin job %s (%s) failed for routine_run=%s: %s",
                job_id,
                job_kind,
                routine_run_id,
                exc,
            )
            await self.cancel_upstream_best_effort(handler, request_id)
            payload = {
                "event_type": "job_settled",
                "plugin_slug": plugin_slug,
                "job_kind": job_kind,
                "label": label,
                "job_id": str(job_id),
                "status": "failed",
                "asset_id": None,
                "prompt": prompt,
                "error": str(exc)[:2000],
            }
        finally:
            if not watcher.done():
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

        await self._deliver_routine_plugin_event(
            agent_key=agent_key,
            routine_run_id=routine_run_id,
            job_id=job_id,
            payload=payload,
        )

    async def get(self, key: str, job_id: UUID) -> PluginJob:
        job = PluginJob.model_validate(
            await self.services.json_request(
                "Tsuchi", "GET", f"/api/agents/{key}/plugin-jobs/{job_id}"
            )
        )
        if job.agent_key != key or job.id != job_id:
            raise ServiceError(
                "Tsuchi returned the wrong plugin job.", 502, "invalid_response"
            )
        return job

    async def save(self, job: PluginJob, **changes: Any) -> PluginJob:
        state = PluginJobState.model_validate(
            {**job.model_dump(include=set(PluginJobState.model_fields)), **changes}
        )
        value = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"/api/agents/{job.agent_key}/plugin-jobs/{job.id}",
            json={
                **state.model_dump(mode="json"),
                "expected_version": job.version,
                "worker_id": str(self.owner),
            },
        )
        saved = PluginJob.model_validate(value)
        if saved.status in TERMINAL and hasattr(self.services, "runs"):
            wakeup = getattr(self.services.runs, "wakeup", None)
            if wakeup is not None:
                wakeup.set()
        return saved

    async def run(self) -> None:
        while not self.stopping:
            self.wakeup.clear()
            try:
                values = await self.services.json_request(
                    "Tsuchi", "GET", "/api/plugin-jobs"
                )
                for value in values:
                    job = PluginJob.model_validate(value)
                    recovering = job.status in {"running", "cancelling"}
                    if recovering and job.lease_expires_at > datetime.now(UTC):
                        continue
                    if job.status not in {"queued", "running", "cancelling"}:
                        continue
                    with job_span(
                        "kadan.plugin_jobs.process",
                        job,
                        queued_at=job.updated_at if not recovering else None,
                        recovering=recovering,
                    ):
                        try:
                            job = await self.save(
                                job,
                                status="cancelling"
                                if job.status == "cancelling"
                                else "running",
                                owner_id=self.owner,
                                lease_expires_at=datetime.now(UTC)
                                + timedelta(seconds=LEASE_SECONDS),
                            )
                        except ServiceError as error:
                            if error.status == 409:
                                continue
                            raise
                        await self.process(job, recovering=recovering)
                    self.wakeup.set()
                    break
            except asyncio.CancelledError:
                raise
            except ServiceError as error:
                if error.status != 404:
                    logger.warning("Plugin queue could not reconcile jobs: %s", error)
            except Exception:
                logger.exception("Plugin queue could not reconcile persisted jobs")
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=2)
            except TimeoutError:
                pass

    async def owned(self, job: PluginJob) -> PluginJob:
        current = await self.get(job.agent_key, job.id)
        if current.owner_id != self.owner or current.status not in {
            "running",
            "cancelling",
        }:
            raise ServiceError(
                "Plugin job ownership changed.", 409, "plugin_lease_lost"
            )
        return current

    async def heartbeat(
        self, job: PluginJob, work: asyncio.Task, *, recovering: bool = False
    ) -> None:
        try:
            last_renewed = monotonic()
            while True:
                poll = max(0.001, min(CANCEL_POLL_SECONDS, HEARTBEAT_SECONDS))
                await asyncio.sleep(poll)
                async with self.lock:
                    current = await self.owned(job)
                    if not recovering and current.status == "cancelling":
                        work.cancel()
                        return
                    now = monotonic()
                    if now - last_renewed >= HEARTBEAT_SECONDS:
                        await self.save(
                            current,
                            lease_expires_at=datetime.now(UTC)
                            + timedelta(seconds=LEASE_SECONDS),
                        )
                        last_renewed = now
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Plugin job lease renewal failed; stopping work")
            work.cancel()

    async def stop_request(self, handler: PluginJobHandler, job: PluginJob) -> None:
        result = await handler.cancel_upstream(self.services, job.request_id)
        if not isinstance(result, dict) or result.get("status") not in {
            "cancelled",
            "not_active",
        }:
            raise ServiceError(
                f"Hikari did not confirm {job.label} cleanup.", 502, "invalid_response"
            )

    async def process(self, job: PluginJob, *, recovering: bool = False) -> None:
        handler = self.handlers.get(job.job_kind)
        if handler is None:
            async with self.lock:
                current = await self.owned(job)
                await self.finish(
                    current,
                    "failed",
                    error=f"No runner handler registered for plugin job '{job.job_kind}'.",
                )
            return

        if not recovering and job.status != "cancelling":
            self._preempt_background_llm()
        work = asyncio.create_task(
            self.recover(handler, job) if recovering else self.execute_job(handler, job)
        )
        hb = asyncio.create_task(self.heartbeat(job, work, recovering=recovering))
        try:
            await work
        except (Exception, asyncio.CancelledError) as error:  # noqa: BLE001 - fence every exit.
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
            try:
                await self.recover(
                    handler,
                    job,
                    failure=str(error)[:10000]
                    or f"The {job.label} generation was interrupted before it was saved.",
                )
            except Exception:
                logger.exception("Plugin job cleanup was not confirmed")
        finally:
            hb.cancel()
            await asyncio.gather(hb, return_exceptions=True)

    @traced("kadan.plugin_jobs.finish")
    async def finish(self, job: PluginJob, status: str, **changes: Any) -> PluginJob:
        return await self.save(
            job, status=status, owner_id=None, lease_expires_at=None, **changes
        )

    @traced("kadan.plugin_jobs.recover")
    async def recover(
        self,
        handler: PluginJobHandler,
        job: PluginJob,
        *,
        failure: str = "Generation was interrupted before the result was saved; it was not resubmitted.",
    ) -> None:
        await self.stop_request(handler, job)
        async with self.lock:
            current = await self.owned(job)
            if current.upload_status == "pending":
                await self.services.json_request(
                    "Tsuchi",
                    "POST",
                    f"/api/agents/{job.agent_key}/plugin-jobs/{job.id}/upload/resolve",
                )
                current = await self.owned(job)
                if current.upload_status == "pending":
                    return
            if current.status == "cancelling":
                await self.finish(current, "cancelled")
                return
            error = failure
            try:
                asset_id = (
                    None
                    if current.upload_status == "failed"
                    else await self.saved_asset(handler, current)
                )
            except UnusableSavedImage as saved_error:
                asset_id = None
                error = str(saved_error)
            if asset_id is not None:
                await self.finish(current, "completed", asset_id=asset_id)
            else:
                await self.finish(current, "failed", error=error)

    @traced("kadan.plugin_jobs.saved_asset")
    async def saved_asset(
        self, handler: PluginJobHandler, job: PluginJob
    ) -> UUID | None:
        asset_id = uuid5(job.id, "asset")
        try:
            value = await self.services.json_request(
                "Tsuchi", "GET", f"/api/agents/{job.agent_key}/assets/{asset_id}"
            )
        except ServiceError as error:
            if error.status == 404:
                return None
            raise
        asset = SavedPluginAsset.model_validate(value)
        if asset.id != asset_id or asset.agent_key != job.agent_key:
            raise ServiceError(
                "Saved plugin asset metadata is invalid.", 502, "invalid_plugin_asset"
            )
        if asset.deleted_at is not None:
            raise UnusableSavedImage("The saved file is in Tsuchi's trash.", 409)
        response = await self.services.client.get(
            self.services.settings.tsuchi_url
            + f"/api/agents/{job.agent_key}/assets/{asset_id}/content",
            timeout=60,
        )
        if response.status_code == 404:
            raise UnusableSavedImage("The saved file is missing.", 404)
        response.raise_for_status()
        try:
            handler.validate_saved_bytes(response.content)
        except ServiceError as error:
            raise UnusableSavedImage(
                "Saved file data could not be verified.", 502, "invalid_plugin_asset"
            ) from error
        if hashlib.sha256(response.content).hexdigest() != asset.sha256:
            raise UnusableSavedImage(
                "Saved file checksum does not match.", 502, "invalid_plugin_asset"
            )
        return asset_id

    @traced("kadan.plugin_jobs.execute")
    async def execute_job(self, handler: PluginJobHandler, job: PluginJob) -> None:
        artifact = await handler.execute(
            self.services,
            prompt=job.prompt,
            input_payload=dict(job.input_payload),
            request_id=job.request_id,
        )
        asset_id = uuid5(job.id, "asset")
        async with self.lock:
            current = await self.owned(job)
            if current.status == "cancelling":
                raise asyncio.CancelledError
            await self.save(current, upload_status="pending")
        value = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/agents/{job.agent_key}/assets",
            files={"file": (artifact.filename, artifact.data, artifact.media_type)},
            data={
                "title": artifact.title,
                "tags": json.dumps(
                    [*artifact.tags, f"plugin:{job.plugin_slug}", str(job.id)]
                ),
                "asset_id": str(asset_id),
                "plugin_job_id": str(job.id),
            },
        )
        asset = SavedPluginAsset.model_validate(value)
        if (
            asset.id != asset_id
            or asset.agent_key != job.agent_key
            or asset.deleted_at
            or asset.sha256 != hashlib.sha256(artifact.data).hexdigest()
        ):
            raise ServiceError(
                f"Tsuchi did not confirm the saved {job.label}.",
                502,
                "invalid_plugin_asset",
            )
        async with self.lock:
            current = await self.owned(job)
            if current.status == "cancelling":
                raise asyncio.CancelledError
            await self.finish(
                current,
                "completed",
                asset_id=asset_id,
                result_metadata=artifact.metadata,
            )

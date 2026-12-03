"""One durable image queue, independent of the conversation inference loop."""

import asyncio
import base64
import hashlib
import io
import json
import logging
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Any, Literal
from uuid import UUID, uuid4, uuid5

import httpx
from kadan_tracing import job_span, traced
from PIL import Image
from pydantic import BaseModel, Field

from ..api.config import ServiceError
from ..api.pydantic_models.agent_runs import ImageJob, ImageJobState
from ..api.pydantic_models.resources import AgentKey
from ..api.pydantic_models.routines import serialize_routine_event_content

logger = logging.getLogger(__name__)
LEASE_SECONDS = 60
HEARTBEAT_SECONDS = 15
CANCEL_POLL_SECONDS = 1.0
MAX_IMAGE_BYTES = 20 * 1024 * 1024
TERMINAL = {"completed", "failed", "cancelled"}


class ImageAsset(BaseModel):
    id: UUID
    agent_key: AgentKey
    media_type: Literal["image/png"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deleted_at: datetime | None = None


class GeneratedImage(BaseModel):
    images_base64: list[str] = Field(min_length=1, max_length=1)
    mime_type: Literal["image/png"] | None = None


class UnusableSavedImage(ServiceError):
    """Saved output is conclusively unavailable or invalid."""


def validate_png(data: bytes) -> None:
    if len(data) > MAX_IMAGE_BYTES or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ServiceError("Hikari returned invalid image data.", 502, "invalid_image")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.width * image.height > 16777216:
                raise ValueError("Invalid PNG dimensions")
            image.verify()
    except Exception as error:
        raise ServiceError(
            "Image data could not be verified.", 502, "invalid_image"
        ) from error


async def has_active_image_jobs(services: Any) -> bool:
    """Return True if any chat or routine image or media plugin job is queued, running, or cancelling."""
    images = getattr(services, "images", None)
    routine_tasks = getattr(images, "routine_tasks", None)
    if isinstance(routine_tasks, dict) and any(
        not task.done() for task in routine_tasks.values()
    ):
        return True
    plugin_jobs = getattr(services, "plugin_jobs", None)
    plugin_routine_tasks = getattr(plugin_jobs, "routine_tasks", None)
    if isinstance(plugin_routine_tasks, dict) and any(
        not task.done() for task in plugin_routine_tasks.values()
    ):
        return True
    try:
        raw_jobs = await services.json_request(
            "Tsuchi", "GET", "/api/image-jobs", params={"active": "true"}
        )
        if isinstance(raw_jobs, list) and bool(raw_jobs):
            return True
    except ServiceError as error:
        logger.debug("Could not check active image jobs: %s", error)
    try:
        raw_plugin_jobs = await services.json_request(
            "Tsuchi", "GET", "/api/plugin-jobs"
        )
        if isinstance(raw_plugin_jobs, list) and bool(raw_plugin_jobs):
            return True
    except ServiceError as error:
        if error.status != 404:
            logger.debug("Could not check active plugin jobs: %s", error)
    return False


class ImageJobs:
    def __init__(self, services):
        self.services = services
        self.owner = uuid4()
        self.wakeup = asyncio.Event()
        self.lock = asyncio.Lock()
        self.runner: asyncio.Task | None = None
        self.routine_tasks: dict[UUID, asyncio.Task[None]] = {}
        self.routine_cancel_poll_seconds: float = CANCEL_POLL_SECONDS
        self.stopping = False

    def start(self) -> None:
        if self.runner is None:
            self.stopping = False
            self.runner = asyncio.create_task(self.run(), name="image-jobs")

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

    async def cancel_image_request(
        self, request_id: UUID, *, timeout: float = 5.0
    ) -> None:
        """Best-effort fence to stop an active Hikari image request on cancel/shutdown."""
        try:
            await asyncio.wait_for(
                self.services.json_request(
                    "Hikari",
                    "POST",
                    f"/v1/images/requests/{request_id}/cancel",
                    timeout=timeout,
                ),
                timeout=timeout,
            )
        except (ServiceError, TimeoutError, httpx.HTTPError, OSError) as exc:
            logger.warning(
                "Could not confirm Hikari cancel for image request %s: %s",
                request_id,
                exc,
            )

    async def _deliver_routine_image_event(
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
                        "id": str(uuid5(job_id, "image-event")),
                        "idempotency_key": f"image:{job_id}",
                        "kind": "image",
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
                "Routine image event for job=%s routine_run=%s dropped: %s",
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

    def submit_routine_image(
        self,
        *,
        agent_key: str,
        routine_run_id: UUID,
        job_id: UUID,
        prompt: str,
    ) -> UUID:
        """Start an async image generation whose completion/failure wakes a routine run."""
        asset_id = uuid5(job_id, "image")
        existing = self.routine_tasks.get(job_id)
        if existing is not None and not existing.done():
            return asset_id
        self._preempt_background_llm()
        task = asyncio.create_task(
            self._run_routine_image(
                agent_key=agent_key,
                routine_run_id=routine_run_id,
                job_id=job_id,
                asset_id=asset_id,
                prompt=prompt,
            ),
            name=f"routine-image-{job_id}",
        )
        self.routine_tasks[job_id] = task
        task.add_done_callback(lambda _: self.routine_tasks.pop(job_id, None))
        return asset_id

    async def _generate_and_upload_routine_image(
        self,
        *,
        agent_key: str,
        routine_run_id: UUID,
        job_id: UUID,
        asset_id: UUID,
        request_id: UUID,
        prompt: str,
    ) -> dict[str, Any]:
        response = await self.services.client.post(
            self.services.settings.hikari_url + "/v1/images/generations",
            json={"prompt": prompt, "count": 1, "aspect": "1:1"},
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
        value = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/agents/{agent_key}/assets",
            files={"file": ("generated-image.png", raw, "image/png")},
            data={
                "title": "Generated image",
                "tags": json.dumps(
                    [
                        "generated-image",
                        str(job_id),
                        f"routine-run:{routine_run_id}",
                    ]
                ),
                "asset_id": str(asset_id),
            },
        )
        asset = ImageAsset.model_validate(value)
        if (
            asset.id != asset_id
            or asset.agent_key != agent_key
            or asset.deleted_at
            or asset.sha256 != hashlib.sha256(raw).hexdigest()
        ):
            raise ServiceError(
                "Tsuchi did not confirm the saved image.",
                502,
                "invalid_image_asset",
            )
        return {
            "job_id": str(job_id),
            "status": "completed",
            "asset_id": str(asset_id),
            "prompt": prompt,
            "error": None,
        }

    async def _run_routine_image(
        self,
        *,
        agent_key: str,
        routine_run_id: UUID,
        job_id: UUID,
        asset_id: UUID,
        prompt: str,
    ) -> None:
        request_id = uuid5(job_id, "request")
        stopped_by_run = False
        gen_task = asyncio.create_task(
            self._generate_and_upload_routine_image(
                agent_key=agent_key,
                routine_run_id=routine_run_id,
                job_id=job_id,
                asset_id=asset_id,
                request_id=request_id,
                prompt=prompt,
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
            await asyncio.shield(self.cancel_image_request(request_id))
            if stopped_by_run:
                return
            if not await self._routine_run_is_terminal(agent_key, routine_run_id):
                interrupted_payload = {
                    "job_id": str(job_id),
                    "status": "failed",
                    "asset_id": None,
                    "prompt": prompt,
                    "error": "Image generation was interrupted before an image was saved.",
                }
                await asyncio.shield(
                    self._deliver_routine_image_event(
                        agent_key=agent_key,
                        routine_run_id=routine_run_id,
                        job_id=job_id,
                        payload=interrupted_payload,
                    )
                )
            raise
        except Exception as exc:  # noqa: BLE001 - routine must always receive a terminal image event.
            logger.warning(
                "Routine image job %s failed for routine_run=%s: %s",
                job_id,
                routine_run_id,
                exc,
            )
            await self.cancel_image_request(request_id)
            payload = {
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

        await self._deliver_routine_image_event(
            agent_key=agent_key,
            routine_run_id=routine_run_id,
            job_id=job_id,
            payload=payload,
        )

    async def get(self, key: str, job_id: UUID) -> ImageJob:
        job = ImageJob.model_validate(
            await self.services.json_request(
                "Tsuchi", "GET", f"/api/agents/{key}/image-jobs/{job_id}"
            )
        )
        if job.agent_key != key or job.id != job_id:
            raise ServiceError(
                "Tsuchi returned the wrong image job.", 502, "invalid_response"
            )
        return job

    async def save(self, job: ImageJob, **changes: Any) -> ImageJob:
        state = ImageJobState.model_validate(
            {**job.model_dump(include=set(ImageJobState.model_fields)), **changes}
        )
        value = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"/api/agents/{job.agent_key}/image-jobs/{job.id}",
            json={
                **state.model_dump(mode="json"),
                "expected_version": job.version,
                "worker_id": str(self.owner),
            },
        )
        saved = ImageJob.model_validate(value)
        if saved.status in TERMINAL:
            self.services.runs.wakeup.set()
        return saved

    async def run(self) -> None:
        while not self.stopping:
            self.wakeup.clear()
            try:
                values = await self.services.json_request(
                    "Tsuchi", "GET", "/api/image-jobs", params={"active": "true"}
                )
                for value in values:
                    job = ImageJob.model_validate(value)
                    recovering = job.status in {"running", "cancelling"}
                    if recovering and job.lease_expires_at > datetime.now(UTC):
                        continue
                    if job.status not in {"queued", "running", "cancelling"}:
                        continue
                    with job_span(
                        "kadan.image_jobs.process",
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
            except Exception:
                logger.exception("Image queue could not reconcile persisted jobs")
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=2)
            except TimeoutError:
                pass

    async def owned(self, job: ImageJob) -> ImageJob:
        current = await self.get(job.agent_key, job.id)
        if current.owner_id != self.owner or current.status not in {
            "running",
            "cancelling",
        }:
            raise ServiceError("Image job ownership changed.", 409, "image_lease_lost")
        return current

    async def heartbeat(
        self, job: ImageJob, work: asyncio.Task, *, recovering: bool = False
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
            logger.exception("Image job lease renewal failed; stopping image work")
            work.cancel()

    def _preempt_background_llm(self) -> None:
        """Yield in-flight background LLM tasks so image generation can acquire memory."""
        for attr in ("heartbeat", "memory_queue", "compactor"):
            component = getattr(self.services, attr, None)
            if component is not None and hasattr(component, "preempt"):
                component.preempt()

    async def stop_request(self, job: ImageJob) -> None:
        result = await self.services.json_request(
            "Hikari", "POST", f"/v1/images/requests/{job.request_id}/cancel"
        )
        if not isinstance(result, dict) or result.get("status") not in {
            "cancelled",
            "not_active",
        }:
            raise ServiceError(
                "Hikari did not confirm image cleanup.", 502, "invalid_response"
            )

    async def process(self, job: ImageJob, *, recovering: bool = False) -> None:
        if not recovering and job.status != "cancelling":
            self._preempt_background_llm()
        # Keep work separate from the queue task so cancellation does not stop the queue.
        work = asyncio.create_task(
            self.recover(job) if recovering else self.generate(job)
        )
        heartbeat = asyncio.create_task(
            self.heartbeat(job, work, recovering=recovering)
        )
        try:
            await work
        except (Exception, asyncio.CancelledError) as error:  # noqa: BLE001 - every worker exit must fence its request.
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
            try:
                # Fence even after ownership changes. Recovery never resubmits this
                # request, so a stale worker may safely stop its own inference.
                await self.recover(
                    job,
                    failure=str(error)[:10000]
                    or "Image generation was interrupted before an image was saved.",
                )
            except Exception:
                # A failed fence/lease write remains active for expiry recovery.
                logger.exception("Image job cleanup was not confirmed")
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    @traced("kadan.image_jobs.finish")
    async def finish(self, job: ImageJob, status: str, **changes: Any) -> ImageJob:
        return await self.save(
            job, status=status, owner_id=None, lease_expires_at=None, **changes
        )

    @traced("kadan.image_jobs.recover")
    async def recover(
        self,
        job: ImageJob,
        *,
        failure: str = "Image generation was interrupted before an image was saved; it was not resubmitted.",
    ) -> None:
        # A generation with an uncertain outcome must never be silently resubmitted.
        await self.stop_request(job)
        async with self.lock:
            current = await self.owned(job)
            if current.upload_status == "pending":
                await self.services.json_request(
                    "Tsuchi",
                    "POST",
                    f"/api/agents/{job.agent_key}/image-jobs/{job.id}/upload/resolve",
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
                    else await self.saved_asset(current)
                )
            except UnusableSavedImage as saved_error:
                asset_id = None
                error = str(saved_error)
            if asset_id is not None:
                await self.finish(current, "completed", asset_id=asset_id)
            else:
                await self.finish(
                    current,
                    "failed",
                    error=error,
                )

    @traced("kadan.image_jobs.saved_asset")
    async def saved_asset(self, job: ImageJob) -> UUID | None:
        asset_id = uuid5(job.id, "image")
        try:
            value = await self.services.json_request(
                "Tsuchi", "GET", f"/api/agents/{job.agent_key}/assets/{asset_id}"
            )
        except ServiceError as error:
            if error.status == 404:
                return None
            raise
        asset = ImageAsset.model_validate(value)
        if asset.id != asset_id or asset.agent_key != job.agent_key:
            raise ServiceError(
                "Saved image metadata is invalid.", 502, "invalid_image_asset"
            )
        if asset.deleted_at is not None:
            raise UnusableSavedImage("The saved image is in Tsuchi's trash.", 409)
        response = await self.services.client.get(
            self.services.settings.tsuchi_url
            + f"/api/agents/{job.agent_key}/assets/{asset_id}/content",
            timeout=60,
        )
        if response.status_code == 404:
            raise UnusableSavedImage("The saved image file is missing.", 404)
        response.raise_for_status()
        try:
            validate_png(response.content)
        except ServiceError as error:
            raise UnusableSavedImage(
                "Saved image data could not be verified.", 502, "invalid_image_asset"
            ) from error
        if hashlib.sha256(response.content).hexdigest() != asset.sha256:
            raise UnusableSavedImage(
                "Saved image checksum does not match.", 502, "invalid_image_asset"
            )
        return asset_id

    @traced("kadan.image_jobs.generate")
    async def generate(self, job: ImageJob) -> None:
        response = await self.services.client.post(
            self.services.settings.hikari_url + "/v1/images/generations",
            json={"prompt": job.prompt, "count": 1, "aspect": "1:1"},
            headers={"x-kadan-request-id": str(job.request_id)},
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
            raise ServiceError(
                message,
                502,
                "image_generation_failed",
            )
        result = GeneratedImage.model_validate(response.json()["image"])
        if len(result.images_base64[0]) > (MAX_IMAGE_BYTES + 2) // 3 * 4:
            raise ServiceError("Generated image is too large.", 502, "invalid_image")
        raw = base64.b64decode(result.images_base64[0], validate=True)
        validate_png(raw)
        asset_id = uuid5(job.id, "image")
        async with self.lock:
            current = await self.owned(job)
            if current.status == "cancelling":
                raise asyncio.CancelledError
            await self.save(current, upload_status="pending")
        value = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/agents/{job.agent_key}/assets",
            files={"file": ("generated-image.png", raw, "image/png")},
            data={
                "title": "Generated image",
                "tags": json.dumps(["generated-image", str(job.id)]),
                "asset_id": str(asset_id),
                "image_job_id": str(job.id),
            },
        )
        asset = ImageAsset.model_validate(value)
        if (
            asset.id != asset_id
            or asset.agent_key != job.agent_key
            or asset.deleted_at
            or asset.sha256 != hashlib.sha256(raw).hexdigest()
        ):
            raise ServiceError(
                "Tsuchi did not confirm the saved image.", 502, "invalid_image_asset"
            )
        async with self.lock:
            current = await self.owned(job)
            if current.status == "cancelling":
                raise asyncio.CancelledError
            await self.finish(current, "completed", asset_id=asset_id)

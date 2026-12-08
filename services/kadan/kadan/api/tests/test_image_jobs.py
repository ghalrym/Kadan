import asyncio
import base64
import hashlib
import io
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4, uuid5

import httpx
import pytest
from PIL import Image

from kadan.api.config import ServiceError
from kadan.api.pydantic_models.agent_runs import ImageJob
from kadan.runner.image_jobs import ImageJobs


def png():
    output = io.BytesIO()
    Image.new("RGB", (2, 2)).save(output, format="PNG")
    return output.getvalue()


class Storage:
    def __init__(self):
        self.assets = {}
        self.fences = []
        self.fail_fence = False
        self.completed = asyncio.Event()
        self.runs = SimpleNamespace(wakeup=asyncio.Event())
        self.settings = SimpleNamespace(
            hikari_url="http://hikari", tsuchi_url="http://tsuchi"
        )
        self.client = SimpleNamespace(
            post=AsyncMock(
                return_value=httpx.Response(
                    200,
                    json={
                        "image": {"images_base64": [base64.b64encode(png()).decode()]}
                    },
                )
            ),
            get=AsyncMock(
                return_value=httpx.Response(
                    200, content=png(), request=httpx.Request("GET", "http://tsuchi")
                )
            ),
        )

    async def json_request(self, service, method, path, **kwargs):
        if service == "Hikari":
            self.fences.append(path)
            if self.fail_fence:
                raise ServiceError("No cleanup acknowledgement")
            return {"status": "not_active"}
        if "/assets" in path:
            if method == "GET":
                asset = self.assets.get(path.rsplit("/", 1)[1])
                if asset is None:
                    raise ServiceError("Missing", 404)
                return asset
            data = kwargs["data"]
            raw = kwargs["files"]["file"][1]
            asset = {
                "id": data["asset_id"],
                "agent_key": self.job.agent_key,
                "media_type": "image/png",
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            self.assets[data["asset_id"]] = asset
            self.job = self.job.model_copy(
                update={"upload_status": "completed", "version": self.job.version + 1}
            )
            return asset
        if method == "PUT":
            body = kwargs["json"]
            if body["expected_version"] != self.job.version:
                raise ServiceError("Conflict", 409)
            state = {
                k: v
                for k, v in body.items()
                if k not in {"expected_version", "worker_id"}
            }
            self.job = ImageJob.model_validate(
                {**self.job.model_dump(), **state, "version": self.job.version + 1}
            )
            if self.job.status in {"completed", "failed", "cancelled"}:
                self.completed.set()
        return self.job.model_dump(mode="json")


def setup():
    services = Storage()
    images = ImageJobs(services)
    job_id = uuid4()
    services.job = ImageJob(
        id=job_id,
        agent_key="andrew",
        run_id=uuid4(),
        conversation_id=uuid4(),
        prompt="An owl",
        request_id=uuid4(),
        event_run_id=uuid5(job_id, "event"),
        status="running",
        owner_id=images.owner,
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
        version=1,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    return services, images, services.job


def test_success_saves_image_and_wakes_conversation_without_changing_model():
    async def run():
        services, images, job = setup()
        await images.process(job)
        assert services.job.status == "completed"
        assert services.job.asset_id == uuid5(job.id, "image")
        assert services.job.owner_id is None
        assert services.runs.wakeup.is_set()
        body = services.client.post.call_args.kwargs
        assert body["json"] == {"prompt": job.prompt, "count": 1, "aspect": "1:1"}
        assert body["headers"] == {"x-kadan-request-id": str(job.request_id)}
        assert services.fences == []

    asyncio.run(run())


def test_failed_generation_emits_terminal_failure_after_fencing():
    async def run():
        services, images, job = setup()
        services.client.post.return_value = httpx.Response(
            503, json={"detail": "Download FLUX.2 Klein 4B in Hikari Settings."}
        )
        await images.process(job)
        assert services.job.status == "failed"
        assert "503" in services.job.error
        assert "Download FLUX.2 Klein 4B in Hikari Settings." in services.job.error
        assert services.fences == [f"/v1/images/requests/{job.request_id}/cancel"]
        assert services.runs.wakeup.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("saved", [True, False])
def test_restart_reconciles_saved_asset_and_never_resubmits(saved):
    async def run():
        services, images, job = setup()
        if saved:
            asset_id = uuid5(job.id, "image")
            services.assets[str(asset_id)] = {
                "id": str(asset_id),
                "agent_key": job.agent_key,
                "media_type": "image/png",
                "sha256": hashlib.sha256(png()).hexdigest(),
            }
        await images.process(job, recovering=True)
        services.client.post.assert_not_called()
        assert services.fences
        assert services.job.status == ("completed" if saved else "failed")
        if not saved:
            assert "not resubmitted" in services.job.error

    asyncio.run(run())


def test_recovered_cancellation_waits_for_fence_then_emits_cancelled():
    async def run():
        services, images, job = setup()
        services.job = job.model_copy(update={"status": "cancelling"})
        await images.process(services.job, recovering=True)
        services.client.post.assert_not_called()
        assert services.job.status == "cancelled"
        assert services.fences
        assert services.runs.wakeup.is_set()

    asyncio.run(run())


def test_missing_cancellation_ack_retains_recoverable_lease():
    async def run():
        services, images, job = setup()
        services.job = job.model_copy(update={"status": "cancelling"})
        services.fail_fence = True
        await images.process(services.job, recovering=True)
        assert services.job.status == "cancelling"
        assert services.job.owner_id == images.owner
        assert not services.runs.wakeup.is_set()

    asyncio.run(run())


def test_cancellation_during_generation_does_not_deliver_image():
    async def run():
        services, images, job = setup()
        response = services.client.post.return_value

        async def cancel_during_generation(*args, **kwargs):
            services.job = services.job.model_copy(
                update={"status": "cancelling", "version": 2}
            )
            return response

        services.client.post.side_effect = cancel_during_generation
        await images.process(job)
        assert services.job.status == "cancelled"
        assert services.assets == {}
        assert services.fences

    asyncio.run(run())


def test_corrupt_png_never_becomes_completed():
    async def run():
        services, images, job = setup()
        services.client.post.return_value = httpx.Response(
            200,
            json={
                "image": {
                    "images_base64": [
                        base64.b64encode(b"\x89PNG\r\n\x1a\ninvalid").decode()
                    ]
                }
            },
        )
        await images.process(job)
        assert services.job.status == "failed"
        assert services.assets == {}

    asyncio.run(run())


def test_ambiguous_upload_recovers_deterministic_saved_image():
    async def run():
        services, images, job = setup()
        original = services.json_request

        async def uncertain_reply(service, method, path, **kwargs):
            result = await original(service, method, path, **kwargs)
            if method == "POST" and path.endswith("/assets"):
                raise ServiceError("Connection lost after upload")
            return result

        services.json_request = uncertain_reply
        await images.process(job)
        assert services.job.status == "completed"
        assert services.job.asset_id == uuid5(job.id, "image")
        services.client.post.assert_awaited_once()

    asyncio.run(run())


def test_late_upload_stays_recoverable_until_storage_confirms_completion():
    async def run():
        services, images, job = setup()
        original = services.json_request

        async def pending_upload(service, method, path, **kwargs):
            if method == "POST" and path.endswith("/assets"):
                raise ServiceError("Upload timed out")
            if path.endswith("/upload/resolve"):
                return services.job.model_dump(mode="json")
            return await original(service, method, path, **kwargs)

        services.json_request = pending_upload
        await images.process(job)
        assert services.job.status == "running"
        assert services.job.upload_status == "pending"
        assert not services.runs.wakeup.is_set()

        asset_id = uuid5(job.id, "image")
        services.assets[str(asset_id)] = {
            "id": str(asset_id),
            "agent_key": job.agent_key,
            "media_type": "image/png",
            "sha256": hashlib.sha256(png()).hexdigest(),
        }
        services.job = services.job.model_copy(
            update={"upload_status": "completed", "version": services.job.version + 1}
        )
        restarted = ImageJobs(services)
        services.job = services.job.model_copy(update={"owner_id": restarted.owner})
        await restarted.process(services.job, recovering=True)
        assert services.job.status == "completed"
        assert services.job.asset_id == asset_id
        assert services.runs.wakeup.is_set()
        services.client.post.assert_awaited_once()

    asyncio.run(run())


def test_shutdown_fences_generation_and_marks_interrupted_failure():
    async def run():
        services, images, job = setup()
        started = asyncio.Event()

        async def pending(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        services.client.post.side_effect = pending
        work = asyncio.create_task(images.process(job))
        await started.wait()
        work.cancel()
        await work
        assert services.job.status == "failed"
        assert "interrupted" in services.job.error
        assert services.fences

    asyncio.run(run())


def test_lease_loss_fences_request_without_overwriting_new_owner(monkeypatch):
    async def run():
        services, images, job = setup()
        new_owner = uuid4()

        async def lost_lease(*args, **kwargs):
            services.job = services.job.model_copy(
                update={"owner_id": new_owner, "version": 2}
            )
            await asyncio.Event().wait()

        services.client.post.side_effect = lost_lease
        await asyncio.wait_for(images.process(job), timeout=1)
        assert services.job.owner_id == new_owner
        assert services.job.status == "running"
        assert services.fences
        assert not services.runs.wakeup.is_set()

    monkeypatch.setattr("kadan.runner.image_jobs.HEARTBEAT_SECONDS", 0.001)
    asyncio.run(run())


def test_heartbeat_observes_cancellation_of_pending_generation(monkeypatch):
    async def run():
        services, images, job = setup()

        async def cancel_pending(*args, **kwargs):
            services.job = services.job.model_copy(
                update={"status": "cancelling", "version": 2}
            )
            await asyncio.Event().wait()

        services.client.post.side_effect = cancel_pending
        await asyncio.wait_for(images.process(job), timeout=1)
        assert services.job.status == "cancelled"
        assert services.fences
        assert services.runs.wakeup.is_set()

    monkeypatch.setattr("kadan.runner.image_jobs.HEARTBEAT_SECONDS", 0.001)
    asyncio.run(run())


@pytest.mark.parametrize("recovering", [False, True])
@pytest.mark.parametrize(
    "unusable", ["trashed", "missing_bytes", "invalid_png", "checksum"]
)
def test_unusable_saved_image_fails_visibly_without_resubmission(recovering, unusable):
    async def run():
        services, images, job = setup()
        asset_id = uuid5(job.id, "image")
        services.assets[str(asset_id)] = {
            "id": str(asset_id),
            "agent_key": job.agent_key,
            "media_type": "image/png",
            "sha256": hashlib.sha256(png()).hexdigest(),
        }
        if unusable == "trashed":
            services.assets[str(asset_id)]["deleted_at"] = datetime.now(UTC).isoformat()
        elif unusable == "checksum":
            services.assets[str(asset_id)]["sha256"] = "0" * 64
        else:
            services.client.get.return_value = httpx.Response(
                404 if unusable == "missing_bytes" else 200,
                content=b"not a PNG",
                request=httpx.Request("GET", "http://tsuchi"),
            )
        services.client.post.side_effect = httpx.ReadError("Interrupted generation")
        await images.process(job, recovering=recovering)
        assert services.job.status == "failed"
        assert {
            "trashed": "trash",
            "missing_bytes": "missing",
            "invalid_png": "verified",
            "checksum": "checksum",
        }[unusable] in services.job.error
        assert services.job.asset_id is None
        assert services.job.owner_id is None
        assert services.job.lease_expires_at is None
        assert services.runs.wakeup.is_set()
        assert services.fences
        assert services.client.post.await_count == (0 if recovering else 1)

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure",
    [
        "metadata",
        "content",
        "network",
        "cleanup",
        "ownership",
        "lease",
        "persistence",
        "identity",
        "metadata_schema",
    ],
)
def test_uncertain_recovery_remains_active_without_resubmission(failure):
    async def run():
        services, images, job = setup()
        asset_id = uuid5(job.id, "image")
        services.assets[str(asset_id)] = {
            "id": str(asset_id),
            "agent_key": job.agent_key,
            "media_type": "image/png",
            "sha256": hashlib.sha256(png()).hexdigest(),
        }
        original = services.json_request

        async def request(service, method, path, **kwargs):
            if failure == "metadata" and method == "GET" and "/assets/" in path:
                raise ServiceError("Storage unavailable", 503)
            if failure == "persistence" and method == "PUT":
                raise ServiceError("Save unavailable", 503)
            if failure == "lease" and method == "PUT":
                raise ServiceError("Lease expired", 409, "image_lease_lost")
            return await original(service, method, path, **kwargs)

        services.json_request = request
        if failure == "content":
            services.client.get.return_value = httpx.Response(
                503, request=httpx.Request("GET", "http://tsuchi")
            )
        elif failure == "network":
            services.client.get.side_effect = httpx.ReadTimeout("Storage unavailable")
        elif failure == "cleanup":
            services.fail_fence = True
        elif failure == "ownership":
            services.job = job.model_copy(update={"owner_id": uuid4()})
        elif failure == "identity":
            services.assets[str(asset_id)]["id"] = str(uuid4())
        elif failure == "metadata_schema":
            services.assets[str(asset_id)]["sha256"] = "invalid"
        before = services.job
        await images.process(job, recovering=True)
        assert services.job == before
        assert not services.runs.wakeup.is_set()
        services.client.post.assert_not_awaited()
        if failure in {"cleanup", "ownership"}:
            services.client.get.assert_not_awaited()

    asyncio.run(run())


def test_cancellation_finishes_without_reading_unusable_saved_output():
    async def run():
        services, images, job = setup()
        services.job = job.model_copy(update={"status": "cancelling"})
        services.client.get.side_effect = AssertionError("Cancelled output is not read")
        await images.process(services.job, recovering=True)
        assert services.job.status == "cancelled"
        assert services.job.error is None
        services.client.get.assert_not_awaited()
        services.client.post.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["completed", "failed"])
def test_stop_during_uncertain_upload_waits_for_outcome_and_never_delivers(outcome):
    async def run():
        services, images, job = setup()
        original = services.json_request

        async def stop_during_upload(service, method, path, **kwargs):
            if method == "POST" and path.endswith("/assets"):
                services.job = services.job.model_copy(
                    update={"status": "cancelling", "version": services.job.version + 1}
                )
                raise ServiceError("Upload timed out")
            if path.endswith("/upload/resolve"):
                return services.job.model_dump(mode="json")
            return await original(service, method, path, **kwargs)

        services.json_request = stop_during_upload
        await images.process(job)
        assert services.job.status == "cancelling"
        assert services.job.upload_status == "pending"
        assert not services.runs.wakeup.is_set()
        services.job = services.job.model_copy(
            update={"upload_status": outcome, "version": services.job.version + 1}
        )
        services.client.get.side_effect = AssertionError("Stopped artwork is not read")
        await images.process(services.job, recovering=True)
        assert services.job.status == "cancelled"
        assert services.job.asset_id is None
        assert services.runs.wakeup.is_set()
        services.client.get.assert_not_awaited()
        services.client.post.assert_awaited_once()

    asyncio.run(run())


def test_stop_after_upload_commit_before_job_completion_suppresses_delivery():
    async def run():
        services, images, job = setup()
        original = services.json_request

        async def stop_before_completion(service, method, path, **kwargs):
            result = await original(service, method, path, **kwargs)
            if method == "POST" and path.endswith("/assets"):
                services.job = services.job.model_copy(
                    update={"status": "cancelling", "version": services.job.version + 1}
                )
            return result

        services.json_request = stop_before_completion
        await images.process(job)
        assert services.job.status == "cancelled"
        assert services.job.asset_id is None
        assert str(uuid5(job.id, "image")) in services.assets
        services.client.get.assert_not_awaited()
        services.client.post.assert_awaited_once()

    asyncio.run(run())


def test_storage_confirmed_failure_finishes_without_resubmission():
    async def run():
        services, images, job = setup()
        services.job = job.model_copy(update={"upload_status": "pending"})
        original = services.json_request

        async def closed_upload(service, method, path, **kwargs):
            if path.endswith("/upload/resolve"):
                services.job = services.job.model_copy(
                    update={
                        "upload_status": "failed",
                        "version": services.job.version + 1,
                    }
                )
                return services.job.model_dump(mode="json")
            return await original(service, method, path, **kwargs)

        services.json_request = closed_upload
        await images.process(services.job, recovering=True)
        assert services.job.status == "failed"
        assert services.job.upload_status == "failed"
        assert services.runs.wakeup.is_set()
        services.client.get.assert_not_awaited()
        services.client.post.assert_not_awaited()

    asyncio.run(run())


def test_unavailable_settlement_remains_pending_across_runner_restart():
    async def run():
        services, images, job = setup()
        services.job = job.model_copy(update={"upload_status": "pending"})
        original = services.json_request

        async def unavailable(service, method, path, **kwargs):
            if path.endswith("/upload/resolve"):
                raise ServiceError("Storage unavailable", 503)
            return await original(service, method, path, **kwargs)

        services.json_request = unavailable
        for _ in range(2):
            images = ImageJobs(services)
            services.job = services.job.model_copy(update={"owner_id": images.owner})
            await images.process(services.job, recovering=True)
            assert services.job.status == "running"
            assert services.job.upload_status == "pending"
            assert not services.runs.wakeup.is_set()
        services.client.get.assert_not_awaited()
        services.client.post.assert_not_awaited()

    asyncio.run(run())


def test_heartbeat_cancels_quickly_on_cancel_poll_interval(monkeypatch):
    async def run():
        services, images, job = setup()

        async def cancel_pending(*args, **kwargs):
            services.job = services.job.model_copy(
                update={"status": "cancelling", "version": 2}
            )
            await asyncio.Event().wait()

        services.client.post.side_effect = cancel_pending
        await asyncio.wait_for(images.process(job), timeout=0.5)
        assert services.job.status == "cancelled"
        assert services.fences

    monkeypatch.setattr("kadan.runner.image_jobs.HEARTBEAT_SECONDS", 60)
    monkeypatch.setattr("kadan.runner.image_jobs.CANCEL_POLL_SECONDS", 0.005)
    asyncio.run(run())


def test_heartbeat_does_not_cancel_recover_on_cancelling_job(monkeypatch):
    async def run():
        services, images, job = setup()
        services.job = job.model_copy(update={"status": "cancelling", "version": 2})
        cancel_calls = 0
        heartbeat_ran = asyncio.Event()
        original_json_request = services.json_request
        original_owned = images.owned

        async def track_owned(current_job):
            result = await original_owned(current_job)
            heartbeat_ran.set()
            return result

        async def slow_cancel(service, method, path, **kwargs):
            nonlocal cancel_calls
            if service == "Hikari" and path.endswith("/cancel"):
                cancel_calls += 1
                await asyncio.wait_for(heartbeat_ran.wait(), timeout=0.5)
            return await original_json_request(service, method, path, **kwargs)

        images.owned = track_owned
        services.json_request = slow_cancel
        await asyncio.wait_for(
            images.process(services.job, recovering=True), timeout=0.5
        )
        assert services.job.status == "cancelled"
        assert cancel_calls == 1

    monkeypatch.setattr("kadan.runner.image_jobs.HEARTBEAT_SECONDS", 60)
    monkeypatch.setattr("kadan.runner.image_jobs.CANCEL_POLL_SECONDS", 0.005)
    asyncio.run(run())


def test_process_preempts_background_llm_loops_before_generation():
    async def run():
        services, images, job = setup()
        preempted: list[str] = []
        services.heartbeat = SimpleNamespace(
            preempt=lambda: preempted.append("heartbeat")
        )
        services.memory_queue = SimpleNamespace(
            preempt=lambda: preempted.append("memory_queue")
        )
        services.compactor = SimpleNamespace(
            preempt=lambda: preempted.append("compactor")
        )
        await images.process(job)
        assert services.job.status == "completed"
        assert preempted == ["heartbeat", "memory_queue", "compactor"]

    asyncio.run(run())


def test_submit_routine_image_preempts_background_llm_loops():
    async def run():
        services, images, _ = setup()
        preempted: list[str] = []
        services.heartbeat = SimpleNamespace(
            preempt=lambda: preempted.append("heartbeat")
        )
        services.memory_queue = SimpleNamespace(
            preempt=lambda: preempted.append("memory_queue")
        )
        services.compactor = SimpleNamespace(
            preempt=lambda: preempted.append("compactor")
        )
        started = asyncio.Event()

        async def fake_run_routine_image(**kwargs):
            started.set()

        images._run_routine_image = fake_run_routine_image
        images.submit_routine_image(
            agent_key="test",
            routine_run_id=uuid4(),
            job_id=uuid4(),
            prompt="Routine bird",
        )
        await asyncio.wait_for(started.wait(), timeout=0.5)
        assert preempted == ["heartbeat", "memory_queue", "compactor"]

    asyncio.run(run())

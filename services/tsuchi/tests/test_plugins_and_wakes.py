"""Unit tests for Tsuchi built-in plugins, generic plugin jobs, MCP event subscriptions, and plugin watches."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4, uuid5

import pytest
from PIL import Image
from tsuchi.config import Settings, StorageError
from tsuchi.models import (
    AgentInput,
    AssetMetadata,
    BuiltinPluginStateInput,
    ConversationContent,
    McpEventSubscriptionInput,
    McpEventSubscriptionUpdate,
    McpServerInput,
    Message,
    PluginJobState,
    PluginWatchInput,
    PluginWatchUpdate,
    ResourceKind,
)
from tsuchi.repository import Repository
from tsuchi.services import FileStorage


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(10, 120, 220)).save(buf, format="PNG")
    return buf.getvalue()


def _msg(role: str, content: str) -> Message:
    return Message(id=uuid4(), role=role, content=content, created_at=datetime.now(UTC))


def _setup(tmp_path):
    settings = Settings(data_dir=tmp_path)
    repo = Repository(settings.data_dir)
    repo.initialize()
    files = FileStorage(repo, settings.max_upload_bytes)
    files.initialize()
    repo.create_agent(AgentInput(key="kadan", name="Kadan"))
    convo = repo.create_resource(
        "kadan",
        ConversationContent(
            kind=ResourceKind.CONVERSATION,
            title="Chat",
            messages=[_msg("user", "Draw a fox")],
        ),
    )
    run = repo.create_run(
        "kadan",
        convo.id,
        expected_version=convo.version,
        message=_msg("user", "Draw a fox"),
    )
    worker_id = uuid4()
    repo.register_runner("runner-1", worker_id, 5)
    repo.assign_runner("runner-1", worker_id)
    run = repo.update_run(
        "kadan",
        run.id,
        run.model_copy(
            update={
                "status": "running",
                "owner_id": worker_id,
                "lease_expires_at": datetime.now(UTC) + timedelta(seconds=60),
            }
        ),
        expected_version=run.version,
        worker_id=worker_id,
    )
    return repo, files, convo, run, worker_id


def test_builtin_plugin_state_upsert_and_optimistic_locking(tmp_path):
    repo, _, _, _, _ = _setup(tmp_path)
    assert repo.list_builtin_plugins() == []

    saved = repo.upsert_builtin_plugin(
        "images", BuiltinPluginStateInput(enabled=True, config={"aspect": "1:1"})
    )
    assert saved.slug == "images"
    assert saved.enabled is True
    assert saved.version == 1

    with pytest.raises(StorageError) as conflict:
        repo.upsert_builtin_plugin(
            "images", BuiltinPluginStateInput(enabled=False, expected_version=99)
        )
    assert conflict.value.status_code == 409

    paused = repo.upsert_builtin_plugin(
        "images", BuiltinPluginStateInput(enabled=False, expected_version=1)
    )
    assert paused.enabled is False
    assert paused.version == 2
    assert repo.get_builtin_plugin("images").enabled is False


def test_plugin_job_lifecycle_upload_wake_and_delivery(tmp_path):
    repo, files, convo, run, worker_id = _setup(tmp_path)
    job_id = uuid4()
    req_id = uuid5(job_id, "request")

    job = repo.create_plugin_job(
        "kadan",
        run.id,
        job_id=job_id,
        plugin_slug="images",
        job_kind="image",
        label="image",
        prompt="A watercolor fox",
        input_payload={"aspect": "1:1"},
        expects_asset=True,
        hide_tools_on_wake=["generate_image"],
        silent_on_cancel=True,
        request_id=req_id,
        worker_id=worker_id,
    )
    assert job.status == "queued"
    assert len(repo.active_plugin_jobs()) == 1

    # Submitting the plugin job ends the originating run.
    repo.update_run(
        "kadan",
        run.id,
        run.model_copy(
            update={"status": "completed", "owner_id": None, "lease_expires_at": None}
        ),
        expected_version=run.version,
        worker_id=worker_id,
    )

    # Claim and open upload gate
    job_worker = uuid4()
    job = repo.update_plugin_job(
        "kadan",
        job.id,
        PluginJobState(
            status="running",
            owner_id=job_worker,
            lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
        ),
        expected_version=job.version,
        worker_id=job_worker,
    )
    job = repo.update_plugin_job(
        "kadan",
        job.id,
        PluginJobState(
            status="running",
            upload_status="pending",
            owner_id=job_worker,
            lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
        ),
        expected_version=job.version,
        worker_id=job_worker,
    )

    asset_id = uuid5(job.id, "asset")
    saved_asset = files.upload(
        "kadan",
        io.BytesIO(_png_bytes()),
        "generated-image.png",
        AssetMetadata(title="Generated image", tags=["generated-image"]),
        asset_id=asset_id,
        plugin_job_id=job.id,
    )
    assert saved_asset.id == asset_id
    job = repo.get_plugin_job("kadan", job.id)
    assert job.upload_status == "completed"

    # Completing the plugin job atomically creates a kind="plugin" wake run.
    completed = repo.update_plugin_job(
        "kadan",
        job.id,
        PluginJobState(
            status="completed",
            upload_status="completed",
            asset_id=asset_id,
            result_metadata={"aspect": "1:1"},
        ),
        expected_version=job.version,
        worker_id=job_worker,
    )
    assert completed.status == "completed"
    assert repo.active_plugin_jobs() == []

    wake_run = repo.get_run("kadan", completed.event_run_id)
    assert wake_run.trigger_event is not None
    assert wake_run.trigger_event.kind == "plugin"
    ev_data = json.loads(wake_run.trigger_event.content)
    assert ev_data["plugin_slug"] == "images"
    assert ev_data["job_id"] == str(job.id)
    assert ev_data["asset_id"] == str(asset_id)
    assert ev_data["hide_tools"] == ["generate_image"]
    assert ev_data["silent_on_cancel"] is True

    # Deliver via deliver_run_message(..., plugin_job_id=...)
    wake_run = repo.update_run(
        "kadan",
        wake_run.id,
        wake_run.model_copy(
            update={
                "status": "running",
                "owner_id": worker_id,
                "lease_expires_at": datetime.now(UTC) + timedelta(seconds=60),
            }
        ),
        expected_version=wake_run.version,
        worker_id=worker_id,
    )
    delivered_msg = _msg("assistant", "Here is your fox!")
    updated_convo = repo.deliver_run_message(
        "kadan",
        wake_run.id,
        worker_id,
        delivered_msg,
        plugin_job_id=job.id,
    )
    assert updated_convo.messages[-1].attachment_ids == [asset_id]
    assert repo.get_plugin_job("kadan", job.id).delivered_message_id == delivered_msg.id

    # Conversation task status surfaces plugin jobs cleanly
    task_page = repo.conversation_task_status("kadan", convo.id, 0)
    assert len(task_page.tasks) == 1
    assert task_page.tasks[0].id == job.id
    assert task_page.tasks[0].kind == "image"
    assert task_page.tasks[0].status == "completed"


def test_plugin_job_queued_cancel_and_agent_cleanup(tmp_path):
    repo, _, _, run, worker_id = _setup(tmp_path)
    job = repo.create_plugin_job(
        "kadan",
        run.id,
        job_id=uuid4(),
        plugin_slug="3d-assets",
        job_kind="3d_asset",
        label="3D model",
        prompt="Low-poly lighthouse",
        input_payload={},
        expects_asset=True,
        hide_tools_on_wake=["generate_3d_asset"],
        silent_on_cancel=True,
        request_id=uuid4(),
        worker_id=worker_id,
    )
    cancelled = repo.cancel_plugin_job("kadan", job.id)
    assert cancelled.status == "cancelled"
    wake = repo.get_run("kadan", cancelled.event_run_id)
    assert wake.trigger_event is not None and wake.trigger_event.kind == "plugin"
    assert json.loads(wake.trigger_event.content)["status"] == "cancelled"

    repo.delete_agent("kadan")
    assert repo.active_plugin_jobs() == []


def test_mcp_event_subscriptions_and_plugin_watches_cascade_on_server_delete(tmp_path):
    repo, _, convo, run, _ = _setup(tmp_path)
    server = repo.create_mcp_server(
        McpServerInput(
            slug="blender-cloud",
            name="Blender Cloud",
            url="https://example.com/mcp",
            supports_events=True,
        )
    )
    sub = repo.create_mcp_event_subscription(
        McpEventSubscriptionInput(
            id=uuid4(),
            server_id=server.id,
            event_name="render.completed",
            callback_url="https://kadan.example.com/kadan/api/mcp/events/123",
            signing_secret="whsec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
            refresh_before=datetime.now(UTC) + timedelta(minutes=45),
        )
    )
    assert sub.status == "active"

    sub_updated = repo.update_mcp_event_subscription(
        sub.id,
        McpEventSubscriptionUpdate(
            remote_subscription_id="remote-sub-1",
            last_cursor="42",
            expected_version=sub.version,
        ),
    )
    assert sub_updated.remote_subscription_id == "remote-sub-1"
    assert sub_updated.last_cursor == "42"

    watch = repo.upsert_plugin_watch(
        PluginWatchInput(
            id=uuid4(),
            server_id=server.id,
            plugin_slug="blender-cloud",
            mode="webhook",
            event_name="render.completed",
            subscription_id=sub.id,
            external_ref="render-job-9",
            origin_agent_key="kadan",
            origin_conversation_id=convo.id,
            origin_run_id=run.id,
        )
    )
    assert len(repo.list_plugin_watches(status="watching", server_id=server.id)) == 1

    updated_watch = repo.update_plugin_watch(
        watch.id,
        PluginWatchUpdate(
            status="delivered",
            last_event_id="ev-9",
            expected_version=watch.version,
        ),
    )
    assert updated_watch.status == "delivered"

    repo.delete_mcp_server(server.id)
    assert repo.list_mcp_event_subscriptions(server_id=server.id) == []
    assert repo.list_plugin_watches(server_id=server.id) == []

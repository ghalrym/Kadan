"""Unit tests for built-in plugins, PluginJobs, SEP-3415 MCP push wakes, and PluginEvents."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4, uuid5

import httpx
import pytest
from PIL import Image

from kadan.api.builtin_plugins import BuiltinPluginClient, BuiltinPluginPatch
from kadan.api.config import ServiceError
from kadan.api.group_chat_webhooks import build_webhook_headers
from kadan.api.mcp_client import McpClient
from kadan.api.pydantic_models.agent_runs import (
    AgentRun,
    PluginJob,
    RunEvent,
)
from kadan.api.pydantic_models.mcp import (
    McpEventSubscriptionRecord,
    McpServerRecord,
    McpToolInfo,
    PluginWatch,
)
from kadan.api.pydantic_models.routines import ROUTINE_RUN_ORIGIN_CONVERSATION_ID
from kadan.runner.agent_runs import AgentRuns
from kadan.runner.mcp_runtime import McpOrigin, execute_mcp_tool
from kadan.runner.plugin_events import PluginEvents
from kadan.runner.plugin_jobs import GeneratedArtifact, PluginJobs


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(50, 150, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_builtin_images_plugin_defaults_off_and_toggles():
    store: dict[str, dict] = {}

    class FakeServices:
        async def image_inference_status(self):
            return SimpleNamespace(
                state="model_required",
                download_state="not_downloaded",
                message="Download Images in Kadan Server → AI models.",
            )

        async def json_request(self, service, method, path, **kwargs):
            assert service == "Tsuchi"
            if path == "/api/builtin-plugins" and method == "GET":
                return list(store.values())
            if path == "/api/builtin-plugins/images" and method == "PUT":
                body = kwargs["json"]
                now = datetime.now(UTC).isoformat()
                prev = store.get("images")
                version = 1 if prev is None else prev["version"] + 1
                store["images"] = {
                    "slug": "images",
                    "enabled": body["enabled"],
                    "config": body.get("config", {}),
                    "version": version,
                    "created_at": prev["created_at"] if prev else now,
                    "updated_at": now,
                }
                return store["images"]
            raise AssertionError(f"Unexpected {method} {path}")

    async def scenario():
        client = BuiltinPluginClient(FakeServices())
        plugins = await client.list_plugins()
        assert len(plugins) == 1
        img = plugins[0]
        assert img.slug == "images"
        assert img.enabled is False
        assert img.model_state == "model_required"
        assert img.model_requirement and "AI models" in img.model_requirement
        assert await client.enabled_slugs() == set()

        toggled = await client.update_plugin("images", BuiltinPluginPatch(enabled=True))
        assert toggled.enabled is True
        assert toggled.version == 1
        assert await client.enabled_slugs() == {"images"}

        paused = await client.update_plugin(
            "images", BuiltinPluginPatch(enabled=False, expected_version=1)
        )
        assert paused.enabled is False
        assert paused.version == 2
        assert await client.enabled_slugs() == set()

    asyncio.run(scenario())


def test_plugin_wake_hides_submit_tools_and_settles_silent_cancel(tmp_path):
    instructions = tmp_path / "instructions.md"
    instructions.write_text("Be helpful.", encoding="utf-8")
    now = datetime.now(UTC)
    convo_id = uuid4()
    job_id = uuid4()
    wake_run = AgentRun(
        id=uuid4(),
        agent_key="kadan",
        conversation_id=convo_id,
        trigger_event=RunEvent(
            kind="plugin",
            content=json.dumps(
                {
                    "event_type": "job_settled",
                    "plugin_slug": "images",
                    "job_kind": "image",
                    "job_id": str(job_id),
                    "status": "completed",
                    "asset_id": str(uuid4()),
                    "hide_tools": ["generate_image"],
                    "silent_on_cancel": True,
                }
            ),
        ),
        version=1,
        created_at=now,
        updated_at=now,
    )

    class MiniServices:
        def __init__(self, run: AgentRun):
            self.client = None
            self.settings = SimpleNamespace(
                hikari_url="http://unused",
                agent_instruction_file=str(instructions),
            )
            self.current = run
            self.updated_statuses: list[str] = []

        async def json_request(self, service, method, path, **kwargs):
            if method == "GET" and path.endswith(f"/runs/{self.current.id}"):
                return self.current.model_dump(mode="json")
            if method == "PUT" and path.endswith(f"/runs/{self.current.id}"):
                body = kwargs["json"]
                self.updated_statuses.append(body["status"])
                self.current = self.current.model_copy(
                    update={
                        "status": body["status"],
                        "owner_id": body["owner_id"],
                        "lease_expires_at": body["lease_expires_at"],
                        "version": self.current.version + 1,
                    }
                )
                return self.current.model_dump(mode="json")
            raise AssertionError(f"Unexpected {method} {path}")

    controller = AgentRuns(MiniServices(wake_run))
    bound_on_wake = {
        t.name
        for t in controller.bound_tools(wake_run, enabled_builtin_plugins={"images"})
    }
    assert "generate_image" not in bound_on_wake
    assert "read_task_status" in bound_on_wake
    assert "send_message" in bound_on_wake

    # Silent cancel settles without touching inference
    cancel_run = wake_run.model_copy(
        update={
            "status": "running",
            "owner_id": controller.owner,
            "lease_expires_at": now + timedelta(seconds=60),
            "trigger_event": RunEvent(
                kind="plugin",
                content=json.dumps(
                    {
                        "event_type": "job_settled",
                        "plugin_slug": "images",
                        "job_id": str(job_id),
                        "status": "cancelled",
                        "silent_on_cancel": True,
                    }
                ),
            ),
        }
    )
    cancel_services = MiniServices(cancel_run)
    cancel_controller = AgentRuns(cancel_services, owner=controller.owner)
    result = asyncio.run(cancel_controller.prepare(SimpleNamespace(run=cancel_run)))
    assert result["run"].status == "completed"
    assert cancel_services.updated_statuses == ["completed"]


def test_plugin_jobs_executes_image_and_custom_3d_handler():
    png = _png_bytes()
    glb = b"glTF\x02\x00\x00\x00fake-3d-mesh"

    class Fake3DHandler:
        job_kind = "3d_asset"
        plugin_slug = "3d-assets"

        async def execute(self, services, *, prompt, input_payload, request_id):
            return GeneratedArtifact(
                data=glb,
                filename="model.glb",
                media_type="model/gltf-binary",
                title="Generated 3D model",
                tags=("generated-3d",),
                metadata={"format": "glb"},
            )

        def validate_saved_bytes(self, data: bytes) -> None:
            if not data.startswith(b"glTF"):
                raise ServiceError("Invalid GLB", 502)

        async def cancel_upstream(self, services, request_id, *, timeout=5.0):
            return {"status": "not_active"}

    async def scenario():
        now = datetime.now(UTC)
        job_id = uuid4()
        convo_id = uuid4()
        run_id = uuid4()
        req_id = uuid5(job_id, "request")
        jobs: dict[UUID, PluginJob] = {
            job_id: PluginJob(
                id=job_id,
                plugin_slug="3d-assets",
                job_kind="3d_asset",
                label="3D model",
                agent_key="kadan",
                run_id=run_id,
                conversation_id=convo_id,
                prompt="A tiny robot",
                input_payload={},
                expects_asset=True,
                hide_tools_on_wake=["generate_3d_asset"],
                silent_on_cancel=True,
                request_id=req_id,
                event_run_id=uuid5(job_id, "plugin-event"),
                version=1,
                created_at=now,
                updated_at=now,
            )
        }
        uploaded_assets: dict[UUID, bytes] = {}

        class FakeServices:
            settings = SimpleNamespace(
                hikari_url="http://hikari.local",
                tsuchi_url="http://tsuchi.local",
            )
            runs = SimpleNamespace(wakeup=asyncio.Event())

            def __init__(self):
                self.client = httpx.AsyncClient(
                    transport=httpx.MockTransport(
                        lambda req: httpx.Response(
                            200,
                            json={
                                "image": {
                                    "images_base64": [
                                        base64.b64encode(png).decode("ascii")
                                    ],
                                    "mime_type": "image/png",
                                }
                            },
                        )
                    )
                )

            async def json_request(self, service, method, path, **kwargs):
                assert service == "Tsuchi"
                if (
                    path == f"/api/agents/kadan/plugin-jobs/{job_id}"
                    and method == "GET"
                ):
                    return jobs[job_id].model_dump(mode="json")
                if (
                    path == f"/api/agents/kadan/plugin-jobs/{job_id}"
                    and method == "PUT"
                ):
                    body = kwargs["json"]
                    cur = jobs[job_id]
                    updated = cur.model_copy(
                        update={
                            "status": body["status"],
                            "upload_status": body["upload_status"],
                            "owner_id": UUID(body["owner_id"])
                            if body.get("owner_id")
                            else None,
                            "lease_expires_at": datetime.fromisoformat(
                                body["lease_expires_at"]
                            )
                            if body.get("lease_expires_at")
                            else None,
                            "asset_id": UUID(body["asset_id"])
                            if body.get("asset_id")
                            else None,
                            "result_metadata": body.get("result_metadata", {}),
                            "error": body.get("error"),
                            "version": cur.version + 1,
                        }
                    )
                    jobs[job_id] = updated
                    return updated.model_dump(mode="json")
                if path == "/api/agents/kadan/assets" and method == "POST":
                    raw_file = kwargs["files"]["file"][1]
                    aid = UUID(kwargs["data"]["asset_id"])
                    uploaded_assets[aid] = raw_file
                    cur = jobs[job_id]
                    jobs[job_id] = cur.model_copy(
                        update={
                            "upload_status": "completed",
                            "version": cur.version + 1,
                        }
                    )
                    return {
                        "id": str(aid),
                        "agent_key": "kadan",
                        "media_type": kwargs["files"]["file"][2],
                        "sha256": hashlib.sha256(raw_file).hexdigest(),
                        "deleted_at": None,
                    }
                raise AssertionError(f"Unexpected {method} {path}")

        services = FakeServices()
        handler = Fake3DHandler()
        runner = PluginJobs(services, handlers={handler.job_kind: handler})
        claimed = await runner.save(
            jobs[job_id],
            status="running",
            owner_id=runner.owner,
            lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
        )
        await runner.process(claimed)
        final_job = jobs[job_id]
        assert final_job.status == "completed"
        assert final_job.asset_id == uuid5(job_id, "asset")
        assert uploaded_assets[final_job.asset_id] == glb
        assert final_job.result_metadata == {"format": "glb"}
        await services.client.aclose()

    asyncio.run(scenario())


def test_mcp_sep3415_discovery_subscribe_and_signed_webhook_wakes_chat_and_routine():
    now = datetime.now(UTC)
    server_id = uuid4()
    convo_id = uuid4()
    run_id = uuid4()
    routine_run_id = uuid4()
    server_state = McpServerRecord(
        id=server_id,
        slug="mesh-studio",
        name="Mesh Studio",
        preset="custom",
        url="https://mesh.example.com/mcp",
        auth_type="none",
        enabled=True,
        status="connected",
        tools=[
            McpToolInfo(
                name="start_mesh_job",
                description="Start a 3D mesh job",
                input_schema={
                    "type": "object",
                    "properties": {"prompt": {"type": "string"}},
                },
            )
        ],
        version=1,
        created_at=now,
        updated_at=now,
    )
    subscriptions: dict[UUID, McpEventSubscriptionRecord] = {}
    watches: dict[UUID, PluginWatch] = {}
    queued_chat_events: list[dict] = []
    queued_routine_events: list[dict] = []
    remote_subscribe_calls: list[dict] = []

    def remote_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        if method == "initialize":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}, "events": {}},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "tools": [
                            {
                                "name": "start_mesh_job",
                                "description": "Start a 3D mesh job",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"prompt": {"type": "string"}},
                                },
                            }
                        ]
                    },
                },
            )
        if method == "events/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "events": [
                            {
                                "name": "mesh.completed",
                                "description": "Fires when a 3D mesh completes",
                                "delivery": ["webhook"],
                            }
                        ]
                    },
                },
            )
        if method == "events/subscribe":
            remote_subscribe_calls.append(body["params"])
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "id": "remote-sub-99",
                        "refreshBefore": (now + timedelta(minutes=45)).isoformat(),
                        "cursor": "0",
                    },
                },
            )
        if method == "tools/call":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "structuredContent": {
                            "job_id": "mesh-42",
                            "status": "queued",
                        }
                    },
                },
            )
        raise AssertionError(f"Unexpected MCP RPC {method}")

    class FakeServices:
        def __init__(self):
            self.client = httpx.AsyncClient(
                transport=httpx.MockTransport(remote_handler)
            )
            self.mcp = McpClient(self)
            self.routine_runs = SimpleNamespace(wakeup=asyncio.Event())

        async def json_request(self, service, method, path, **kwargs):
            nonlocal server_state
            assert service == "Tsuchi"
            body = kwargs.get("json", {})
            params = kwargs.get("params") or {}
            if path == f"/api/mcp-servers/{server_id}" and method == "GET":
                return server_state.model_dump(mode="json")
            if path == f"/api/mcp-servers/{server_id}" and method == "PUT":
                server_state = McpServerRecord.model_validate(
                    {
                        **server_state.model_dump(mode="json"),
                        **{k: v for k, v in body.items() if k != "expected_version"},
                        "version": server_state.version + 1,
                    }
                )
                return server_state.model_dump(mode="json")
            if path == "/api/mcp-event-subscriptions" and method == "POST":
                sub = McpEventSubscriptionRecord(
                    **body,
                    status="active",
                    last_error=None,
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                subscriptions[sub.id] = sub
                return sub.model_dump(mode="json")
            if path == "/api/mcp-event-subscriptions" and method == "GET":
                out = list(subscriptions.values())
                if params.get("server_id"):
                    out = [s for s in out if str(s.server_id) == params["server_id"]]
                if params.get("status"):
                    out = [s for s in out if s.status == params["status"]]
                return [s.model_dump(mode="json") for s in out]
            if path.startswith("/api/mcp-event-subscriptions/") and method == "GET":
                sid = UUID(path.rsplit("/", 1)[1])
                if sid not in subscriptions:
                    raise ServiceError("Not found", 404)
                return subscriptions[sid].model_dump(mode="json")
            if path.startswith("/api/mcp-event-subscriptions/") and method == "PUT":
                sid = UUID(path.rsplit("/", 1)[1])
                cur = subscriptions[sid]
                updates = {"version": cur.version + 1}
                for key in (
                    "status",
                    "remote_subscription_id",
                    "expires_at",
                    "refresh_before",
                    "last_cursor",
                ):
                    if body.get(key) is not None:
                        updates[key] = body[key]
                if body.get("set_last_error"):
                    updates["last_error"] = body.get("last_error")
                subscriptions[sid] = McpEventSubscriptionRecord.model_validate(
                    {**cur.model_dump(mode="json"), **updates}
                )
                return subscriptions[sid].model_dump(mode="json")
            if path == "/api/plugin-watches" and method == "POST":
                w = PluginWatch(
                    **body,
                    status="watching",
                    last_event_id=None,
                    cursor=None,
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                watches[w.id] = w
                return w.model_dump(mode="json")
            if path == "/api/plugin-watches" and method == "GET":
                out = list(watches.values())
                if params.get("status"):
                    out = [w for w in out if w.status == params["status"]]
                if params.get("server_id"):
                    out = [w for w in out if str(w.server_id) == params["server_id"]]
                return [w.model_dump(mode="json") for w in out]
            if path.startswith("/api/plugin-watches/") and method == "PUT":
                wid = UUID(path.rsplit("/", 1)[1])
                cur = watches[wid]
                watches[wid] = cur.model_copy(
                    update={
                        "status": body["status"],
                        "last_event_id": body.get("last_event_id"),
                        "cursor": body.get("cursor"),
                        "version": cur.version + 1,
                    }
                )
                return watches[wid].model_dump(mode="json")
            if (
                path == f"/api/agents/kadan/resources/{convo_id}/event-runs"
                and method == "POST"
            ):
                queued_chat_events.append(body)
                return body
            if (
                path == f"/api/agents/kadan/routine-runs/{routine_run_id}/events"
                and method == "POST"
            ):
                queued_routine_events.append(body)
                return body
            raise AssertionError(f"Unexpected {method} {path}")

    async def scenario():
        services = FakeServices()
        # 1. Refresh discovers capabilities.events + events/list
        refreshed = await services.mcp.refresh_tools(server_id)
        assert refreshed.supports_events is True
        assert [e.name for e in refreshed.events] == ["mesh.completed"]

        # 2. Subscribe via SEP-3415
        sub = await services.mcp.subscribe_event(
            server_id,
            "mesh.completed",
            callback_base_url="https://kadan.example.com/kadan/api/mcp/events",
        )
        assert sub.remote_subscription_id == "remote-sub-99"
        assert len(remote_subscribe_calls) == 1

        # 3. Verification challenge succeeds
        challenge_resp = await services.mcp.handle_inbound_webhook(
            sub.id,
            {"content-type": "application/json"},
            json.dumps({"type": "verification", "challenge": "abc123"}).encode("utf-8"),
        )
        assert challenge_resp == {"challenge": "abc123"}

        # 4. Calling an async tool auto-registers a durable plugin watch (for chat & routine)
        res_chat = await execute_mcp_tool(
            services,
            refreshed,
            refreshed.tools[0],
            {"prompt": "crystal tower"},
            action_id=uuid4(),
            replayed=False,
            origin=McpOrigin(
                agent_key="kadan", conversation_id=convo_id, run_id=run_id
            ),
        )
        assert res_chat["background_watch"] is True
        res_routine = await execute_mcp_tool(
            services,
            refreshed,
            refreshed.tools[0],
            {"prompt": "crystal tower"},
            action_id=uuid4(),
            replayed=False,
            origin=McpOrigin(
                agent_key="kadan",
                conversation_id=ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
                run_id=routine_run_id,
                is_routine_run=True,
            ),
        )
        assert res_routine["background_watch"] is True
        assert len(watches) == 2

        # 5. Unsigned / bad signature webhook is rejected with 401
        payload_bytes = json.dumps(
            {
                "eventId": "ev-100",
                "name": "mesh.completed",
                "cursor": "1",
                "data": {
                    "job_id": "mesh-42",
                    "status": "completed",
                    "url": "https://mesh.example.com/42.glb",
                },
            }
        ).encode("utf-8")
        with pytest.raises(ServiceError) as bad_sig:
            await services.mcp.handle_inbound_webhook(
                sub.id,
                {
                    "webhook-id": "ev-100",
                    "webhook-timestamp": str(int(time.time())),
                    "webhook-signature": "v1,invalidsignature",
                },
                payload_bytes,
            )
        assert bad_sig.value.status == 401

        # 6. Properly signed Standard Webhooks delivery wakes both watches and marks them delivered
        headers = build_webhook_headers(
            subscription_id=str(sub.id),
            event_id="ev-100",
            timestamp=int(time.time()),
            signing_secret=sub.signing_secret,
            payload_bytes=payload_bytes,
        )
        out = await services.mcp.handle_inbound_webhook(sub.id, headers, payload_bytes)
        assert out == {"ok": True, "woken": 2}
        assert len(queued_chat_events) == 1
        assert queued_chat_events[0]["event"]["kind"] == "plugin"
        assert len(queued_routine_events) == 1
        assert queued_routine_events[0]["kind"] == "plugin"
        assert all(w.status == "delivered" for w in watches.values())
        await services.client.aclose()

    asyncio.run(scenario())


def test_plugin_events_polls_fallback_watch_and_renews_due_subscription():
    now = datetime.now(UTC)
    server_id = uuid4()
    convo_id = uuid4()
    run_id = uuid4()
    sub_id = uuid4()
    watch_id = uuid4()
    refreshed_subs: list[UUID] = []
    queued_events: list[dict] = []
    watch_updates: list[dict] = []

    server = McpServerRecord(
        id=server_id,
        slug="poller-plugin",
        name="Poller Plugin",
        preset="custom",
        url="https://poll.example.com/mcp",
        auth_type="none",
        enabled=True,
        status="connected",
        tools=[McpToolInfo(name="check_job", description="Check job")],
        version=1,
        created_at=now,
        updated_at=now,
    )
    due_sub = McpEventSubscriptionRecord(
        id=sub_id,
        server_id=server_id,
        event_name="job.done",
        remote_subscription_id="r-1",
        callback_url="https://kadan.example.com/kadan/api/mcp/events/" + str(sub_id),
        signing_secret="whsec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        expires_at=now + timedelta(minutes=10),
        refresh_before=now - timedelta(seconds=5),
        status="active",
        version=1,
        created_at=now,
        updated_at=now,
    )
    poll_watch = PluginWatch(
        id=watch_id,
        server_id=server_id,
        plugin_slug="poller-plugin",
        mode="poll",
        event_name="job.done",
        external_ref="job-7",
        poll_tool="check_job",
        poll_args={"job_id": "job-7"},
        origin_agent_key="kadan",
        origin_conversation_id=convo_id,
        origin_run_id=run_id,
        status="watching",
        version=1,
        created_at=now,
        updated_at=now,
    )

    class FakeMcp:
        async def list_event_subscriptions(self, *, status=None, server_id=None):
            return [due_sub]

        async def refresh_event_subscription(self, sub):
            refreshed_subs.append(sub.id)
            return sub

        async def list_servers(self):
            return [server]

        async def call_tool(self, srv, tool_name, args):
            assert tool_name == "check_job"
            return {"job_id": "job-7", "status": "completed", "result": "ok"}

    class FakeServices:
        mcp = FakeMcp()

        async def json_request(self, service, method, path, **kwargs):
            if path == "/api/plugin-watches" and method == "GET":
                return [poll_watch.model_dump(mode="json")]
            if (
                path == f"/api/agents/kadan/resources/{convo_id}/event-runs"
                and method == "POST"
            ):
                queued_events.append(kwargs["json"])
                return kwargs["json"]
            if path == f"/api/plugin-watches/{watch_id}" and method == "PUT":
                watch_updates.append(kwargs["json"])
                return poll_watch.model_copy(
                    update={"status": kwargs["json"]["status"]}
                ).model_dump(mode="json")
            raise AssertionError(f"Unexpected {method} {path}")

    events = PluginEvents(FakeServices())
    asyncio.run(events.poll_once(now=now))
    assert refreshed_subs == [sub_id]
    assert len(queued_events) == 1
    assert queued_events[0]["event"]["kind"] == "plugin"
    assert watch_updates == [
        {
            "status": "delivered",
            "last_event_id": str(uuid5(watch_id, "poll-done:completed")),
            "expected_version": 1,
        }
    ]

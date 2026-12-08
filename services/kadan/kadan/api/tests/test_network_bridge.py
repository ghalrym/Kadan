"""Unit tests for NetworkAgentBridge (two-node arrival-order sync, offline queue, remote Group Chat, live relay)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from tsuchi.config import Settings as TsuchiSettings
from tsuchi.main import create_app as create_tsuchi_app

from kadan.api.config import Settings
from kadan.api.server import create_app as create_kadan_app
from kadan.api.services import LocalServices
from kadan.runner.network_bridge import NetworkAgentBridge


@pytest.mark.anyio
async def test_network_agent_bridge_arrival_order_group_chat_and_relay(tmp_path):
    server_tsuchi = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "server"))
    laptop_tsuchi = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "laptop"))
    async with (
        server_tsuchi.router.lifespan_context(server_tsuchi),
        laptop_tsuchi.router.lifespan_context(laptop_tsuchi),
    ):
        server_tsuchi_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server_tsuchi),
            base_url="http://tsuchi-server.test",
        )
        laptop_tsuchi_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=laptop_tsuchi),
            base_url="http://tsuchi-laptop.test",
        )

        # Mount server Kadan API under /kadan to match combined app URLs
        from fastapi import FastAPI

        server_kadan = create_kadan_app(
            Settings(
                tsuchi_url="http://tsuchi-server.test",
                hikari_url="http://hikari-server.test",
            )
        )
        server_kadan.state.services = LocalServices(
            server_tsuchi_client,
            Settings(
                tsuchi_url="http://tsuchi-server.test",
                hikari_url="http://hikari-server.test",
            ),
        )
        server_root = FastAPI()
        server_root.mount("/kadan", server_kadan)

        # Mount laptop local Kadan API under /kadan for live relay testing
        laptop_id = uuid4()
        laptop_settings = Settings(
            tsuchi_url="http://tsuchi-laptop.test",
            hikari_url="http://hikari-laptop.test",
            machine_id=str(laptop_id),
            machine_role="remote",
            computer_name="Work Laptop",
            kadan_server_url="http://127.0.0.1:8000",
            local_api_url="http://127.0.0.1:8001",
        )
        laptop_kadan = create_kadan_app(laptop_settings)
        laptop_services = LocalServices(laptop_tsuchi_client, laptop_settings)
        laptop_kadan.state.services = laptop_services
        laptop_root = FastAPI()
        laptop_root.mount("/kadan", laptop_kadan)

        # Bootstrap laptop's local agent & persistent conversation
        await laptop_services.list_agents()
        laptop_convo = await laptop_services.conversations.create("kadan", "New chat")

        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server_root),
                base_url="http://127.0.0.1:8000",
            ) as server_http,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=laptop_root),
                base_url="http://127.0.0.1:8001",
            ) as local_http,
        ):
            bridge = NetworkAgentBridge(
                laptop_services,
                remote_client=server_http,
                local_relay_client=local_http,
            )

            # 1. Laptop registers once with server
            await bridge.sync_heartbeat_and_chat()
            roster = (await server_http.get("/kadan/api/network/agents")).json()
            assert len(roster) == 1
            assert roster[0]["machine_id"] == str(laptop_id)
            laptop_gc_pid = roster[0]["group_chat_participant_id"]
            assert laptop_gc_pid is not None

            # 2. Simulate offline split:
            #    - Message A queued on server at noon while laptop is offline
            #    - Message B sent directly on laptop locally at 1pm
            noon = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
            q_resp = await server_http.post(
                f"/kadan/api/network/agents/{laptop_id}/messages",
                json={
                    "client_request_id": "offline-a",
                    "content": "Message A sent at noon",
                    "sent_at": noon.isoformat(),
                },
            )
            assert q_resp.status_code == 201

            msg_b_id = uuid4()
            latest_convo = await laptop_services.resource("kadan", laptop_convo.id)
            await laptop_services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/kadan/resources/{laptop_convo.id}/messages",
                json={
                    "expected_version": latest_convo.version,
                    "message": {
                        "id": str(msg_b_id),
                        "role": "user",
                        "content": "Message B sent locally at 1pm",
                        "created_at": (noon + timedelta(hours=1)).isoformat(),
                    },
                },
            )

            # 3. Laptop reconnects: syncs local chat (B arrived first!) then drains queue (A arrives second!)
            await bridge.sync_heartbeat_and_chat()
            await bridge.poll_once(timeout=0.0)

            server_chat = (
                await server_http.get(f"/kadan/api/network/agents/{laptop_id}/chat")
            ).json()
            contents = [m["content"] for m in server_chat["messages"]]
            assert "Message B sent locally at 1pm" in contents
            assert "Message A sent at noon" in contents
            assert contents.index("Message B sent locally at 1pm") < contents.index(
                "Message A sent at noon"
            )
            assert server_chat["queued_messages"] == []
            msg_a = next(
                m
                for m in server_chat["messages"]
                if m["content"] == "Message A sent at noon"
            )
            assert msg_a["sent_at"].startswith("2026-12-04T12:00:00")

            # Verify a local AgentRun was created on laptop for Message A
            local_runs = await laptop_services.json_request(
                "Tsuchi",
                "GET",
                f"/api/agents/kadan/resources/{laptop_convo.id}/runs",
            )
            assert any(r["status"] == "queued" for r in local_runs)

            # 4. Group Chat wake-up on server -> creates local remote_server group_chat event-run on laptop
            gc_msg = await server_http.post(
                "/kadan/api/group-chat/messages",
                json={
                    "content": "Hey laptop agent, check in!",
                    "handoff_to_participant_ids": [laptop_gc_pid],
                },
            )
            assert gc_msg.status_code == 201
            await bridge.poll_once(timeout=0.0)

            local_runs_after = await laptop_services.json_request(
                "Tsuchi",
                "GET",
                f"/api/agents/kadan/resources/{laptop_convo.id}/runs",
            )
            gc_runs = [
                r
                for r in local_runs_after
                if isinstance(r.get("trigger_event"), dict)
                and r["trigger_event"].get("kind") == "group_chat"
            ]
            assert len(gc_runs) == 1
            assert '"remote_server"' in gc_runs[0]["trigger_event"]["content"]

            # Laptop replies back to Server Group Chat via bridge
            reply_res = await bridge.send_remote_group_chat_message(
                content="Checked in from Work Laptop!",
                client_request_id="gc-reply-1",
            )
            assert reply_res.message.content == "Checked in from Work Laptop!"
            assert str(reply_res.message.participant_id) == laptop_gc_pid

            # 5. Live relay from server to laptop's local API
            listener_ready = asyncio.Event()
            server_broker = server_kadan.state.services.network_agent_broker
            orig_register = server_broker.register_listener

            def track_register(mid, *args, **kwargs):
                event = orig_register(mid, *args, **kwargs)
                if mid == laptop_id:
                    listener_ready.set()
                return event

            server_broker.register_listener = track_register  # type: ignore[method-assign]
            try:
                poll_task = asyncio.create_task(bridge.poll_once(timeout=2.0))
                await asyncio.wait_for(listener_ready.wait(), timeout=2.0)
            finally:
                server_broker.register_listener = orig_register  # type: ignore[method-assign]
            relayed = await server_http.get(
                f"/kadan/api/network/agents/{laptop_id}/relay/kadan/api/agents"
            )
            await poll_task
            assert relayed.status_code == 200
            agents_payload = relayed.json()
            assert any(a["key"] == "kadan" for a in agents_payload)

            # 6. Clean offline shutdown
            await bridge.close()
            after_close = (
                await server_http.get(f"/kadan/api/network/agents/{laptop_id}")
            ).json()
            assert after_close["online"] is False

        await server_tsuchi_client.aclose()
        await laptop_tsuchi_client.aclose()


@pytest.mark.anyio
async def test_network_bridge_uploads_custom_pet_atlas_sprite(tmp_path):
    """Ensure a ready PetJob with manifest.atlas_asset_id uploads real PNG bytes via bytes_request."""
    from fastapi import FastAPI

    tsuchi = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "host"))
    async with tsuchi.router.lifespan_context(tsuchi):
        tsuchi_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi),
            base_url="http://tsuchi-host.test",
        )
        host_id = uuid4()
        settings = Settings(
            tsuchi_url="http://tsuchi-host.test",
            hikari_url="http://hikari-host.test",
            machine_id=str(host_id),
            machine_role="host",
            computer_name="Home Server",
        )
        kadan_app = create_kadan_app(settings)
        services = LocalServices(tsuchi_client, settings)
        kadan_app.state.services = services
        root = FastAPI()
        root.mount("/kadan", kadan_app)

        await services.list_agents()
        # Minimal valid 1x1 PNG
        import base64

        png_bytes = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        upload = await tsuchi_client.post(
            "/api/agents/kadan/assets",
            files={"file": ("atlas.png", png_bytes, "image/png")},
        )
        assert upload.status_code == 201
        atlas_asset_id = upload.json()["id"]

        from tsuchi.models import PET_ANIMATIONS

        imported = await tsuchi_client.post(
            "/api/agents/kadan/pets/imports",
            json={
                "id": str(uuid4()),
                "prompt": "Mi\nCustom sprite",
                "manifest": {
                    "atlas_asset_id": atlas_asset_id,
                    "animations": [
                        {"name": anim, "row": row, "durations": [120]}
                        for row, anim in enumerate(PET_ANIMATIONS)
                    ],
                },
            },
        )
        assert imported.status_code == 201, imported.text
        pet_id = imported.json()["id"]
        selected = await tsuchi_client.put(
            "/api/agents/kadan/pet", json={"pet_id": pet_id}
        )
        assert selected.status_code == 200

        bridge = NetworkAgentBridge(services)
        await bridge.sync_heartbeat_and_chat()

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=root),
            base_url="http://127.0.0.1:8000",
        ) as http:
            agent = (await http.get(f"/kadan/api/network/agents/{host_id}")).json()
            assert agent["has_cached_pet"] is True
            assert (
                agent["pet_url"]
                == f"/kadan/api/network/agents/{host_id}/pet/sprite.png"
            )

            pet_record = (
                await http.get(f"/kadan/api/network/agents/{host_id}/pet")
            ).json()
            assert pet_record["has_sprite"] is True
            assert pet_record["manifest"]["atlas_asset_id"] == atlas_asset_id

            sprite_resp = await http.get(agent["pet_url"])
            assert sprite_resp.status_code == 200
            assert sprite_resp.content == png_bytes

        await tsuchi_client.aclose()

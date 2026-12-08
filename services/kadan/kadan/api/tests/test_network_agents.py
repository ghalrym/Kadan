"""Unit tests for Network Kadan Agents API, broker, offline queueing, live relay, and multi-Kadan Group Chat."""

from __future__ import annotations

import asyncio
import base64
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest
from tsuchi.config import Settings as TsuchiSettings
from tsuchi.main import create_app as create_tsuchi_app

from kadan.api.config import ServiceError, Settings
from kadan.api.network_agent_broker import NetworkAgentBroker, validate_relay_path
from kadan.api.pydantic_models.network_agents import (
    NetworkAgentRelayResponse,
)
from kadan.api.server import create_app as create_kadan_app
from kadan.api.services import LocalServices


def test_validate_relay_path_allowlist_and_traversal_blocking():
    assert (
        validate_relay_path("kadan/api/agents/kadan/space/items")
        == "/kadan/api/agents/kadan/space/items"
    )
    assert validate_relay_path("/hikari/v1/models") == "/hikari/v1/models"
    assert validate_relay_path("kadan/api/mcp/servers") == "/kadan/api/mcp/servers"
    assert (
        validate_relay_path("tsuchi/api/agents/kadan/resources")
        == "/tsuchi/api/agents/kadan/resources"
    )

    with pytest.raises(ServiceError) as exc:
        validate_relay_path("__kadan_desktop__/host/settings")
    assert exc.value.status == 403

    with pytest.raises(ServiceError) as exc:
        validate_relay_path("tsuchi/api/owner-auth/login")
    assert exc.value.status == 403

    with pytest.raises(ServiceError) as exc:
        validate_relay_path("kadan/api/agents/../auth/login")
    assert exc.value.status == 400


@pytest.mark.anyio
async def test_network_agent_broker_relay_and_disconnect():
    broker = NetworkAgentBroker()
    mid = uuid4()

    async def responder():
        assert await broker.wait_for_event(mid, timeout=2.0) is True
        pending = broker.drain_pending_relays(mid)
        assert len(pending) == 1
        req = pending[0]
        assert req.path == "/kadan/api/agents/kadan/space/items"
        broker.complete_relay(
            mid,
            req.id,
            NetworkAgentRelayResponse(
                ok=True,
                status=200,
                headers={"content-type": "application/json"},
                body_base64=base64.b64encode(b'{"items":[]}').decode("ascii"),
            ),
        )

    task = asyncio.create_task(responder())
    await asyncio.sleep(0)
    assert broker.has_listener(mid) is True
    reply = await broker.dispatch_relay(
        mid, "GET", "kadan/api/agents/kadan/space/items", timeout=2.0
    )
    await task
    assert reply.status == 200
    assert base64.b64decode(reply.body_base64 or "") == b'{"items":[]}'

    # Disconnect fails in-flight relay cleanly with 409 computer_offline
    inflight = asyncio.create_task(
        broker.dispatch_relay(mid, "GET", "hikari/v1/models", timeout=2.0)
    )
    await asyncio.sleep(0)
    assert len(broker._pending) == 1
    broker.disconnect(mid, "Laptop went offline.")
    with pytest.raises(ServiceError) as exc:
        await inflight
    assert exc.value.status == 409
    assert exc.value.code == "computer_offline"


@pytest.mark.anyio
async def test_network_agents_api_end_to_end_with_tsuchi(tmp_path):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path))
    async with tsuchi_app.router.lifespan_context(tsuchi_app):
        tsuchi_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app),
            base_url="http://tsuchi.test",
        )
        kadan_app = create_kadan_app(
            Settings(tsuchi_url="http://tsuchi.test", hikari_url="http://hikari.test")
        )
        kadan_app.state.services = LocalServices(
            tsuchi_client,
            Settings(tsuchi_url="http://tsuchi.test", hikari_url="http://hikari.test"),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=kadan_app),
            base_url="http://127.0.0.1:8000",
        ) as api:
            host_id = str(uuid4())
            laptop_id = str(uuid4())

            # Register host and remote laptop with colliding display names
            r_host = await api.put(
                f"/api/network/agents/{host_id}/link/heartbeat",
                json={
                    "computer_name": "Home Server",
                    "role": "host",
                    "agent_enabled": True,
                    "display_name": "Kadan Agent",
                    "online": True,
                    "model_readiness": "ready",
                },
            )
            assert r_host.status_code == 200

            r_laptop = await api.put(
                f"/api/network/agents/{laptop_id}/link/heartbeat",
                json={
                    "computer_name": "Work Laptop",
                    "role": "remote",
                    "agent_enabled": True,
                    "display_name": "Kadan Agent",
                    "online": True,
                    "model_readiness": "ready",
                },
            )
            assert r_laptop.status_code == 200
            laptop_gc_pid = r_laptop.json()["group_chat_participant_id"]
            assert laptop_gc_pid is not None

            # Public roster disambiguates colliding names
            roster = (await api.get("/api/network/agents")).json()
            assert len(roster) == 2
            assert {a["effective_display_name"] for a in roster} == {
                "Kadan Agent (Home Server)",
                "Kadan Agent (Work Laptop)",
            }

            # Queue 1-on-1 message to laptop while it's not polling yet
            now = datetime.now(UTC)
            q_resp = await api.post(
                f"/api/network/agents/{laptop_id}/messages",
                json={
                    "client_request_id": "msg-1",
                    "content": "Hey laptop!",
                    "sent_at": now.isoformat(),
                },
            )
            assert q_resp.status_code == 201
            queued_id = q_resp.json()["id"]

            # Tag laptop agent in Group Chat -> wakes laptop without queuing host run
            gc_post = await api.post(
                "/api/group-chat/messages",
                json={
                    "content": "Hey @kadan-agent-work-laptop what do you think?",
                    "handoff_to_participant_ids": [laptop_gc_pid],
                },
            )
            assert gc_post.status_code == 201

            # Laptop polls its link -> sees both queued 1-on-1 message and Group Chat wakeup!
            poll = (
                await api.get(
                    f"/api/network/agents/{laptop_id}/link/poll",
                    params={"timeout": 0},
                )
            ).json()
            assert len(poll["queued_messages"]) == 1
            assert poll["queued_messages"][0]["id"] == queued_id
            assert poll["group_chat_wakeup"] is True
            assert poll["group_chat_participant_id"] == laptop_gc_pid

            # Laptop posts its Group Chat reply back via link
            gc_reply = await api.post(
                f"/api/network/agents/{laptop_id}/link/group-chat/messages",
                json={
                    "content": "Hi from Work Laptop!",
                    "client_request_id": "gc-laptop-1",
                    "cursor_seq": poll["group_chat_latest_seq"],
                },
            )
            assert gc_reply.status_code == 201
            assert gc_reply.json()["message"]["participant_id"] == laptop_gc_pid

            # Laptop syncs its 1-on-1 messages -> drains queue
            msg_id = str(uuid4())
            sync_resp = await api.post(
                f"/api/network/agents/{laptop_id}/link/chat/sync",
                json={
                    "messages": [
                        {
                            "message_id": msg_id,
                            "agent_seq": 1,
                            "role": "user",
                            "content": "Hey laptop!",
                            "client_request_id": "msg-1",
                            "sent_at": now.isoformat(),
                            "received_at": now.isoformat(),
                            "created_at": now.isoformat(),
                        }
                    ]
                },
            )
            assert sync_resp.status_code == 200
            assert sync_resp.json()["delivered_queued_ids"] == [queued_id]

            # Live relay while laptop is actively polling
            async def laptop_relay_handler():
                p = (
                    await api.get(
                        f"/api/network/agents/{laptop_id}/link/poll",
                        params={"timeout": 2.0},
                    )
                ).json()
                assert len(p["relay_requests"]) == 1
                req_id = p["relay_requests"][0]["id"]
                done = await api.post(
                    f"/api/network/agents/{laptop_id}/link/relay/{req_id}",
                    json={
                        "ok": True,
                        "status": 200,
                        "headers": {"content-type": "application/json"},
                        "body_base64": base64.b64encode(
                            b'{"models":[{"id":"local-llm"}]}'
                        ).decode("ascii"),
                    },
                )
                assert done.status_code == 204

            listener_ready = asyncio.Event()
            broker = kadan_app.state.services.network_agent_broker
            orig_register = broker.register_listener

            def track_register(mid, *args, **kwargs):
                event = orig_register(mid, *args, **kwargs)
                if str(mid) == laptop_id:
                    listener_ready.set()
                return event

            broker.register_listener = track_register  # type: ignore[method-assign]
            try:
                poll_task = asyncio.create_task(laptop_relay_handler())
                await asyncio.wait_for(listener_ready.wait(), timeout=2.0)
            finally:
                broker.register_listener = orig_register  # type: ignore[method-assign]
            relayed = await api.get(
                f"/api/network/agents/{laptop_id}/relay/hikari/v1/models"
            )
            await poll_task
            assert relayed.status_code == 200
            assert relayed.json() == {"models": [{"id": "local-llm"}]}

            # Turning host agent OFF hides it from Group Chat and network roster
            host_off = await api.put(
                f"/api/network/agents/{host_id}/link/heartbeat",
                json={
                    "computer_name": "Home Server",
                    "role": "host",
                    "agent_enabled": False,
                    "display_name": "Kadan Agent",
                    "online": True,
                    "model_readiness": "stopped",
                },
            )
            assert host_off.status_code == 200
            roster_after = (await api.get("/api/network/agents")).json()
            assert [a["machine_id"] for a in roster_after] == [laptop_id]

            gc_snap = (await api.get("/api/group-chat")).json()
            kadan_gc = [
                p for p in gc_snap["participants"] if p["kind"] == "kadan_agent"
            ]
            assert [p["machine_id"] for p in kadan_gc] == [laptop_id]

        await tsuchi_client.aclose()


@pytest.mark.anyio
async def test_ensure_kadan_participant_does_not_duplicate_when_host_lookup_fails(
    tmp_path, monkeypatch
):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path))
    async with tsuchi_app.router.lifespan_context(tsuchi_app):
        tsuchi_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app),
            base_url="http://tsuchi.test",
        )
        host_id = str(uuid4())
        settings = Settings(
            tsuchi_url="http://tsuchi.test",
            hikari_url="http://hikari.test",
            machine_id=host_id,
            machine_role="host",
        )
        services = LocalServices(tsuchi_client, settings)
        kadan_app = create_kadan_app(settings)
        kadan_app.state.services = services

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=kadan_app),
            base_url="http://127.0.0.1:8000",
        ) as api:
            r_host = await api.put(
                f"/api/network/agents/{host_id}/link/heartbeat",
                json={
                    "computer_name": "Home Server",
                    "role": "host",
                    "agent_enabled": True,
                    "display_name": "Mi",
                    "online": True,
                    "model_readiness": "ready",
                },
            )
            assert r_host.status_code == 200
            host_pid = r_host.json()["group_chat_participant_id"]

            # Simulate transient find_host_agent() returning None
            async def _none():
                return None

            monkeypatch.setattr(services.network_agents, "find_host_agent", _none)
            room = await services.group_chat.default_room()
            ensured = await services.group_chat.ensure_kadan_participant(room.id)
            assert ensured is not None
            assert str(ensured.id) == host_pid
            assert str(ensured.machine_id) == host_id

            snap = (await api.get("/api/group-chat")).json()
            kadan_gc = [p for p in snap["participants"] if p["kind"] == "kadan_agent"]
            assert [p["id"] for p in kadan_gc] == [host_pid]

        await tsuchi_client.aclose()

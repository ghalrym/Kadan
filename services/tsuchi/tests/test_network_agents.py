import base64
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi.testclient import TestClient
from tsuchi.config import Settings
from tsuchi.main import create_app
from tsuchi.models import DEFAULT_GROUP_CHAT_ROOM_ID


def _make_app(tmp_path):
    return create_app(Settings(data_dir=tmp_path))


def test_network_agent_registration_toggle_and_group_chat_participants(tmp_path):
    with TestClient(_make_app(tmp_path)) as client:
        host_id = str(uuid4())
        laptop_id = str(uuid4())

        # Seed legacy host Kadan agent participant before host registers its machine_id
        room_resp = client.get("/api/group-chat/rooms/default")
        assert room_resp.status_code == 200
        legacy_resp = client.post(
            f"/api/group-chat/rooms/{DEFAULT_GROUP_CHAT_ROOM_ID}/participants",
            json={
                "display_name": "Kadan Agent",
                "kind": "kadan_agent",
                "agent_key": "kadan",
            },
        )
        assert legacy_resp.status_code == 201
        legacy_participant_id = legacy_resp.json()["id"]

        # Register host network agent -> reclaims legacy Group Chat participant
        host_resp = client.put(
            f"/api/network-agents/{host_id}",
            json={
                "computer_name": "Home Server",
                "role": "host",
                "agent_enabled": True,
                "display_name": "Kadan Agent",
                "online": True,
                "model_readiness": "ready",
            },
        )
        assert host_resp.status_code == 200
        host = host_resp.json()
        assert host["group_chat_participant_id"] == legacy_participant_id
        assert host["online"] is True
        assert host["agent_enabled"] is True

        # Register laptop with colliding display name -> gets separate Group Chat participant & unique handle
        laptop_resp = client.put(
            f"/api/network-agents/{laptop_id}",
            json={
                "computer_name": "Work Laptop",
                "role": "remote",
                "agent_enabled": True,
                "display_name": "Kadan Agent",
                "online": True,
                "model_readiness": "ready",
            },
        )
        assert laptop_resp.status_code == 200
        laptop = laptop_resp.json()
        assert laptop["group_chat_participant_id"] is not None
        assert laptop["group_chat_participant_id"] != legacy_participant_id

        participants = client.get(
            f"/api/group-chat/rooms/{DEFAULT_GROUP_CHAT_ROOM_ID}/participants"
        ).json()
        kadan_participants = [p for p in participants if p["kind"] == "kadan_agent"]
        assert len(kadan_participants) == 2
        assert len({p["handle"] for p in kadan_participants}) == 2
        assert {p["machine_id"] for p in kadan_participants} == {host_id, laptop_id}

        # Enabled list includes both, host first
        listed = client.get("/api/network-agents").json()
        assert [a["machine_id"] for a in listed] == [host_id, laptop_id]

        # Toggle laptop agent OFF -> hidden from default list and paused in Group Chat
        off_resp = client.put(
            f"/api/network-agents/{laptop_id}",
            json={
                "computer_name": "Work Laptop",
                "role": "remote",
                "agent_enabled": False,
                "display_name": "Kadan Agent",
                "online": True,
                "model_readiness": "stopped",
            },
        )
        assert off_resp.status_code == 200
        assert [a["machine_id"] for a in client.get("/api/network-agents").json()] == [
            host_id
        ]
        assert len(client.get("/api/network-agents?include_disabled=true").json()) == 2

        participants_after = client.get(
            f"/api/group-chat/rooms/{DEFAULT_GROUP_CHAT_ROOM_ID}/participants"
        ).json()
        laptop_p = next(p for p in participants_after if p["machine_id"] == laptop_id)
        assert laptop_p["enabled"] is False

        # Re-enabling brings back the same participant cleanly
        on_resp = client.put(
            f"/api/network-agents/{laptop_id}",
            json={
                "computer_name": "Work Laptop",
                "role": "remote",
                "agent_enabled": True,
                "display_name": "Laptop Buddy",
                "online": True,
                "model_readiness": "ready",
            },
        )
        assert on_resp.status_code == 200
        assert on_resp.json()["group_chat_participant_id"] == laptop_p["id"]
        participants_re = client.get(
            f"/api/group-chat/rooms/{DEFAULT_GROUP_CHAT_ROOM_ID}/participants"
        ).json()
        laptop_p_re = next(p for p in participants_re if p["machine_id"] == laptop_id)
        assert laptop_p_re["enabled"] is True
        assert laptop_p_re["display_name"] == "Laptop Buddy"


def test_network_agent_arrival_order_sync_and_offline_queue(tmp_path):
    with TestClient(_make_app(tmp_path)) as client:
        laptop_id = str(uuid4())
        client.put(
            f"/api/network-agents/{laptop_id}",
            json={
                "computer_name": "Work Laptop",
                "role": "remote",
                "agent_enabled": True,
                "display_name": "Laptop Agent",
                "online": False,
            },
        )

        noon = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
        one_pm = noon + timedelta(hours=1)
        one_oh_five = noon + timedelta(hours=1, minutes=5)

        # Message A is queued on the server at noon while laptop is offline
        q_resp = client.post(
            f"/api/network-agents/{laptop_id}/queue",
            json={
                "client_request_id": "req-a",
                "content": "Message A sent at noon",
                "sent_at": noon.isoformat(),
            },
        )
        assert q_resp.status_code == 201
        queued_a = q_resp.json()
        assert queued_a["status"] == "queued"

        # Idempotent replay returns same record; mismatch returns 409
        assert (
            client.post(
                f"/api/network-agents/{laptop_id}/queue",
                json={
                    "client_request_id": "req-a",
                    "content": "Message A sent at noon",
                    "sent_at": noon.isoformat(),
                },
            ).json()["id"]
            == queued_a["id"]
        )
        assert (
            client.post(
                f"/api/network-agents/{laptop_id}/queue",
                json={
                    "client_request_id": "req-a",
                    "content": "Different content",
                },
            ).status_code
            == 409
        )

        # Message B was sent locally on laptop at 1pm (received first -> agent_seq=1),
        # then laptop reconnected at 1:05pm and received queued Message A (agent_seq=2).
        msg_b_id = str(uuid4())
        msg_a_id = str(uuid4())
        sync_resp = client.post(
            f"/api/network-agents/{laptop_id}/chat/sync",
            json={
                "messages": [
                    {
                        "message_id": msg_b_id,
                        "agent_seq": 1,
                        "role": "user",
                        "content": "Message B received first",
                        "sent_at": one_pm.isoformat(),
                        "received_at": one_pm.isoformat(),
                        "created_at": one_pm.isoformat(),
                    },
                    {
                        "message_id": msg_a_id,
                        "agent_seq": 2,
                        "role": "user",
                        "content": "Message A sent at noon",
                        "client_request_id": "req-a",
                        "sent_at": noon.isoformat(),
                        "received_at": one_oh_five.isoformat(),
                        "created_at": one_oh_five.isoformat(),
                    },
                ]
            },
        )
        assert sync_resp.status_code == 200
        result = sync_resp.json()
        assert result["synced"] == 2
        assert result["last_agent_seq"] == 2
        assert result["delivered_queued_ids"] == [queued_a["id"]]

        # Verify arrival order (B before A) and that queue drained
        chat = client.get(f"/api/network-agents/{laptop_id}/chat").json()
        assert [m["message_id"] for m in chat["messages"]] == [msg_b_id, msg_a_id]
        assert chat["messages"][1]["sent_at"].startswith("2026-12-04T12:00:00")
        assert chat["queued_messages"] == []

        # Sequence conflict with a different message_id is rejected
        conflict = client.post(
            f"/api/network-agents/{laptop_id}/chat/sync",
            json={
                "messages": [
                    {
                        "message_id": str(uuid4()),
                        "agent_seq": 1,
                        "role": "user",
                        "content": "Conflicting seq",
                        "received_at": one_oh_five.isoformat(),
                        "created_at": one_oh_five.isoformat(),
                    }
                ]
            },
        )
        assert conflict.status_code == 409


def test_network_agent_pet_cache_and_disabled_queue_rejection(tmp_path):
    with TestClient(_make_app(tmp_path)) as client:
        machine_id = str(uuid4())
        client.put(
            f"/api/network-agents/{machine_id}",
            json={
                "computer_name": "Studio",
                "role": "remote",
                "agent_enabled": False,
                "display_name": "Studio Agent",
                "online": True,
            },
        )

        # Disabled agent rejects queued messages
        assert (
            client.post(
                f"/api/network-agents/{machine_id}/queue",
                json={"client_request_id": "r1", "content": "hello"},
            ).status_code
            == 409
        )

        # Upload and retrieve cached pet + sprite PNG
        fake_png = b"\x89PNG\r\n\x1a\nfake"
        put_pet = client.put(
            f"/api/network-agents/{machine_id}/pet",
            json={
                "pet_hash": "abc12345def67890",
                "manifest": {"name": "Mochi", "version": 3},
                "sprite_png_base64": base64.b64encode(fake_png).decode("ascii"),
            },
        )
        assert put_pet.status_code == 200
        assert put_pet.json()["has_sprite"] is True

        get_pet = client.get(f"/api/network-agents/{machine_id}/pet")
        assert get_pet.status_code == 200
        assert get_pet.json()["manifest"]["name"] == "Mochi"

        sprite_resp = client.get(f"/api/network-agents/{machine_id}/pet/sprite.png")
        assert sprite_resp.status_code == 200
        assert sprite_resp.content == fake_png
        assert sprite_resp.headers["content-type"] == "image/png"


def test_work_machine_offline_and_delete_cascade_to_network_agent(tmp_path):
    with TestClient(_make_app(tmp_path)) as client:
        machine_id = str(uuid4())
        reg = client.post(
            "/api/work/machines",
            json={
                "id": machine_id,
                "display_name": "Garage PC",
                "role": "remote",
                "os": "linux",
                "hostname": "garage-pc",
                "app_version": "1.0.0",
            },
        )
        assert reg.status_code == 200

        client.put(
            f"/api/network-agents/{machine_id}",
            json={
                "computer_name": "Garage PC",
                "role": "remote",
                "agent_enabled": True,
                "display_name": "Garage Agent",
                "online": True,
            },
        )

        # Mark work machine offline -> network agent also marked offline
        assert (
            client.post(f"/api/work/machines/{machine_id}/offline").status_code == 200
        )
        assert client.get(f"/api/network-agents/{machine_id}").json()["online"] is False

        # Delete work machine -> deletes network agent and disables Group Chat participant
        assert client.delete(f"/api/work/machines/{machine_id}").status_code == 204
        assert client.get(f"/api/network-agents/{machine_id}").status_code == 404
        participants = client.get(
            f"/api/group-chat/rooms/{DEFAULT_GROUP_CHAT_ROOM_ID}/participants"
        ).json()
        garage_p = next(p for p in participants if p["machine_id"] == machine_id)
        assert garage_p["enabled"] is False

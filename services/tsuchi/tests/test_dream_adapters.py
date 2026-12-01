"""Unit tests for Dreaming v2 three-domain adapters and staging storage in Tsuchi."""

from __future__ import annotations

import json
import zipfile
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from tsuchi.config import Settings
from tsuchi.main import create_app
from tsuchi.models import (
    DEFAULT_ADAPTER_SNAPSHOT_RETENTION,
    ExportManifest,
)


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as test_client:
        yield test_client, tmp_path


def _create_agent(test_client: TestClient, key: str = "kadan") -> None:
    res = test_client.post("/api/agents", json={"key": key, "name": "Kadan"})
    assert res.status_code == 201


def test_three_domain_promotion_and_cognitive_cascade(client):
    test_client, _ = client
    _create_agent(test_client)

    # 1. Create and promote cognitive v1 -> cascades rebuild flags to chat & harness
    cog1 = test_client.post(
        "/api/agents/kadan/dream-adapters",
        json={
            "domain": "cognitive",
            "adapter_kind": "lora",
            "base_model_id": "inkling-2-mini-iq4-nl",
            "weight_variant": "base",
            "quant": "iq4-nl",
            "rank": 16,
            "dataset_fingerprint": "fp-cog-1",
            "judge_gate_passed": True,
            "judge_metrics_json": {"pass_rate": 0.96, "thinking_tokens_delta": -0.38},
            "asset_path": "/adapters/cog-1.kadp",
            "promote": True,
        },
    )
    assert cog1.status_code == 201
    cog1_data = cog1.json()
    assert cog1_data["active"] is True
    assert cog1_data["promoted_at"] is not None

    settings = test_client.get("/api/agents/kadan/dream-settings").json()
    assert settings["needs_cognitive_adapter_rebuild"] is False
    assert settings["needs_chat_adapter_rebuild"] is True
    assert settings["needs_harness_adapter_rebuild"] is True

    # 2. Promote chat bundle stacked on cog1 -> clears chat rebuild flag only
    chat1 = test_client.post(
        "/api/agents/kadan/dream-adapters",
        json={
            "domain": "chat",
            "adapter_kind": "bundle",
            "base_model_id": "inkling-2-mini-abliterated-iq4-nl",
            "weight_variant": "abliterated",
            "quant": "iq4-nl",
            "rank": 8,
            "hidden_dim": 128,
            "parent_cognitive_adapter_id": cog1_data["id"],
            "dataset_fingerprint": "fp-chat-1",
            "asset_path": "/adapters/chat-1.kadp",
            "promote": False,
        },
    )
    assert chat1.status_code == 201
    assert chat1.json()["active"] is False

    promoted_chat = test_client.post(
        f"/api/agents/kadan/dream-adapters/{chat1.json()['id']}/promote",
        json={"judge_gate_passed": True, "judge_metrics_json": {"pass_rate": 0.94}},
    )
    assert promoted_chat.status_code == 200
    assert promoted_chat.json()["active"] is True

    settings = test_client.get("/api/agents/kadan/dream-settings").json()
    assert settings["needs_chat_adapter_rebuild"] is False
    assert settings["needs_harness_adapter_rebuild"] is True

    # 3. Promote harness bundle -> clears harness rebuild flag
    har1 = test_client.post(
        "/api/agents/kadan/dream-adapters",
        json={
            "domain": "harness",
            "adapter_kind": "bundle",
            "base_model_id": "inkling-2-mini-iq4-nl",
            "weight_variant": "base",
            "quant": "iq4-nl",
            "rank": 8,
            "hidden_dim": 256,
            "parent_cognitive_adapter_id": cog1_data["id"],
            "dataset_fingerprint": "fp-har-1",
            "asset_path": "/adapters/har-1.kadp",
            "promote": True,
        },
    )
    assert har1.status_code == 201
    settings = test_client.get("/api/agents/kadan/dream-settings").json()
    assert settings["needs_harness_adapter_rebuild"] is False

    listed = test_client.get("/api/agents/kadan/dream-adapters").json()
    assert listed["active_by_domain"]["cognitive"]["id"] == cog1_data["id"]
    assert listed["active_by_domain"]["chat"]["id"] == chat1.json()["id"]
    assert listed["active_by_domain"]["harness"]["id"] == har1.json()["id"]


def test_domain_validation_rules(client):
    test_client, _ = client
    _create_agent(test_client)

    # Cognitive cannot use residual FFN or abliterated
    bad_cog = test_client.post(
        "/api/agents/kadan/dream-adapters",
        json={
            "domain": "cognitive",
            "adapter_kind": "bundle",
            "base_model_id": "inkling-2-mini-iq4-nl",
            "weight_variant": "base",
            "rank": 16,
            "hidden_dim": 128,
            "dataset_fingerprint": "fp",
            "asset_path": "/tmp/bad.kadp",
        },
    )
    assert bad_cog.status_code == 422

    # Harness cannot use abliterated
    bad_har = test_client.post(
        "/api/agents/kadan/dream-adapters",
        json={
            "domain": "harness",
            "adapter_kind": "bundle",
            "base_model_id": "inkling-2-mini-abliterated-iq4-nl",
            "weight_variant": "abliterated",
            "rank": 8,
            "hidden_dim": 128,
            "dataset_fingerprint": "fp",
            "asset_path": "/tmp/bad.kadp",
        },
    )
    assert bad_har.status_code == 422


def test_rolling_snapshot_retention_and_rollback(client):
    test_client, _ = client
    _create_agent(test_client)

    created_ids = []
    for idx in range(DEFAULT_ADAPTER_SNAPSHOT_RETENTION + 3):
        res = test_client.post(
            "/api/agents/kadan/dream-adapters",
            json={
                "domain": "chat",
                "adapter_kind": "bundle",
                "base_model_id": "inkling-2-mini-abliterated-iq4-nl",
                "weight_variant": "abliterated",
                "rank": 8,
                "hidden_dim": 128,
                "dataset_fingerprint": f"fp-{idx}",
                "asset_path": f"/adapters/chat-{idx}.kadp",
                "promote": True,
            },
        )
        assert res.status_code == 201
        created_ids.append(res.json()["id"])

    listed = test_client.get("/api/agents/kadan/dream-adapters?domain=chat").json()
    assert len(listed["items"]) == DEFAULT_ADAPTER_SNAPSHOT_RETENTION
    assert listed["active_by_domain"]["chat"]["id"] == created_ids[-1]

    # Rollback to previous promoted snapshot
    rb = test_client.post(
        "/api/agents/kadan/dream-adapters/rollback",
        json={"domain": "chat"},
    )
    assert rb.status_code == 200
    rb_data = rb.json()
    assert rb_data["previous_active_id"] == created_ids[-1]
    assert rb_data["active_adapter"]["id"] == created_ids[-2]
    assert rb_data["cascaded_rebuild_domains"] == []


def test_piecemeal_staging_and_independent_reset(client):
    test_client, _ = client
    _create_agent(test_client)

    # Persist multi-night staging progress without affecting active daytime adapters
    stage_put = test_client.put(
        "/api/agents/kadan/dream-adapters/staging/chat",
        json={
            "adapter_kind": "bundle",
            "base_model_id": "inkling-2-mini-abliterated-iq4-nl",
            "weight_variant": "abliterated",
            "quant": "iq4-nl",
            "rank": 8,
            "hidden_dim": 128,
            "staging_checkpoint_path": "/staging/chat.ktrn",
            "staging_adapter_path": "/staging/chat.kadp",
            "completed_steps": 35,
            "total_steps": 100,
            "dataset_fingerprint": "fp-stage-1",
            "status": "paused",
            "mean_loss": 0.42,
        },
    )
    assert stage_put.status_code == 200
    assert stage_put.json()["completed_steps"] == 35

    # Active chat adapter is still None (staging never leaks into daytime inference!)
    listed = test_client.get("/api/agents/kadan/dream-adapters").json()
    assert listed["active_by_domain"]["chat"] is None
    assert listed["staging_by_domain"]["chat"]["completed_steps"] == 35

    # Promote a cognitive & chat adapter, then reset chat only -> cognitive untouched!
    cog = test_client.post(
        "/api/agents/kadan/dream-adapters",
        json={
            "domain": "cognitive",
            "adapter_kind": "lora",
            "base_model_id": "inkling-2-mini-iq4-nl",
            "weight_variant": "base",
            "rank": 16,
            "dataset_fingerprint": "fp-cog",
            "asset_path": "/adapters/cog.kadp",
            "promote": True,
        },
    ).json()
    test_client.post(
        "/api/agents/kadan/dream-adapters",
        json={
            "domain": "chat",
            "adapter_kind": "bundle",
            "base_model_id": "inkling-2-mini-abliterated-iq4-nl",
            "weight_variant": "abliterated",
            "rank": 8,
            "hidden_dim": 128,
            "dataset_fingerprint": "fp-chat",
            "asset_path": "/adapters/chat.kadp",
            "promote": True,
        },
    )
    # Re-create chat staging to verify reset clears staging too
    test_client.put(
        "/api/agents/kadan/dream-adapters/staging/chat",
        json={
            "adapter_kind": "bundle",
            "base_model_id": "inkling-2-mini-abliterated-iq4-nl",
            "weight_variant": "abliterated",
            "rank": 8,
            "hidden_dim": 128,
            "staging_checkpoint_path": "/staging/chat2.ktrn",
            "staging_adapter_path": "/staging/chat2.kadp",
            "completed_steps": 12,
            "total_steps": 50,
            "dataset_fingerprint": "fp-stage-2",
            "status": "paused",
        },
    )

    reset_chat = test_client.post(
        "/api/agents/kadan/dream-adapters/reset",
        json={"scope": "chat"},
    )
    assert reset_chat.status_code == 200
    assert reset_chat.json()["cleared_domains"] == ["chat"]
    assert reset_chat.json()["deleted_adapter_count"] == 1
    assert reset_chat.json()["cleared_staging_count"] == 1

    after = test_client.get("/api/agents/kadan/dream-adapters").json()
    assert after["active_by_domain"]["chat"] is None
    assert after["staging_by_domain"]["chat"] is None
    assert after["active_by_domain"]["cognitive"]["id"] == cog["id"]


def test_forget_and_persona_update_never_touch_cognitive_and_export_works(client):
    test_client, tmp_path = client
    _create_agent(test_client)

    # Clear rebuild flags
    settings = test_client.get("/api/agents/kadan/dream-settings").json()
    test_client.put(
        "/api/agents/kadan/dream-settings",
        json={
            "deep_dreaming_enabled": True,
            "only_when_idle_and_plugged_in": True,
            "needs_cognitive_adapter_rebuild": False,
            "needs_chat_adapter_rebuild": False,
            "needs_harness_adapter_rebuild": False,
            "expected_version": settings["version"],
        },
    )

    # Add a chat dataset item referencing a memory and purge it (Forget)
    mem_id = str(uuid4())
    ds_res = test_client.post(
        "/api/agents/kadan/dream-dataset",
        json={
            "domain": "chat",
            "category": "conversation_variation",
            "messages_json": json.dumps(
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "yo"},
                ]
            ),
            "weight_variant": "abliterated",
            "prompt_origin": "chat",
            "source_memory_ids": [mem_id],
        },
    )
    assert ds_res.status_code == 201
    purge = test_client.post(
        "/api/agents/kadan/dream-dataset/purge",
        json={"memory_ids": [mem_id]},
    )
    assert purge.status_code == 200
    assert purge.json()["rebuilt_domains"] == ["chat"]

    settings = test_client.get("/api/agents/kadan/dream-settings").json()
    assert settings["deep_dreaming_enabled"] is True
    assert settings["only_when_idle_and_plugged_in"] is True
    assert settings["needs_chat_adapter_rebuild"] is True
    assert settings["needs_cognitive_adapter_rebuild"] is False
    assert settings["needs_harness_adapter_rebuild"] is False

    # Clear chat rebuild flag, edit the persona, and verify only chat is flagged
    cleared = test_client.put(
        "/api/agents/kadan/dream-settings",
        json={
            "needs_chat_adapter_rebuild": False,
            "expected_version": settings["version"],
        },
    )
    assert cleared.status_code == 200
    persona_save1 = test_client.put(
        "/api/agents/kadan/persona",
        json={"title": "Kadan", "markdown": "Be helpful.", "expected_version": None},
    )
    assert persona_save1.status_code == 200
    persona_save2 = test_client.put(
        "/api/agents/kadan/persona",
        json={
            "title": "Kadan",
            "markdown": "Be concise and warm.",
            "expected_version": 1,
        },
    )
    assert persona_save2.status_code == 200
    settings_after_persona = test_client.get("/api/agents/kadan/dream-settings").json()
    assert settings_after_persona["needs_chat_adapter_rebuild"] is True
    assert settings_after_persona["needs_cognitive_adapter_rebuild"] is False
    assert settings_after_persona["needs_harness_adapter_rebuild"] is False

    # Create an adapter and verify it appears in ExportManifest zip
    test_client.post(
        "/api/agents/kadan/dream-adapters",
        json={
            "domain": "cognitive",
            "adapter_kind": "lora",
            "base_model_id": "inkling-2-mini-iq4-nl",
            "weight_variant": "base",
            "rank": 16,
            "dataset_fingerprint": "fp-export",
            "asset_path": "/adapters/cog-export.kadp",
            "promote": True,
        },
    )
    export_res = test_client.get("/api/agents/kadan/export")
    assert export_res.status_code == 200
    zip_path = tmp_path / "export.zip"
    zip_path.write_bytes(export_res.content)
    with zipfile.ZipFile(zip_path) as archive:
        manifest = ExportManifest.model_validate_json(archive.read("manifest.json"))
    assert len(manifest.agent_lora_adapters) == 1
    assert manifest.agent_lora_adapters[0].domain == "cognitive"

    # Deleting the agent cleans up adapters cleanly
    del_res = test_client.delete("/api/agents/kadan")
    assert del_res.status_code == 204

"""Unit tests for Hikari adapter routing, staged training jobs, and hardware suitability."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from api.routes.v1 import adapters as adapters_route
from api.routes.v1.chat.completions import CompletionRequest
from api.routes.v1.decisions import DecisionRequest
from api.server import app
from api.services.adapter_training import (
    adapter_training,
    evaluate_deep_dreaming_suitability,
)

GIB = 1024 * 1024 * 1024


class AdapterSuitabilityAndRoutingTests(unittest.TestCase):
    def tearDown(self):
        adapter_training.reset_for_tests()

    def test_hardware_suitability_tiers_and_plain_language(self):
        # 24 GiB GPU -> full d_ff=256 tier
        high = evaluate_deep_dreaming_suitability(
            available_vram_bytes=24 * GIB,
            base_model_vram_bytes=11 * GIB,
        )
        assert high.deep_dreaming_supported is True
        assert high.recommended_residual_ffn_dim == 256
        assert high.recommended_cognitive_rank == 32
        assert high.recommended_domain_rank == 16
        for jargon in ("CUDA", "VRAM", "LoRA", "FFN"):
            assert jargon not in high.plain_language_summary

        # 16 GiB GPU -> compact d_ff=128 tier
        compact = evaluate_deep_dreaming_suitability(
            available_vram_bytes=16 * GIB,
            base_model_vram_bytes=13 * GIB,
        )
        assert compact.deep_dreaming_supported is True
        assert compact.recommended_residual_ffn_dim == 128
        assert compact.recommended_cognitive_rank == 16
        assert compact.recommended_domain_rank == 8

        # Tight 8 GiB GPU -> unsupported, recommends Light Dreaming cleanly
        tight = evaluate_deep_dreaming_suitability(
            available_vram_bytes=8 * GIB,
            base_model_vram_bytes=int(7.6 * GIB),
        )
        assert tight.deep_dreaming_supported is False
        assert tight.recommended_residual_ffn_dim == 0
        assert "Light Dreaming" in tight.plain_language_summary

        # CPU-only / no GPU -> unsupported, no raw CUDA errors
        none_gpu = evaluate_deep_dreaming_suitability(available_vram_bytes=None)
        assert none_gpu.deep_dreaming_supported is False
        assert "CUDA" not in none_gpu.plain_language_summary

    def test_completion_and_decision_adapter_routing_rules(self):
        # 1. Web search mode strictly strips adapters and forces adapter_slot="off"
        web_req = CompletionRequest(
            messages=[{"role": "user", "content": "search docs"}],
            weight_variant="base",
            task_class="harness",
            adapter_slot="active",
            cognitive_adapter_id="cog-1",
            domain_adapter_id="har-1",
            domain_adapter_domain="harness",
            web_search_mode=True,
        )
        assert web_req.adapter_slot == "off"
        assert web_req.cognitive_adapter_id is None
        assert web_req.domain_adapter_id is None

        # 2. Web search on abliterated is rejected
        with self.assertRaises(ValueError):
            CompletionRequest(
                messages=[{"role": "user", "content": "search"}],
                weight_variant="abliterated",
                task_class="web_search",
            )

        # 3. Harness adapter on abliterated is rejected
        with self.assertRaises(ValueError):
            CompletionRequest(
                messages=[{"role": "user", "content": "code"}],
                weight_variant="abliterated",
                task_class="harness",
                domain_adapter_id="har-1",
                domain_adapter_domain="harness",
            )

        # 4. Judge evaluation supports candidate slot and trusted off slot on Decisions
        judge_cand = DecisionRequest(
            state="Check answer quality.",
            questions=[{"key": "ok", "instructions": "Valid?", "type": "Noul"}],
            weight_variant="base",
            task_class="judge_eval",
            adapter_slot="candidate",
            cognitive_adapter_id="cog-cand",
        )
        assert judge_cand.adapter_slot == "candidate"
        assert judge_cand.cognitive_adapter_id == "cog-cand"

        judge_old = DecisionRequest(
            state="Check answer quality.",
            questions=[{"key": "ok", "instructions": "Valid?", "type": "Noul"}],
            weight_variant="base",
            task_class="judge_eval",
            adapter_slot="off",
            cognitive_adapter_id="cog-cand",
        )
        assert judge_old.adapter_slot == "off"
        assert judge_old.cognitive_adapter_id is None

    def test_adapter_suitability_and_training_routes(self):
        fake_worker = SimpleNamespace(
            memory=SimpleNamespace(capacity=[32 * GIB, 24 * GIB]),
            machines={},
            models=SimpleNamespace(selected_model_id="inkling-2-mini-iq4-nl"),
        )
        with (
            patch.object(
                adapters_route,
                "detect_hardware_suitability",
                wraps=adapters_route.detect_hardware_suitability,
            ),
            patch("api.services.adapter_training.inference.worker", fake_worker),
        ):
            client = TestClient(app)
            suit = client.get("/v1/adapters/suitability")
            assert suit.status_code == 200
            data = suit.json()
            assert data["deep_dreaming_supported"] is True
            assert data["recommended_residual_ffn_dim"] == 256

    def test_qwen4_active_disables_suitability_and_rejects_training(self):
        fake_worker = SimpleNamespace(
            memory=SimpleNamespace(capacity=[64 * GIB, 24 * GIB]),
            machines={},
            models=SimpleNamespace(selected_model_id="qwen4-35b-q4-engram-q8"),
        )
        with patch("api.services.adapter_training.inference.worker", fake_worker):
            client = TestClient(app)
            suit = client.get("/v1/adapters/suitability")
            assert suit.status_code == 200
            data = suit.json()
            assert data["deep_dreaming_supported"] is False
            assert "Inkling 2 Mini" in data["plain_language_summary"]

            resp = client.post(
                "/v1/adapters/train",
                json={
                    "domain": "cognitive",
                    "adapter_kind": "lora",
                    "adapter_id": "cog-1",
                    "examples": [{"tokens": [1, 2, 3], "assistant_mask": [0, 1, 1]}],
                },
            )
            assert resp.status_code == 422
            assert "Inkling 2 Mini" in resp.json()["detail"]


class AdapterTrainingJobLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        adapter_training.reset_for_tests()

    async def test_single_adapter_training_start_conflict_and_cancel(self):
        gate = asyncio.Event()

        async def _fake_run():
            await gate.wait()
            return {
                "status": "paused",
                "step": 25,
                "max_steps": 100,
                "steps_completed_in_slice": 25,
                "mean_loss": 0.35,
                "vram_required_bytes": 420_000_000,
            }

        task = asyncio.create_task(_fake_run())
        with (
            patch(
                "api.services.adapter_training.inference._submit",
                new=AsyncMock(return_value=("job12345", task)),
            ),
            patch(
                "api.services.adapter_training.inference.cancel",
                new=AsyncMock(),
            ) as mock_cancel,
        ):
            payload = adapters_route.TrainAdapterTask(
                domain="chat",
                adapter_kind="bundle",
                adapter_id="chat-v1",
                lora_rank=8,
                lora_alpha=16.0,
                residual_ffn_dim=128,
                max_steps=100,
                max_steps_this_slice=25,
                staging_checkpoint_path="/tmp/chat.ktrn",
                staging_adapter_path="/tmp/chat.kadp",
                frozen_cognitive_adapter_path="/tmp/cog.kadp",
                examples=[
                    {
                        "tokens": [1, 2, 3, 4],
                        "assistant_mask": [0, 0, 1, 1],
                        "advantage_weight": 1.2,
                    }
                ],
            )
            started = await adapter_training.start_job(payload)
            assert started.job_id == "job12345"
            assert started.status == "running"

            # Concurrent second training job must be rejected (one adapter at a time)
            with self.assertRaises(Exception) as ctx:
                await adapter_training.start_job(payload)
            assert getattr(ctx.exception, "status_code", None) == 409

            # Cancel preempts immediately
            cancelled = await adapter_training.cancel_job("job12345")
            mock_cancel.assert_awaited_once_with("job12345")
            assert cancelled.status == "cancelled"

        gate.set()
        await task

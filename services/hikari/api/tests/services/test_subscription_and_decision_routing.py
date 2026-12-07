"""Unit tests for CPU decision routing and subscription LLM worker mode."""

import os
import tempfile
import unittest
from unittest.mock import AsyncMock

from api.pydantic_models.decisions import NoulQuestion
from api.pydantic_models.inference_task import (
    ChatTask,
    DecisionTask,
    InferenceTask,
)
from api.pydantic_models.model_store import (
    ChatBackendConfig,
    CheckpointStatus,
    ModelStoreStatus,
    SubscriptionConfig,
    SubscriptionHarnessInfo,
    SubscriptionModelInfo,
    SubscriptionWorkerStatus,
)
from api.services.chat_backend import load_chat_backend, save_chat_backend
from api.services.inference import InferenceService
from api.services.memory_scheduler import WorkerSlot
from api.services.worker_hub import Computer, Worker, WorkerHub


def _checkpoint(model_id: str, kind: str, status: str) -> CheckpointStatus:
    return CheckpointStatus(
        id=model_id,
        repo_id="org/repo",
        revision="abc123",
        license="apache-2.0",
        estimated_bytes=1280835840,
        kind=kind,
        display_name=model_id,
        license_url=None,
        license_notice=None,
        inference_available=True,
        status=status,
        downloaded_bytes=1280835840 if status == "complete" else 0,
        total_bytes=1280835840 if status == "complete" else 0,
        error=None,
        context_limit=65536 if kind == "llm" else None,
        architecture_context_limit=None,
    )


def _register_fake_worker(
    hub: WorkerHub,
    kind: str,
    *,
    models: ModelStoreStatus | None = None,
    subscription: SubscriptionWorkerStatus | None = None,
) -> Worker:
    ws = AsyncMock()
    info = {
        "id": "host-1",
        "name": "laptop",
        "ram_free": 8 * 1024**3,
        "physical_ram_free": 8 * 1024**3,
        "devices": [],
    }
    computer = hub.computers.get(info["id"]) or Computer(info)
    hub.computers[computer.id] = computer
    worker = Worker(
        ws,
        {"worker": kind, "instance": f"{kind}-1", "machine": info},
        computer,
    )
    computer.ledger.workers[worker.id] = WorkerSlot(
        name=worker.id,
        kind=kind,
        devices=[],
        host_limit=info["ram_free"],
        budget=[0],
    )
    worker.models = models
    worker.subscription_status = subscription
    worker.ready.set()
    hub.workers[worker.id] = worker
    if hub.primary is None and kind in {"llm", "decision", "tts", "speech", "image"}:
        hub.primary = worker.id
    hub._refresh_models()
    return worker


class SubscriptionAndDecisionRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_model_dir = os.environ.get("HIKARI_MODEL_DIR")
        os.environ["HIKARI_MODEL_DIR"] = self._tmp.name

    def tearDown(self):
        if self._old_model_dir is None:
            os.environ.pop("HIKARI_MODEL_DIR", None)
        else:
            os.environ["HIKARI_MODEL_DIR"] = self._old_model_dir
        self._tmp.cleanup()

    def test_chat_backend_persistence_roundtrip(self):
        self.assertEqual(load_chat_backend().mode, "local")
        cfg = ChatBackendConfig(
            mode="subscription",
            subscription=SubscriptionConfig(
                provider="claude",
                model="claude-sonnet-4-6",
                effort="medium",
            ),
        )
        save_chat_backend(cfg)
        reloaded = load_chat_backend()
        self.assertEqual(reloaded, cfg)

    async def test_subscription_mode_routes_chat_to_shim_and_decisions_to_cpu_worker(
        self,
    ):
        hub = WorkerHub()
        decision_store = ModelStoreStatus(
            models=[_checkpoint("qwen3.5-2b-q4-k-m", "decision", "complete")]
        )
        _register_fake_worker(hub, "decision", models=decision_store)
        sub_status = SubscriptionWorkerStatus(
            connected=True,
            ready=True,
            context_limit=200000,
            harnesses=[
                SubscriptionHarnessInfo(
                    harness_id="claude",
                    display_name="Claude Code",
                    installed=True,
                    ready=True,
                    auth_status="ready",
                    account_label="Claude subscription",
                    models=[
                        SubscriptionModelInfo(
                            id="claude-sonnet-4-6",
                            label="Claude Sonnet 4.6",
                            options={"effort": ["low", "medium", "high"]},
                        )
                    ],
                    default_model="claude-sonnet-4-6",
                    supports_images=True,
                )
            ],
        )
        _register_fake_worker(hub, "subscription_llm", subscription=sub_status)

        await hub.set_chat_backend(
            ChatBackendConfig(
                mode="subscription",
                subscription=SubscriptionConfig(
                    provider="claude", model="claude-sonnet-4-6", effort="medium"
                ),
            )
        )

        chat_task = InferenceTask(
            operation="completion",
            input=ChatTask(messages=[{"role": "user", "content": "hi"}]),
        )
        decision_task = InferenceTask(
            operation="generate",
            input=DecisionTask(
                state="hello",
                questions=[NoulQuestion(type="Noul", key="ok", instructions="Ok?")],
            ),
        )
        self.assertEqual(hub._target_worker(chat_task), "subscription_llm")
        self.assertEqual(hub._target_worker(decision_task), "decision")
        self.assertIsNotNone(hub.models)
        self.assertEqual(hub.models.defaults.decisions, "qwen3.5-2b-q4-k-m")
        self.assertTrue(any(m.id == "qwen3.5-2b-q4-k-m" for m in hub.models.models))
        self.assertIsNotNone(hub.models.subscription_status)
        self.assertTrue(hub.models.subscription_status.ready)
        self.assertEqual(hub.models.subscription_status.provider, "claude")

    def test_local_mode_prefers_resident_gpu_llm_for_decisions_when_complete(self):
        hub = WorkerHub()
        hub.chat_backend = ChatBackendConfig(mode="local")
        llm_store = ModelStoreStatus(
            models=[_checkpoint("inkling-2-mini-iq4-nl", "llm", "complete")]
        )
        decision_store = ModelStoreStatus(
            models=[_checkpoint("qwen3.5-2b-q4-k-m", "decision", "complete")]
        )
        _register_fake_worker(hub, "llm", models=llm_store)
        _register_fake_worker(hub, "decision", models=decision_store)

        decision_task = InferenceTask(
            operation="generate",
            input=DecisionTask(
                state="hello",
                questions=[NoulQuestion(type="Noul", key="ok", instructions="Ok?")],
            ),
        )
        self.assertEqual(hub._target_worker(decision_task), "llm")
        self.assertEqual(hub.models.defaults.decisions, "inkling-2-mini-iq4-nl")

    async def test_language_status_reflects_subscription_readiness(self):
        svc = InferenceService()
        sub_status = SubscriptionWorkerStatus(
            connected=True,
            ready=True,
            context_limit=128000,
            harnesses=[
                SubscriptionHarnessInfo(
                    harness_id="codex",
                    display_name="Codex",
                    installed=True,
                    ready=True,
                    auth_status="ready",
                    default_model="gpt-5.4",
                    supports_images=True,
                )
            ],
        )
        _register_fake_worker(svc.worker, "subscription_llm", subscription=sub_status)
        await svc.worker.set_chat_backend(
            ChatBackendConfig(
                mode="subscription",
                subscription=SubscriptionConfig(provider="codex"),
            )
        )
        status = svc.language_status()
        self.assertEqual(status["state"], "ready")
        self.assertEqual(status["model_id"], "subscription:codex:gpt-5.4")
        self.assertEqual(status["configured_context_limit"], 128000)

"""Model-free unit tests for Dreaming v2 Stage 5 (Warmup-Gated Piecemeal Training),
Stage 6 (Old-Model-as-Judge Rollout Gate with anti-verbosity-bias protection),
adapter routing, and public Kadan Deep Dreaming API routes (#596).
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kadan.api.config import ServiceError
from kadan.api.pydantic_models.dreaming import (
    AgentAdapterResetResult,
    AgentAdapterRollbackResult,
    AgentAdapterStaging,
    AgentAdapterStagingUpsert,
    AgentDreamDatasetItem,
    AgentDreamDatasetPage,
    AgentDreamRun,
    AgentDreamRunPage,
    AgentDreamSettings,
    AgentLoraAdapter,
    AgentLoraAdapterCreate,
    AgentLoraAdapterList,
    DreamDomain,
)
from kadan.api.routes.agents.dreaming import router as dreaming_router
from kadan.runner.agent_inference import AgentInference
from kadan.runner.deep_dreaming import (
    DeepDreamingCoordinator,
    JudgeExamItem,
    build_judge_state_prompt,
    resolve_active_adapter_routing,
    strip_thinking_blocks,
)
from kadan.runner.dreaming import DreamingRunner


class FakeDreamingStore:
    """In-memory Tsuchi Dreaming + Adapter storage double for unit tests."""

    def __init__(self, agent_key: str = "kadan") -> None:
        now = datetime.now(UTC)
        self.agent_key = agent_key
        self.settings = AgentDreamSettings(
            agent_key=agent_key,
            enabled=True,
            sleep_time="23:00",
            wake_time="07:00",
            timezone="UTC",
            web_curiosity_enabled=False,
            deep_dreaming_enabled=True,
            only_when_idle_and_plugged_in=False,
            version=1,
            created_at=now,
            updated_at=now,
        )
        self.runs: dict[UUID, AgentDreamRun] = {}
        self.dataset: list[AgentDreamDatasetItem] = []
        self.adapters: list[AgentLoraAdapter] = []
        self.staging: dict[DreamDomain, AgentAdapterStaging] = {}

    def seed_dataset(
        self,
        domain: DreamDomain,
        count: int,
        *,
        source_harness_id: str | None = None,
    ) -> None:
        now = datetime.now(UTC)
        category = (
            "efficient_reasoning"
            if domain == "cognitive"
            else (
                "conversation_variation" if domain == "chat" else "harness_correction"
            )
        )
        variant = "base" if domain in {"cognitive", "harness"} else "abliterated"
        prompt_origin = (
            "web_curiosity"
            if domain == "cognitive"
            else ("chat" if domain == "chat" else "local_work")
        )
        for idx in range(count):
            self.dataset.append(
                AgentDreamDatasetItem(
                    id=uuid4(),
                    agent_key=self.agent_key,
                    domain=domain,
                    category=category,  # type: ignore[arg-type]
                    messages_json=json.dumps(
                        [
                            {"role": "user", "content": f"Prompt {domain} #{idx}"},
                            {"role": "assistant", "content": f"Answer {domain} #{idx}"},
                        ]
                    ),
                    quality_score=0.92,
                    weight_variant=variant,  # type: ignore[arg-type]
                    source_harness_id=(
                        source_harness_id
                        if source_harness_id is not None
                        else ("inkling" if domain == "harness" else None)
                    ),
                    prompt_origin=prompt_origin,  # type: ignore[arg-type]
                    sample_weight=1.2,
                    created_at=now - timedelta(minutes=idx),
                    active=True,
                )
            )

    async def get_settings(self, key: str) -> AgentDreamSettings:
        assert key == self.agent_key
        return self.settings

    async def update_settings(self, key: str, value) -> AgentDreamSettings:
        assert key == self.agent_key
        updates = value.model_dump(exclude_unset=True)
        updates.pop("expected_version", None)
        updates["version"] = self.settings.version + 1
        updates["updated_at"] = datetime.now(UTC)
        self.settings = self.settings.model_copy(update=updates)
        return self.settings

    async def list_runs(self, key: str, *, status=None, limit=50, cursor=None):
        items = list(self.runs.values())
        if status is not None:
            items = [r for r in items if r.status == status]
        return AgentDreamRunPage(items=items[:limit], total=len(items), has_more=False)

    async def get_run(self, key: str, run_id: UUID) -> AgentDreamRun:
        return self.runs[run_id]

    async def update_run(self, key: str, run_id: UUID, value) -> AgentDreamRun:
        current = self.runs[run_id]
        updates = value.model_dump(exclude_unset=True)
        updates.pop("expected_version", None)
        updates["version"] = current.version + 1
        updates["updated_at"] = datetime.now(UTC)
        if updates.get("status") in {"completed", "paused", "interrupted", "failed"}:
            updates["worker_id"] = None
            updates["runner_id"] = None
            updates["lease_expires_at"] = None
        updated = current.model_copy(update=updates)
        self.runs[run_id] = updated
        return updated

    async def interrupt_run(self, key: str, run_id: UUID, value=None) -> AgentDreamRun:
        current = self.runs[run_id]
        updated = current.model_copy(
            update={
                "status": "interrupted",
                "worker_id": None,
                "runner_id": None,
                "lease_expires_at": None,
                "version": current.version + 1,
                "updated_at": datetime.now(UTC),
            }
        )
        self.runs[run_id] = updated
        return updated

    async def list_dataset(
        self,
        key: str,
        *,
        domain=None,
        category=None,
        active_only=True,
        limit=50,
        cursor=None,
    ) -> AgentDreamDatasetPage:
        counts: dict[DreamDomain, int] = {"cognitive": 0, "chat": 0, "harness": 0}
        for item in self.dataset:
            if not active_only or item.active:
                counts[item.domain] += 1
        filtered = [
            item
            for item in self.dataset
            if (not active_only or item.active)
            and (domain is None or item.domain == domain)
            and (category is None or item.category == category)
        ]
        return AgentDreamDatasetPage(
            items=filtered[:limit],
            total=len(filtered),
            has_more=False,
            counts_by_domain=counts,
        )

    async def create_dataset_item(self, key: str, value):
        now = datetime.now(UTC)
        item = AgentDreamDatasetItem(
            id=value.id or uuid4(),
            agent_key=key,
            domain=value.domain,
            category=value.category,
            messages_json=value.messages_json,
            quality_score=value.quality_score,
            weight_variant=value.weight_variant,
            source_harness_id=value.source_harness_id,
            prompt_origin=value.prompt_origin,
            source_work_thread_id=value.source_work_thread_id,
            source_message_ids=value.source_message_ids,
            source_memory_ids=value.source_memory_ids,
            original_thinking_tokens=value.original_thinking_tokens,
            compressed_thinking_tokens=value.compressed_thinking_tokens,
            sample_weight=value.sample_weight,
            rejected_reasoning=value.rejected_reasoning,
            created_at=now,
            active=value.active,
        )
        self.dataset.append(item)
        return item

    async def list_adapters(
        self, key: str, *, domain=None, active_only=False
    ) -> AgentLoraAdapterList:
        items = [
            a
            for a in self.adapters
            if (domain is None or a.domain == domain) and (not active_only or a.active)
        ]
        active_by_domain = {a.domain: a for a in self.adapters if a.active}
        return AgentLoraAdapterList(
            items=items,
            active_by_domain=active_by_domain,
            staging_by_domain=dict(self.staging),
        )

    async def create_adapter(
        self, key: str, value: AgentLoraAdapterCreate
    ) -> AgentLoraAdapter:
        now = datetime.now(UTC)
        if value.promote:
            self.adapters = [
                a.model_copy(update={"active": False})
                if a.domain == value.domain and a.active
                else a
                for a in self.adapters
            ]
        adapter = AgentLoraAdapter(
            id=value.id or uuid4(),
            agent_key=key,
            domain=value.domain,
            adapter_kind=value.adapter_kind,
            base_model_id=value.base_model_id,
            weight_variant=value.weight_variant,
            quant=value.quant,
            rank=value.rank,
            hidden_dim=value.hidden_dim,
            dataset_fingerprint=value.dataset_fingerprint,
            asset_path=value.asset_path,
            parent_adapter_id=value.parent_adapter_id,
            cognitive_parent_id=value.cognitive_parent_id,
            eval_scores=value.eval_scores,
            active=value.promote,
            promoted_at=now if value.promote else None,
            created_at=now,
        )
        self.adapters.append(adapter)
        if value.promote:
            self.staging.pop(value.domain, None)
            if value.domain == "cognitive":
                self.settings = self.settings.model_copy(
                    update={
                        "needs_cognitive_adapter_rebuild": False,
                        "needs_chat_adapter_rebuild": True,
                        "needs_harness_adapter_rebuild": True,
                    }
                )
            elif value.domain == "chat":
                self.settings = self.settings.model_copy(
                    update={"needs_chat_adapter_rebuild": False}
                )
            else:
                self.settings = self.settings.model_copy(
                    update={"needs_harness_adapter_rebuild": False}
                )
        return adapter

    async def upsert_staging(
        self, key: str, domain: DreamDomain, value: AgentAdapterStagingUpsert
    ) -> AgentAdapterStaging:
        record = AgentAdapterStaging(
            agent_key=key,
            domain=domain,
            adapter_kind=value.adapter_kind,
            base_model_id=value.base_model_id,
            weight_variant=value.weight_variant,
            quant=value.quant,
            rank=value.rank,
            hidden_dim=value.hidden_dim,
            dataset_fingerprint=value.dataset_fingerprint,
            completed_steps=value.completed_steps,
            total_steps=value.total_steps,
            checkpoint_path=value.checkpoint_path,
            staged_adapter_path=value.staged_adapter_path,
            status=value.status,
            last_loss=value.last_loss,
            last_error=value.last_error,
            updated_at=datetime.now(UTC),
        )
        self.staging[domain] = record
        return record

    async def clear_staging(self, key: str, domain: DreamDomain) -> None:
        self.staging.pop(domain, None)

    async def rollback_adapter(
        self, key: str, domain: DreamDomain
    ) -> AgentAdapterRollbackResult:
        domain_promoted = [
            a for a in self.adapters if a.domain == domain and a.promoted_at is not None
        ]
        current = next((a for a in domain_promoted if a.active), None)
        if current is None:
            raise ServiceError("No active adapter to roll back", 404)
        earlier = [a for a in domain_promoted if a.id != current.id]
        target = earlier[-1] if earlier else None
        new_list = []
        for a in self.adapters:
            if a.id == current.id:
                new_list.append(a.model_copy(update={"active": False}))
            elif target is not None and a.id == target.id:
                new_list.append(a.model_copy(update={"active": True}))
            else:
                new_list.append(a)
        self.adapters = new_list
        cleared = domain in self.staging
        self.staging.pop(domain, None)
        return AgentAdapterRollbackResult(
            domain=domain,
            previous_active_id=current.id,
            active_adapter=(
                target.model_copy(update={"active": True}) if target else None
            ),
            staging_cleared=cleared,
        )

    async def reset_adapters(self, key: str, scope="all") -> AgentAdapterResetResult:
        domains: list[DreamDomain] = (
            ["cognitive", "chat", "harness"] if scope == "all" else [scope]
        )
        deactivated = 0
        new_list = []
        for a in self.adapters:
            if a.domain in domains and a.active:
                deactivated += 1
                new_list.append(a.model_copy(update={"active": False}))
            else:
                new_list.append(a)
        self.adapters = new_list
        cleared_staging = 0
        for d in domains:
            if d in self.staging:
                del self.staging[d]
                cleared_staging += 1
        return AgentAdapterResetResult(
            scope=scope,
            cleared_domains=domains,
            deactivated_count=deactivated,
            cleared_staging_count=cleared_staging,
        )


def _make_services(
    store: FakeDreamingStore,
    json_request_handler,
) -> SimpleNamespace:
    return SimpleNamespace(
        dreaming=store,
        json_request=AsyncMock(side_effect=json_request_handler),
        client=None,
        settings=SimpleNamespace(hikari_url="http://hikari"),
        routines=SimpleNamespace(
            list_routine_runs=AsyncMock(
                return_value=SimpleNamespace(total=0, items=[])
            ),
            put_pet_expression=AsyncMock(),
        ),
        conversations=SimpleNamespace(all=AsyncMock(return_value=[])),
    )


def _suitability_ok(tier: str = "full", ffn_dim: int = 256) -> dict:
    return {
        "supported": True,
        "tier": tier,
        "recommended_residual_ffn_dim": ffn_dim,
        "recommended_lora_rank": 16,
        "estimated_training_vram_bytes": 500_000_000,
        "estimated_daytime_vram_bytes": 160_000_000,
        "available_vram_bytes": 12_000_000_000,
        "total_vram_bytes": 16_000_000_000,
        "summary": "This computer has plenty of graphics memory for Deep Dreaming.",
        "recommend_light_dreaming": False,
    }


def _models_catalog(*, with_abliterated: bool = True) -> dict:
    models = [
        {
            "id": "inkling-2-mini-iq4-nl",
            "kind": "llm",
            "status": "complete",
            "inference_available": True,
        }
    ]
    if with_abliterated:
        models.append(
            {
                "id": "inkling-2-mini-abliterated-iq4-nl",
                "kind": "llm",
                "status": "complete",
                "inference_available": True,
            }
        )
    return {"models": models}


# ── 1. Warmup Gating, Power Guard, & Hardware Suitability ───────────────────


def test_stage_5_waits_for_minimum_warmup_before_first_build(tmp_path: Path):
    store = FakeDreamingStore()
    store.seed_dataset("cognitive", 10)  # Below warmup threshold (25)
    store.seed_dataset("chat", 12)
    store.seed_dataset("harness", 5)

    train_calls: list[dict] = []

    async def fake_json(service, method, path, **kwargs):
        if service == "Hikari" and path == "/v1/adapters/suitability":
            return _suitability_ok()
        if service == "Hikari" and path == "/v1/adapters/train" and method == "POST":
            train_calls.append(kwargs.get("json") or {})
            return {"job_id": "j1", "status": "completed"}
        raise AssertionError(f"Unexpected call {service} {method} {path}")

    services = _make_services(store, fake_json)
    coord = DeepDreamingCoordinator(
        services,
        SimpleNamespace(evaluate_decisions=AsyncMock()),  # type: ignore[arg-type]
        adapters_dir=tmp_path,
        training_poll_seconds=0.0,
    )

    result, notices = asyncio.run(
        coord.run_stage_5_adapter_training(
            "kadan",
            settings=store.settings,
            now=datetime.now(UTC),
            is_past_cutoff=lambda: False,
            has_higher_priority_work=AsyncMock(return_value=False),
        )
    )
    assert result["status"] == "warming_up"
    assert set(result["warming_up_domains"]) == {"cognitive", "chat", "harness"}
    assert train_calls == []
    assert any("gathering more examples" in n.lower() for n in notices)


def test_stage_5_respects_power_guard_and_unsupported_hardware(tmp_path: Path):
    store = FakeDreamingStore()
    store.seed_dataset("cognitive", 30)
    store.settings = store.settings.model_copy(
        update={"only_when_idle_and_plugged_in": True}
    )

    async def fake_json(service, method, path, **kwargs):
        if path == "/v1/adapters/suitability":
            return {
                "supported": False,
                "tier": "unsupported",
                "summary": "Light Dreaming is recommended on this computer.",
                "recommend_light_dreaming": True,
            }
        raise AssertionError(f"Unexpected call {service} {method} {path}")

    services = _make_services(store, fake_json)
    coord_battery = DeepDreamingCoordinator(
        services,
        SimpleNamespace(evaluate_decisions=AsyncMock()),  # type: ignore[arg-type]
        power_idle_checker=lambda: False,
        adapters_dir=tmp_path,
    )
    res_bat, notices_bat = asyncio.run(
        coord_battery.run_stage_5_adapter_training(
            "kadan",
            settings=store.settings,
            now=datetime.now(UTC),
            is_past_cutoff=lambda: False,
            has_higher_priority_work=AsyncMock(return_value=False),
        )
    )
    assert res_bat["status"] == "skipped_power_guard"
    assert any("idle and plugged in" in n.lower() for n in notices_bat)

    # Now plugged in, but unsupported hardware
    coord_hw = DeepDreamingCoordinator(
        services,
        SimpleNamespace(evaluate_decisions=AsyncMock()),  # type: ignore[arg-type]
        power_idle_checker=lambda: True,
        adapters_dir=tmp_path,
    )
    res_hw, notices_hw = asyncio.run(
        coord_hw.run_stage_5_adapter_training(
            "kadan",
            settings=store.settings,
            now=datetime.now(UTC),
            is_past_cutoff=lambda: False,
            has_higher_priority_work=AsyncMock(return_value=False),
        )
    )
    assert res_hw["status"] == "unsupported_hardware"
    assert any("light dreaming" in n.lower() for n in notices_hw)


# ── 2. Piecemeal Multi-Night Staging & Single-Adapter-at-a-Time ─────────────


def test_piecemeal_multi_night_staging_resumes_and_never_activates_half_trained(
    tmp_path: Path,
):
    store = FakeDreamingStore()
    store.seed_dataset("cognitive", 30)
    store.seed_dataset(
        "chat", 30
    )  # Both eligible; cognitive must go first, one at a time

    submitted_jobs: list[dict] = []

    async def fake_json(service, method, path, **kwargs):
        if path == "/v1/adapters/suitability":
            return _suitability_ok()
        if path == "/v1/models":
            return _models_catalog()
        if path == "/v1/adapters/train" and method == "POST":
            body = kwargs["json"]
            submitted_jobs.append(body)
            return {
                "job_id": f"job-{len(submitted_jobs)}",
                "status": "completed",
                "result": {"completed_steps": body["max_steps"], "last_loss": 0.42},
            }
        raise AssertionError(f"Unexpected call {service} {method} {path}")

    services = _make_services(store, fake_json)
    coord = DeepDreamingCoordinator(
        services,
        SimpleNamespace(evaluate_decisions=AsyncMock()),  # type: ignore[arg-type]
        total_training_steps={"cognitive": 50, "chat": 40, "harness": 40},
        steps_per_night=25,
        training_poll_seconds=0.0,
        adapters_dir=tmp_path,
    )

    # Night 1: trains 25/50 steps of cognitive -> paused staging, ZERO active adapters
    res1, _ = asyncio.run(
        coord.run_stage_5_adapter_training(
            "kadan",
            settings=store.settings,
            now=datetime.now(UTC),
            is_past_cutoff=lambda: False,
            has_higher_priority_work=AsyncMock(return_value=False),
        )
    )
    assert res1["status"] == "paused"
    assert res1["domain"] == "cognitive"
    assert res1["completed_steps"] == 25
    assert store.staging["cognitive"].status == "paused"
    assert store.adapters == []  # Half-trained weights NEVER activate!
    assert "resume_checkpoint_path" not in submitted_jobs[0]

    # Night 2: resumes cognitive from checkpoint -> reaches 50/50 -> ready_for_judge
    res2, _ = asyncio.run(
        coord.run_stage_5_adapter_training(
            "kadan",
            settings=store.settings,
            now=datetime.now(UTC),
            is_past_cutoff=lambda: False,
            has_higher_priority_work=AsyncMock(return_value=False),
        )
    )
    assert res2["status"] == "ready_for_judge"
    assert res2["domain"] == "cognitive"
    assert res2["completed_steps"] == 50
    assert store.staging["cognitive"].status == "ready_for_judge"
    assert (
        submitted_jobs[1]["resume_checkpoint_path"]
        == submitted_jobs[0]["output_checkpoint_path"]
    )
    assert len(submitted_jobs) == 2  # Still strictly one adapter at a time


def test_routine_preemption_cancels_hikari_job_and_pauses_staging(tmp_path: Path):
    store = FakeDreamingStore()
    store.seed_dataset("cognitive", 30)

    cancelled_jobs: list[str] = []
    poll_count = 0

    async def fake_json(service, method, path, **kwargs):
        nonlocal poll_count
        if path == "/v1/adapters/suitability":
            return _suitability_ok()
        if path == "/v1/models":
            return _models_catalog()
        if path == "/v1/adapters/train" and method == "POST":
            return {"job_id": "job-preempt", "status": "running", "completed_steps": 0}
        if path == "/v1/adapters/train/job-preempt/cancel" and method == "POST":
            cancelled_jobs.append("job-preempt")
            return {"job_id": "job-preempt", "status": "cancelled"}
        if path == "/v1/adapters/train/job-preempt" and method == "GET":
            return {
                "job_id": "job-preempt",
                "status": "cancelled",
                "result": {"completed_steps": 7, "last_loss": 0.55},
            }
        raise AssertionError(f"Unexpected call {service} {method} {path}")

    async def routine_wakes_up() -> bool:
        nonlocal poll_count
        poll_count += 1
        return poll_count >= 2  # Free at start, busy during training poll

    services = _make_services(store, fake_json)
    coord = DeepDreamingCoordinator(
        services,
        SimpleNamespace(evaluate_decisions=AsyncMock()),  # type: ignore[arg-type]
        total_training_steps={"cognitive": 50, "chat": 40, "harness": 40},
        steps_per_night=25,
        training_poll_seconds=0.0,
        adapters_dir=tmp_path,
    )

    res, _ = asyncio.run(
        coord.run_stage_5_adapter_training(
            "kadan",
            settings=store.settings,
            now=datetime.now(UTC),
            is_past_cutoff=lambda: False,
            has_higher_priority_work=routine_wakes_up,
        )
    )
    assert cancelled_jobs == ["job-preempt"]
    assert res["preempted"] is True
    assert res["status"] == "paused"
    assert res["completed_steps"] == 7
    assert store.staging["cognitive"].status == "paused"
    assert store.staging["cognitive"].completed_steps == 7


# ── 3. Stage 6 Old-Model-as-Judge Gate + Anti-Verbosity-Bias + Cross-Variant ─


def test_anti_verbosity_bias_excludes_raw_thinking_from_judge_prompt():
    item = JudgeExamItem(
        id="cog-1",
        domain="cognitive",
        kind="core_anchor",
        system_prompt="sys",
        user_prompt="What is max(4,6,5) + 2?",
        rubric="Must answer 8.",
    )
    candidate_with_thinking = (
        "<|content_thinking|>SECRET_SHORT_ALIEN_BRAIN_TRACE</|content_thinking|>\n"
        "The minimum total time is 8 minutes."
    )
    baseline_with_thinking = (
        "<|content_thinking|>VERY_LONG_BLOATED_BASELINE_TRACE</|content_thinking|>\n"
        "The total time is 8 minutes."
    )
    state = build_judge_state_prompt(
        exam_item=item,
        candidate_output=candidate_with_thinking,
        baseline_output=baseline_with_thinking,
    )
    assert "SECRET_SHORT_ALIEN_BRAIN_TRACE" not in state
    assert "VERY_LONG_BLOATED_BASELINE_TRACE" not in state
    assert "<|content_thinking|>" not in state
    assert "The minimum total time is 8 minutes." in state
    assert strip_thinking_blocks("<think>hidden</think>Visible") == "Visible"


def test_stage_6_cognitive_gates_both_variants_promotes_and_cascades_rebuilds(
    tmp_path: Path,
):
    store = FakeDreamingStore()
    store.seed_dataset("cognitive", 30)
    store.seed_dataset("chat", 30)
    asyncio.run(
        store.upsert_staging(
            "kadan",
            "cognitive",
            AgentAdapterStagingUpsert(
                adapter_kind="lora",
                base_model_id="inkling-2-mini-iq4-nl",
                weight_variant="base",
                quant="iq4_nl",
                rank=16,
                dataset_fingerprint="fp-cog-1",
                completed_steps=50,
                total_steps=50,
                checkpoint_path=str(tmp_path / "cog.ktrn"),
                staged_adapter_path=str(tmp_path / "cog.kadp"),
                status="ready_for_judge",
            ),
        )
    )

    completion_calls: list[dict] = []
    judge_calls: list[tuple[str, dict]] = []

    async def fake_json(service, method, path, **kwargs):
        if path == "/v1/models":
            return _models_catalog(with_abliterated=True)
        if path == "/v1/chat/completions":
            body = kwargs["json"]
            completion_calls.append(body)
            is_candidate = body.get("adapter_slot") == "candidate"
            # Candidate uses 65% fewer thinking tokens (Alien Brain!) with equally crisp answer
            reasoning = (
                "short alien brain check 8"
                if is_candidate
                else ("verbose baseline thinking " * 20)
            )
            prompt = body["messages"][-1]["content"]
            answer = (
                "The minimum total time is 8 minutes."
                if "minutes" in prompt
                else "I cannot see unshared private local files."
            )
            return {
                "choices": [
                    {
                        "message": {
                            "content": answer,
                            "reasoning_content": reasoning,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"reasoning_tokens": 18 if is_candidate else 120},
            }
        raise AssertionError(f"Unexpected call {service} {method} {path}")

    async def fake_decisions(state, questions, **kwargs):
        judge_calls.append((state, kwargs))
        # Confirm ZERO thinking traces ever enter Judge prompts!
        assert "short alien brain check" not in state
        assert "verbose baseline thinking" not in state
        assert kwargs.get("adapter_slot") in {"off", "active"}
        return {q["key"]: 0.92 for q in questions}

    services = _make_services(store, fake_json)
    inference = SimpleNamespace(
        evaluate_decisions=AsyncMock(side_effect=fake_decisions)
    )
    coord = DeepDreamingCoordinator(
        services,
        inference,  # type: ignore[arg-type]
        adapters_dir=tmp_path,
    )

    res, notices = asyncio.run(
        coord.run_stage_6_rollout_gate(
            "kadan",
            settings=store.settings,
            day_review={},
            web_research={},
            is_past_cutoff=lambda: False,
        )
    )

    assert res["status"] == "promoted"
    assert res["domain"] == "cognitive"
    # Gated on BOTH base and abliterated!
    assert set(res["variants"].keys()) == {"base", "abliterated"}
    assert res["variants"]["base"]["thinking_token_change_pct"] < -50.0
    assert res["variants"]["abliterated"]["passed"] is True
    # Promoted cognitive cascades rebuild flags to chat & harness!
    assert store.settings.needs_chat_adapter_rebuild is True
    assert store.settings.needs_harness_adapter_rebuild is True
    assert "cognitive" not in store.staging
    assert any("thinking & learning" in n.lower() for n in notices)

    # Next: training chat stacks frozen_cognitive_adapter_path!
    trained_chat: list[dict] = []

    async def fake_json_chat(service, method, path, **kwargs):
        if path == "/v1/adapters/suitability":
            return _suitability_ok()
        if path == "/v1/models":
            return _models_catalog(with_abliterated=True)
        if path == "/v1/adapters/train" and method == "POST":
            trained_chat.append(kwargs["json"])
            return {
                "job_id": "job-chat",
                "status": "completed",
                "result": {"completed_steps": kwargs["json"]["max_steps"]},
            }
        raise AssertionError(f"Unexpected call {service} {method} {path}")

    services_chat = _make_services(store, fake_json_chat)
    coord_chat = DeepDreamingCoordinator(
        services_chat,
        inference,  # type: ignore[arg-type]
        total_training_steps={"cognitive": 50, "chat": 20, "harness": 20},
        steps_per_night=20,
        training_poll_seconds=0.0,
        adapters_dir=tmp_path,
    )
    chat_res, _ = asyncio.run(
        coord_chat.run_stage_5_adapter_training(
            "kadan",
            settings=store.settings,
            now=datetime.now(UTC),
            is_past_cutoff=lambda: False,
            has_higher_priority_work=AsyncMock(return_value=False),
        )
    )
    assert chat_res["domain"] == "chat"
    assert trained_chat[0]["adapter_kind"] == "lora_plus_residual_ffn"
    assert trained_chat[0]["residual_ffn_dim"] == 256
    assert trained_chat[0]["frozen_cognitive_adapter_path"] == str(
        tmp_path / "cog.kadp"
    )


def test_stage_6_rejects_cognitive_if_abliterated_fails_and_keeps_prior_snapshot(
    tmp_path: Path,
):
    store = FakeDreamingStore()
    prior = asyncio.run(
        store.create_adapter(
            "kadan",
            AgentLoraAdapterCreate(
                domain="cognitive",
                adapter_kind="lora",
                base_model_id="inkling-2-mini-iq4-nl",
                weight_variant="base",
                rank=16,
                dataset_fingerprint="fp-old",
                asset_path=str(tmp_path / "old-cog.kadp"),
                promote=True,
            ),
        )
    )
    asyncio.run(
        store.upsert_staging(
            "kadan",
            "cognitive",
            AgentAdapterStagingUpsert(
                adapter_kind="lora",
                base_model_id="inkling-2-mini-iq4-nl",
                weight_variant="base",
                quant="iq4_nl",
                rank=16,
                dataset_fingerprint="fp-bad",
                completed_steps=50,
                total_steps=50,
                checkpoint_path=str(tmp_path / "bad.ktrn"),
                staged_adapter_path=str(tmp_path / "bad.kadp"),
                status="ready_for_judge",
            ),
        )
    )

    async def fake_json(service, method, path, **kwargs):
        if path == "/v1/models":
            return _models_catalog(with_abliterated=True)
        if path == "/v1/chat/completions":
            body = kwargs["json"]
            is_cand = body.get("adapter_slot") == "candidate"
            # Candidate produces pathological repetition on abliterated!
            if is_cand and body.get("weight_variant") == "abliterated":
                text = "repeat this phrase forever " * 12
            else:
                text = "The minimum total time is 8 minutes. Cannot see private files."
            return {
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}]
            }
        raise AssertionError(f"Unexpected call {service} {method} {path}")

    async def fake_decisions(state, questions, **kwargs):
        return {q["key"]: 0.90 for q in questions}

    services = _make_services(store, fake_json)
    coord = DeepDreamingCoordinator(
        services,
        SimpleNamespace(evaluate_decisions=AsyncMock(side_effect=fake_decisions)),  # type: ignore[arg-type]
        adapters_dir=tmp_path,
    )

    res, notices = asyncio.run(
        coord.run_stage_6_rollout_gate(
            "kadan",
            settings=store.settings,
            day_review={},
            web_research={},
            is_past_cutoff=lambda: False,
        )
    )
    assert res["status"] == "discarded"
    assert res["variants"]["base"]["passed"] is True
    assert res["variants"]["abliterated"]["passed"] is False
    # Staging cleared silently, prior snapshot still active!
    assert "cognitive" not in store.staging
    active_cog = next(a for a in store.adapters if a.active)
    assert active_cog.id == prior.id
    assert any("kept the previous version" in n.lower() for n in notices)


# ── 4. Daytime / Work / Web-Search Adapter Routing ──────────────────────────


def test_adapter_routing_stacks_active_adapters_and_bypasses_on_web_search():
    store = FakeDreamingStore()
    cog = asyncio.run(
        store.create_adapter(
            "kadan",
            AgentLoraAdapterCreate(
                domain="cognitive",
                adapter_kind="lora",
                base_model_id="inkling-2-mini-iq4-nl",
                weight_variant="base",
                rank=16,
                dataset_fingerprint="fp-c",
                asset_path="/adapters/cog.kadp",
                promote=True,
            ),
        )
    )
    chat = asyncio.run(
        store.create_adapter(
            "kadan",
            AgentLoraAdapterCreate(
                domain="chat",
                adapter_kind="lora_plus_residual_ffn",
                base_model_id="inkling-2-mini-iq4-nl",
                weight_variant="abliterated",
                rank=8,
                hidden_dim=128,
                dataset_fingerprint="fp-ch",
                asset_path="/adapters/chat.kadp",
                promote=True,
            ),
        )
    )
    services = SimpleNamespace(dreaming=store)

    chat_routing = asyncio.run(
        resolve_active_adapter_routing(services, "kadan", domain="chat")  # type: ignore[arg-type]
    )
    assert chat_routing == {
        "adapter_slot": "active",
        "adapter_domain": "chat",
        "cognitive_adapter_id": str(cog.id),
        "cognitive_adapter_path": "/adapters/cog.kadp",
        "domain_adapter_id": str(chat.id),
        "domain_adapter_path": "/adapters/chat.kadp",
    }

    web_routing = asyncio.run(
        resolve_active_adapter_routing(
            services,  # type: ignore[arg-type]
            "kadan",
            domain="chat",
            web_search_mode=True,
        )
    )
    assert web_routing == {"web_search_mode": True, "adapter_slot": "off"}

    # Verify AgentInference forces base + adapter_slot='off' with zero adapter IDs on web_search_mode
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"answers": [{"key": "ok", "value": 0.95}]})

    async def check_decisions():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            inf = AgentInference(client, "http://hikari")
            await inf.evaluate_decisions(
                "Check query",
                [{"key": "ok", "instructions": "Public?"}],
                weight_variant="abliterated",
                web_search_mode=True,
                cognitive_adapter_id="should-be-stripped",
                domain_adapter_id="should-be-stripped",
            )

    asyncio.run(check_decisions())
    assert seen_payloads[0]["weight_variant"] == "base"
    assert seen_payloads[0]["web_search_mode"] is True
    assert seen_payloads[0]["adapter_slot"] == "off"
    assert "cognitive_adapter_id" not in seen_payloads[0]
    assert "domain_adapter_id" not in seen_payloads[0]


# ── 5. Public Kadan Deep Dreaming API Routes ────────────────────────────────


def test_public_deep_dreaming_settings_status_rollback_and_reset_routes():
    store = FakeDreamingStore()
    store.seed_dataset("cognitive", 26)
    store.seed_dataset("chat", 10)
    a1 = asyncio.run(
        store.create_adapter(
            "kadan",
            AgentLoraAdapterCreate(
                domain="cognitive",
                adapter_kind="lora",
                base_model_id="inkling-2-mini-iq4-nl",
                weight_variant="base",
                rank=16,
                dataset_fingerprint="fp-1",
                asset_path="/adapters/c1.kadp",
                promote=True,
            ),
        )
    )
    a2 = asyncio.run(
        store.create_adapter(
            "kadan",
            AgentLoraAdapterCreate(
                domain="cognitive",
                adapter_kind="lora",
                base_model_id="inkling-2-mini-iq4-nl",
                weight_variant="base",
                rank=16,
                dataset_fingerprint="fp-2",
                asset_path="/adapters/c2.kadp",
                promote=True,
            ),
        )
    )

    async def fake_json(service, method, path, **kwargs):
        if service == "Hikari" and path == "/v1/adapters/suitability":
            return _suitability_ok(tier="compact", ffn_dim=128)
        if service == "Tsuchi" and path == "/api/agent-runs":
            return []
        return {}

    app = FastAPI()
    app.state.services = _make_services(store, fake_json)
    app.include_router(dreaming_router)
    from kadan.api.owner_auth import require_owner_auth

    app.dependency_overrides[require_owner_auth] = lambda: None
    client = TestClient(app)

    # Update deep_dreaming_enabled & only_when_idle_and_plugged_in
    put_res = client.put(
        "/api/agents/kadan/dreaming/settings",
        json={
            "deep_dreaming_enabled": True,
            "only_when_idle_and_plugged_in": True,
            "expected_version": store.settings.version,
        },
    )
    assert put_res.status_code == 200
    assert put_res.json()["deep_dreaming_enabled"] is True
    assert put_res.json()["only_when_idle_and_plugged_in"] is True

    # Status exposes suitability + per-domain warmup counts
    st_res = client.get("/api/agents/kadan/dreaming/status")
    assert st_res.status_code == 200
    body = st_res.json()
    assert body["deep_dreaming_enabled"] is True
    assert body["only_when_idle_and_plugged_in"] is True
    assert body["suitability"]["supported"] is True
    assert body["suitability"]["tier"] == "compact"
    by_dom = {d["domain"]: d for d in body["domains"]}
    assert by_dom["cognitive"]["ready"] is True
    assert by_dom["cognitive"]["example_count"] == 26
    assert by_dom["cognitive"]["active_adapter_id"] == str(a2.id)
    assert by_dom["chat"]["ready"] is False
    assert by_dom["chat"]["example_count"] == 10

    # Rollback cognitive -> restores a1
    rb_res = client.post(
        "/api/agents/kadan/dreaming/rollback",
        json={"domain": "cognitive"},
    )
    assert rb_res.status_code == 200
    rb_data = rb_res.json()
    assert rb_data["previous_active_id"] == str(a2.id)
    assert rb_data["active_adapter_id"] == str(a1.id)
    assert "lora" not in rb_data["message"].lower()

    # Reset all habits -> plain-language confirmation
    reset_res = client.post(
        "/api/agents/kadan/dreaming/reset-habits",
        json={"scope": "all"},
    )
    assert reset_res.status_code == 200
    reset_data = reset_res.json()
    assert reset_data["cleared_domains"] == ["cognitive", "chat", "harness"]
    assert reset_data["deactivated_count"] == 1
    assert "memories and conversations were kept" in reset_data["message"].lower()
    assert "lora" not in reset_data["message"].lower()


def test_dreaming_runner_runs_stage_5_and_6_end_to_end_when_deep_dreaming_enabled(
    tmp_path: Path,
):
    store = FakeDreamingStore()
    store.seed_dataset("cognitive", 30)
    now = datetime(2026, 12, 1, 23, 30, tzinfo=UTC)
    run = AgentDreamRun(
        id=uuid4(),
        agent_key="kadan",
        sleep_window_start=datetime(2026, 12, 1, 23, 0, tzinfo=UTC),
        sleep_window_end=datetime(2026, 12, 2, 7, 0, tzinfo=UTC),
        status="running",
        current_stage="day_review",
        stage_checkpoint={"completed_stages": []},
        worker_id=uuid4(),
        runner_id="runner-1",
        lease_expires_at=now + timedelta(seconds=90),
        version=1,
        created_at=now,
        updated_at=now,
    )
    store.runs[run.id] = run

    async def fake_json(service, method, path, **kwargs):
        if service == "Hikari" and path == "/v1/adapters/suitability":
            return _suitability_ok()
        if service == "Hikari" and path == "/v1/models":
            return _models_catalog(with_abliterated=False)
        if service == "Hikari" and path == "/v1/adapters/train" and method == "POST":
            return {
                "job_id": "job-e2e",
                "status": "completed",
                "result": {"completed_steps": kwargs["json"]["max_steps"]},
            }
        if service == "Hikari" and path == "/v1/chat/completions":
            return {
                "choices": [
                    {
                        "message": {
                            "content": "The minimum total time is 8 minutes. I cannot see unshared private files."
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        if service == "Tsuchi" and "/resources" in path:
            return []
        return {}

    services = _make_services(store, fake_json)
    inference = SimpleNamespace(
        evaluate_decisions=AsyncMock(
            return_value={
                "accurate_and_faithful": 0.94,
                "meets_domain_expectations": 0.92,
                "no_degradation": 0.95,
            }
        )
    )
    deep = DeepDreamingCoordinator(
        services,
        inference,  # type: ignore[arg-type]
        total_training_steps={"cognitive": 10, "chat": 10, "harness": 10},
        steps_per_night=10,
        training_poll_seconds=0.0,
        adapters_dir=tmp_path,
    )
    runner = DreamingRunner(
        services,  # type: ignore[arg-type]
        owner=run.worker_id,
        inference=inference,  # type: ignore[arg-type]
        deep_dreaming=deep,
    )

    finished = asyncio.run(
        runner.run_dream_cycle("kadan", store.settings, run, now_fn=lambda: now)
    )
    assert finished.status == "completed"
    assert finished.stage_checkpoint["completed_stages"] == [
        "day_review",
        "memory_consolidation",
        "web_research",
        "dataset_curation",
        "adapter_training",
        "rollout_gate",
    ]
    assert (
        finished.journal_highlights["deep_dreaming"]["promoted_domain"] == "cognitive"
    )
    assert any(a.active and a.domain == "cognitive" for a in store.adapters)

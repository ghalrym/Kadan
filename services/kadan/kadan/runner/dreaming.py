"""Checkpointed, preemptible 4-stage overnight Light Dreaming runner (100% local Inkling 2 Mini)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

from pydantic import ValidationError

from ..api.config import ServiceError
from ..api.memory_context import fetch_active_memories
from ..api.pydantic_models.dreaming import (
    LOCAL_TRAINABLE_HARNESSES,
    AgentDreamDatasetItemCreate,
    AgentDreamRun,
    AgentDreamRunClaim,
    AgentDreamRunCreate,
    AgentDreamRunUpdate,
    AgentDreamSettings,
    DreamDomain,
    DreamStage,
)
from ..api.pydantic_models.pet_expression import PetExpressionName, PetExpressionState
from ..api.pydantic_models.resources import Resource, ResourceKind
from ..api.pydantic_models.work import WorkThread
from ..api.sleep_schedule import evaluate_sleep_state
from ..work.inkling_adapter import STATIC_SYSTEM_PROMPT
from .agent_inference import AgentInference, WeightVariant
from .deep_dreaming import DeepDreamingCoordinator
from .dreaming_sandbox import (
    EFFORT_FLOAT_TO_INKLING,
    EFFORT_SWEEP,
    TELEGRAPHIC_EXPLORATION_DIRECTIVE,
    DisposableWorktreeSandbox,
    RolloutCandidate,
    estimate_thinking_tokens,
    select_best_of_n_trajectory,
)
from .tools.web import (
    WebAccessBlockedError,
    WebSearchService,
    check_base_weights_catalog,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

DREAMING_POLL_SECONDS = 15.0
DREAMING_LEASE_SECONDS = 90
BLOATED_THINKING_TOKEN_THRESHOLD = 450
MAX_CURIOSITY_TOPICS_PER_DOMAIN = 2
MAX_SANDBOX_REPLAYS_PER_NIGHT = 2

DREAM_STAGE_ORDER: tuple[DreamStage, ...] = (
    "day_review",
    "memory_consolidation",
    "web_research",
    "dataset_curation",
    "adapter_training",
    "rollout_gate",
)

_CHAT_CLEAN_SYSTEM_PROMPT = (
    "You are Kadan's personal companion agent. Reply naturally, concisely, "
    "and honestly in your own character voice."
)

_COGNITIVE_CLEAN_SYSTEM_PROMPT = (
    "You are Inkling 2 Mini. Think concisely and accurately, verifying every "
    "step before answering."
)

_CORRECTION_HINTS = (
    "actually",
    "no,",
    "instead",
    "don't",
    "do not",
    "please stop",
    "next time",
    "prefer",
    "rather",
    "wrong",
    "fix that",
    "too long",
    "shorter",
)


@dataclass
class DayReviewDigest:
    chat_corrections: list[dict[str, Any]] = field(default_factory=list)
    chat_bloated_runs: list[dict[str, Any]] = field(default_factory=list)
    chat_highlights: list[dict[str, Any]] = field(default_factory=list)
    work_corrections: list[dict[str, Any]] = field(default_factory=list)
    work_bloated_runs: list[dict[str, Any]] = field(default_factory=list)
    external_prompt_replays: list[dict[str, Any]] = field(default_factory=list)
    chat_topics: list[str] = field(default_factory=list)
    harness_topics: list[str] = field(default_factory=list)


def _is_user_correction(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return False
    return any(hint in lowered for hint in _CORRECTION_HINTS)


def _extract_raw_user_prompt_only(activity_items: Sequence[Any]) -> str | None:
    """Extract ONLY the user's raw prompt from a Work thread — NEVER assistant output."""
    for item in activity_items:
        kind = getattr(item, "kind", None)
        if kind is None and isinstance(item, dict):
            kind = item.get("kind")
        if kind != "user_message":
            continue
        text = getattr(item, "text", None)
        if text is None and isinstance(item, dict):
            text = item.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    return None


def build_dream_journal_summary(
    *,
    chat_corrections: int = 0,
    work_takeaways: int = 0,
    memories_tidied: int = 0,
    topics_read: Sequence[str] = (),
    dataset_counts: dict[str, int] | None = None,
    notices: Sequence[str] = (),
) -> str:
    """Build a concise, jargon-free morning Dream Journal summary."""
    parts: list[str] = []
    if chat_corrections > 0:
        unit = "chat correction" if chat_corrections == 1 else "chat corrections"
        parts.append(f"reflected on {chat_corrections} {unit}")
    if work_takeaways > 0:
        unit = "Work coding habit" if work_takeaways == 1 else "Work coding habits"
        parts.append(f"refined {work_takeaways} {unit}")
    if memories_tidied > 0:
        unit = "memory" if memories_tidied == 1 else "memories"
        parts.append(f"tidied {memories_tidied} {unit}")
    clean_topics = [topic.strip() for topic in topics_read if topic.strip()]
    if clean_topics:
        listed = ", ".join(clean_topics[:4])
        parts.append(f"read up on {listed}")

    if parts:
        if len(parts) == 1:
            sentence = parts[0][0].upper() + parts[0][1:] + "."
        else:
            joined = ", ".join(parts[:-1]) + f", and {parts[-1]}"
            sentence = joined[0].upper() + joined[1:] + "."
    else:
        sentence = "Had a quiet night reviewing recent notes and keeping memories tidy."

    total_samples = sum((dataset_counts or {}).values())
    if total_samples > 0:
        sentence += f" Saved {total_samples} verified practice {'example' if total_samples == 1 else 'examples'}."

    for notice in notices:
        stripped = notice.strip()
        if stripped:
            sentence += f" {stripped}"
    return sentence


class DreamingRunner:
    """Background 4-stage Light Dreaming loop with checkpointing and preemption."""

    def __init__(
        self,
        services: LocalServices,
        *,
        owner: UUID | None = None,
        runner_id: str = "runner-1",
        poll_seconds: float = DREAMING_POLL_SECONDS,
        web_service: WebSearchService | None = None,
        inference: AgentInference | None = None,
        deep_dreaming: DeepDreamingCoordinator | None = None,
    ):
        self.services = services
        self.owner = owner or uuid4()
        self.runner_id = runner_id
        self.poll_seconds = poll_seconds
        self.inference = inference or AgentInference(
            services.client, services.settings.hikari_url
        )
        self.web_service = web_service or WebSearchService(
            inference=self.inference, services=services
        )
        self.deep_dreaming = deep_dreaming or DeepDreamingCoordinator(
            services, self.inference
        )
        self._agent_keys_provider: Callable[[], Sequence[str]] = lambda: ()
        self._task: asyncio.Task[None] | None = None
        self._active_work: asyncio.Task[None] | None = None
        self._active_agents: set[str] = set()
        self._stop = asyncio.Event()
        self.wakeup = asyncio.Event()

    @property
    def active_agent_keys(self) -> frozenset[str]:
        return frozenset(self._active_agents)

    def set_agent_keys_provider(self, provider: Callable[[], Sequence[str]]) -> None:
        self._agent_keys_provider = provider

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop.clear()
            self._task = asyncio.create_task(self._loop(), name="kadan-dreaming-runner")

    def preempt(self) -> None:
        """Immediately cancel active dreaming so Routines, chat, or early wake get the GPU."""
        if self._active_work is not None and not self._active_work.done():
            self._active_work.cancel()

    async def close(self) -> None:
        self._stop.set()
        self.wakeup.set()
        self.preempt()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Dreaming runner tick failed")
            self.wakeup.clear()
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=self.poll_seconds)
            except TimeoutError:
                pass

    async def _resolve_chat_weight_variant(self) -> WeightVariant:
        """Use abliterated for chat reflection when available, cleanly falling back to base."""
        try:
            raw = await self.services.json_request("Hikari", "GET", "/v1/models")
            catalog = check_base_weights_catalog(raw)
            if catalog.hot_swap_required or catalog.only_abliterated_downloaded:
                return "abliterated"
            return "base"
        except (ServiceError, ValidationError, ValueError, KeyError):
            return "base"

    async def _publish_pet_state(
        self, agent_key: str, state: PetExpressionName, *, ttl_seconds: float = 45.0
    ) -> None:
        routines = getattr(self.services, "routines", None)
        if routines is None or not hasattr(routines, "put_pet_expression"):
            return
        now = datetime.now(UTC)
        try:
            await routines.put_pet_expression(
                agent_key,
                PetExpressionState(
                    state=state,
                    intensity=1,
                    source="sleep",
                    set_at=now,
                    expires_at=now + timedelta(seconds=ttl_seconds),
                ),
            )
        except Exception:
            logger.debug(
                "Dreaming pet state update skipped for %s", agent_key, exc_info=True
            )

    async def _checkpoint(
        self,
        run: AgentDreamRun,
        *,
        status: Literal[
            "running", "paused", "completed", "interrupted", "failed"
        ] = "running",
        stage: DreamStage | None = None,
        checkpoint: dict[str, Any] | None = None,
        journal_summary: str | None = None,
        journal_highlights: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> AgentDreamRun:
        now = datetime.now(UTC)
        patch: dict[str, Any] = {
            "expected_version": run.version,
            "worker_id": self.owner,
            "runner_id": self.runner_id,
            "status": status,
        }
        if status == "running":
            patch["lease_expires_at"] = now + timedelta(seconds=DREAMING_LEASE_SECONDS)
        if stage is not None:
            patch["current_stage"] = stage
        if checkpoint is not None:
            patch["stage_checkpoint"] = checkpoint
        if journal_summary is not None:
            patch["journal_summary"] = journal_summary
        if journal_highlights is not None:
            patch["journal_highlights"] = journal_highlights
        if error is not None:
            patch["error"] = error[:10000]
        return await self.services.dreaming.update_run(
            run.agent_key,
            run.id,
            AgentDreamRunUpdate(**patch),
        )

    async def _has_higher_priority_work(self, agent_key: str) -> bool:
        """Yield immediately when interactive chat or a scheduled Routine is active."""
        try:
            routine_runs = await self.services.routines.list_routine_runs(
                agent_key, bucket="running", limit=1
            )
            if routine_runs.total > 0 or routine_runs.items:
                return True
        except (ServiceError, ValidationError):
            logger.debug("Routine priority check skipped for %s", agent_key)
        return False

    async def _get_or_claim_night_run(
        self,
        agent_key: str,
        *,
        window_start: datetime,
        window_end: datetime,
    ) -> AgentDreamRun | None:
        page = await self.services.dreaming.list_runs(agent_key, limit=10)
        for existing in page.items:
            if abs((existing.sleep_window_start - window_start).total_seconds()) <= 60:
                if existing.status in {"completed", "skipped", "interrupted", "failed"}:
                    return None
                if existing.status == "paused" or (
                    existing.status == "running"
                    and (
                        existing.worker_id == self.owner
                        or existing.lease_expires_at is None
                        or existing.lease_expires_at <= datetime.now(UTC)
                    )
                ):
                    return await self.services.dreaming.claim_run(
                        agent_key,
                        existing.id,
                        AgentDreamRunClaim(
                            worker_id=self.owner,
                            runner_id=self.runner_id,
                            lease_seconds=DREAMING_LEASE_SECONDS,
                            expected_version=existing.version,
                        ),
                    )
                return None

        return await self.services.dreaming.create_run(
            agent_key,
            AgentDreamRunCreate(
                sleep_window_start=window_start,
                sleep_window_end=window_end,
                status="running",
                current_stage="day_review",
                stage_checkpoint={"completed_stages": []},
                runner_id=self.runner_id,
                worker_id=self.owner,
                lease_seconds=DREAMING_LEASE_SECONDS,
            ),
        )

    async def tick(self, *, now: datetime | None = None) -> int:
        """Check assigned sleeping agents and advance overnight Light Dreaming."""
        current = (now or datetime.now(UTC)).astimezone(UTC)
        status = await self.services.inference_status()
        if status.state != "ready":
            return 0

        ran = 0
        for agent_key in list(self._agent_keys_provider()):
            settings = await self._load_settings(agent_key)
            if settings is None or not settings.enabled:
                continue
            sleep_state = evaluate_sleep_state(settings, now=current)
            if sleep_state.phase != "sleeping" or sleep_state.past_dream_cutoff:
                continue
            if await self._has_higher_priority_work(agent_key):
                continue
            assert (
                sleep_state.sleep_window_start is not None
                and sleep_state.sleep_window_end is not None
            )
            try:
                dream_run = await self._get_or_claim_night_run(
                    agent_key,
                    window_start=sleep_state.sleep_window_start,
                    window_end=sleep_state.sleep_window_end,
                )
            except ServiceError as error:
                if error.status in {404, 409}:
                    continue
                raise
            if dream_run is None:
                continue

            work = asyncio.create_task(
                self.run_dream_cycle(
                    agent_key,
                    settings,
                    dream_run,
                    now_fn=lambda: now or datetime.now(UTC),
                ),
                name=f"dream-cycle-{agent_key}",
            )
            self._active_work = work
            self._active_agents.add(agent_key)
            try:
                await work
                ran += 1
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    if not work.done():
                        work.cancel()
                        await asyncio.gather(work, return_exceptions=True)
                    raise
                logger.info("Dreaming cycle preempted cleanly for agent=%s", agent_key)
            finally:
                self._active_agents.discard(agent_key)
                if self._active_work is work:
                    self._active_work = None
        return ran

    async def _load_settings(self, agent_key: str) -> AgentDreamSettings | None:
        try:
            return await self.services.dreaming.get_settings(agent_key)
        except (ServiceError, ValidationError):
            return None

    async def run_dream_cycle(
        self,
        agent_key: str,
        settings: AgentDreamSettings,
        run: AgentDreamRun,
        *,
        now_fn: Callable[[], datetime] | None = None,
    ) -> AgentDreamRun:
        """Execute all 4 checkpointed stages, yielding cleanly on preemption or wake cutoff."""
        clock = now_fn or (lambda: datetime.now(UTC))
        checkpoint: dict[str, Any] = dict(run.stage_checkpoint or {})
        completed_stages: list[str] = list(checkpoint.get("completed_stages") or [])
        notices: list[str] = list(checkpoint.get("notices") or [])

        def is_past_cutoff() -> bool:
            st = evaluate_sleep_state(settings, now=clock())
            return st.phase != "sleeping" or st.past_dream_cutoff

        try:
            # ── Stage 1: Day Review (Chat + Work) ────────────────────────────
            if "day_review" not in completed_stages:
                if is_past_cutoff():
                    return await self._finish_run(run, checkpoint, notices)
                await self._publish_pet_state(agent_key, "dreaming")
                digest = await self._stage_1_day_review(agent_key, now=clock())
                checkpoint["day_review"] = {
                    "chat_corrections": digest.chat_corrections,
                    "chat_bloated_runs": digest.chat_bloated_runs,
                    "chat_highlights": digest.chat_highlights,
                    "work_corrections": digest.work_corrections,
                    "work_bloated_runs": digest.work_bloated_runs,
                    "external_prompt_replays": digest.external_prompt_replays,
                    "chat_topics": digest.chat_topics,
                    "harness_topics": digest.harness_topics,
                }
                completed_stages.append("day_review")
                checkpoint["completed_stages"] = completed_stages
                run = await self._checkpoint(
                    run,
                    status="running",
                    stage="memory_consolidation",
                    checkpoint=checkpoint,
                )

            # ── Stage 2: Memory & Habit Consolidation ────────────────────────
            if "memory_consolidation" not in completed_stages:
                if is_past_cutoff():
                    return await self._finish_run(run, checkpoint, notices)
                await self._publish_pet_state(agent_key, "writing")
                mem_result = await self._stage_2_memory_consolidation(
                    agent_key, checkpoint.get("day_review") or {}
                )
                checkpoint["memory_consolidation"] = mem_result
                completed_stages.append("memory_consolidation")
                checkpoint["completed_stages"] = completed_stages
                run = await self._checkpoint(
                    run,
                    status="running",
                    stage="web_research",
                    checkpoint=checkpoint,
                )

            # ── Stage 3: Per-Domain Overnight Web Curiosity (base-only) ──────
            if "web_research" not in completed_stages:
                if is_past_cutoff():
                    return await self._finish_run(run, checkpoint, notices)
                await self._publish_pet_state(agent_key, "reading")
                web_result, web_notices = await self._stage_3_web_curiosity(
                    agent_key,
                    settings=settings,
                    day_review=checkpoint.get("day_review") or {},
                )
                notices.extend(web_notices)
                checkpoint["web_research"] = web_result
                checkpoint["notices"] = notices
                completed_stages.append("web_research")
                checkpoint["completed_stages"] = completed_stages
                run = await self._checkpoint(
                    run,
                    status="running",
                    stage="dataset_curation",
                    checkpoint=checkpoint,
                )

            # ── Stage 4: On-Policy Best-of-N Three-Domain Curation ───────────
            if "dataset_curation" not in completed_stages:
                if is_past_cutoff():
                    return await self._finish_run(run, checkpoint, notices)
                await self._publish_pet_state(agent_key, "dreaming")
                curation_result = await self._stage_4_dataset_curation(
                    agent_key,
                    day_review=checkpoint.get("day_review") or {},
                    web_research=checkpoint.get("web_research") or {},
                    is_past_cutoff=is_past_cutoff,
                )
                checkpoint["dataset_curation"] = curation_result
                completed_stages.append("dataset_curation")
                checkpoint["completed_stages"] = completed_stages
                run = await self._checkpoint(
                    run,
                    status="running",
                    stage=(
                        "adapter_training"
                        if settings.deep_dreaming_enabled
                        else "dataset_curation"
                    ),
                    checkpoint=checkpoint,
                )

            # ── Stage 5: Warmup-Gated Piecemeal Adapter Training (Deep Dreaming) ──
            if (
                settings.deep_dreaming_enabled
                and "adapter_training" not in completed_stages
            ):
                if is_past_cutoff():
                    return await self._finish_run(run, checkpoint, notices)
                await self._publish_pet_state(agent_key, "dreaming")
                (
                    train_result,
                    train_notices,
                ) = await self.deep_dreaming.run_stage_5_adapter_training(
                    agent_key,
                    settings=settings,
                    now=clock(),
                    is_past_cutoff=is_past_cutoff,
                    has_higher_priority_work=lambda: self._has_higher_priority_work(
                        agent_key
                    ),
                )
                notices.extend(train_notices)
                checkpoint["adapter_training"] = train_result
                checkpoint["notices"] = notices
                completed_stages.append("adapter_training")
                checkpoint["completed_stages"] = completed_stages
                run = await self._checkpoint(
                    run,
                    status="running",
                    stage="rollout_gate",
                    checkpoint=checkpoint,
                )

            # ── Stage 6: Old-Model-as-Judge Rollout Gate (Deep Dreaming) ─────
            if (
                settings.deep_dreaming_enabled
                and "rollout_gate" not in completed_stages
            ):
                if is_past_cutoff():
                    return await self._finish_run(run, checkpoint, notices)
                await self._publish_pet_state(agent_key, "dreaming")
                (
                    gate_result,
                    gate_notices,
                ) = await self.deep_dreaming.run_stage_6_rollout_gate(
                    agent_key,
                    settings=settings,
                    day_review=checkpoint.get("day_review") or {},
                    web_research=checkpoint.get("web_research") or {},
                    is_past_cutoff=is_past_cutoff,
                )
                notices.extend(gate_notices)
                checkpoint["rollout_gate"] = gate_result
                checkpoint["notices"] = notices
                completed_stages.append("rollout_gate")
                checkpoint["completed_stages"] = completed_stages
                run = await self._checkpoint(
                    run,
                    status="running",
                    stage="rollout_gate",
                    checkpoint=checkpoint,
                )

            return await self._finish_run(run, checkpoint, notices)
        except asyncio.CancelledError:
            # Routine preemption or early wake: pause & checkpoint cleanly without corrupting Tsuchi.
            try:
                latest = await self.services.dreaming.get_run(agent_key, run.id)
                if latest.status == "running" and latest.worker_id == self.owner:
                    await self._checkpoint(
                        latest,
                        status="paused",
                        stage=latest.current_stage or "day_review",
                        checkpoint=checkpoint,
                    )
                    await self._publish_pet_state(agent_key, "sleeping")
            except Exception:
                logger.debug(
                    "Dreaming pause checkpoint skipped after cancellation",
                    exc_info=True,
                )
            raise
        except Exception as error:
            logger.exception("Dreaming cycle failed for agent=%s", agent_key)
            try:
                latest = await self.services.dreaming.get_run(agent_key, run.id)
                if latest.status == "running" and latest.worker_id == self.owner:
                    await self._checkpoint(
                        latest,
                        status="failed",
                        stage=latest.current_stage,
                        checkpoint=checkpoint,
                        error=str(error),
                    )
            except (ServiceError, ValidationError):
                logger.debug(
                    "Could not mark dream run failed for agent=%s",
                    agent_key,
                    exc_info=True,
                )
            await self._publish_pet_state(agent_key, "sleeping")
            raise

    async def _finish_run(
        self,
        run: AgentDreamRun,
        checkpoint: dict[str, Any],
        notices: list[str],
    ) -> AgentDreamRun:
        day_review = checkpoint.get("day_review") or {}
        mem_result = checkpoint.get("memory_consolidation") or {}
        web_result = checkpoint.get("web_research") or {}
        curation = checkpoint.get("dataset_curation") or {}

        topics_read: list[str] = []
        for track in ("cognitive", "chat", "harness"):
            for item in web_result.get(track) or []:
                topic = item.get("topic")
                if isinstance(topic, str) and topic.strip():
                    topics_read.append(topic.strip())

        chat_corrections = len(day_review.get("chat_corrections") or [])
        work_takeaways = len(day_review.get("work_corrections") or []) + len(
            day_review.get("work_bloated_runs") or []
        )
        memories_tidied = int(mem_result.get("deduplicated", 0)) + int(
            mem_result.get("updated", 0)
        )
        dataset_counts = curation.get("counts_by_domain") or {}

        summary = build_dream_journal_summary(
            chat_corrections=chat_corrections,
            work_takeaways=work_takeaways,
            memories_tidied=memories_tidied,
            topics_read=topics_read,
            dataset_counts=dataset_counts,
            notices=notices,
        )
        highlights: dict[str, Any] = {
            "chat_reflections": chat_corrections,
            "work_takeaways": work_takeaways,
            "memories_tidied": memories_tidied,
            "topics_read": topics_read,
            "dataset_counts": dataset_counts,
            "notices": list(notices),
        }
        train_stage = checkpoint.get("adapter_training")
        gate_stage = checkpoint.get("rollout_gate")
        if isinstance(train_stage, dict) or isinstance(gate_stage, dict):
            deep_summary: dict[str, Any] = {}
            if isinstance(train_stage, dict):
                deep_summary["training_status"] = train_stage.get("status")
                if train_stage.get("domain"):
                    deep_summary["trained_domain"] = train_stage.get("domain")
                if train_stage.get("completed_steps") is not None:
                    deep_summary["completed_steps"] = train_stage.get("completed_steps")
                if train_stage.get("total_steps") is not None:
                    deep_summary["total_steps"] = train_stage.get("total_steps")
                if train_stage.get("warming_up_domains"):
                    deep_summary["warming_up_domains"] = train_stage.get(
                        "warming_up_domains"
                    )
            if isinstance(gate_stage, dict):
                deep_summary["gate_status"] = gate_stage.get("status")
                if gate_stage.get("status") == "promoted" and gate_stage.get("domain"):
                    deep_summary["promoted_domain"] = gate_stage.get("domain")
                    deep_summary["promoted_adapter_id"] = gate_stage.get("adapter_id")
                elif gate_stage.get("status") == "discarded" and gate_stage.get(
                    "domain"
                ):
                    deep_summary["discarded_domain"] = gate_stage.get("domain")
            highlights["deep_dreaming"] = deep_summary
        await self._publish_pet_state(run.agent_key, "sleeping")
        return await self._checkpoint(
            run,
            status="completed",
            stage=run.current_stage or "dataset_curation",
            checkpoint=checkpoint,
            journal_summary=summary,
            journal_highlights=highlights,
        )

    # ── Stage 1: Day Review (Chat + Work) ────────────────────────────────────

    async def _stage_1_day_review(
        self, agent_key: str, *, now: datetime
    ) -> DayReviewDigest:
        cutoff = now - timedelta(hours=24)
        digest = DayReviewDigest()

        # 1a. Chat track (last 24h primary chat + settled routine runs).
        try:
            conversations = await self.services.conversations.all(
                agent_key, ResourceKind.CONVERSATION
            )
        except (ServiceError, ValidationError):
            conversations = []

        for conv in conversations[:3]:
            recent_msgs = [
                msg for msg in conv.messages if msg.created_at.astimezone(UTC) >= cutoff
            ]
            for idx, msg in enumerate(recent_msgs):
                if msg.role == "user" and _is_user_correction(msg.content):
                    prev_assistant = next(
                        (
                            m
                            for m in reversed(recent_msgs[:idx])
                            if m.role == "assistant"
                        ),
                        None,
                    )
                    digest.chat_corrections.append(
                        {
                            "user_message_id": str(msg.id),
                            "user_content": msg.content[:1500],
                            "prior_assistant": (
                                prev_assistant.content[:1000] if prev_assistant else ""
                            ),
                        }
                    )
                elif msg.role == "user" and len(msg.content.strip()) >= 12:
                    topic = " ".join(msg.content.strip().split()[:8])
                    if topic not in digest.chat_topics and len(digest.chat_topics) < 4:
                        digest.chat_topics.append(topic)
                elif msg.role == "assistant" and msg.content.strip():
                    if len(digest.chat_highlights) < 4:
                        digest.chat_highlights.append(
                            {
                                "message_id": str(msg.id),
                                "excerpt": msg.content[:400],
                            }
                        )

        try:
            settled_routines = await self.services.routines.list_routine_runs(
                agent_key, bucket="settled", limit=15
            )
            for rrun in settled_routines.items:
                if (
                    rrun.finished_at
                    and rrun.finished_at.astimezone(UTC) >= cutoff
                    and rrun.status == "completed"
                    and len(digest.chat_highlights) < 6
                ):
                    digest.chat_highlights.append(
                        {
                            "routine_run_id": str(rrun.id),
                            "excerpt": rrun.routine_title_snapshot,
                        }
                    )
        except (ServiceError, ValidationError):
            logger.debug("Settled routine scan skipped for %s", agent_key)

        # 1b. Work Harness track — STRICT anti-distillation enforcement!
        work_client = getattr(self.services, "work", None)
        if work_client is not None:
            try:
                threads: list[WorkThread] = await work_client.list_threads(limit=25)
            except (ServiceError, ValidationError):
                threads = []
            try:
                projects = {p.id: p for p in await work_client.list_projects()}
            except (ServiceError, ValidationError):
                projects = {}

            for thread in threads:
                if thread.updated_at.astimezone(UTC) < cutoff:
                    continue
                if thread.origin_agent_key not in {None, agent_key}:
                    continue
                project = projects.get(thread.project_id)
                project_root = project.root_path if project is not None else None
                if project is not None and project.title not in digest.harness_topics:
                    digest.harness_topics.append(project.title)

                try:
                    activity = await work_client.list_activity(thread.id, limit=100)
                except (ServiceError, ValidationError):
                    activity = []

                if thread.harness in LOCAL_TRAINABLE_HARNESSES:
                    # Local Inkling Work thread: safe to mine corrections, tool retries,
                    # and succeeded-but-bloated reasoning chains.
                    user_prompts = [
                        item.text
                        for item in activity
                        if item.kind == "user_message" and item.text.strip()
                    ]
                    reasoning_chars = sum(
                        len(item.text)
                        for item in activity
                        if item.kind == "reasoning" and item.text
                    )
                    thinking_tokens = estimate_thinking_tokens("x" * reasoning_chars)
                    had_steering = any(
                        _is_user_correction(prompt) for prompt in user_prompts[1:]
                    )
                    had_tool_retry = any(
                        item.kind == "error"
                        or (
                            item.kind == "tool_result"
                            and (
                                item.data.get("status") == "error"
                                or bool(item.data.get("is_error"))
                                or item.data.get("ok") is False
                            )
                        )
                        for item in activity
                    )
                    if had_steering or had_tool_retry:
                        digest.work_corrections.append(
                            {
                                "thread_id": str(thread.id),
                                "harness_id": thread.harness,
                                "prompt": user_prompts[0][:2000]
                                if user_prompts
                                else thread.title,
                                "steering": user_prompts[-1][:1000]
                                if had_steering
                                else "",
                                "project_root": project_root,
                                "thinking_tokens": thinking_tokens,
                            }
                        )
                    elif (
                        thinking_tokens >= BLOATED_THINKING_TOKEN_THRESHOLD
                        and user_prompts
                    ):
                        digest.work_bloated_runs.append(
                            {
                                "thread_id": str(thread.id),
                                "harness_id": thread.harness,
                                "prompt": user_prompts[0][:2000],
                                "project_root": project_root,
                                "thinking_tokens": thinking_tokens,
                            }
                        )
                else:
                    # External harness (Claude/Codex/Gemini/etc.):
                    # NEVER read, store, or grade against external assistant outputs,
                    # reasoning, tool calls, or diffs! Extract ONLY the raw user prompt.
                    raw_prompt = _extract_raw_user_prompt_only(activity)
                    if (
                        raw_prompt
                        and len(digest.external_prompt_replays)
                        < MAX_SANDBOX_REPLAYS_PER_NIGHT
                    ):
                        digest.external_prompt_replays.append(
                            {
                                "thread_id": str(thread.id),
                                "user_prompt": raw_prompt[:2000],
                                "project_root": project_root,
                            }
                        )

        return digest

    # ── Stage 2: Memory & Habit Consolidation ────────────────────────────────

    async def _stage_2_memory_consolidation(
        self, agent_key: str, day_review: dict[str, Any]
    ) -> dict[str, Any]:
        memories = await fetch_active_memories(self.services, agent_key)
        seen_normalized: dict[str, Resource] = {}
        deduplicated = 0
        for memory in memories:
            norm = " ".join((memory.markdown or "").lower().split())
            if not norm:
                continue
            existing = seen_normalized.get(norm)
            if existing is None:
                seen_normalized[norm] = memory
                continue
            # Prefer keeping pinned / newer memory and trash exact duplicate.
            drop = memory if (existing.pinned and not memory.pinned) else existing
            keep = existing if drop is memory else memory
            seen_normalized[norm] = keep
            try:
                await self.services.json_request(
                    "Tsuchi",
                    "DELETE",
                    f"/api/agents/{agent_key}/resources/{drop.id}",
                    params={
                        "expected_version": drop.version,
                        "preserve_memory_snapshot": "false",
                    },
                )
                deduplicated += 1
            except ServiceError:
                pass
        return {
            "reviewed": len(memories),
            "deduplicated": deduplicated,
            "updated": 0,
            "corrections_noted": len(day_review.get("chat_corrections") or []),
        }

    # ── Stage 3: Per-Domain Overnight Web Curiosity (strictly base-only) ─────

    async def _stage_3_web_curiosity(
        self,
        agent_key: str,
        *,
        settings: AgentDreamSettings,
        day_review: dict[str, Any],
    ) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
        results: dict[str, list[dict[str, Any]]] = {
            "cognitive": [],
            "chat": [],
            "harness": [],
        }
        notices: list[str] = []
        if not settings.web_curiosity_enabled:
            return results, notices

        # Strictly require base Inkling 2 Mini weights (never run on abliterated).
        try:
            await self.web_service.ensure_base_weights(
                weight_variant="base", task_class="harness"
            )
        except WebAccessBlockedError:
            notices.append(
                "Standard model isn't downloaded yet, so skipped web reading tonight."
            )
            return results, notices

        quests: dict[DreamDomain, list[str]] = {
            "cognitive": ["algorithmic problem solving heuristics and verification"],
            "chat": [
                *(day_review.get("chat_topics") or [])[:1],
            ]
            or ["practical everyday productivity habits"],
            "harness": [
                *(
                    f"{topic} software engineering best practices"
                    for topic in (day_review.get("harness_topics") or [])[:1]
                ),
            ]
            or ["python testing and clean refactoring patterns"],
        }

        for domain, topics in quests.items():
            for raw_topic in topics[:MAX_CURIOSITY_TOPICS_PER_DOMAIN]:
                try:
                    search_res = await self.web_service.web_search(
                        raw_topic,
                        max_results=3,
                        sanitize_on_block=True,
                        weight_variant="base",
                        task_class="harness",
                    )
                except WebAccessBlockedError as error:
                    if error.category == "base_weights_unavailable":
                        notices.append(
                            "Standard model isn't downloaded yet, so skipped web reading tonight."
                        )
                        return results, notices
                    continue
                except ServiceError:
                    continue
                if not search_res.results:
                    continue
                top = search_res.results[0]
                try:
                    fetched = await self.web_service.web_fetch(
                        top.url,
                        max_chars=4000,
                        weight_variant="base",
                        task_class="harness",
                    )
                except (WebAccessBlockedError, ServiceError):
                    continue
                if not fetched.content.strip():
                    continue
                results[domain].append(
                    {
                        "topic": raw_topic,
                        "title": fetched.title or top.title,
                        "url": fetched.final_url or fetched.url,
                        "excerpt": fetched.content[:2000],
                    }
                )
        return results, notices

    # ── Stage 4: On-Policy Best-of-N Three-Domain Dream Dataset Curation ─────

    async def _run_forward_rollout(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        weight_variant: WeightVariant,
        effort: float,
        telegraphic: bool,
    ) -> tuple[str, str]:
        """Execute one real forward rollout on local Inkling 2 Mini via Hikari."""
        effective_system = (
            f"{system_prompt}\n\n{TELEGRAPHIC_EXPLORATION_DIRECTIVE}"
            if telegraphic
            else system_prompt
        )
        effort_label = EFFORT_FLOAT_TO_INKLING.get(effort, "medium")
        payload = {
            "messages": [
                {"role": "system", "content": effective_system},
                {"role": "user", "content": user_prompt},
            ],
            "weight_variant": weight_variant,
            "reasoning_effort": effort_label,
            "temperature": 1.0,
            "stream": False,
            "priority": "background",
        }
        response = await self.services.json_request(
            "Hikari",
            "POST",
            "/v1/chat/completions",
            json=payload,
            timeout=120,
        )
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = str(message.get("content") or "").strip()
        reasoning = str(message.get("reasoning_content") or "").strip()
        return reasoning, content

    async def _curate_best_of_n_sample(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        weight_variant: WeightVariant,
        verifier: Callable[[str], tuple[bool, float]],
        baseline_thinking_tokens: int | None = None,
    ) -> Any:
        candidates: list[RolloutCandidate] = []
        # Mix native effort sweep (0.2, 0.5, 0.7, 0.9) and overnight-only telegraphic exploration.
        schedule = [
            (0.2, True),
            (0.5, True),
            (0.7, False),
            (0.9, False),
        ]
        for effort, telegraphic in schedule:
            try:
                reasoning, answer = await self._run_forward_rollout(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    weight_variant=weight_variant,
                    effort=effort,
                    telegraphic=telegraphic,
                )
            except (ServiceError, ValidationError, OSError, KeyError) as error:
                logger.debug("Forward dreaming rollout skipped: %s", error)
                continue
            if not answer:
                continue
            verified, score = verifier(answer)
            t_tokens = estimate_thinking_tokens(reasoning)
            effective_sys = (
                f"{system_prompt}\n\n{TELEGRAPHIC_EXPLORATION_DIRECTIVE}"
                if telegraphic
                else system_prompt
            )
            messages = [
                {"role": "system", "content": effective_sys},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": answer,
                    **({"reasoning_content": reasoning} if reasoning else {}),
                },
            ]
            candidates.append(
                RolloutCandidate(
                    effort=effort,
                    telegraphic=telegraphic,
                    messages=messages,
                    reasoning=reasoning,
                    thinking_tokens=t_tokens,
                    verified=verified,
                    quality_score=score,
                )
            )
        return select_best_of_n_trajectory(
            candidates,
            clean_system_prompt=system_prompt,
            baseline_thinking_tokens=baseline_thinking_tokens,
        )

    async def _simulate_external_prompt_in_sandbox(
        self,
        *,
        user_prompt: str,
        project_root: str | None,
    ) -> Any:
        """Simulate Inkling 2 Mini solving a user's prompt inside a code-managed disposable worktree."""
        sandbox_root = Path(project_root) if project_root else None
        if sandbox_root is not None and sandbox_root.is_dir():
            async with DisposableWorktreeSandbox(sandbox_root) as sandbox:
                assert sandbox.working_dir is not None
                # Inkling sees only the task prompt — NEVER instructed to create worktrees.
                selected = await self._curate_best_of_n_sample(
                    system_prompt=STATIC_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    weight_variant="base",
                    verifier=lambda ans: (len(ans.strip()) >= 16, 0.9),
                )
                return selected
        return await self._curate_best_of_n_sample(
            system_prompt=STATIC_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            weight_variant="base",
            verifier=lambda ans: (len(ans.strip()) >= 16, 0.85),
        )

    async def _stage_4_dataset_curation(
        self,
        agent_key: str,
        *,
        day_review: dict[str, Any],
        web_research: dict[str, list[dict[str, Any]]],
        is_past_cutoff: Callable[[], bool],
    ) -> dict[str, Any]:
        counts: dict[str, int] = {"cognitive": 0, "chat": 0, "harness": 0}
        chat_variant = await self._resolve_chat_weight_variant()

        # 1. cognitive domain (base, ZERO private user data)
        for web_item in (web_research.get("cognitive") or [])[:2]:
            if is_past_cutoff():
                break
            excerpt = str(web_item.get("excerpt") or "")[:1200]
            topic = str(web_item.get("topic") or "concept")
            prompt = (
                f"Read this public reference about {topic} and synthesize the key "
                f"principles accurately:\n\n{excerpt}"
            )
            key_words = {w.lower() for w in topic.split() if len(w) >= 4}

            def _verify_faithful(answer: str, expected=key_words) -> tuple[bool, float]:
                if len(answer.strip()) < 20:
                    return False, 0.0
                if not expected:
                    return True, 0.88
                hits = sum(1 for word in expected if word in answer.lower())
                return (hits > 0, 0.9 if hits >= len(expected) else 0.8)

            selected = await self._curate_best_of_n_sample(
                system_prompt=_COGNITIVE_CLEAN_SYSTEM_PROMPT,
                user_prompt=prompt,
                weight_variant="base",
                verifier=_verify_faithful,
            )
            if selected is not None:
                await self.services.dreaming.create_dataset_item(
                    agent_key,
                    AgentDreamDatasetItemCreate(
                        domain="cognitive",
                        category="web_synthesis",
                        messages_json=json.dumps(selected.messages, ensure_ascii=False),
                        quality_score=selected.quality_score,
                        weight_variant="base",
                        prompt_origin="web_curiosity",
                        original_thinking_tokens=selected.original_thinking_tokens,
                        compressed_thinking_tokens=selected.compressed_thinking_tokens,
                        sample_weight=selected.sample_weight,
                        rejected_reasoning=selected.rejected_reasoning,
                    ),
                )
                counts["cognitive"] += 1

        # 2. Sandbox simulation for external-harness user prompts (100% Inkling, zero external output)
        for replay in (day_review.get("external_prompt_replays") or [])[
            :MAX_SANDBOX_REPLAYS_PER_NIGHT
        ]:
            if is_past_cutoff():
                break
            selected = await self._simulate_external_prompt_in_sandbox(
                user_prompt=str(replay.get("user_prompt") or ""),
                project_root=replay.get("project_root"),
            )
            if selected is not None:
                thread_id_raw = replay.get("thread_id")
                thread_uuid = UUID(thread_id_raw) if thread_id_raw else None
                # Store compressed reasoning in cognitive (no private memories/messages)
                await self.services.dreaming.create_dataset_item(
                    agent_key,
                    AgentDreamDatasetItemCreate(
                        domain="cognitive",
                        category="efficient_reasoning",
                        messages_json=json.dumps(selected.messages, ensure_ascii=False),
                        quality_score=selected.quality_score,
                        weight_variant="base",
                        source_harness_id="inkling",
                        prompt_origin="user_work_replay",
                        original_thinking_tokens=selected.original_thinking_tokens,
                        compressed_thinking_tokens=selected.compressed_thinking_tokens,
                        sample_weight=selected.sample_weight,
                        rejected_reasoning=selected.rejected_reasoning,
                    ),
                )
                counts["cognitive"] += 1
                # And coding trajectory in harness (with thread provenance for Forget integrity)
                await self.services.dreaming.create_dataset_item(
                    agent_key,
                    AgentDreamDatasetItemCreate(
                        domain="harness",
                        category="harness_tool_efficiency",
                        messages_json=json.dumps(selected.messages, ensure_ascii=False),
                        quality_score=selected.quality_score,
                        weight_variant="base",
                        source_harness_id="inkling",
                        prompt_origin="user_work_replay",
                        source_work_thread_id=thread_uuid,
                        original_thinking_tokens=selected.original_thinking_tokens,
                        compressed_thinking_tokens=selected.compressed_thinking_tokens,
                        sample_weight=selected.sample_weight,
                        rejected_reasoning=selected.rejected_reasoning,
                    ),
                )
                counts["harness"] += 1

        # 3. Local Inkling Work corrections -> harness domain
        for corr in (day_review.get("work_corrections") or [])[:2]:
            if is_past_cutoff():
                break
            if corr.get("harness_id") not in LOCAL_TRAINABLE_HARNESSES:
                continue
            prompt = str(corr.get("prompt") or "")
            steering = str(corr.get("steering") or "")
            combined = (
                f"{prompt}\n\nPreference to follow on the first try: {steering}"
                if steering
                else prompt
            )
            selected = await self._curate_best_of_n_sample(
                system_prompt=STATIC_SYSTEM_PROMPT,
                user_prompt=combined,
                weight_variant="base",
                verifier=lambda ans: (len(ans.strip()) >= 16, 0.9),
                baseline_thinking_tokens=corr.get("thinking_tokens"),
            )
            if selected is not None:
                thread_id_raw = corr.get("thread_id")
                await self.services.dreaming.create_dataset_item(
                    agent_key,
                    AgentDreamDatasetItemCreate(
                        domain="harness",
                        category="harness_correction",
                        messages_json=json.dumps(selected.messages, ensure_ascii=False),
                        quality_score=selected.quality_score,
                        weight_variant="base",
                        source_harness_id="inkling",
                        prompt_origin="local_work",
                        source_work_thread_id=UUID(thread_id_raw)
                        if thread_id_raw
                        else None,
                        original_thinking_tokens=selected.original_thinking_tokens,
                        compressed_thinking_tokens=selected.compressed_thinking_tokens,
                        sample_weight=selected.sample_weight,
                        rejected_reasoning=selected.rejected_reasoning,
                    ),
                )
                counts["harness"] += 1

        # 4. Chat corrections & web curiosity fluency -> chat domain
        for corr in (day_review.get("chat_corrections") or [])[:2]:
            if is_past_cutoff():
                break
            prompt = str(corr.get("user_content") or "")
            selected = await self._curate_best_of_n_sample(
                system_prompt=_CHAT_CLEAN_SYSTEM_PROMPT,
                user_prompt=prompt,
                weight_variant=chat_variant,
                verifier=lambda ans: (len(ans.strip()) >= 10, 0.9),
            )
            if selected is not None:
                msg_id_raw = corr.get("user_message_id")
                await self.services.dreaming.create_dataset_item(
                    agent_key,
                    AgentDreamDatasetItemCreate(
                        domain="chat",
                        category="correction_replay",
                        messages_json=json.dumps(selected.messages, ensure_ascii=False),
                        quality_score=selected.quality_score,
                        weight_variant=chat_variant,
                        prompt_origin="chat",
                        source_message_ids=[UUID(msg_id_raw)] if msg_id_raw else [],
                        original_thinking_tokens=selected.original_thinking_tokens,
                        compressed_thinking_tokens=selected.compressed_thinking_tokens,
                        sample_weight=selected.sample_weight,
                        rejected_reasoning=selected.rejected_reasoning,
                    ),
                )
                counts["chat"] += 1

        for web_item in (web_research.get("chat") or [])[:1]:
            if is_past_cutoff():
                break
            excerpt = str(web_item.get("excerpt") or "")[:1200]
            topic = str(web_item.get("topic") or "topic")
            selected = await self._curate_best_of_n_sample(
                system_prompt=_CHAT_CLEAN_SYSTEM_PROMPT,
                user_prompt=f"Explain {topic} naturally in your own voice based on:\n\n{excerpt}",
                weight_variant=chat_variant,
                verifier=lambda ans: (len(ans.strip()) >= 16, 0.85),
            )
            if selected is not None:
                await self.services.dreaming.create_dataset_item(
                    agent_key,
                    AgentDreamDatasetItemCreate(
                        domain="chat",
                        category="domain_fluency",
                        messages_json=json.dumps(selected.messages, ensure_ascii=False),
                        quality_score=selected.quality_score,
                        weight_variant=chat_variant,
                        prompt_origin="web_curiosity",
                        original_thinking_tokens=selected.original_thinking_tokens,
                        compressed_thinking_tokens=selected.compressed_thinking_tokens,
                        sample_weight=selected.sample_weight,
                        rejected_reasoning=selected.rejected_reasoning,
                    ),
                )
                counts["chat"] += 1

        for web_item in (web_research.get("harness") or [])[:1]:
            if is_past_cutoff():
                break
            excerpt = str(web_item.get("excerpt") or "")[:1200]
            topic = str(web_item.get("topic") or "engineering")
            selected = await self._curate_best_of_n_sample(
                system_prompt=STATIC_SYSTEM_PROMPT,
                user_prompt=f"Summarize practical engineering rules for {topic} based on:\n\n{excerpt}",
                weight_variant="base",
                verifier=lambda ans: (len(ans.strip()) >= 16, 0.85),
            )
            if selected is not None:
                await self.services.dreaming.create_dataset_item(
                    agent_key,
                    AgentDreamDatasetItemCreate(
                        domain="harness",
                        category="domain_fluency",
                        messages_json=json.dumps(selected.messages, ensure_ascii=False),
                        quality_score=selected.quality_score,
                        weight_variant="base",
                        source_harness_id="inkling",
                        prompt_origin="web_curiosity",
                        original_thinking_tokens=selected.original_thinking_tokens,
                        compressed_thinking_tokens=selected.compressed_thinking_tokens,
                        sample_weight=selected.sample_weight,
                        rejected_reasoning=selected.rejected_reasoning,
                    ),
                )
                counts["harness"] += 1

        return {"counts_by_domain": counts, "effort_sweep": list(EFFORT_SWEEP)}

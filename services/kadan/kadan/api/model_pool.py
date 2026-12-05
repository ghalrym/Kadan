"""Federated LLM model pool and worker-first routing across Kadan Server and connected computers.

Under-the-hood lifecycle:
1. The Kadan Server registers its own local Hikari LLM models into the pool.
2. Each connected client computer running a local model advertises its ready LLM
   models and parallel slot capacity inside its authenticated outbound heartbeat.
3. The Kadan Harness queries `GET /kadan/api/network/models` for one unified model
   list across all subscribed workers (falling back to local Hikari if offline).
4. Inference requests hit `POST /kadan/api/network/inference/chat/completions`,
   splitting FIRST by worker (preferring an idle computer/worker serving that
   model, with KV cache affinity tie-breaking) and THEN by subagent within a
   worker (least-loaded worker up to its recommended parallel slot capacity).
"""

from __future__ import annotations

import logging
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from .config import ServiceError
from .pydantic_models.network_agents import (
    FederatedModelEntry,
    NetworkAgentUpsert,
    NetworkModelPoolSnapshot,
    PooledModelSummary,
)

if TYPE_CHECKING:
    from .network_agent_broker import NetworkAgentBroker
    from .services import LocalServices

logger = logging.getLogger(__name__)

HOST_SENTINEL_MACHINE_ID = UUID("00000000-0000-0000-0000-000000000001")
HOST_REFRESH_TTL_SECONDS = 5.0
REMOTE_MEMBER_TTL_SECONDS = 45.0
MAX_POOL_PARALLEL_SLOTS = 16

QWEN_EFFORT_OPTIONS: list[str] = ["none", "low", "high", "xhigh"]
INKLING_EFFORT_OPTIONS: list[str] = ["minimal", "low", "medium", "high", "xhigh"]


def is_qwen4_model_id(model_id: str | None) -> bool:
    return bool(model_id and model_id.startswith("qwen4-"))


def _base_inkling_id(model_id: str) -> str:
    if model_id == "inkling-2-mini-abliterated-q8-0":
        return "inkling-2-mini-q8-0"
    if model_id == "inkling-2-mini-abliterated-iq4-nl":
        return "inkling-2-mini-iq4-nl"
    return model_id


def friendly_model_label(model_id: str, fallback: str | None = None) -> str:
    if model_id.startswith("qwen4-"):
        if "-q2-" in model_id:
            return "Qwen 4 35B (Compact)"
        if "-q8-" in model_id:
            return "Qwen 4 35B (Higher quality)"
        return "Qwen 4 35B"
    if "q8-0" in model_id:
        return "Inkling 2 Mini (Q8)"
    if model_id.startswith("inkling-"):
        return "Inkling 2 Mini"
    if fallback and fallback.strip():
        return fallback.strip()
    return model_id


def model_effort_options(model_id: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    if is_qwen4_model_id(model_id):
        return (
            {"reasoning_effort": list(QWEN_EFFORT_OPTIONS)},
            {"reasoning_effort": "high"},
        )
    return (
        {"reasoning_effort": list(INKLING_EFFORT_OPTIONS)},
        {"reasoning_effort": "high"},
    )


def extract_ready_llm_models(
    hikari_payload: dict[str, Any] | None,
) -> tuple[list[FederatedModelEntry], str | None, int, int]:
    """Extract ready LLM checkpoints and parallel slot counts from `/hikari/v1/models`."""
    if not isinstance(hikari_payload, dict):
        return [], None, 1, 2
    raw_models = hikari_payload.get("models")
    if not isinstance(raw_models, list):
        return [], None, 1, 2

    raw_selected = hikari_payload.get("selected_model_id")
    selected_id = (
        raw_selected.strip()
        if isinstance(raw_selected, str) and raw_selected.strip()
        else None
    )
    raw_rec = hikari_payload.get("recommended_parallel_slots")
    raw_max = hikari_payload.get("max_concurrent_llm_slots")
    recommended_slots = (
        max(1, min(MAX_POOL_PARALLEL_SLOTS, int(raw_rec)))
        if isinstance(raw_rec, int) and not isinstance(raw_rec, bool) and raw_rec >= 1
        else 1
    )
    max_slots = (
        max(recommended_slots, min(MAX_POOL_PARALLEL_SLOTS, int(raw_max)))
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max >= 1
        else max(2, recommended_slots + 1)
    )

    llm_rows = [
        row
        for row in raw_models
        if isinstance(row, dict)
        and row.get("kind") == "llm"
        and str(row.get("status") or "").lower() == "complete"
        and row.get("inference_available") is not False
        and isinstance(row.get("id"), str)
        and row["id"].strip()
    ]
    if not llm_rows:
        return [], selected_id, recommended_slots, max_slots

    by_id = {str(row["id"]).strip(): row for row in llm_rows}

    # Prefer the active/selected checkpoint first. For Inkling, map an
    # abliterated active checkpoint to its same-precision base checkpoint if
    # that base checkpoint is also complete locally (matching Work coding rules).
    preferred_id = selected_id
    if preferred_id and not is_qwen4_model_id(preferred_id):
        base_id = _base_inkling_id(preferred_id)
        if base_id in by_id:
            preferred_id = base_id

    ordered_ids: list[str] = []
    if preferred_id and preferred_id in by_id:
        ordered_ids.append(preferred_id)
    for row_id in by_id:
        if row_id in ordered_ids:
            continue
        # Don't expose duplicate abliterated Inkling alongside its base checkpoint.
        if (
            not is_qwen4_model_id(row_id)
            and _base_inkling_id(row_id) != row_id
            and _base_inkling_id(row_id) in by_id
        ):
            continue
        ordered_ids.append(row_id)

    entries: list[FederatedModelEntry] = []
    for row_id in ordered_ids:
        row = by_id[row_id]
        raw_ctx = row.get("context_limit")
        raw_arch_ctx = row.get("architecture_context_limit")
        ctx = int(raw_ctx) if isinstance(raw_ctx, int) and raw_ctx >= 1024 else 32768
        arch_ctx = (
            int(raw_arch_ctx)
            if isinstance(raw_arch_ctx, int) and raw_arch_ctx >= 1024
            else max(ctx, 65536)
        )
        options, default_options = model_effort_options(row_id)
        entries.append(
            FederatedModelEntry(
                id=row_id,
                label=friendly_model_label(
                    row_id,
                    row.get("short_name")
                    if isinstance(row.get("short_name"), str)
                    else None,
                ),
                kind="llm",
                status="complete",
                inference_available=True,
                context_limit=ctx,
                architecture_context_limit=arch_ctx,
                recommended_parallel_slots=recommended_slots,
                max_concurrent_llm_slots=max_slots,
                options=options,
                default_options=default_options,
            )
        )

    effective_selected = entries[0].id if entries else selected_id
    return entries, effective_selected, recommended_slots, max_slots


def _model_matches(candidate_id: str, requested_id: str) -> bool:
    if candidate_id == requested_id:
        return True
    if not is_qwen4_model_id(candidate_id) and not is_qwen4_model_id(requested_id):
        return _base_inkling_id(candidate_id) == _base_inkling_id(requested_id)
    return False


@dataclass
class WorkerPoolMember:
    machine_id: UUID
    computer_name: str
    role: Literal["host", "remote"]
    models: list[FederatedModelEntry] = field(default_factory=list)
    selected_model_id: str | None = None
    recommended_parallel_slots: int = 1
    max_concurrent_llm_slots: int = 2
    last_seen_monotonic: float = 0.0

    def supports_model(self, model_id: str | None) -> FederatedModelEntry | None:
        if not self.models:
            return None
        if not model_id:
            return self.models[0]
        for entry in self.models:
            if entry.id == model_id:
                return entry
        for entry in self.models:
            if _model_matches(entry.id, model_id):
                return entry
        return None


class FederatedModelPool:
    """Live server-side registry of ready LLM workers + worker-first router."""

    def __init__(
        self,
        *,
        host_refresh_ttl: float = HOST_REFRESH_TTL_SECONDS,
        remote_ttl: float = REMOTE_MEMBER_TTL_SECONDS,
    ):
        self._host_refresh_ttl = host_refresh_ttl
        self._remote_ttl = remote_ttl
        self._host_member: WorkerPoolMember | None = None
        self._host_refreshed_at: float = 0.0
        self._remote_members: dict[UUID, WorkerPoolMember] = {}
        self._known_remote_models: dict[
            UUID, tuple[str, list[FederatedModelEntry]]
        ] = {}
        self._in_flight: dict[UUID, int] = {}
        self._last_affinity: dict[UUID, str] = {}

    def invalidate_host_cache(self) -> None:
        self._host_refreshed_at = 0.0

    def upsert_remote(
        self,
        machine_id: UUID,
        body: NetworkAgentUpsert,
        *,
        now: float | None = None,
    ) -> None:
        """Record or update a connected client computer's advertised LLM models."""
        if not body.online:
            self._remote_members.pop(machine_id, None)
            return
        if body.llm_models is None:
            # Older clients that don't advertise llm_models yet: touch TTL if already present.
            existing = self._remote_members.get(machine_id)
            if existing is not None:
                existing.last_seen_monotonic = (
                    now if now is not None else time.monotonic()
                )
            return
        ready = [
            entry
            for entry in body.llm_models
            if entry.status == "complete" and entry.inference_available
        ]
        if not ready:
            self._remote_members.pop(machine_id, None)
            return
        ts = now if now is not None else time.monotonic()
        rec_slots = body.recommended_parallel_slots or max(
            (e.recommended_parallel_slots for e in ready), default=1
        )
        max_slots = body.max_concurrent_llm_slots or max(
            (e.max_concurrent_llm_slots for e in ready), default=max(2, rec_slots + 1)
        )
        computer_name = body.computer_name.strip() or "Connected computer"
        self._known_remote_models[machine_id] = (computer_name, list(ready))
        self._remote_members[machine_id] = WorkerPoolMember(
            machine_id=machine_id,
            computer_name=computer_name,
            role="remote",
            models=ready,
            selected_model_id=body.selected_model_id or ready[0].id,
            recommended_parallel_slots=max(1, min(MAX_POOL_PARALLEL_SLOTS, rec_slots)),
            max_concurrent_llm_slots=max(1, min(MAX_POOL_PARALLEL_SLOTS, max_slots)),
            last_seen_monotonic=ts,
        )

    def remove_remote(self, machine_id: UUID) -> None:
        self._remote_members.pop(machine_id, None)
        self._last_affinity.pop(machine_id, None)

    def in_flight_count(self, machine_id: UUID) -> int:
        return self._in_flight.get(machine_id, 0)

    async def refresh_host(
        self, services: LocalServices, *, force: bool = False
    ) -> WorkerPoolMember | None:
        now = time.monotonic()
        if (
            not force
            and self._host_refreshed_at > 0.0
            and (now - self._host_refreshed_at) < self._host_refresh_ttl
        ):
            return self._host_member
        self._host_refreshed_at = now
        try:
            payload = await services.json_request(
                "Hikari", "GET", "/v1/models", timeout=5.0
            )
        except ServiceError:
            self._host_member = None
            return None
        entries, selected_id, rec_slots, max_slots = extract_ready_llm_models(payload)
        if not entries:
            self._host_member = None
            return None
        settings = services.settings
        host_id = (
            UUID(settings.machine_id)
            if settings.machine_id
            else HOST_SENTINEL_MACHINE_ID
        )
        computer_name = (
            (settings.computer_name or settings.machine_hostname or "").strip()
            or socket.gethostname().strip()
            or "Kadan Server"
        )
        self._host_member = WorkerPoolMember(
            machine_id=host_id,
            computer_name=computer_name,
            role="host",
            models=entries,
            selected_model_id=selected_id,
            recommended_parallel_slots=rec_slots,
            max_concurrent_llm_slots=max_slots,
            last_seen_monotonic=now,
        )
        return self._host_member

    def has_remote_members(self, *, broker: NetworkAgentBroker | None = None) -> bool:
        return bool(self._active_remote_members(broker=broker))

    def has_known_remote_models(self) -> bool:
        return bool(self._known_remote_models)

    def _active_remote_members(
        self,
        *,
        broker: NetworkAgentBroker | None = None,
        now: float | None = None,
    ) -> list[WorkerPoolMember]:
        ts = now if now is not None else time.monotonic()
        active: list[WorkerPoolMember] = []
        expired: list[UUID] = []
        for mid, member in self._remote_members.items():
            if (ts - member.last_seen_monotonic) > self._remote_ttl:
                expired.append(mid)
                continue
            if broker is not None and not broker.has_listener(mid):
                continue
            active.append(member)
        for mid in expired:
            self._remote_members.pop(mid, None)
        return active

    async def active_members(
        self,
        services: LocalServices,
        *,
        broker: NetworkAgentBroker | None = None,
        force_host_refresh: bool = False,
    ) -> list[WorkerPoolMember]:
        host = await self.refresh_host(services, force=force_host_refresh)
        members: list[WorkerPoolMember] = []
        seen_ids: set[UUID] = set()
        if host is not None:
            members.append(host)
            seen_ids.add(host.machine_id)
        for remote in self._active_remote_members(broker=broker):
            if remote.machine_id not in seen_ids:
                members.append(remote)
                seen_ids.add(remote.machine_id)
        return members

    async def snapshot(
        self,
        services: LocalServices,
        *,
        broker: NetworkAgentBroker | None = None,
        force_host_refresh: bool = False,
    ) -> NetworkModelPoolSnapshot:
        members = await self.active_members(
            services, broker=broker, force_host_refresh=force_host_refresh
        )
        by_model: dict[str, PooledModelSummary] = {}
        order: list[str] = []
        total_slots = 0
        for member in members:
            total_slots += max(1, member.recommended_parallel_slots)
            for entry in member.models:
                existing = by_model.get(entry.id)
                if existing is None:
                    options = (
                        dict(entry.options)
                        if entry.options
                        else model_effort_options(entry.id)[0]
                    )
                    default_options = (
                        dict(entry.default_options)
                        if entry.default_options
                        else model_effort_options(entry.id)[1]
                    )
                    by_model[entry.id] = PooledModelSummary(
                        id=entry.id,
                        label=entry.label or friendly_model_label(entry.id),
                        context_limit=entry.context_limit,
                        architecture_context_limit=entry.architecture_context_limit,
                        options=options,
                        default_options=default_options,
                        worker_count=1,
                        recommended_parallel_slots=max(
                            1, entry.recommended_parallel_slots
                        ),
                        worker_names=[member.computer_name],
                    )
                    order.append(entry.id)
                else:
                    existing.worker_count += 1
                    existing.recommended_parallel_slots = min(
                        MAX_POOL_PARALLEL_SLOTS,
                        existing.recommended_parallel_slots
                        + max(1, entry.recommended_parallel_slots),
                    )
                    existing.context_limit = max(
                        existing.context_limit, entry.context_limit
                    )
                    existing.architecture_context_limit = max(
                        existing.architecture_context_limit,
                        entry.architecture_context_limit,
                    )
                    if member.computer_name not in existing.worker_names:
                        existing.worker_names.append(member.computer_name)

        # Include models known from currently offline computers as greyed-out/unavailable.
        active_ids = {m.machine_id for m in members}
        for remote_id, (
            computer_name,
            cached_entries,
        ) in self._known_remote_models.items():
            if remote_id in active_ids:
                continue
            for entry in cached_entries:
                if entry.id in by_model:
                    continue
                options = (
                    dict(entry.options)
                    if entry.options
                    else model_effort_options(entry.id)[0]
                )
                default_options = (
                    dict(entry.default_options)
                    if entry.default_options
                    else model_effort_options(entry.id)[1]
                )
                by_model[entry.id] = PooledModelSummary(
                    id=entry.id,
                    label=entry.label or friendly_model_label(entry.id),
                    context_limit=entry.context_limit,
                    architecture_context_limit=entry.architecture_context_limit,
                    options=options,
                    default_options=default_options,
                    worker_count=0,
                    recommended_parallel_slots=0,
                    worker_names=[computer_name],
                    available=False,
                    unavailable_reason="Offline",
                )
                order.append(entry.id)

        models = [by_model[mid] for mid in order]
        default_model_id: str | None = None
        if (
            self._host_member is not None
            and self._host_member.selected_model_id
            and self._host_member.selected_model_id in by_model
            and by_model[self._host_member.selected_model_id].available
        ):
            default_model_id = self._host_member.selected_model_id
        if default_model_id is None:
            first_available = next((m for m in models if m.available), None)
            if first_available is not None:
                default_model_id = first_available.id
            elif models:
                default_model_id = models[0].id

        return NetworkModelPoolSnapshot(
            models=models,
            default_model_id=default_model_id,
            total_recommended_parallel_slots=min(MAX_POOL_PARALLEL_SLOTS, total_slots),
            total_workers=len(members),
        )

    async def select_worker(
        self,
        services: LocalServices,
        model_id: str | None,
        *,
        affinity_key: str | None = None,
        exclude_machine_ids: set[UUID] | None = None,
        broker: NetworkAgentBroker | None = None,
    ) -> tuple[WorkerPoolMember, FederatedModelEntry] | None:
        """Pick the best worker for `model_id`: split FIRST by worker, THEN by subagent within worker."""
        members = await self.active_members(services, broker=broker)
        excluded = exclude_machine_ids or set()
        candidates: list[tuple[WorkerPoolMember, FederatedModelEntry]] = []
        for member in members:
            if member.machine_id in excluded:
                continue
            matched = member.supports_model(model_id)
            if matched is not None:
                candidates.append((member, matched))
        if not candidates:
            return None

        def _sort_key(pair: tuple[WorkerPoolMember, FederatedModelEntry]) -> tuple:
            member, entry = pair
            in_flight = self._in_flight.get(member.machine_id, 0)
            is_busy = 1 if in_flight > 0 else 0
            affinity_miss = (
                0
                if affinity_key
                and self._last_affinity.get(member.machine_id) == affinity_key
                else 1
            )
            slots = max(1, member.recommended_parallel_slots)
            load_ratio = in_flight / float(slots)
            role_rank = 0 if member.role == "host" else 1
            exact_miss = 0 if (not model_id or entry.id == model_id) else 1
            if is_busy == 0:
                # Idle workers ALWAYS win over busy workers (split by worker first!).
                return (0, exact_miss, affinity_miss, -slots, role_rank)
            # When all matching workers are busy, split by subagent load ratio within worker.
            return (1, exact_miss, load_ratio, in_flight, affinity_miss, role_rank)

        candidates.sort(key=_sort_key)
        return candidates[0]

    @asynccontextmanager
    async def lease(
        self,
        member: WorkerPoolMember,
        *,
        affinity_key: str | None = None,
    ) -> AsyncIterator[None]:
        mid = member.machine_id
        self._in_flight[mid] = self._in_flight.get(mid, 0) + 1
        if affinity_key:
            self._last_affinity[mid] = affinity_key
        try:
            yield
        finally:
            remaining = self._in_flight.get(mid, 1) - 1
            if remaining <= 0:
                self._in_flight.pop(mid, None)
            else:
                self._in_flight[mid] = remaining

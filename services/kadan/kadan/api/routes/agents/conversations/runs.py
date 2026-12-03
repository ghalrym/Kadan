import asyncio
from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, ValidationError

from ....config import ServiceError
from ....pydantic_models.agent_runs import AgentRun, ImageJob, PluginJob
from ....pydantic_models.conversation_work import (
    AgentRunSummary,
    ImageJobSummary,
    PluginJobSummary,
)
from ....pydantic_models.dreaming import DreamStage, SleepPhase
from ....pydantic_models.pet_expression import PetExpressionState
from ....pydantic_models.resources import AgentKey, Resource, ResourceKind
from ....pydantic_models.routines import (
    ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
    AgentHeartbeatState,
)
from ....sleep_schedule import evaluate_sleep_state, format_local_clock
from .notes import NoteInput

router = APIRouter()


class RunInput(NoteInput):
    pass


class RunCreated(BaseModel):
    run: AgentRun
    conversation: Resource


class ConversationRuns(BaseModel):
    runs: list[AgentRunSummary]
    images: list[ImageJobSummary]
    plugin_jobs: list[PluginJobSummary] = Field(default_factory=list)
    conversation: Resource
    agent_name: str | None = None
    heartbeat_pulsing: bool = False
    last_heartbeat_at: datetime | None = None
    pet_expression: PetExpressionState | None = None
    unread_failed_routine_runs: int = Field(default=0, ge=0)
    sleep_phase: SleepPhase = "awake"
    wake_at: datetime | None = None
    wake_at_local: str | None = None
    dreaming_stage: DreamStage | None = None


@router.post("/api/agents/{key}/conversations/{conversation_id}/runs", status_code=202)
async def create_run(
    key: AgentKey, conversation_id: UUID, value: RunInput, request: Request
) -> RunCreated:
    services = request.app.state.services
    run = await services.runs.enqueue(key, conversation_id, value)
    return RunCreated(
        run=run, conversation=await services.resource(key, conversation_id)
    )


@router.get("/api/agents/{key}/conversations/{conversation_id}/runs")
async def conversation_runs(
    key: AgentKey, conversation_id: UUID, request: Request
) -> ConversationRuns:
    services = request.app.state.services

    async def read_agent_name() -> str | None:
        if not hasattr(services, "agent"):
            return None
        try:
            agent = await services.agent(key)
        except ServiceError:
            return None
        return agent.name

    async def read_heartbeat() -> AgentHeartbeatState:
        routines = getattr(services, "routines", None)
        if routines is None or not hasattr(routines, "get_heartbeat_state"):
            return AgentHeartbeatState(agent_key=key)
        try:
            return await routines.get_heartbeat_state(key)
        except (ServiceError, ValidationError):
            return AgentHeartbeatState(agent_key=key)

    async def read_unread_failed_routine_runs() -> int:
        routines = getattr(services, "routines", None)
        if routines is None or not hasattr(routines, "list_routine_runs"):
            return 0
        try:
            page = await routines.list_routine_runs(
                key, bucket="settled", status="failed", limit=1
            )
        except (ServiceError, ValidationError):
            return 0
        return max(0, int(page.unread_failed_count))

    async def read_sleep_snapshot() -> tuple[
        SleepPhase, datetime | None, str | None, DreamStage | None
    ]:
        dreaming = getattr(services, "dreaming", None)
        if dreaming is None or not hasattr(dreaming, "get_settings"):
            return ("awake", None, None, None)
        try:
            settings = await dreaming.get_settings(key)
        except (ServiceError, ValidationError):
            return ("awake", None, None, None)
        sleep_state = evaluate_sleep_state(settings)
        wake_at = (
            sleep_state.sleep_window_end
            if sleep_state.phase == "sleeping"
            else sleep_state.next_wake_at
            if sleep_state.phase == "drowsy"
            else None
        )
        wake_at_local = (
            format_local_clock(wake_at, sleep_state.timezone)
            if wake_at is not None
            else None
        )
        stage: DreamStage | None = None
        if sleep_state.phase == "sleeping" and hasattr(dreaming, "list_runs"):
            try:
                page = await dreaming.list_runs(key, status="running", limit=1)
                if page.items:
                    stage = page.items[0].current_stage
            except (ServiceError, ValidationError):
                stage = None
        return (sleep_state.phase, wake_at, wake_at_local, stage)

    async def read_plugin_jobs() -> list:
        try:
            raw = await services.json_request(
                "Tsuchi",
                "GET",
                f"/api/agents/{key}/resources/{conversation_id}/plugin-jobs",
            )
            return raw if isinstance(raw, list) else []
        except ServiceError as error:
            if error.status == 404:
                return []
            raise

    (
        runs,
        images,
        plugin_jobs_raw,
        conversation,
        agent_name,
        heartbeat,
        unread_failed_routine_runs,
        sleep_snapshot,
    ) = await asyncio.gather(
        services.json_request(
            "Tsuchi", "GET", f"/api/agents/{key}/resources/{conversation_id}/runs"
        ),
        services.json_request(
            "Tsuchi", "GET", f"/api/agents/{key}/resources/{conversation_id}/image-jobs"
        ),
        read_plugin_jobs(),
        services.resource_of_kinds(key, conversation_id, (ResourceKind.CONVERSATION,)),
        read_agent_name(),
        read_heartbeat(),
        read_unread_failed_routine_runs(),
        read_sleep_snapshot(),
    )
    if not isinstance(runs, list) or not isinstance(images, list):
        raise ServiceError(
            "Tsuchi returned an invalid work collection.", 502, "invalid_response"
        )
    run_records = [AgentRun.model_validate(value) for value in runs]
    image_records = [ImageJob.model_validate(value) for value in images]
    plugin_job_records = [PluginJob.model_validate(value) for value in plugin_jobs_raw]
    if any(
        record.agent_key != key or record.conversation_id != conversation_id
        for record in [*run_records, *image_records, *plugin_job_records]
    ):
        raise ServiceError(
            "Tsuchi returned work outside this conversation.", 502, "invalid_response"
        )
    expression = heartbeat.pet_expression
    if expression is not None and expression.conversation_id not in (
        None,
        conversation_id,
        ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
    ):
        expression = None
    return ConversationRuns(
        runs=[
            AgentRunSummary.model_validate(run)
            for run in sorted(run_records, key=lambda run: (run.created_at, run.id))
        ],
        images=[ImageJobSummary.model_validate(image) for image in image_records],
        plugin_jobs=[
            PluginJobSummary.model_validate(job) for job in plugin_job_records
        ],
        conversation=conversation,
        agent_name=agent_name,
        heartbeat_pulsing=heartbeat.pulsing,
        last_heartbeat_at=heartbeat.last_heartbeat_at,
        pet_expression=expression,
        unread_failed_routine_runs=unread_failed_routine_runs,
        sleep_phase=sleep_snapshot[0],
        wake_at=sleep_snapshot[1],
        wake_at_local=sleep_snapshot[2],
        dreaming_stage=sleep_snapshot[3],
    )


@router.post("/api/agents/{key}/runs/{run_id}/cancel")
async def cancel_run(key: AgentKey, run_id: UUID, request: Request) -> AgentRun:
    return await request.app.state.services.runs.cancel(key, run_id)


@router.post("/api/agents/{key}/image-jobs/{job_id}/cancel")
async def cancel_image(key: AgentKey, job_id: UUID, request: Request) -> ImageJob:
    services = request.app.state.services
    value = await services.json_request(
        "Tsuchi", "POST", f"/api/agents/{key}/image-jobs/{job_id}/cancel", json={}
    )
    return ImageJob.model_validate(value)


@router.post("/api/agents/{key}/plugin-jobs/{job_id}/cancel")
async def cancel_plugin_job(key: AgentKey, job_id: UUID, request: Request) -> PluginJob:
    services = request.app.state.services
    value = await services.json_request(
        "Tsuchi", "POST", f"/api/agents/{key}/plugin-jobs/{job_id}/cancel", json={}
    )
    return PluginJob.model_validate(value)

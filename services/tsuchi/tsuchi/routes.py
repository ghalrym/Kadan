import json
import logging
import threading
from datetime import datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, File, Form, Query, Response, UploadFile
from pydantic import Field, ValidationError, field_validator
from starlette.responses import FileResponse

from .config import StorageError
from .models import (
    Activity,
    Agent,
    AgentHeartbeatPulseUpdate,
    AgentHeartbeatState,
    AgentHeartbeatStateUpdate,
    AgentInput,
    AgentKey,
    AgentRename,
    AgentRoutine,
    AgentRoutineInput,
    AgentRoutineUpdate,
    AgentRun,
    AgentRunState,
    Asset,
    AssetMetadata,
    AssetUpdate,
    BuiltinPluginSlug,
    BuiltinPluginState,
    BuiltinPluginStateInput,
    ChatGptImportJob,
    ChatGptImportJobCreate,
    ChatGptImportJobStatus,
    ChatGptImportJobUpdate,
    ChatGptImportLedgerBulkUpsertRequest,
    ChatGptImportLedgerBulkUpsertResponse,
    ChatGptImportLedgerEntry,
    ChatGptImportLedgerLookupRequest,
    ChatGptImportLedgerLookupResponse,
    ChatGptImportSourceType,
    ChatResultInput,
    ConversationCompactionUpdate,
    ConversationMemoryStateUpdate,
    ConversationTaskPage,
    GroupChatDeliveryStatus,
    GroupChatDirectRoomSummary,
    GroupChatEventSubscription,
    GroupChatEventSubscriptionInput,
    GroupChatEventSubscriptionUpdate,
    GroupChatMessageInput,
    GroupChatMessagesPage,
    GroupChatMessageWriteResult,
    GroupChatOAuthClient,
    GroupChatOAuthClientInput,
    GroupChatOAuthCode,
    GroupChatOAuthCodeConsume,
    GroupChatOAuthCodeInput,
    GroupChatOAuthToken,
    GroupChatOAuthTokenInput,
    GroupChatOAuthTokenRefresh,
    GroupChatParticipant,
    GroupChatParticipantInput,
    GroupChatParticipantTouch,
    GroupChatParticipantUpdate,
    GroupChatRoom,
    GroupChatRoomUpdate,
    GroupChatSubscriptionStatus,
    GroupChatTokenAuth,
    GroupChatWebhookDelivery,
    GroupChatWebhookDeliveryUpdate,
    ImageJob,
    ImageJobState,
    MarkdownResource,
    McpEventSubscription,
    McpEventSubscriptionInput,
    McpEventSubscriptionStatus,
    McpEventSubscriptionUpdate,
    McpOAuthState,
    McpServer,
    McpServerInput,
    McpServerUpdate,
    MemoryDuplicatePair,
    MemoryObservation,
    MemoryObservationInput,
    MemoryObservationReflectInput,
    MemoryRecallRequest,
    MemoryRecallResponse,
    MemorySupersedeInput,
    MemorySupersedeResult,
    Message,
    MessageAppend,
    Model,
    NetworkAgent,
    NetworkAgentChatSnapshot,
    NetworkAgentChatSyncRequest,
    NetworkAgentChatSyncResult,
    NetworkAgentPetRecord,
    NetworkAgentPetUpload,
    NetworkAgentQueuedMessage,
    NetworkAgentQueuedMessageAck,
    NetworkAgentQueuedMessageInput,
    NetworkAgentQueuedStatus,
    NetworkAgentUpsert,
    OwnedPersonaUpdate,
    OwnerAuthRecord,
    OwnerPasswordUpdate,
    OwnerPasswordVerify,
    OwnerPasswordVerifyResult,
    OwnerSession,
    OwnerSessionInput,
    OwnerSessionKind,
    OwnerSessionResolve,
    OwnerSessionsRevoked,
    PetJob,
    PetManifest,
    PetReferenceMode,
    PetState,
    PluginJob,
    PluginJobState,
    PluginWatch,
    PluginWatchInput,
    PluginWatchMode,
    PluginWatchStatus,
    PluginWatchUpdate,
    RegularChatMemoryCursorUpdate,
    RegularChatMessageBatchInput,
    RegularChatMessageBatchResult,
    RegularChatMessageInput,
    RegularChatMessagesPage,
    RegularChatMessageWriteResult,
    RegularChatThread,
    RegularChatThreadInput,
    RegularChatThreadPage,
    RegularChatThreadUpdate,
    RemoteAccessSettings,
    RemoteAccessSettingsUpdate,
    RequestReference,
    Resource,
    ResourceInput,
    ResourceKind,
    ResourceUpdate,
    ResourceVersion,
    RoutinePrimaryChatDelivery,
    RoutineRun,
    RoutineRunBucket,
    RoutineRunClaim,
    RoutineRunCreate,
    RoutineRunEventInput,
    RoutineRunPage,
    RoutineRunSource,
    RoutineRunStatus,
    RoutineRunUpdate,
    RoutineTriggerInput,
    RoutineTriggerResult,
    RunEvent,
    Runner,
    Stats,
    T3ThreadWatch,
    T3ThreadWatchInput,
    T3ThreadWatchUpdate,
    UserProfile,
    UserProfileUpdate,
    VersionInput,
    WorkActivityInput,
    WorkActivityItem,
    WorkBucket,
    WorkHarnessConfig,
    WorkHarnessConfigInput,
    WorkHarnessId,
    WorkMachine,
    WorkMachineHeartbeat,
    WorkMachineRegister,
    WorkMachineUpdate,
    WorkPendingRequest,
    WorkPendingRequestResponse,
    WorkProject,
    WorkProjectInput,
    WorkProjectUpdate,
    WorkRun,
    WorkRunClaimInput,
    WorkRunInput,
    WorkRunUpdate,
    WorkSettings,
    WorkSettingsUpdate,
    WorkSyncImportRequest,
    WorkSyncRequest,
    WorkSyncResponse,
    WorkSyncSnapshot,
    WorkThread,
    WorkThreadInput,
    WorkThreadOrganize,
    WorkThreadUpdate,
    resource_input_adapter,
    utc_now,
)
from .pet_expression import PetExpressionName, PetExpressionSource, PetExpressionState
from .repository import Repository
from .services import FileStorage, inline_media, safe_filename
from .site_routes import register_site_routes

logger = logging.getLogger(__name__)


class PetUpgrade(Model):
    id: UUID
    expected_version: int = Field(ge=1)


class PetCreate(Model):
    id: UUID
    prompt: str = Field(min_length=1, max_length=10000)
    reference_mode: PetReferenceMode = "template_strips"

    @field_validator("prompt")
    @classmethod
    def nonblank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Describe the pet to create")
        return value.strip()


class PetImport(Model):
    id: UUID
    prompt: str = Field(min_length=1, max_length=10000)
    manifest: PetManifest

    @field_validator("prompt")
    @classmethod
    def nonblank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Name the imported pet")
        return value.strip()


class PetRevision(Model):
    id: UUID
    expected_version: int = Field(ge=1)
    frame_names: list[str] = Field(min_length=1, max_length=73)
    reason: str = Field(min_length=1, max_length=10000)

    @field_validator("reason")
    @classmethod
    def nonblank_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Describe why the frames need repair")
        return value.strip()


class PetUpdate(PetState):
    expected_version: int = Field(ge=1)
    worker_id: UUID | None = None


class PetSelection(Model):
    pet_id: UUID | None


class RunCreate(Model):
    expected_version: int = Field(ge=1)
    message: Message
    persona_id: UUID | None = None
    references: list[RequestReference] = Field(default_factory=list, max_length=3)


class EventRunCreate(Model):
    id: UUID
    origin_run_id: UUID | None = None
    event: RunEvent


class RunUpdate(AgentRunState):
    transcript_format: Literal[2]
    expected_version: int = Field(ge=1)
    worker_id: UUID


class RunDelivery(Model):
    worker_id: UUID
    message: Message
    image_job_id: UUID | None = None
    plugin_job_id: UUID | None = None


class RunDraftUpdate(Model):
    worker_id: UUID
    content: str = Field(max_length=48000)


class ImageJobCreate(Model):
    id: UUID
    prompt: str = Field(min_length=1, max_length=10000)
    request_id: UUID
    worker_id: UUID


class ImageJobUpdate(ImageJobState):
    expected_version: int = Field(ge=1)
    worker_id: UUID


class PluginJobCreate(Model):
    id: UUID
    plugin_slug: BuiltinPluginSlug
    job_kind: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=1, max_length=10000)
    input_payload: dict[str, object] = Field(default_factory=dict)
    expects_asset: bool = True
    hide_tools_on_wake: list[str] = Field(default_factory=list, max_length=32)
    silent_on_cancel: bool = True
    request_id: UUID
    worker_id: UUID


class PluginJobUpdate(PluginJobState):
    expected_version: int = Field(ge=1)
    worker_id: UUID


class ExportResponse(FileResponse):
    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.path.unlink(missing_ok=True)


class RunnerRegistration(Model):
    worker_id: UUID
    capacity: int = Field(default=5, ge=1, strict=True)
    expected_worker_id: UUID | None = None


class RunnerAssignment(Model):
    worker_id: UUID


class AgentRunnerAssignment(Model):
    runner_id: AgentKey | None
    expected_runner_id: AgentKey | None


def create_router(repository: Repository, files: FileStorage) -> APIRouter:
    router = APIRouter(prefix="/api")
    draft_lock = threading.Lock()
    run_drafts: dict[tuple[str, UUID], str] = {}
    heartbeat_pulse_lock = threading.Lock()
    heartbeat_pulses: dict[str, datetime] = {}

    pet_expressions: dict[str, PetExpressionState] = {}
    expression_lock = threading.Lock()
    latest_interactive_runs: dict[str, tuple[datetime, UUID]] = {}
    source_priority = {"heartbeat": 0, "decision": 1, "activity": 2, "sleep": 3}

    def active_expression(key: str) -> PetExpressionState | None:
        # Called under expression_lock.
        now = utc_now()
        for agent_key, expression in tuple(pet_expressions.items()):
            if expression.expires_at <= now:
                del pet_expressions[agent_key]
        return pet_expressions.get(key)

    def publish_expression(
        key: str, value: PetExpressionState, *, run_id: UUID | None = None
    ) -> PetExpressionState | None:
        with expression_lock:
            current = active_expression(key)
            latest = latest_interactive_runs.get(key)
            if run_id is not None and latest is not None and run_id != latest[1]:
                return current
            if value.expires_at <= utc_now():
                return current
            if current is not None:
                incoming = source_priority[value.source]
                existing = source_priority[current.source]
                if incoming < existing or (
                    incoming == existing and value.set_at < current.set_at
                ):
                    return current
            pet_expressions[key] = value
            return value

    def activity_expression(
        key: str,
        state: PetExpressionName,
        conversation_id: UUID | None = None,
        *,
        source: PetExpressionSource = "activity",
    ) -> None:
        now = utc_now()
        publish_expression(
            key,
            PetExpressionState(
                state=state,
                source=source,
                intensity=1,
                set_at=now,
                expires_at=now + timedelta(seconds=2.5),
                conversation_id=conversation_id,
            ),
        )

    def clear_draft(key: str, run_id: UUID) -> None:
        with draft_lock:
            run_drafts.pop((key, run_id), None)

    def clear_agent_drafts(key: str) -> None:
        with draft_lock:
            for draft_key in [entry for entry in run_drafts if entry[0] == key]:
                run_drafts.pop(draft_key, None)

    def clear_agent_pulse(key: str) -> None:
        with heartbeat_pulse_lock:
            heartbeat_pulses.pop(key, None)

    def with_heartbeat_pulse(state: AgentHeartbeatState) -> AgentHeartbeatState:
        now = utc_now()
        with heartbeat_pulse_lock:
            pulse_until = heartbeat_pulses.get(state.agent_key)
            if pulse_until is not None and pulse_until <= now:
                heartbeat_pulses.pop(state.agent_key, None)
                pulse_until = None
        with expression_lock:
            expression = active_expression(state.agent_key)
        return state.model_copy(
            update={
                "pulsing": pulse_until is not None,
                "pulse_until": pulse_until,
                "pet_expression": expression,
            }
        )

    def with_draft(key: str, run: AgentRun) -> AgentRun:
        if run.status != "running":
            clear_draft(key, run.id)
            return run
        with draft_lock:
            content = run_drafts.get((key, run.id))
        if not content:
            return run
        return run.model_copy(update={"draft": content})

    @router.get("/runners", response_model=list[Runner])
    def list_runners():
        return repository.list_runners()

    @router.put("/runners/{runner_id}", response_model=Runner)
    def register_runner(runner_id: AgentKey, value: RunnerRegistration):
        return repository.register_runner(runner_id, **value.model_dump())

    @router.post("/runners/{runner_id}/assign", response_model=Runner)
    def assign_runner(runner_id: AgentKey, value: RunnerAssignment):
        return repository.assign_runner(runner_id, value.worker_id)

    @router.post("/agents/{key}/runner", status_code=204)
    def reassign_agent(key: AgentKey, value: AgentRunnerAssignment):
        repository.reassign_agent(key, **value.model_dump())

    @router.get("/health")
    def health() -> dict[str, str]:
        repository.health()
        return {"status": "ok", "version": "0.1.0"}

    @router.get("/agents", response_model=list[Agent])
    def list_agents():
        return repository.list_agents()

    @router.post("/agents", response_model=Agent, status_code=201)
    def create_agent(value: AgentInput):
        return repository.create_agent(value)

    @router.get("/agents/{key}/persona", response_model=MarkdownResource | None)
    def get_owned_persona(key: AgentKey):
        return repository.get_owned_persona(key)

    @router.put("/agents/{key}/persona", response_model=MarkdownResource)
    def save_owned_persona(key: AgentKey, value: OwnedPersonaUpdate):
        return repository.save_owned_persona(key, value)

    @router.get("/agents/{key}", response_model=Agent)
    def get_agent(key: AgentKey):
        return repository.get_agent(key)

    @router.put("/agents/{key}", response_model=Agent)
    def rename_agent(key: AgentKey, value: AgentRename):
        return repository.rename_agent(key, value)

    @router.delete("/agents/{key}", status_code=204)
    def delete_agent(key: AgentKey):
        files.delete_agent(key)
        clear_agent_drafts(key)
        clear_agent_pulse(key)
        with expression_lock:
            pet_expressions.pop(key, None)
            latest_interactive_runs.pop(key, None)

    @router.get("/agent-runs", response_model=list[AgentRun])
    def active_runs():
        return repository.active_runs()

    @router.get(
        "/agents/{key}/resources/{conversation_id}/runs", response_model=list[AgentRun]
    )
    def conversation_runs(
        key: AgentKey,
        conversation_id: UUID,
        status: str | None = None,
    ):
        return [
            with_draft(key, run)
            for run in repository.conversation_runs(key, conversation_id, status=status)
        ]

    @router.post(
        "/agents/{key}/resources/{conversation_id}/runs",
        response_model=AgentRun,
        status_code=201,
    )
    def create_run(key: AgentKey, conversation_id: UUID, value: RunCreate):
        return repository.create_run(
            key,
            conversation_id,
            value.message,
            value.expected_version,
            value.persona_id,
            value.references,
        )

    @router.post(
        "/agents/{key}/resources/{conversation_id}/event-runs",
        response_model=AgentRun,
        status_code=201,
    )
    def create_event_run(key: AgentKey, conversation_id: UUID, value: EventRunCreate):
        return repository.create_event_run(
            key, conversation_id, value.id, value.origin_run_id, value.event
        )

    @router.get("/agents/{key}/runs/{run_id}", response_model=AgentRun)
    def get_run(key: AgentKey, run_id: UUID):
        return with_draft(key, repository.get_run(key, run_id))

    @router.put("/agents/{key}/runs/{run_id}/draft", status_code=204)
    def update_run_draft(key: AgentKey, run_id: UUID, value: RunDraftUpdate):
        run = repository.get_run(key, run_id)
        if run.status != "running":
            clear_draft(key, run_id)
            raise StorageError("This agent run is not running.", 409)
        if run.owner_id != value.worker_id:
            raise StorageError("This agent run is not owned by this worker.", 409)
        with draft_lock:
            if value.content:
                if len(run_drafts) >= 128 and (key, run_id) not in run_drafts:
                    run_drafts.pop(next(iter(run_drafts)))
                run_drafts[(key, run_id)] = value.content
            else:
                run_drafts.pop((key, run_id), None)

    @router.put("/agents/{key}/runs/{run_id}", response_model=AgentRun)
    def update_run(key: AgentKey, run_id: UUID, value: RunUpdate):
        state = AgentRunState.model_validate(
            value.model_dump(include=set(AgentRunState.model_fields))
        )
        updated = repository.update_run(
            key, run_id, state, value.expected_version, value.worker_id
        )
        if updated.status == "running" and updated.trigger_message_id is not None:
            with expression_lock:
                latest = latest_interactive_runs.get(key)
                if latest is None or updated.created_at >= latest[0]:
                    latest_interactive_runs[key] = (updated.created_at, updated.id)
        if updated.status != "running":
            clear_draft(key, run_id)
        return updated

    @router.post("/agents/{key}/runs/{run_id}/cancel", response_model=AgentRun)
    def cancel_run(key: AgentKey, run_id: UUID):
        clear_draft(key, run_id)
        return repository.cancel_run(key, run_id)

    @router.post("/agents/{key}/runs/{run_id}/messages", response_model=Resource)
    def deliver_run_message(key: AgentKey, run_id: UUID, value: RunDelivery):
        resource = repository.deliver_run_message(
            key,
            run_id,
            value.worker_id,
            value.message,
            value.image_job_id,
            value.plugin_job_id,
        )
        clear_draft(key, run_id)
        return resource

    @router.post(
        "/agents/{key}/runs/{run_id}/image-jobs",
        response_model=ImageJob,
        status_code=201,
    )
    def create_image_job(key: AgentKey, run_id: UUID, value: ImageJobCreate):
        return repository.create_image_job(
            key, run_id, value.id, value.prompt, value.request_id, value.worker_id
        )

    @router.get("/image-jobs", response_model=list[ImageJob])
    def active_image_jobs():
        return repository.active_image_jobs()

    @router.get(
        "/agents/{key}/resources/{conversation_id}/image-jobs",
        response_model=list[ImageJob],
    )
    def conversation_image_jobs(key: AgentKey, conversation_id: UUID):
        return repository.conversation_image_jobs(key, conversation_id)

    @router.get(
        "/agents/{key}/resources/{conversation_id}/task-status",
        response_model=ConversationTaskPage,
    )
    def conversation_task_status(
        key: AgentKey, conversation_id: UUID, offset: Annotated[int, Query(ge=0)] = 0
    ):
        return repository.conversation_task_status(key, conversation_id, offset)

    @router.get("/agents/{key}/image-jobs/{job_id}", response_model=ImageJob)
    def get_image_job(key: AgentKey, job_id: UUID):
        return repository.get_image_job(key, job_id)

    @router.put("/agents/{key}/image-jobs/{job_id}", response_model=ImageJob)
    def update_image_job(key: AgentKey, job_id: UUID, value: ImageJobUpdate):
        state = ImageJobState.model_validate(
            value.model_dump(exclude={"expected_version", "worker_id"})
        )
        return repository.update_image_job(
            key, job_id, state, value.expected_version, value.worker_id
        )

    @router.post("/agents/{key}/image-jobs/{job_id}/cancel", response_model=ImageJob)
    def cancel_image_job(key: AgentKey, job_id: UUID):
        return repository.cancel_image_job(key, job_id)

    @router.post(
        "/agents/{key}/image-jobs/{job_id}/upload/resolve", response_model=ImageJob
    )
    def resolve_image_upload(key: AgentKey, job_id: UUID):
        return files.resolve_image_upload(key, job_id)

    @router.post(
        "/agents/{key}/runs/{run_id}/plugin-jobs",
        response_model=PluginJob,
        status_code=201,
    )
    def create_plugin_job(key: AgentKey, run_id: UUID, value: PluginJobCreate):
        return repository.create_plugin_job(
            key,
            run_id,
            job_id=value.id,
            plugin_slug=value.plugin_slug,
            job_kind=value.job_kind,
            label=value.label,
            prompt=value.prompt,
            input_payload=value.input_payload,
            expects_asset=value.expects_asset,
            hide_tools_on_wake=value.hide_tools_on_wake,
            silent_on_cancel=value.silent_on_cancel,
            request_id=value.request_id,
            worker_id=value.worker_id,
        )

    @router.get("/plugin-jobs", response_model=list[PluginJob])
    def active_plugin_jobs():
        return repository.active_plugin_jobs()

    @router.get(
        "/agents/{key}/resources/{conversation_id}/plugin-jobs",
        response_model=list[PluginJob],
    )
    def conversation_plugin_jobs(key: AgentKey, conversation_id: UUID):
        return repository.conversation_plugin_jobs(key, conversation_id)

    @router.get("/agents/{key}/plugin-jobs/{job_id}", response_model=PluginJob)
    def get_plugin_job(key: AgentKey, job_id: UUID):
        return repository.get_plugin_job(key, job_id)

    @router.put("/agents/{key}/plugin-jobs/{job_id}", response_model=PluginJob)
    def update_plugin_job(key: AgentKey, job_id: UUID, value: PluginJobUpdate):
        state = PluginJobState.model_validate(
            value.model_dump(exclude={"expected_version", "worker_id"})
        )
        return repository.update_plugin_job(
            key, job_id, state, value.expected_version, value.worker_id
        )

    @router.post("/agents/{key}/plugin-jobs/{job_id}/cancel", response_model=PluginJob)
    def cancel_plugin_job(key: AgentKey, job_id: UUID):
        return repository.cancel_plugin_job(key, job_id)

    @router.post(
        "/agents/{key}/plugin-jobs/{job_id}/upload/resolve", response_model=PluginJob
    )
    def resolve_plugin_upload(key: AgentKey, job_id: UUID):
        return files.resolve_plugin_upload(key, job_id)

    @router.get("/pet-jobs", response_model=list[PetJob])
    def active_pet_jobs():
        return repository.active_pet_jobs()

    @router.get("/agents/{key}/pets", response_model=list[PetJob])
    def list_pets(key: AgentKey):
        return repository.list_pets(key)

    @router.post("/agents/{key}/pets", response_model=PetJob, status_code=201)
    def create_pet(key: AgentKey, value: PetCreate):
        return repository.create_pet(key, value.id, value.prompt, value.reference_mode)

    @router.post("/agents/{key}/pets/imports", response_model=PetJob, status_code=201)
    def import_pet(key: AgentKey, value: PetImport):
        return repository.import_pet(key, value.id, value.prompt, value.manifest)

    @router.post(
        "/agents/{key}/pets/{pet_id}/upgrade-v3", response_model=PetJob, status_code=201
    )
    def upgrade_pet(key: AgentKey, pet_id: UUID, value: PetUpgrade):
        return repository.upgrade_pet(key, pet_id, value.id, value.expected_version)

    @router.post(
        "/agents/{key}/pets/{pet_id}/revisions", response_model=PetJob, status_code=201
    )
    def revise_pet(key: AgentKey, pet_id: UUID, value: PetRevision):
        return repository.revise_pet(
            key,
            pet_id,
            value.id,
            value.expected_version,
            value.frame_names,
            value.reason,
        )

    @router.get("/agents/{key}/pets/{pet_id}", response_model=PetJob)
    def get_pet(key: AgentKey, pet_id: UUID):
        return repository.get_pet(key, pet_id)

    @router.put("/agents/{key}/pets/{pet_id}", response_model=PetJob)
    def update_pet(key: AgentKey, pet_id: UUID, value: PetUpdate):
        state = PetState.model_validate(
            value.model_dump(exclude={"expected_version", "worker_id"})
        )
        return repository.update_pet(
            key, pet_id, state, value.expected_version, value.worker_id
        )

    @router.get("/agents/{key}/pet", response_model=PetJob | None)
    def selected_pet(key: AgentKey):
        return repository.selected_pet(key)

    @router.put("/agents/{key}/pet", response_model=PetJob | None)
    def select_pet(key: AgentKey, value: PetSelection):
        return repository.select_pet(key, value.pet_id)

    @router.get("/agents/{key}/stats", response_model=Stats)
    def stats(key: AgentKey):
        return repository.stats(key)

    @router.get("/agents/{key}/activity", response_model=list[Activity])
    def activity(key: AgentKey, limit: Annotated[int, Query(ge=1, le=200)] = 50):
        return repository.activity(key, limit)

    @router.get("/agents/{key}/resources", response_model=list[Resource])
    def list_resources(
        key: AgentKey,
        kind: ResourceKind | None = None,
        q: str = "",
        trash: bool = False,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
        kinds: Annotated[list[ResourceKind] | None, Query()] = None,
        include_superseded: bool = False,
        memory_type: str | None = None,
        profile_slot: str | None = None,
        core_only: bool = False,
    ):
        return repository.list_resources(
            key,
            kind,
            q,
            trash,
            limit,
            offset,
            kinds=kinds,
            include_superseded=include_superseded,
            memory_type=memory_type,
            profile_slot=profile_slot,
            core_only=core_only,
        )

    @router.post(
        "/agents/{key}/memories/recall",
        response_model=MemoryRecallResponse,
    )
    def recall_memories(key: AgentKey, value: MemoryRecallRequest):
        return repository.recall_memories(key, value)

    @router.get(
        "/agents/{key}/memories/duplicates",
        response_model=list[MemoryDuplicatePair],
    )
    def find_memory_duplicates(
        key: AgentKey,
        min_similarity: Annotated[float, Query(ge=0.5, le=1.0)] = 0.78,
        limit: Annotated[int, Query(ge=1, le=50)] = 20,
    ):
        return repository.find_memory_duplicates(
            key, min_similarity=min_similarity, limit=limit
        )

    @router.post(
        "/agents/{key}/memories/{resource_id}/supersede",
        response_model=MemorySupersedeResult,
    )
    def supersede_memory(key: AgentKey, resource_id: UUID, value: MemorySupersedeInput):
        return repository.supersede_memory(key, resource_id, value)

    @router.get(
        "/agents/{key}/memory-observations",
        response_model=list[MemoryObservation],
    )
    def list_memory_observations(
        key: AgentKey,
        include_compacted: bool = False,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ):
        return repository.list_memory_observations(
            key, include_compacted=include_compacted, limit=limit
        )

    @router.post(
        "/agents/{key}/memory-observations",
        response_model=MemoryObservation,
        status_code=201,
    )
    def create_memory_observation(key: AgentKey, value: MemoryObservationInput):
        return repository.create_memory_observation(key, value)

    @router.post(
        "/agents/{key}/memory-observations/reflect",
        response_model=list[MemoryObservation],
    )
    def reflect_memory_observations(
        key: AgentKey, value: MemoryObservationReflectInput
    ):
        return repository.reflect_memory_observations(key, value)

    @router.post("/agents/{key}/resources", response_model=Resource, status_code=201)
    def create_resource(
        key: AgentKey,
        value: ResourceInput,
        preserve_memory_snapshot: bool = False,
    ):
        return repository.create_resource(
            key, value, preserve_memory_snapshot=preserve_memory_snapshot
        )

    @router.post(
        "/agents/{key}/resources/{conversation_id}/messages/{message_id}/document",
        response_model=Resource,
    )
    def save_chat_result(
        key: AgentKey,
        conversation_id: UUID,
        message_id: UUID,
        value: ChatResultInput,
    ):
        return repository.save_chat_result(
            key, conversation_id, message_id, value.title
        )

    @router.get("/agents/{key}/resources/{resource_id}", response_model=Resource)
    def get_resource(
        key: AgentKey,
        resource_id: UUID,
        uncompacted_only: bool = False,
    ):
        return repository.get_resource(
            key, resource_id, uncompacted_only=uncompacted_only
        )

    @router.put("/agents/{key}/resources/{resource_id}", response_model=Resource)
    def update_resource(
        key: AgentKey,
        resource_id: UUID,
        value: ResourceUpdate,
        preserve_memory_snapshot: bool = False,
    ):
        fields = value.model_dump(exclude={"expected_version"})
        for name in {
            "pinned",
            "memory_type",
            "profile_slot",
            "entities",
            "cues",
            "valid_from",
            "valid_until",
            "superseded_by_id",
            "supersedes_id",
            "confidence",
            "source_conversation_id",
            "source_message_id",
            "last_recalled_at",
            "recall_count",
            "compacted_summary",
            "compacted_through_message_id",
            "compacted_at",
            "memory_extracted_through_message_id",
            "core_memories_snapshot",
            "core_memories_refreshed_at",
        } - value.model_fields_set:
            # Leave unset fields out so saved pin, compaction, and memory state are kept.
            fields.pop(name, None)
        content = resource_input_adapter.validate_python(fields)
        return repository.update_resource(
            key,
            resource_id,
            content,
            value.expected_version,
            preserve_memory_snapshot=preserve_memory_snapshot,
        )

    @router.delete("/agents/{key}/resources/{resource_id}", response_model=Resource)
    def trash_resource(
        key: AgentKey,
        resource_id: UUID,
        expected_version: Annotated[int, Query(ge=1)],
        preserve_memory_snapshot: bool = False,
    ):
        return repository.trash_resource(
            key,
            resource_id,
            expected_version,
            preserve_memory_snapshot=preserve_memory_snapshot,
        )

    @router.post(
        "/agents/{key}/resources/{resource_id}/restore", response_model=Resource
    )
    def restore_resource(
        key: AgentKey,
        resource_id: UUID,
        value: VersionInput,
        preserve_memory_snapshot: bool = False,
    ):
        return repository.restore_resource(
            key,
            resource_id,
            value.expected_version,
            preserve_memory_snapshot=preserve_memory_snapshot,
        )

    @router.get(
        "/agents/{key}/resources/{resource_id}/versions",
        response_model=list[ResourceVersion],
    )
    def versions(key: AgentKey, resource_id: UUID):
        return repository.versions(key, resource_id)

    @router.post(
        "/agents/{key}/resources/{resource_id}/versions/{version}/restore",
        response_model=Resource,
    )
    def restore_version(
        key: AgentKey,
        resource_id: UUID,
        version: int,
        value: VersionInput,
        preserve_memory_snapshot: bool = False,
    ):
        return repository.restore_version(
            key,
            resource_id,
            version,
            value.expected_version,
            preserve_memory_snapshot=preserve_memory_snapshot,
        )

    @router.post(
        "/agents/{key}/resources/{resource_id}/messages", response_model=Resource
    )
    def append_message(key: AgentKey, resource_id: UUID, value: MessageAppend):
        return repository.append_message(
            key, resource_id, value.message, value.expected_version
        )

    @router.put(
        "/agents/{key}/resources/{resource_id}/compaction", response_model=Resource
    )
    def update_conversation_compaction(
        key: AgentKey, resource_id: UUID, value: ConversationCompactionUpdate
    ):
        return repository.update_conversation_compaction(key, resource_id, value)

    @router.put(
        "/agents/{key}/resources/{resource_id}/memory-state", response_model=Resource
    )
    def update_conversation_memory_state(
        key: AgentKey, resource_id: UUID, value: ConversationMemoryStateUpdate
    ):
        return repository.update_conversation_memory_state(key, resource_id, value)

    @router.get("/agents/{key}/assets", response_model=list[Asset])
    def list_assets(
        key: AgentKey,
        images: bool = False,
        trash: bool = False,
        q: str = "",
        limit: Annotated[int | None, Query(ge=1, le=200)] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return repository.list_assets(key, images, trash, q, limit, offset)

    @router.post("/agents/{key}/assets", response_model=Asset, status_code=201)
    def upload_asset(
        key: AgentKey,
        file: Annotated[UploadFile, File()],
        title: Annotated[str | None, Form()] = None,
        tags: Annotated[str, Form()] = "[]",
        sources: Annotated[str, Form()] = "[]",
        asset_id: Annotated[UUID | None, Form()] = None,
        image_job_id: Annotated[UUID | None, Form()] = None,
        plugin_job_id: Annotated[UUID | None, Form()] = None,
        folder_id: Annotated[UUID | None, Form()] = None,
    ):
        try:
            metadata = AssetMetadata(
                title=title or safe_filename(file.filename),
                tags=json.loads(tags),
                sources=json.loads(sources),
                folder_id=folder_id,
            )
        except (json.JSONDecodeError, ValidationError) as error:
            raise StorageError(
                "Upload title, tags or sources are invalid", 422
            ) from error
        return files.upload(
            key,
            file.file,
            file.filename,
            metadata,
            asset_id,
            image_job_id,
            plugin_job_id,
        )

    @router.get("/agents/{key}/assets/{asset_id}", response_model=Asset)
    def get_asset(key: AgentKey, asset_id: UUID):
        return repository.get_asset(key, asset_id)

    @router.get("/agents/{key}/assets/{asset_id}/content")
    def asset_content(key: AgentKey, asset_id: UUID, download: bool = False):
        asset = repository.get_asset(key, asset_id)
        path = files.blob_path(asset.id)
        if not path.is_file():
            raise StorageError("Stored file is missing", 404)
        return FileResponse(
            path,
            media_type=asset.media_type,
            filename=asset.filename,
            content_disposition_type="inline"
            if inline_media(asset) and not download
            else "attachment",
            headers={
                "Cache-Control": "private, no-store",
            },
        )

    @router.put("/agents/{key}/assets/{asset_id}", response_model=Asset)
    def update_asset(key: AgentKey, asset_id: UUID, value: AssetUpdate):
        fields = value.model_dump(exclude={"expected_version"})
        for name in {"pinned", "folder_id"} - value.model_fields_set:
            # Leave it unset so the saved value is kept.
            del fields[name]
        metadata = AssetMetadata.model_validate(fields)
        return repository.update_asset(key, asset_id, metadata, value.expected_version)

    @router.delete("/agents/{key}/assets/{asset_id}", response_model=Asset)
    def trash_asset(
        key: AgentKey, asset_id: UUID, expected_version: Annotated[int, Query(ge=1)]
    ):
        return repository.trash_asset(key, asset_id, expected_version)

    @router.post("/agents/{key}/assets/{asset_id}/restore", response_model=Asset)
    def restore_asset(key: AgentKey, asset_id: UUID, value: VersionInput):
        return repository.restore_asset(key, asset_id, value.expected_version)

    @router.get("/agents/{key}/export")
    def export(key: AgentKey):
        path = files.export(key)
        return ExportResponse(
            path, media_type="application/zip", filename=f"tsuchi-{key}.zip"
        )

    @router.get("/mcp-servers", response_model=list[McpServer])
    def list_mcp_servers():
        return repository.list_mcp_servers()

    @router.post("/mcp-servers", response_model=McpServer, status_code=201)
    def create_mcp_server(value: McpServerInput):
        return repository.create_mcp_server(value)

    @router.get("/mcp-servers/{server_id}", response_model=McpServer)
    def get_mcp_server(server_id: UUID):
        return repository.get_mcp_server(server_id)

    @router.put("/mcp-servers/{server_id}", response_model=McpServer)
    def update_mcp_server(server_id: UUID, value: McpServerUpdate):
        return repository.update_mcp_server(server_id, value)

    @router.delete("/mcp-servers/{server_id}", status_code=204)
    def delete_mcp_server(server_id: UUID):
        repository.delete_mcp_server(server_id)

    @router.post("/mcp-oauth-states", response_model=McpOAuthState, status_code=201)
    def save_mcp_oauth_state(value: McpOAuthState):
        return repository.save_mcp_oauth_state(value)

    @router.post("/mcp-oauth-states/{state}/consume", response_model=McpOAuthState)
    def consume_mcp_oauth_state(state: str):
        return repository.consume_mcp_oauth_state(state)

    @router.get("/t3-watches", response_model=list[T3ThreadWatch])
    def list_t3_watches(
        status: Literal["watching", "delivered", "dropped"] | None = None,
    ):
        return repository.list_t3_watches(status)

    @router.post("/t3-watches", response_model=T3ThreadWatch, status_code=201)
    def upsert_t3_watch(value: T3ThreadWatchInput):
        return repository.upsert_t3_watch(value)

    @router.put("/t3-watches/{watch_id}", response_model=T3ThreadWatch)
    def update_t3_watch(watch_id: UUID, value: T3ThreadWatchUpdate):
        return repository.update_t3_watch(watch_id, value)

    @router.get("/builtin-plugins", response_model=list[BuiltinPluginState])
    def list_builtin_plugins():
        return repository.list_builtin_plugins()

    @router.get("/builtin-plugins/{slug}", response_model=BuiltinPluginState)
    def get_builtin_plugin(slug: BuiltinPluginSlug):
        return repository.get_builtin_plugin(slug)

    @router.put("/builtin-plugins/{slug}", response_model=BuiltinPluginState)
    def upsert_builtin_plugin(slug: BuiltinPluginSlug, value: BuiltinPluginStateInput):
        return repository.upsert_builtin_plugin(slug, value)

    @router.get("/mcp-event-subscriptions", response_model=list[McpEventSubscription])
    def list_mcp_event_subscriptions(
        server_id: UUID | None = None,
        status: McpEventSubscriptionStatus | None = None,
    ):
        return repository.list_mcp_event_subscriptions(
            server_id=server_id, status=status
        )

    @router.post(
        "/mcp-event-subscriptions",
        response_model=McpEventSubscription,
        status_code=201,
    )
    def create_mcp_event_subscription(value: McpEventSubscriptionInput):
        return repository.create_mcp_event_subscription(value)

    @router.get(
        "/mcp-event-subscriptions/{subscription_id}",
        response_model=McpEventSubscription,
    )
    def get_mcp_event_subscription(subscription_id: UUID):
        return repository.get_mcp_event_subscription(subscription_id)

    @router.put(
        "/mcp-event-subscriptions/{subscription_id}",
        response_model=McpEventSubscription,
    )
    def update_mcp_event_subscription(
        subscription_id: UUID, value: McpEventSubscriptionUpdate
    ):
        return repository.update_mcp_event_subscription(subscription_id, value)

    @router.delete("/mcp-event-subscriptions/{subscription_id}", status_code=204)
    def delete_mcp_event_subscription(subscription_id: UUID):
        repository.delete_mcp_event_subscription(subscription_id)

    @router.get("/plugin-watches", response_model=list[PluginWatch])
    def list_plugin_watches(
        status: PluginWatchStatus | None = None,
        server_id: UUID | None = None,
        mode: PluginWatchMode | None = None,
        subscription_id: UUID | None = None,
    ):
        return repository.list_plugin_watches(
            status=status,
            server_id=server_id,
            mode=mode,
            subscription_id=subscription_id,
        )

    @router.post("/plugin-watches", response_model=PluginWatch, status_code=201)
    def upsert_plugin_watch(value: PluginWatchInput):
        return repository.upsert_plugin_watch(value)

    @router.put("/plugin-watches/{watch_id}", response_model=PluginWatch)
    def update_plugin_watch(watch_id: UUID, value: PluginWatchUpdate):
        return repository.update_plugin_watch(watch_id, value)

    @router.get("/group-chat/rooms/default", response_model=GroupChatRoom)
    def default_group_chat_room():
        return repository.get_or_create_default_group_chat_room()

    @router.get(
        "/group-chat/direct-rooms", response_model=list[GroupChatDirectRoomSummary]
    )
    def list_direct_group_chat_rooms():
        return repository.list_direct_group_chat_rooms()

    @router.post(
        "/group-chat/participants/{participant_id}/direct-room",
        response_model=GroupChatRoom,
    )
    def direct_group_chat_room(participant_id: UUID):
        return repository.get_or_create_direct_group_chat_room(participant_id)

    @router.get("/group-chat/rooms/{room_id}", response_model=GroupChatRoom)
    def get_group_chat_room(room_id: UUID):
        return repository.get_group_chat_room(room_id)

    @router.put("/group-chat/rooms/{room_id}", response_model=GroupChatRoom)
    def update_group_chat_room(room_id: UUID, value: GroupChatRoomUpdate):
        return repository.update_group_chat_room(room_id, value)

    @router.get(
        "/group-chat/rooms/{room_id}/participants",
        response_model=list[GroupChatParticipant],
    )
    def list_group_chat_participants(room_id: UUID):
        return repository.list_group_chat_participants(room_id)

    @router.post(
        "/group-chat/rooms/{room_id}/participants",
        response_model=GroupChatParticipant,
        status_code=201,
    )
    def create_group_chat_participant(room_id: UUID, value: GroupChatParticipantInput):
        return repository.create_group_chat_participant(room_id, value)

    @router.put(
        "/group-chat/rooms/{room_id}/participants/{participant_id}",
        response_model=GroupChatParticipant,
    )
    def update_group_chat_participant(
        room_id: UUID, participant_id: UUID, value: GroupChatParticipantUpdate
    ):
        return repository.update_group_chat_participant(room_id, participant_id, value)

    @router.post(
        "/group-chat/rooms/{room_id}/participants/{participant_id}/touch",
        response_model=GroupChatParticipant,
    )
    def touch_group_chat_participant(
        room_id: UUID, participant_id: UUID, value: GroupChatParticipantTouch
    ):
        return repository.touch_group_chat_participant(room_id, participant_id, value)

    @router.post(
        "/group-chat/participants/authenticate",
        response_model=GroupChatParticipant,
    )
    def authenticate_group_chat_participant(value: GroupChatTokenAuth):
        return repository.authenticate_group_chat_token(value.token_hash)

    @router.get(
        "/group-chat/rooms/{room_id}/messages", response_model=GroupChatMessagesPage
    )
    def list_group_chat_messages(
        room_id: UUID,
        after_seq: Annotated[int | None, Query(ge=0)] = None,
        before_seq: Annotated[int | None, Query(ge=1)] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ):
        return repository.list_group_chat_messages(
            room_id, after_seq=after_seq, before_seq=before_seq, limit=limit
        )

    @router.post(
        "/group-chat/rooms/{room_id}/messages",
        response_model=GroupChatMessageWriteResult,
        status_code=201,
    )
    def create_group_chat_message(room_id: UUID, value: GroupChatMessageInput):
        return repository.create_group_chat_message(room_id, value)

    @router.get(
        "/group-chat/rooms/{room_id}/subscriptions",
        response_model=list[GroupChatEventSubscription],
    )
    def list_group_chat_subscriptions(
        room_id: UUID,
        participant_id: UUID | None = None,
        status: GroupChatSubscriptionStatus | None = None,
    ):
        return repository.list_group_chat_subscriptions(
            room_id, participant_id=participant_id, status=status
        )

    @router.post(
        "/group-chat/rooms/{room_id}/subscriptions",
        response_model=GroupChatEventSubscription,
        status_code=201,
    )
    def create_group_chat_subscription(
        room_id: UUID, value: GroupChatEventSubscriptionInput
    ):
        return repository.create_group_chat_subscription(room_id, value)

    @router.get(
        "/group-chat/subscriptions/{subscription_id}",
        response_model=GroupChatEventSubscription,
    )
    def get_group_chat_subscription(subscription_id: UUID):
        return repository.get_group_chat_subscription(subscription_id)

    @router.put(
        "/group-chat/subscriptions/{subscription_id}",
        response_model=GroupChatEventSubscription,
    )
    def update_group_chat_subscription(
        subscription_id: UUID, value: GroupChatEventSubscriptionUpdate
    ):
        return repository.update_group_chat_subscription(subscription_id, value)

    @router.delete("/group-chat/subscriptions/{subscription_id}", status_code=204)
    def revoke_group_chat_subscription(
        subscription_id: UUID, participant_id: UUID | None = None
    ):
        repository.revoke_group_chat_subscription(
            subscription_id, participant_id=participant_id
        )

    @router.get(
        "/group-chat/webhook-deliveries",
        response_model=list[GroupChatWebhookDelivery],
    )
    def list_group_chat_webhook_deliveries(
        status: GroupChatDeliveryStatus | None = None,
        due_before: datetime | None = None,
        room_id: UUID | None = None,
        participant_id: UUID | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
    ):
        return repository.list_group_chat_webhook_deliveries(
            status=status,
            due_before=due_before,
            room_id=room_id,
            participant_id=participant_id,
            limit=limit,
        )

    @router.put(
        "/group-chat/webhook-deliveries/{delivery_id}",
        response_model=GroupChatWebhookDelivery,
    )
    def update_group_chat_webhook_delivery(
        delivery_id: UUID, value: GroupChatWebhookDeliveryUpdate
    ):
        return repository.update_group_chat_webhook_delivery(delivery_id, value)

    @router.post(
        "/group-chat/oauth/clients",
        response_model=GroupChatOAuthClient,
        status_code=201,
    )
    def save_group_chat_oauth_client(value: GroupChatOAuthClientInput):
        return repository.save_group_chat_oauth_client(value)

    @router.get(
        "/group-chat/oauth/clients/{client_id:path}",
        response_model=GroupChatOAuthClient,
    )
    def get_group_chat_oauth_client(client_id: str):
        return repository.get_group_chat_oauth_client(client_id)

    @router.post(
        "/group-chat/oauth/codes",
        response_model=GroupChatOAuthCode,
        status_code=201,
    )
    def save_group_chat_oauth_code(value: GroupChatOAuthCodeInput):
        return repository.save_group_chat_oauth_code(value)

    @router.post(
        "/group-chat/oauth/codes/consume",
        response_model=GroupChatOAuthCode,
    )
    def consume_group_chat_oauth_code(value: GroupChatOAuthCodeConsume):
        return repository.consume_group_chat_oauth_code(value.code_hash)

    @router.post(
        "/group-chat/oauth/tokens",
        response_model=GroupChatOAuthToken,
        status_code=201,
    )
    def create_group_chat_oauth_token(value: GroupChatOAuthTokenInput):
        return repository.create_group_chat_oauth_token(value)

    @router.post(
        "/group-chat/oauth/tokens/refresh",
        response_model=GroupChatOAuthToken,
    )
    def refresh_group_chat_oauth_token(value: GroupChatOAuthTokenRefresh):
        return repository.refresh_group_chat_oauth_token(value)

    # ── Native Work storage routes ───────────────────────────────────────────

    @router.get("/work/machines", response_model=list[WorkMachine])
    def list_work_machines():
        return repository.list_work_machines()

    @router.post("/work/machines", response_model=WorkMachine)
    def register_work_machine(value: WorkMachineRegister):
        return repository.register_work_machine(value)

    @router.get("/work/machines/{machine_id}", response_model=WorkMachine)
    def get_work_machine(machine_id: UUID):
        return repository.get_work_machine(machine_id)

    @router.post("/work/machines/{machine_id}/heartbeat", response_model=WorkMachine)
    def heartbeat_work_machine(
        machine_id: UUID, value: WorkMachineHeartbeat | None = None
    ):
        return repository.heartbeat_work_machine(
            machine_id, value or WorkMachineHeartbeat()
        )

    @router.post("/work/machines/{machine_id}/offline", response_model=WorkMachine)
    def mark_work_machine_offline(machine_id: UUID):
        return repository.mark_work_machine_offline(machine_id)

    @router.put("/work/machines/{machine_id}", response_model=WorkMachine)
    def update_work_machine(machine_id: UUID, value: WorkMachineUpdate):
        return repository.update_work_machine(machine_id, value)

    @router.delete("/work/machines/{machine_id}", status_code=204)
    def delete_work_machine(machine_id: UUID):
        repository.delete_work_machine(machine_id)

    @router.get("/work/projects", response_model=list[WorkProject])
    def list_work_projects(machine_id: UUID | None = None):
        return repository.list_work_projects(machine_id)

    @router.post("/work/projects", response_model=WorkProject, status_code=201)
    def create_work_project(value: WorkProjectInput):
        return repository.create_work_project(value)

    @router.get("/work/projects/{project_id}", response_model=WorkProject)
    def get_work_project(project_id: UUID):
        return repository.get_work_project(project_id)

    @router.put("/work/projects/{project_id}", response_model=WorkProject)
    def update_work_project(project_id: UUID, value: WorkProjectUpdate):
        return repository.update_work_project(project_id, value)

    @router.delete("/work/projects/{project_id}", status_code=204)
    def delete_work_project(project_id: UUID, force: bool = False):
        repository.delete_work_project(project_id, force=force)

    @router.get("/work/threads", response_model=list[WorkThread])
    def list_work_threads(
        bucket: WorkBucket | None = None,
        project_id: UUID | None = None,
        machine_id: UUID | None = None,
        parent_thread_id: UUID | None = None,
        include_subagents: bool = False,
        q: str = "",
        limit: Annotated[int, Query(ge=1, le=500)] = 200,
    ):
        return repository.list_work_threads(
            bucket=bucket,
            project_id=project_id,
            machine_id=machine_id,
            parent_thread_id=parent_thread_id,
            include_subagents=include_subagents,
            query=q,
            limit=limit,
        )

    @router.post("/work/threads", response_model=WorkThread, status_code=201)
    def create_work_thread(value: WorkThreadInput):
        return repository.create_work_thread(value)

    @router.post("/work/threads/wake-snoozed", response_model=list[WorkThread])
    def wake_snoozed_work_threads():
        return repository.wake_snoozed_work_threads()

    @router.get("/work/threads/{thread_id}", response_model=WorkThread)
    def get_work_thread(thread_id: UUID):
        return repository.get_work_thread(thread_id)

    @router.put("/work/threads/{thread_id}", response_model=WorkThread)
    def update_work_thread(thread_id: UUID, value: WorkThreadUpdate):
        return repository.update_work_thread(thread_id, value)

    @router.post("/work/threads/{thread_id}/organize", response_model=WorkThread)
    def organize_work_thread(thread_id: UUID, value: WorkThreadOrganize):
        return repository.organize_work_thread(thread_id, value)

    @router.delete("/work/threads/{thread_id}", status_code=204)
    def delete_work_thread(thread_id: UUID):
        repository.delete_work_thread(thread_id)

    @router.post(
        "/work/threads/{thread_id}/pending-requests", response_model=WorkThread
    )
    def upsert_work_pending_request(thread_id: UUID, value: WorkPendingRequest):
        thread = repository.upsert_work_pending_request(thread_id, value)
        if thread.origin_agent_key and any(
            request.id == value.id
            and request.kind == "approval"
            and request.status == "pending"
            for request in thread.pending_requests
        ):
            activity_expression(
                thread.origin_agent_key, "startled", thread.origin_conversation_id
            )
        return thread

    @router.post(
        "/work/threads/{thread_id}/pending-requests/{request_id}/respond",
        response_model=WorkThread,
    )
    def respond_work_pending_request(
        thread_id: UUID, request_id: str, value: WorkPendingRequestResponse
    ):
        return repository.respond_work_pending_request(thread_id, request_id, value)

    @router.get("/work/runs", response_model=list[WorkRun])
    def list_work_runs(
        thread_id: UUID | None = None,
        active_only: bool = False,
        machine_id: UUID | None = None,
    ):
        return repository.list_work_runs(
            thread_id=thread_id, active_only=active_only, machine_id=machine_id
        )

    @router.post("/work/runs/claim", response_model=WorkRun | None)
    def claim_work_run(value: WorkRunClaimInput):
        return repository.claim_work_run(value)

    @router.get("/work/threads/{thread_id}/runs", response_model=list[WorkRun])
    def list_thread_work_runs(thread_id: UUID):
        return repository.list_work_runs(thread_id=thread_id)

    @router.post(
        "/work/threads/{thread_id}/runs", response_model=WorkRun, status_code=201
    )
    def create_work_run(thread_id: UUID, value: WorkRunInput):
        return repository.create_work_run(thread_id, value)

    @router.get("/work/runs/{run_id}", response_model=WorkRun)
    def get_work_run(run_id: UUID):
        return repository.get_work_run(run_id)

    @router.put("/work/runs/{run_id}", response_model=WorkRun)
    def update_work_run(run_id: UUID, value: WorkRunUpdate):
        run = repository.update_work_run(run_id, value)
        if run.status == "completed":
            try:
                thread = repository.get_work_thread(run.thread_id)
            except Exception:
                logger.debug(
                    "Work completion expression skipped for run %s",
                    run.id,
                    exc_info=True,
                )
            else:
                if thread.origin_agent_key:
                    activity_expression(
                        thread.origin_agent_key, "happy", thread.origin_conversation_id
                    )
        return run

    @router.post("/work/runs/{run_id}/cancel", response_model=WorkRun)
    def cancel_work_run(run_id: UUID):
        return repository.cancel_work_run(run_id)

    @router.get(
        "/work/threads/{thread_id}/activity", response_model=list[WorkActivityItem]
    )
    def list_work_activity(
        thread_id: UUID,
        after_position: int = -1,
        before_position: int | None = None,
        tail: bool = False,
        limit: Annotated[int, Query(ge=1, le=500)] = 200,
    ):
        return repository.list_work_activity(
            thread_id,
            after_position=after_position,
            before_position=before_position,
            tail=tail,
            limit=limit,
        )

    @router.post(
        "/work/threads/{thread_id}/activity",
        response_model=list[WorkActivityItem],
        status_code=201,
    )
    def append_work_activity(thread_id: UUID, items: list[WorkActivityInput]):
        return repository.append_work_activity(thread_id, items)

    @router.get("/profile", response_model=UserProfile)
    def get_user_profile():
        return repository.get_user_profile()

    @router.put("/profile", response_model=UserProfile)
    def update_user_profile(value: UserProfileUpdate):
        return repository.update_user_profile(value)

    @router.get("/work/harnesses", response_model=list[WorkHarnessConfig])
    def list_work_harnesses():
        return repository.list_work_harnesses()

    @router.get("/work/harnesses/{harness}", response_model=WorkHarnessConfig | None)
    def get_work_harness(harness: WorkHarnessId):
        return repository.get_work_harness(harness)

    @router.put("/work/harnesses/{harness}", response_model=WorkHarnessConfig)
    def put_work_harness(harness: WorkHarnessId, value: WorkHarnessConfigInput):
        return repository.put_work_harness(harness, value)

    @router.delete("/work/harnesses/{harness}", status_code=204)
    def delete_work_harness(harness: WorkHarnessId):
        repository.delete_work_harness(harness)

    @router.get("/work/settings", response_model=WorkSettings)
    def get_work_settings():
        return repository.get_work_settings()

    @router.put("/work/settings", response_model=WorkSettings)
    def update_work_settings(value: WorkSettingsUpdate):
        return repository.update_work_settings(value)

    @router.get("/work/sync/snapshot", response_model=WorkSyncSnapshot)
    def get_work_sync_snapshot(
        machine_id: UUID,
        include_activity: bool = True,
    ):
        return repository.get_work_sync_snapshot(
            machine_id, include_activity=include_activity
        )

    @router.post("/work/sync", response_model=WorkSyncResponse)
    def sync_work_machine(value: WorkSyncRequest):
        return repository.sync_work_machine(value)

    @router.post("/work/sync/import", response_model=WorkSyncSnapshot)
    def import_work_sync_snapshot(value: WorkSyncImportRequest):
        return repository.import_work_sync_snapshot(value)

    # ── Owner Authentication & Sessions ──────────────────────────────────────

    @router.get("/owner-auth/status", response_model=OwnerAuthRecord)
    def get_owner_auth_status():
        return repository.get_owner_auth_status()

    @router.put("/owner-auth/password", response_model=OwnerAuthRecord)
    def set_owner_password(value: OwnerPasswordUpdate):
        return repository.set_owner_password(value)

    @router.delete("/owner-auth/password", response_model=OwnerSessionsRevoked)
    def delete_owner_password():
        return repository.delete_owner_password()

    @router.post(
        "/owner-auth/verify-password", response_model=OwnerPasswordVerifyResult
    )
    def verify_owner_password(value: OwnerPasswordVerify):
        return repository.verify_owner_password(value.password)

    @router.post("/owner-auth/sessions", response_model=OwnerSession, status_code=201)
    def create_owner_session(value: OwnerSessionInput):
        return repository.create_owner_session(value)

    @router.post("/owner-auth/sessions/resolve", response_model=OwnerSession | None)
    def resolve_owner_session(value: OwnerSessionResolve):
        return repository.resolve_owner_session(
            value.token_hash,
            touch=value.touch,
            extend_ttl_seconds=value.extend_ttl_seconds,
        )

    @router.get("/owner-auth/sessions", response_model=list[OwnerSession])
    def list_owner_sessions(
        kind: OwnerSessionKind | None = None, machine_id: UUID | None = None
    ):
        return repository.list_owner_sessions(kind=kind, machine_id=machine_id)

    @router.delete("/owner-auth/sessions/{session_id}", status_code=204)
    def revoke_owner_session(session_id: UUID):
        repository.revoke_owner_session(session_id)

    @router.delete(
        "/owner-auth/machines/{machine_id}/sessions",
        response_model=OwnerSessionsRevoked,
    )
    def revoke_work_machine_sessions(machine_id: UUID):
        return repository.revoke_work_machine_sessions(machine_id)

    @router.delete("/owner-auth/sessions", response_model=OwnerSessionsRevoked)
    def revoke_all_owner_sessions(except_session_id: UUID | None = None):
        return repository.revoke_all_owner_sessions(except_session_id=except_session_id)

    # ── Remote Access Settings ───────────────────────────────────────────────

    @router.get("/remote-access", response_model=RemoteAccessSettings)
    def get_remote_access_settings():
        return repository.get_remote_access_settings()

    @router.put("/remote-access", response_model=RemoteAccessSettings)
    def update_remote_access_settings(value: RemoteAccessSettingsUpdate):
        return repository.update_remote_access_settings(value)

    # ── Agent Routines, Routine Runs, and Heartbeat State ────────────────────

    @router.get("/runners/{runner_id}/due-routines", response_model=list[AgentRoutine])
    def list_runner_due_routines(
        runner_id: AgentKey,
        due_before: datetime | None = None,
    ):
        return repository.list_runner_due_routines(runner_id, due_before=due_before)

    @router.post(
        "/runners/{runner_id}/routine-runs/claim", response_model=RoutineRun | None
    )
    def claim_routine_run(runner_id: AgentKey, value: RoutineRunClaim):
        return repository.claim_routine_run(runner_id, value)

    @router.get("/agents/{key}/routines", response_model=list[AgentRoutine])
    def list_routines(
        key: AgentKey,
        due_before: datetime | None = None,
        q: str = "",
    ):
        return repository.list_routines(key, due_before=due_before, query=q)

    @router.post("/agents/{key}/routines", response_model=AgentRoutine, status_code=201)
    def create_routine(key: AgentKey, value: AgentRoutineInput):
        return repository.create_routine(key, value)

    @router.get("/agents/{key}/routines/{routine_id}", response_model=AgentRoutine)
    def get_routine(key: AgentKey, routine_id: UUID):
        return repository.get_routine(key, routine_id)

    @router.put("/agents/{key}/routines/{routine_id}", response_model=AgentRoutine)
    def update_routine(key: AgentKey, routine_id: UUID, value: AgentRoutineUpdate):
        return repository.update_routine(key, routine_id, value)

    @router.delete("/agents/{key}/routines/{routine_id}", status_code=204)
    def delete_routine(
        key: AgentKey,
        routine_id: UUID,
        expected_version: Annotated[int | None, Query(ge=1)] = None,
    ):
        repository.delete_routine(key, routine_id, expected_version=expected_version)

    @router.post(
        "/agents/{key}/routines/{routine_id}/trigger",
        response_model=RoutineTriggerResult,
    )
    def trigger_routine(
        key: AgentKey,
        routine_id: UUID,
        value: RoutineTriggerInput | None = None,
    ):
        return repository.trigger_routine(key, routine_id, value)

    @router.get("/agents/{key}/routine-runs", response_model=RoutineRunPage)
    def list_routine_runs(
        key: AgentKey,
        bucket: RoutineRunBucket | None = None,
        routine_id: UUID | None = None,
        status: RoutineRunStatus | None = None,
        source: RoutineRunSource | None = None,
        q: str = "",
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
        cursor: str | None = None,
    ):
        return repository.list_routine_runs(
            key,
            bucket=bucket,
            routine_id=routine_id,
            status=status,
            source=source,
            query=q,
            limit=limit,
            offset=offset,
            cursor=cursor,
        )

    @router.post(
        "/agents/{key}/routine-runs", response_model=RoutineRun, status_code=201
    )
    def create_routine_run(key: AgentKey, value: RoutineRunCreate):
        return repository.create_routine_run(key, value)

    @router.get("/agents/{key}/routine-runs/{run_id}", response_model=RoutineRun)
    def get_routine_run(key: AgentKey, run_id: UUID):
        return repository.get_routine_run(key, run_id)

    @router.put("/agents/{key}/routine-runs/{run_id}", response_model=RoutineRun)
    def update_routine_run(key: AgentKey, run_id: UUID, value: RoutineRunUpdate):
        run = repository.update_routine_run(key, run_id, value)
        if value.status == "completed" and run.status == "completed":
            activity_expression(key, "proud")
        return run

    @router.post(
        "/agents/{key}/routine-runs/{run_id}/primary-chat-deliveries",
        response_model=RoutineRun,
    )
    def record_routine_run_primary_chat_delivery(
        key: AgentKey, run_id: UUID, value: RoutinePrimaryChatDelivery
    ):
        return repository.record_routine_run_primary_chat_delivery(
            key, run_id, value.worker_id, value.message_id
        )

    @router.post("/agents/{key}/routine-runs/{run_id}/stop", response_model=RoutineRun)
    def stop_routine_run(key: AgentKey, run_id: UUID):
        return repository.stop_routine_run(key, run_id)

    @router.post(
        "/agents/{key}/routine-runs/{run_id}/acknowledge", response_model=RoutineRun
    )
    def acknowledge_routine_run_error(key: AgentKey, run_id: UUID):
        return repository.acknowledge_routine_run_error(key, run_id)

    @router.post(
        "/agents/{key}/routine-runs/{run_id}/events", response_model=RoutineRun
    )
    def enqueue_routine_run_event(
        key: AgentKey, run_id: UUID, value: RoutineRunEventInput
    ):
        return repository.enqueue_routine_run_event(key, run_id, value)

    @router.get(
        "/agents/{key}/pet-expression", response_model=PetExpressionState | None
    )
    def get_pet_expression(key: AgentKey):
        repository.get_agent(key)
        with expression_lock:
            return active_expression(key)

    @router.put(
        "/agents/{key}/pet-expression", response_model=PetExpressionState | None
    )
    def put_pet_expression(
        key: AgentKey, value: PetExpressionState, run_id: UUID | None = None
    ):
        repository.get_agent(key)
        return publish_expression(key, value, run_id=run_id)

    @router.delete("/agents/{key}/pet-expression", status_code=204)
    def delete_pet_expression(key: AgentKey):
        repository.get_agent(key)
        with expression_lock:
            pet_expressions.pop(key, None)

    @router.get("/agents/{key}/heartbeat", response_model=AgentHeartbeatState)
    def get_heartbeat_state(key: AgentKey):
        return with_heartbeat_pulse(repository.get_heartbeat_state(key))

    @router.put("/agents/{key}/heartbeat", response_model=AgentHeartbeatState)
    def update_heartbeat_state(key: AgentKey, value: AgentHeartbeatStateUpdate):
        updated = repository.update_heartbeat_state(key, value)
        if value.clear_pulse:
            clear_agent_pulse(key)
        if (
            value.last_wake_at is not None
            and updated.last_wake_at == value.last_wake_at
        ):
            activity_expression(key, "startled", source="heartbeat")
        return with_heartbeat_pulse(updated)

    @router.put("/agents/{key}/heartbeat/pulse", response_model=AgentHeartbeatState)
    def update_heartbeat_pulse(key: AgentKey, value: AgentHeartbeatPulseUpdate):
        state = repository.get_heartbeat_state(key)
        now = utc_now()
        with heartbeat_pulse_lock:
            for agent_key in [
                entry for entry, expiry in heartbeat_pulses.items() if expiry <= now
            ]:
                heartbeat_pulses.pop(agent_key, None)
            if value.pulsing:
                heartbeat_pulses[key] = now + timedelta(seconds=value.ttl_seconds)
            else:
                heartbeat_pulses.pop(key, None)
        return with_heartbeat_pulse(state)

    # ── Network Kadan Agents ──────────────────────────────────────────────────

    @router.get("/network-agents", response_model=list[NetworkAgent])
    def list_network_agents(include_disabled: bool = False):
        return repository.list_network_agents(include_disabled=include_disabled)

    @router.get("/network-agents/{machine_id}", response_model=NetworkAgent)
    def get_network_agent(machine_id: UUID):
        return repository.get_network_agent(machine_id)

    @router.put("/network-agents/{machine_id}", response_model=NetworkAgent)
    def upsert_network_agent(machine_id: UUID, value: NetworkAgentUpsert):
        return repository.upsert_network_agent(machine_id, value)

    @router.post("/network-agents/{machine_id}/offline", response_model=NetworkAgent)
    def mark_network_agent_offline(machine_id: UUID):
        return repository.mark_network_agent_offline(machine_id)

    @router.put(
        "/network-agents/{machine_id}/pet", response_model=NetworkAgentPetRecord
    )
    def put_network_agent_pet(machine_id: UUID, value: NetworkAgentPetUpload):
        return repository.put_network_agent_pet(machine_id, value)

    @router.get(
        "/network-agents/{machine_id}/pet", response_model=NetworkAgentPetRecord
    )
    def get_network_agent_pet(machine_id: UUID):
        record, _ = repository.get_network_agent_pet(machine_id)
        return record

    @router.get("/network-agents/{machine_id}/pet/sprite.png")
    def get_network_agent_pet_sprite(machine_id: UUID):
        _, sprite = repository.get_network_agent_pet(machine_id)
        if sprite is None:
            raise StorageError("Cached pet sprite not found", 404)
        return Response(content=sprite, media_type="image/png")

    @router.get(
        "/network-agents/{machine_id}/chat",
        response_model=NetworkAgentChatSnapshot,
    )
    def list_network_agent_chat(
        machine_id: UUID,
        after_seq: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=500)] = 200,
    ):
        return repository.list_network_agent_chat(
            machine_id, after_seq=after_seq, limit=limit
        )

    @router.post(
        "/network-agents/{machine_id}/chat/sync",
        response_model=NetworkAgentChatSyncResult,
    )
    def sync_network_agent_chat(machine_id: UUID, value: NetworkAgentChatSyncRequest):
        return repository.sync_network_agent_chat_messages(machine_id, value)

    @router.post(
        "/network-agents/{machine_id}/queue",
        response_model=NetworkAgentQueuedMessage,
        status_code=201,
    )
    def enqueue_network_agent_message(
        machine_id: UUID, value: NetworkAgentQueuedMessageInput
    ):
        return repository.enqueue_network_agent_message(machine_id, value)

    @router.get(
        "/network-agents/{machine_id}/queue",
        response_model=list[NetworkAgentQueuedMessage],
    )
    def list_network_agent_queued_messages(
        machine_id: UUID,
        status: NetworkAgentQueuedStatus | None = "queued",
    ):
        return repository.list_network_agent_queued_messages(machine_id, status=status)

    @router.post(
        "/network-agents/{machine_id}/queue/{queued_id}/ack",
        response_model=NetworkAgentQueuedMessage,
    )
    def ack_network_agent_queued_message(
        machine_id: UUID,
        queued_id: UUID,
        value: NetworkAgentQueuedMessageAck,
    ):
        return repository.ack_network_agent_queued_message(machine_id, queued_id, value)

    # ── ChatGPT Import Jobs & Source-ID Idempotency Ledger ────────────────────

    @router.get("/chatgpt-imports/active", response_model=list[ChatGptImportJob])
    def active_chatgpt_import_jobs():
        return repository.active_chatgpt_import_jobs()

    @router.get("/agents/{key}/chatgpt-imports", response_model=list[ChatGptImportJob])
    def list_chatgpt_import_jobs(
        key: AgentKey,
        status: ChatGptImportJobStatus | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return repository.list_chatgpt_import_jobs(
            key, status=status, limit=limit, offset=offset
        )

    @router.post(
        "/agents/{key}/chatgpt-imports",
        response_model=ChatGptImportJob,
        status_code=201,
    )
    def create_chatgpt_import_job(key: AgentKey, value: ChatGptImportJobCreate):
        return repository.create_chatgpt_import_job(key, value)

    @router.get(
        "/agents/{key}/chatgpt-imports/ledger",
        response_model=list[ChatGptImportLedgerEntry],
    )
    def list_chatgpt_import_ledger(
        key: AgentKey,
        source_type: ChatGptImportSourceType | None = None,
        source_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=5000)] = 200,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return repository.list_chatgpt_import_ledger(
            key,
            source_type=source_type,
            source_id=source_id,
            limit=limit,
            offset=offset,
        )

    @router.post(
        "/agents/{key}/chatgpt-imports/ledger/lookup",
        response_model=ChatGptImportLedgerLookupResponse,
    )
    def lookup_chatgpt_import_ledger(
        key: AgentKey, value: ChatGptImportLedgerLookupRequest
    ):
        return repository.lookup_chatgpt_import_ledger(key, value)

    @router.put(
        "/agents/{key}/chatgpt-imports/ledger",
        response_model=ChatGptImportLedgerBulkUpsertResponse,
    )
    def upsert_chatgpt_import_ledger(
        key: AgentKey, value: ChatGptImportLedgerBulkUpsertRequest
    ):
        return repository.upsert_chatgpt_import_ledger(key, value)

    @router.get(
        "/agents/{key}/chatgpt-imports/{job_id}",
        response_model=ChatGptImportJob,
    )
    def get_chatgpt_import_job(key: AgentKey, job_id: UUID):
        return repository.get_chatgpt_import_job(key, job_id)

    @router.put(
        "/agents/{key}/chatgpt-imports/{job_id}",
        response_model=ChatGptImportJob,
    )
    def update_chatgpt_import_job(
        key: AgentKey, job_id: UUID, value: ChatGptImportJobUpdate
    ):
        return repository.update_chatgpt_import_job(key, job_id, value)

    register_site_routes(router, repository, files)

    # ── Regular Chat (isolated multi-thread chats) ───────────────────────────

    @router.get(
        "/agents/{key}/regular-chats",
        response_model=RegularChatThreadPage,
    )
    def list_regular_chat_threads(
        key: AgentKey,
        q: str = "",
        external_source: str | None = None,
        external_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
        cursor: str | None = None,
    ):
        return repository.list_regular_chat_threads(
            key,
            query=q,
            external_source=external_source,
            external_id=external_id,
            limit=limit,
            offset=offset,
            cursor=cursor,
        )

    @router.post(
        "/agents/{key}/regular-chats",
        response_model=RegularChatThread,
        status_code=201,
    )
    def create_regular_chat_thread(
        key: AgentKey, value: RegularChatThreadInput, response: Response
    ):
        result = repository.create_regular_chat_thread(key, value)
        if not result.created:
            response.status_code = 200
        return result.thread

    @router.get(
        "/agents/{key}/regular-chats/{thread_id}",
        response_model=RegularChatThread,
    )
    def get_regular_chat_thread(key: AgentKey, thread_id: UUID):
        return repository.get_regular_chat_thread(key, thread_id)

    @router.put(
        "/agents/{key}/regular-chats/{thread_id}",
        response_model=RegularChatThread,
    )
    def rename_regular_chat_thread(
        key: AgentKey, thread_id: UUID, value: RegularChatThreadUpdate
    ):
        return repository.rename_regular_chat_thread(key, thread_id, value)

    @router.delete("/agents/{key}/regular-chats/{thread_id}", status_code=204)
    def delete_regular_chat_thread(
        key: AgentKey,
        thread_id: UUID,
        expected_version: Annotated[int | None, Query(ge=1)] = None,
    ):
        repository.delete_regular_chat_thread(
            key, thread_id, expected_version=expected_version
        )

    @router.get(
        "/agents/{key}/regular-chats/{thread_id}/messages",
        response_model=RegularChatMessagesPage,
    )
    def list_regular_chat_messages(
        key: AgentKey,
        thread_id: UUID,
        after_seq: Annotated[int | None, Query(ge=0)] = None,
        before_seq: Annotated[int | None, Query(ge=1)] = None,
        offset: Annotated[int | None, Query(ge=0, le=1_000_000)] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ):
        return repository.list_regular_chat_messages(
            key,
            thread_id,
            after_seq=after_seq,
            before_seq=before_seq,
            offset=offset,
            limit=limit,
        )

    @router.post(
        "/agents/{key}/regular-chats/{thread_id}/messages",
        response_model=RegularChatMessageWriteResult,
        status_code=201,
    )
    def append_regular_chat_message(
        key: AgentKey,
        thread_id: UUID,
        value: RegularChatMessageInput,
        response: Response,
    ):
        result = repository.append_regular_chat_message(key, thread_id, value)
        if not result.created:
            response.status_code = 200
        return result

    @router.post(
        "/agents/{key}/regular-chats/{thread_id}/messages/batch",
        response_model=RegularChatMessageBatchResult,
        status_code=201,
    )
    def append_regular_chat_messages_batch(
        key: AgentKey,
        thread_id: UUID,
        value: RegularChatMessageBatchInput,
        response: Response,
    ):
        result = repository.append_regular_chat_messages_batch(key, thread_id, value)
        if result.created_count == 0:
            response.status_code = 200
        return result

    @router.put(
        "/agents/{key}/regular-chats/{thread_id}/memory-cursor",
        response_model=RegularChatThread,
    )
    def update_regular_chat_memory_cursor(
        key: AgentKey,
        thread_id: UUID,
        value: RegularChatMemoryCursorUpdate,
    ):
        return repository.update_regular_chat_memory_cursor(key, thread_id, value)

    return router

"""Pydantic models for Kadan's native Work projects, threads, runs, activity, and harnesses."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from .resources import AgentKey

WorkBucket = Literal["default", "working", "snoozed", "settled"]
WorkPermissionMode = Literal["ask", "full_auto"]
WorkRunStatus = Literal[
    "idle",
    "preparing",
    "queued",
    "running",
    "waiting",
    "completed",
    "failed",
    "interrupted",
    "cancelled",
]
WorkHarnessId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,47}$")]
WorkActivityKind = Literal[
    "user_message",
    "assistant_message",
    "reasoning",
    "tool_call",
    "tool_result",
    "file_change",
    "pending_request",
    "status",
    "error",
]


class WorkModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WorkMachineFields(BaseModel):
    machine_id: UUID | None = None
    machine_name: str | None = None
    machine_online: bool = False


class WorkProject(WorkMachineFields):
    id: UUID
    title: str
    root_path: str
    version: int
    created_at: datetime
    updated_at: datetime


class WorkProjectCreate(WorkModel, WorkMachineFields):
    title: str | None = Field(default=None, max_length=500)
    root_path: str = Field(min_length=1, max_length=4000)

    @field_validator("root_path")
    @classmethod
    def nonblank_root_path(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Choose a local project folder")
        return stripped


class WorkProjectPatch(WorkModel):
    title: str | None = Field(default=None, min_length=1, max_length=500)
    expected_version: int = Field(ge=1)


class WorkPendingRequest(BaseModel):
    id: str
    run_id: UUID | None = None
    kind: Literal["question", "approval"]
    title: str = ""
    prompt: str
    options: list[dict[str, JsonValue]] = Field(default_factory=list)
    tool_name: str | None = None
    arguments: dict[str, JsonValue] | None = None
    status: Literal["pending", "answered", "cancelled"] = "pending"
    response: dict[str, JsonValue] | None = None
    created_at: datetime
    resolved_at: datetime | None = None


class WorkThread(WorkMachineFields):
    id: UUID
    client_request_id: str | None = None
    project_id: UUID
    title: str
    harness: str
    model: str | None = None
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    run_status: WorkRunStatus = "idle"
    bucket: WorkBucket = "default"
    snoozed_until: datetime | None = None
    origin_agent_key: AgentKey | None = None
    origin_conversation_id: UUID | None = None
    origin_run_id: UUID | None = None
    origin_participant_id: UUID | None = None
    parent_thread_id: UUID | None = None
    parent_run_id: UUID | None = None
    subagent_role: str | None = None
    subagent_depth: int = 0
    subagent_count: int = 0
    active_subagent_count: int = 0
    harness_session_id: str | None = None
    pending_requests: list[WorkPendingRequest] = Field(default_factory=list)
    error: str | None = None
    version: int
    created_at: datetime
    updated_at: datetime


class WorkRun(BaseModel):
    id: UUID
    machine_id: UUID | None = None
    thread_id: UUID
    ordinal: int
    client_request_id: str | None = None
    mode: Literal["send", "steer", "queue"] = "send"
    prompt: str
    images: list[str] = Field(default_factory=list)
    status: WorkRunStatus
    owner_id: UUID | None = None
    lease_expires_at: datetime | None = None
    error: str | None = None
    final_message: str | None = None
    wakeup_delivered: bool = False
    version: int
    created_at: datetime
    updated_at: datetime


class WorkActivityItem(BaseModel):
    id: str
    thread_id: UUID
    position: int
    run_id: UUID | None = None
    kind: WorkActivityKind
    text: str = ""
    data: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime


class WorkThreadDetail(BaseModel):
    thread: WorkThread
    project: WorkProject | None = None
    runs: list[WorkRun] = Field(default_factory=list)
    activity: list[WorkActivityItem] = Field(default_factory=list)
    children: list[WorkThread] = Field(default_factory=list)
    ancestors: list[WorkThread] = Field(default_factory=list)


class WorkThreadCreate(WorkModel, WorkMachineFields):
    origin_participant_id: UUID | None = None
    parent_thread_id: UUID | None = None
    parent_run_id: UUID | None = None
    subagent_role: str | None = Field(default=None, max_length=64)
    subagent_depth: int = Field(default=0, ge=0, le=32)
    project_id: UUID
    title: str | None = Field(default=None, max_length=500)
    harness: WorkHarnessId = "kadan"
    model: str | None = Field(default=None, max_length=256)
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    prompt: str | None = Field(default=None, max_length=200000)
    images: list[str] = Field(default_factory=list, max_length=16)
    client_request_id: str | None = Field(default=None, max_length=256)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class WorkThreadPatch(WorkModel):
    title: str | None = Field(default=None, min_length=1, max_length=500)
    harness: WorkHarnessId | None = None
    model: str | None = Field(default=None, max_length=256)
    model_options: dict[str, JsonValue] | None = None
    expected_version: int = Field(ge=1)


class WorkThreadOrganizeRequest(WorkModel):
    action: Literal["default", "snooze", "settle", "unsettle"]
    snoozed_until: datetime | None = None
    snooze_minutes: int | None = Field(default=None, ge=1, le=43200)
    expected_version: int | None = Field(default=None, ge=1)


class WorkRunCreate(WorkModel):
    prompt: str = Field(min_length=1, max_length=200000)
    mode: Literal["send", "steer", "queue"] = "send"
    images: list[str] = Field(default_factory=list, max_length=16)
    client_request_id: str | None = Field(default=None, max_length=256)


class WorkPendingRespondRequest(WorkModel):
    response: dict[str, JsonValue]
    expected_version: int | None = Field(default=None, ge=1)


class WorkHarnessModelInfo(BaseModel):
    id: str
    label: str
    description: str = ""
    options: dict[str, list[str]] = Field(default_factory=dict)
    default_options: dict[str, str] = Field(default_factory=dict)
    available: bool = True
    unavailable_reason: str | None = None


class WorkHarnessAuthPublic(BaseModel):
    status: Literal[
        "ready",
        "sign_in_required",
        "starting",
        "waiting",
        "verifying",
        "not_connected",
        "unavailable",
        "error",
    ]
    login_method: Literal[
        "device_code", "oauth_code", "api_key", "browser", "local", "none"
    ] = "none"
    authorize_url: str | None = None
    user_code: str | None = None
    needs_code: bool = False
    account_label: str | None = None
    message: str = ""


class WorkHarnessPublic(BaseModel):
    id: str
    display_name: str
    description: str
    installed: bool
    auth_source: Literal["kadan", "local", "server", "none"] | None = None
    auth: WorkHarnessAuthPublic
    models: list[WorkHarnessModelInfo] = Field(default_factory=list)
    default_model: str | None = None
    supports_steer: bool = False
    supports_resume: bool = True
    supports_approvals: bool = True
    supports_questions: bool = True
    supports_images: bool = False


class WorkHarnessSignInSubmit(WorkModel):
    code: str | None = Field(default=None, max_length=4096)
    credential: str | None = Field(default=None, max_length=65536)
    account_label: str | None = Field(default=None, max_length=256)


class WorkSettings(BaseModel):
    default_permission_mode: WorkPermissionMode = "full_auto"
    max_subagent_depth: int = Field(default=2, ge=1, le=10)
    prefer_kadan_subagents: bool = False
    updated_at: datetime | None = None


class WorkSettingsUpdate(WorkModel):
    default_permission_mode: WorkPermissionMode | None = None
    max_subagent_depth: int | None = Field(default=None, ge=1, le=10)
    prefer_kadan_subagents: bool | None = None


WorkMachineRole = Literal["host", "remote"]
WorkMachineOS = Literal["linux", "windows", "macos"]
WorkMachineName = Annotated[str, Field(min_length=1, max_length=500, pattern=r"\S")]


class WorkMachineRegister(WorkModel):
    id: UUID
    role: WorkMachineRole
    os: WorkMachineOS
    hostname: WorkMachineName
    display_name: WorkMachineName | None = None
    app_version: str = ""
    harnesses: list[WorkHarnessPublic] | None = None


class WorkMachineHeartbeat(WorkModel):
    os: WorkMachineOS | None = None
    hostname: WorkMachineName | None = None
    app_version: str | None = None
    harnesses: list[WorkHarnessPublic] | None = None


class WorkMachineUpdate(WorkModel):
    display_name: WorkMachineName
    expected_version: int = Field(ge=1)


class WorkMachine(WorkMachineRegister):
    display_name: WorkMachineName
    status: Literal["online", "offline"]
    online: bool = False
    harnesses: list[WorkHarnessPublic] = Field(default_factory=list)
    last_seen_at: datetime
    created_at: datetime
    updated_at: datetime
    version: int


WorkMachineCommandKind = Literal["list_directory", "inspect_directory"]


class WorkMachineCommand(WorkModel):
    id: UUID
    kind: WorkMachineCommandKind
    payload: dict[str, JsonValue] = Field(default_factory=dict)


class WorkMachineCommandResult(WorkModel):
    ok: bool
    result: dict[str, JsonValue] | None = None
    error: str | None = None
    error_code: str | None = None
    status: int | None = Field(default=None, ge=400, le=599)


class FilesystemRoot(BaseModel):
    name: str
    path: str


class FilesystemEntry(FilesystemRoot):
    is_git_repo: bool = False


class FilesystemBrowseResponse(BaseModel):
    current_path: str
    parent_path: str | None = None
    entries: list[FilesystemEntry] = Field(default_factory=list)
    roots: list[FilesystemRoot] = Field(default_factory=list)
    machine_id: UUID | None = None


class WorkSyncProjectInput(BaseModel):
    id: UUID
    title: str
    root_path: str
    created_at: datetime
    updated_at: datetime


class WorkSyncThreadInput(BaseModel):
    id: UUID
    client_request_id: str | None = None
    project_id: UUID
    title: str
    harness: WorkHarnessId
    model: str | None = None
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    run_status: WorkRunStatus = "idle"
    bucket: WorkBucket = "default"
    snoozed_until: datetime | None = None
    origin_agent_key: AgentKey | None = None
    origin_conversation_id: UUID | None = None
    origin_run_id: UUID | None = None
    origin_participant_id: UUID | None = None
    parent_thread_id: UUID | None = None
    parent_run_id: UUID | None = None
    subagent_role: str | None = None
    subagent_depth: int = 0
    harness_session_id: str | None = None
    pending_requests: list[WorkPendingRequest] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class WorkSyncRunInput(BaseModel):
    id: UUID
    thread_id: UUID
    ordinal: int = Field(ge=1)
    client_request_id: str | None = None
    mode: Literal["send", "steer", "queue"] = "send"
    prompt: str
    images: list[str] = Field(default_factory=list)
    status: WorkRunStatus = "completed"
    error: str | None = None
    final_message: str | None = None
    wakeup_delivered: bool = False
    created_at: datetime
    updated_at: datetime


class WorkSyncActivityInput(BaseModel):
    id: str
    thread_id: UUID
    position: int | None = None
    run_id: UUID | None = None
    kind: WorkActivityKind
    text: str = ""
    data: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime


class WorkSyncRequest(BaseModel):
    machine_id: UUID
    projects: list[WorkSyncProjectInput] = Field(default_factory=list)
    threads: list[WorkSyncThreadInput] = Field(default_factory=list)
    runs: list[WorkSyncRunInput] = Field(default_factory=list)
    activity: list[WorkSyncActivityInput] = Field(default_factory=list)
    deleted_thread_ids: list[UUID] = Field(default_factory=list)
    deleted_project_ids: list[UUID] = Field(default_factory=list)
    settings: WorkSettings | None = None


class WorkSyncResponse(BaseModel):
    project_id_map: dict[UUID, UUID] = Field(default_factory=dict)
    thread_id_map: dict[UUID, UUID] = Field(default_factory=dict)
    synced_project_ids: list[UUID] = Field(default_factory=list)
    synced_thread_ids: list[UUID] = Field(default_factory=list)
    synced_run_ids: list[UUID] = Field(default_factory=list)
    synced_activity_count: int = 0
    deleted_thread_ids: list[UUID] = Field(default_factory=list)
    deleted_project_ids: list[UUID] = Field(default_factory=list)


class WorkSyncSnapshot(BaseModel):
    machine: WorkMachine | None = None
    projects: list[WorkProject] = Field(default_factory=list)
    threads: list[WorkThread] = Field(default_factory=list)
    runs: list[WorkRun] = Field(default_factory=list)
    activity: list[WorkActivityItem] = Field(default_factory=list)
    settings: WorkSettings = Field(default_factory=WorkSettings)
    snapshot_at: datetime


class WorkSyncImportRequest(BaseModel):
    snapshot: WorkSyncSnapshot
    preserve_project_ids: list[UUID] = Field(default_factory=list)
    preserve_thread_ids: list[UUID] = Field(default_factory=list)

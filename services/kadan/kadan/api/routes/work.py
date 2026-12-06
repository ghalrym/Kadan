"""HTTP API routes for Kadan native Work projects, threads, runs, activity, and harnesses."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response

from ..config import ServiceError
from ..owner_auth import require_owner_auth, require_work_access
from ..pydantic_models.work import (
    FilesystemBrowseResponse,
    WorkActivityItem,
    WorkBucket,
    WorkHarnessAuthPublic,
    WorkHarnessPublic,
    WorkHarnessSignInSubmit,
    WorkMachine,
    WorkMachineCommand,
    WorkMachineCommandResult,
    WorkMachineHeartbeat,
    WorkMachineRegister,
    WorkMachineUpdate,
    WorkPendingRespondRequest,
    WorkProject,
    WorkProjectCreate,
    WorkProjectPatch,
    WorkRun,
    WorkRunCreate,
    WorkSettings,
    WorkSettingsUpdate,
    WorkSyncRequest,
    WorkSyncResponse,
    WorkSyncSnapshot,
    WorkThread,
    WorkThreadCreate,
    WorkThreadDetail,
    WorkThreadOrganizeRequest,
    WorkThreadPatch,
)

router = APIRouter(prefix="/api/work", tags=["work"])


def work_client(request: Request):
    services = (
        getattr(request.state, "work_services", None) or request.app.state.services
    )
    return services.work


@router.get("/machines", response_model=list[WorkMachine])
async def list_machines(request: Request):
    await require_owner_auth(request)
    return await work_client(request).list_machines()


@router.post("/machines", response_model=WorkMachine)
async def register_machine(request: Request, body: WorkMachineRegister):
    device = await require_work_access(request, machine_id=body.id)
    work = work_client(request)
    if device is not None:
        current = await work.get_machine(body.id)
        if current.role != body.role:
            raise ServiceError(
                "This computer's role has changed.", 403, "machine_access_denied"
            )
    return await work.register_machine(body)


@router.get("/machines/{machine_id}", response_model=WorkMachine)
async def get_machine(request: Request, machine_id: UUID):
    await require_owner_auth(request)
    return await work_client(request).get_machine(machine_id)


@router.post("/machines/{machine_id}/heartbeat", response_model=WorkMachine)
async def heartbeat_machine(
    request: Request, machine_id: UUID, body: WorkMachineHeartbeat | None = None
):
    await require_work_access(request, machine_id=machine_id)
    return await work_client(request).heartbeat_machine(
        machine_id, body or WorkMachineHeartbeat()
    )


@router.post("/machines/{machine_id}/offline", response_model=WorkMachine)
async def offline_machine(request: Request, machine_id: UUID):
    await require_work_access(request, machine_id=machine_id)
    machine = await work_client(request).offline_machine(machine_id)
    request.app.state.services.work_commands.disconnect(
        machine_id,
        f"{machine.display_name} is offline. Open Kadan there to browse folders.",
    )
    request.app.state.services.network_agent_broker.disconnect(
        machine_id,
        f"{machine.display_name} is offline.",
    )
    return machine


@router.put("/machines/{machine_id}", response_model=WorkMachine)
async def update_machine(request: Request, machine_id: UUID, body: WorkMachineUpdate):
    await require_work_access(request)
    return await work_client(request).update_machine(machine_id, body)


@router.delete("/machines/{machine_id}", status_code=204)
async def delete_machine(request: Request, machine_id: UUID):
    await require_work_access(request)
    await work_client(request).delete_machine(machine_id)


@router.post("/machines/{machine_id}/revoke")
async def revoke_machine(request: Request, machine_id: UUID):
    await require_work_access(request)
    return await work_client(request).revoke_machine(machine_id)


@router.get("/machines/{machine_id}/harnesses", response_model=list[WorkHarnessPublic])
async def machine_harnesses(request: Request, machine_id: UUID):
    await require_owner_auth(request)
    return await work_client(request).list_harnesses(machine_id)


@router.get(
    "/machines/{machine_id}/filesystem/browse", response_model=FilesystemBrowseResponse
)
async def browse_machine(request: Request, machine_id: UUID, path: str | None = None):
    await require_owner_auth(request)
    return await work_client(request).browse_filesystem(path, machine_id)


@router.get("/machines/{machine_id}/commands", response_model=WorkMachineCommand | None)
async def poll_commands(request: Request, machine_id: UUID):
    await require_work_access(request, machine_id=machine_id)
    await work_client(request).get_machine(machine_id)
    command = await request.app.state.services.work_commands.poll(machine_id)
    if command is None:
        return Response(status_code=204)
    # Revocation can happen while this request is waiting for a command.
    await require_work_access(request, machine_id=machine_id)
    return command


@router.post("/machines/{machine_id}/commands/{command_id}/result", status_code=204)
async def complete_command(
    request: Request, machine_id: UUID, command_id: UUID, body: WorkMachineCommandResult
):
    await require_work_access(request, machine_id=machine_id)
    request.app.state.services.work_commands.complete(machine_id, command_id, body)


# ── Filesystem picker ────────────────────────────────────────────────────────


@router.get("/filesystem/browse", response_model=FilesystemBrowseResponse)
async def browse_filesystem(
    request: Request, path: str | None = None, machine_id: UUID | None = None
):
    if machine_id is not None:
        await require_owner_auth(request)
    return await work_client(request).browse_filesystem(path, machine_id)


# ── Projects ─────────────────────────────────────────────────────────────────


@router.get("/projects", response_model=list[WorkProject])
async def list_projects(request: Request, machine_id: UUID | None = None):
    return await work_client(request).list_projects(machine_id)


@router.post("/projects", response_model=WorkProject, status_code=201)
async def create_project(request: Request, body: WorkProjectCreate):
    if body.machine_id is not None:
        await require_owner_auth(request)
    return await work_client(request).create_project(body)


@router.put("/projects/{project_id}", response_model=WorkProject)
async def update_project(request: Request, project_id: UUID, body: WorkProjectPatch):
    return await work_client(request).update_project(project_id, body)


@router.delete("/projects/{project_id}", status_code=204)
async def delete_project(request: Request, project_id: UUID, force: bool = False):
    await work_client(request).delete_project(project_id, force=force)


# ── Harnesses ────────────────────────────────────────────────────────────────


@router.get("/harnesses", response_model=list[WorkHarnessPublic])
async def list_harnesses(request: Request, machine_id: UUID | None = None):
    return await work_client(request).list_harnesses(machine_id)


@router.post("/harnesses/{harness}/sign-in", response_model=WorkHarnessAuthPublic)
async def start_harness_sign_in(request: Request, harness: str):
    return await work_client(request).start_harness_sign_in(harness)


@router.get("/harnesses/{harness}/sign-in", response_model=WorkHarnessAuthPublic)
async def get_harness_sign_in(request: Request, harness: str):
    return await work_client(request).get_harness_sign_in(harness)


@router.post(
    "/harnesses/{harness}/sign-in/submit", response_model=WorkHarnessAuthPublic
)
async def submit_harness_sign_in(
    request: Request, harness: str, body: WorkHarnessSignInSubmit
):
    return await work_client(request).submit_harness_sign_in(harness, body)


@router.delete("/harnesses/{harness}/sign-in", response_model=WorkHarnessAuthPublic)
async def sign_out_harness(request: Request, harness: str):
    return await work_client(request).sign_out_harness(harness)


# ── Settings ─────────────────────────────────────────────────────────────────


@router.get("/settings", response_model=WorkSettings)
async def get_settings(request: Request):
    return await work_client(request).get_settings()


@router.put("/settings", response_model=WorkSettings)
async def update_settings(request: Request, body: WorkSettingsUpdate):
    return await work_client(request).update_settings(body)


# ── Offline mirror & reconnect sync ──────────────────────────────────────────


@router.get("/sync/snapshot", response_model=WorkSyncSnapshot)
async def get_sync_snapshot(
    request: Request,
    machine_id: UUID,
    include_activity: bool = True,
):
    await require_work_access(request, machine_id=machine_id)
    return await work_client(request).get_sync_snapshot(
        machine_id, include_activity=include_activity
    )


@router.post("/sync", response_model=WorkSyncResponse)
async def sync_machine(request: Request, body: WorkSyncRequest):
    await require_work_access(request, machine_id=body.machine_id)
    return await work_client(request).sync_machine(body)


# ── Threads ──────────────────────────────────────────────────────────────────


@router.get("/threads", response_model=list[WorkThread])
async def list_threads(
    request: Request,
    bucket: WorkBucket | None = None,
    project_id: UUID | None = None,
    machine_id: UUID | None = None,
    parent_thread_id: UUID | None = None,
    include_subagents: bool = False,
    q: str = "",
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
):
    return await work_client(request).list_threads(
        bucket=bucket,
        project_id=project_id,
        machine_id=machine_id,
        parent_thread_id=parent_thread_id,
        include_subagents=include_subagents,
        q=q,
        limit=limit,
    )


@router.post("/threads", response_model=WorkThread, status_code=201)
async def create_thread(request: Request, body: WorkThreadCreate):
    thread, _ = await work_client(request).create_thread(body)
    return thread


@router.get("/threads/{thread_id}", response_model=WorkThreadDetail)
async def get_thread_detail(request: Request, thread_id: UUID):
    return await work_client(request).get_thread_detail(thread_id)


@router.put("/threads/{thread_id}", response_model=WorkThread)
async def update_thread(request: Request, thread_id: UUID, body: WorkThreadPatch):
    return await work_client(request).update_thread(thread_id, body)


@router.delete("/threads/{thread_id}", status_code=204)
async def delete_thread(request: Request, thread_id: UUID):
    await work_client(request).delete_thread(thread_id)


@router.post("/threads/{thread_id}/organize", response_model=WorkThread)
async def organize_thread(
    request: Request, thread_id: UUID, body: WorkThreadOrganizeRequest
):
    return await work_client(request).organize_thread(thread_id, body)


@router.post("/threads/{thread_id}/runs", response_model=WorkRun, status_code=201)
async def send_thread_message(request: Request, thread_id: UUID, body: WorkRunCreate):
    return await work_client(request).send_message(thread_id, body)


@router.post("/threads/{thread_id}/interrupt", response_model=WorkThread)
async def interrupt_thread(request: Request, thread_id: UUID):
    return await work_client(request).interrupt_thread(thread_id)


@router.post(
    "/threads/{thread_id}/pending-requests/{request_id}/respond",
    response_model=WorkThread,
)
async def respond_pending_request(
    request: Request,
    thread_id: UUID,
    request_id: str,
    body: WorkPendingRespondRequest,
):
    return await work_client(request).respond_pending_request(
        thread_id, request_id, body
    )


@router.get("/threads/{thread_id}/activity", response_model=list[WorkActivityItem])
async def list_thread_activity(
    request: Request,
    thread_id: UUID,
    after_position: int = -1,
    before_position: int | None = None,
    tail: bool = False,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
):
    return await work_client(request).list_activity(
        thread_id,
        after_position=after_position,
        before_position=before_position,
        tail=tail,
        limit=limit,
    )

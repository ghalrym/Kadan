"""High-level Work service client bridging Kadan API/tools, Tsuchi storage, folder browser, and harnesses."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from uuid import UUID, uuid5

from ..api.config import ServiceError
from ..api.pydantic_models.work import (
    FilesystemBrowseResponse,
    WorkActivityItem,
    WorkHarnessAuthPublic,
    WorkHarnessModelInfo,
    WorkHarnessPublic,
    WorkHarnessSignInSubmit,
    WorkMachine,
    WorkMachineCommandKind,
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
    WorkSyncImportRequest,
    WorkSyncRequest,
    WorkSyncResponse,
    WorkSyncSnapshot,
    WorkThread,
    WorkThreadCreate,
    WorkThreadDetail,
    WorkThreadOrganizeRequest,
    WorkThreadPatch,
)
from .contract import HarnessAdapter, HarnessAuthStatus, HarnessError
from .filesystem import browse_directory, inspect_directory
from .registry import HarnessRegistry, default_registry

LEGACY_HOST_MACHINE_ID = UUID("7433ef7b-d691-5f7e-882c-9e81190dbc4a")


if TYPE_CHECKING:
    from ..api.services import LocalServices


def auto_thread_title(
    prompt: str | None, *, has_images: bool = False, max_chars: int = 60
) -> str:
    """Derive a concise readable thread title from the first prompt."""
    if prompt:
        for raw_line in prompt.splitlines():
            line = " ".join(raw_line.strip().lstrip("#*-•> ").split())
            if not line:
                continue
            if len(line) <= max_chars:
                return line
            cut = line[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
            return f"{cut or line[:max_chars]}…"
    return "Image task" if has_images else "New thread"


def work_thread_url(thread_id: UUID) -> str:
    """Canonical in-app anchor link for opening a Work thread inside Kadan."""
    return f"#work/{thread_id}"


def work_thread_markdown_link(thread_id: UUID, title: str) -> str:
    safe_title = title.replace("[", "(").replace("]", ")")
    return f"[{safe_title}]({work_thread_url(thread_id)})"


def _public_auth(auth: HarnessAuthStatus) -> WorkHarnessAuthPublic:
    return WorkHarnessAuthPublic(
        status=auth.status,
        login_method=auth.login_method,
        authorize_url=auth.authorize_url,
        user_code=auth.user_code,
        needs_code=auth.needs_code,
        account_label=auth.account_label,
        message=auth.message,
    )


class WorkClient:
    """Manages native Work projects, threads, runs, and coding harnesses."""

    def __init__(
        self,
        services: LocalServices,
        *,
        registry: HarnessRegistry | None = None,
    ):
        self.services = services
        self.registry = registry or default_registry()
        self.on_harness_change: Callable[[], None] | None = None

    async def list_machines(self) -> list[WorkMachine]:
        rows = await self.services.json_request("Tsuchi", "GET", "/api/work/machines")
        machines = [WorkMachine.model_validate(row) for row in rows]
        if getattr(self.services.settings, "offline_mode", False):
            local_adapters = [
                adapter
                for adapter in self.registry.list()
                if adapter.harness_id in ("kadan", "inkling")
            ]
            if local_adapters:
                live_local = await self.probe_harnesses(local_adapters, snapshot=True)
                machines = [
                    machine.model_copy(
                        update={
                            "harnesses": [
                                *live_local,
                                *(
                                    h
                                    for h in machine.harnesses
                                    if h.id not in ("kadan", "inkling")
                                ),
                            ]
                        }
                    )
                    if self.is_local_machine(machine)
                    else machine
                    for machine in machines
                ]
        return machines

    async def get_machine(self, machine_id: UUID) -> WorkMachine:
        raw = await self.services.json_request(
            "Tsuchi", "GET", f"/api/work/machines/{machine_id}"
        )
        return WorkMachine.model_validate(raw)

    async def register_machine(
        self, body: WorkMachineRegister, *, upstream: bool = False
    ) -> WorkMachine:
        service = (
            "Kadan"
            if upstream and self.services.settings.kadan_server_url
            else "Tsuchi"
        )
        raw = await self.services.json_request(
            service,
            "POST",
            "/api/work/machines",
            json=body.model_dump(mode="json", exclude_none=True),
        )
        return WorkMachine.model_validate(raw)

    async def heartbeat_machine(
        self, machine_id: UUID, body: WorkMachineHeartbeat, *, upstream: bool = False
    ) -> WorkMachine:
        service = (
            "Kadan"
            if upstream and self.services.settings.kadan_server_url
            else "Tsuchi"
        )
        raw = await self.services.json_request(
            service,
            "POST",
            f"/api/work/machines/{machine_id}/heartbeat",
            json=body.model_dump(mode="json", exclude_none=True),
        )
        return WorkMachine.model_validate(raw)

    async def offline_machine(
        self, machine_id: UUID, *, upstream: bool = False
    ) -> WorkMachine:
        service = (
            "Kadan"
            if upstream and self.services.settings.kadan_server_url
            else "Tsuchi"
        )
        raw = await self.services.json_request(
            service, "POST", f"/api/work/machines/{machine_id}/offline", timeout=2
        )
        return WorkMachine.model_validate(raw)

    async def update_machine(
        self, machine_id: UUID, body: WorkMachineUpdate
    ) -> WorkMachine:
        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"/api/work/machines/{machine_id}",
            json=body.model_dump(mode="json"),
        )
        return WorkMachine.model_validate(raw)

    async def delete_machine(self, machine_id: UUID) -> None:
        await self.services.json_request(
            "Tsuchi", "DELETE", f"/api/work/machines/{machine_id}"
        )

    async def revoke_machine(self, machine_id: UUID) -> dict:
        raw = await self.services.owner_auth.revoke_machine_sessions(machine_id)
        self.services.work_commands.disconnect(
            machine_id, "This computer was disconnected."
        )
        return raw

    def is_local_machine(self, machine: WorkMachine) -> bool:
        settings = self.services.settings
        if settings.machine_id is not None:
            return str(machine.id) == settings.machine_id
        return (
            machine.role == "host"
            and not settings.kadan_server_url
            and machine.hostname == (settings.machine_hostname or socket.gethostname())
        )

    async def resolve_local_machine_id(self) -> UUID | None:
        settings = self.services.settings
        if settings.machine_id:
            return UUID(settings.machine_id)
        machines = [
            machine
            for machine in await self.list_machines()
            if self.is_local_machine(machine)
        ]
        return machines[0].id if len(machines) == 1 else None

    async def require_online(
        self, machine_id: UUID, *, action: str = "run work"
    ) -> WorkMachine:
        machine = await self.get_machine(machine_id)
        if not machine.online:
            raise ServiceError(
                f"{machine.display_name} is offline. Open Kadan on "
                f"{machine.display_name} to {action} there.",
                409,
                "computer_offline",
            )
        return machine

    async def _filesystem_request(
        self, machine_id: UUID | None, kind: WorkMachineCommandKind, path: str | None
    ) -> dict:
        if machine_id is not None:
            machine = await self.require_online(machine_id, action="browse folders")
            broker = self.services.work_commands
            if not self.is_local_machine(machine) or broker.has_listener(machine_id):
                return await broker.dispatch(machine_id, kind, path)
        if kind == "inspect_directory":
            assert path is not None
            return await inspect_directory(path)
        return await browse_directory(path)

    async def browse_filesystem(
        self, path: str | None = None, machine_id: UUID | None = None
    ) -> FilesystemBrowseResponse:
        settings = self.services.settings
        local_id = UUID(settings.machine_id) if settings.machine_id else None
        if machine_id and machine_id != local_id and settings.kadan_server_url:
            raw = await self.services.json_request(
                "Kadan",
                "GET",
                f"/api/work/machines/{machine_id}/filesystem/browse",
                params={"path": path} if path is not None else None,
                timeout=35,
            )
        else:
            raw = await self._filesystem_request(machine_id, "list_directory", path)
        return FilesystemBrowseResponse.model_validate(
            {**raw, "machine_id": machine_id or local_id}
        )

    async def list_projects(self, machine_id: UUID | None = None) -> list[WorkProject]:
        params = {"machine_id": str(machine_id)} if machine_id is not None else None
        rows = await self.services.json_request(
            "Tsuchi", "GET", "/api/work/projects", params=params
        )
        return [WorkProject.model_validate(row) for row in rows]

    async def get_project(self, project_id: UUID) -> WorkProject:
        raw = await self.services.json_request(
            "Tsuchi", "GET", f"/api/work/projects/{project_id}"
        )
        return WorkProject.model_validate(raw)

    async def create_project(self, data: WorkProjectCreate) -> WorkProject:
        settings = self.services.settings
        local_id = UUID(settings.machine_id) if settings.machine_id else None
        machine_id = data.machine_id or local_id
        if settings.kadan_server_url and machine_id is None:
            raise ServiceError(
                "Connect this computer to Kadan Server before adding a project here.",
                409,
                "computer_offline",
            )
        if machine_id and machine_id != local_id and settings.kadan_server_url:
            raw = await self.services.json_request(
                "Kadan",
                "POST",
                "/api/work/projects",
                json=data.model_dump(
                    mode="json", exclude={"machine_name", "machine_online"}
                ),
                timeout=35,
            )
        else:
            info = await self._filesystem_request(
                machine_id, "inspect_directory", data.root_path
            )
            payload = {
                "title": (data.title or "").strip() or info["name"],
                "root_path": info["path"],
                "machine_id": str(machine_id) if machine_id else None,
            }
            try:
                raw = await self.services.json_request(
                    "Tsuchi", "POST", "/api/work/projects", json=payload
                )
            except ServiceError as exc:
                if exc.status != 409 or machine_id is None:
                    raise
                projects = await self.list_projects(machine_id)
                existing = next(
                    (
                        project
                        for project in projects
                        if project.root_path == info["path"]
                    ),
                    None,
                )
                if existing is None:
                    raise
                return existing
        return WorkProject.model_validate(raw)

    async def update_project(
        self, project_id: UUID, patch: WorkProjectPatch
    ) -> WorkProject:
        current = await self.get_project(project_id)
        payload = {
            "title": patch.title if patch.title is not None else current.title,
            "root_path": current.root_path,
            "machine_id": str(current.machine_id) if current.machine_id else None,
            "expected_version": patch.expected_version,
        }
        raw = await self.services.json_request(
            "Tsuchi", "PUT", f"/api/work/projects/{project_id}", json=payload
        )
        return WorkProject.model_validate(raw)

    async def delete_project(self, project_id: UUID, *, force: bool = False) -> None:
        await self.services.json_request(
            "Tsuchi",
            "DELETE",
            f"/api/work/projects/{project_id}",
            params={"force": "true"} if force else None,
        )

    # ── Harnesses ────────────────────────────────────────────────────────────

    async def list_harnesses(
        self, machine_id: UUID | None = None
    ) -> list[WorkHarnessPublic]:
        if machine_id is not None:
            machine = await self.get_machine(machine_id)
            return await self.machine_harnesses(machine)
        harnesses = await self.probe_harnesses()
        if self.on_harness_change is not None:
            self.on_harness_change()
        return harnesses

    async def machine_harnesses(self, machine: WorkMachine) -> list[WorkHarnessPublic]:
        if not machine.online:
            return machine.harnesses
        if self.is_local_machine(
            machine
        ) and not self.services.work_commands.has_listener(machine.id):
            return await self.probe_harnesses()
        adapters = [
            adapter
            for adapter in self.registry.list()
            if adapter.harness_id in ("kadan", "inkling")
        ]
        local_harnesses = await self.probe_harnesses(adapters)
        return [
            *local_harnesses,
            *(h for h in machine.harnesses if h.id not in ("kadan", "inkling")),
        ]

    async def probe_harnesses(
        self, adapters: list[HarnessAdapter] | None = None, *, snapshot: bool = False
    ) -> list[WorkHarnessPublic]:
        if adapters is None:
            adapters = self.registry.list()
        availabilities = await asyncio.gather(
            *(adapter.check_availability(self.services) for adapter in adapters)
        )
        return [
            WorkHarnessPublic(
                id=avail.harness_id,
                display_name=avail.display_name,
                description=avail.description,
                installed=avail.installed,
                auth=(
                    _public_auth(avail.auth).model_copy(
                        update={"authorize_url": None, "user_code": None}
                    )
                    if snapshot
                    else _public_auth(avail.auth)
                ),
                auth_source="server"
                if avail.harness_id in ("kadan", "inkling")
                else avail.auth_source,
                models=[
                    WorkHarnessModelInfo(
                        id=m.id,
                        label=m.label,
                        description=m.description,
                        options=m.options,
                        default_options=m.default_options,
                        available=m.available,
                        unavailable_reason=m.unavailable_reason,
                    )
                    for m in avail.models
                ],
                default_model=avail.default_model,
                supports_steer=avail.supports_steer,
                supports_resume=avail.supports_resume,
                supports_approvals=avail.supports_approvals,
                supports_questions=avail.supports_questions,
                supports_images=avail.supports_images,
            )
            for avail in availabilities
        ]

    async def start_harness_sign_in(
        self, harness_id: str, payload: dict[str, Any] | None = None
    ) -> WorkHarnessAuthPublic:
        adapter = self.registry.get(harness_id)
        try:
            auth = await adapter.start_sign_in(self.services, payload)
        except HarnessError as exc:
            raise ServiceError(str(exc), 422, "harness_sign_in_failed") from exc
        if self.on_harness_change is not None:
            self.on_harness_change()
        return _public_auth(auth)

    async def get_harness_sign_in(self, harness_id: str) -> WorkHarnessAuthPublic:
        adapter = self.registry.get(harness_id)
        auth = await adapter.sign_in_status(self.services)
        if self.on_harness_change is not None and auth.status == "ready":
            self.on_harness_change()
        return _public_auth(auth)

    async def submit_harness_sign_in(
        self, harness_id: str, data: WorkHarnessSignInSubmit
    ) -> WorkHarnessAuthPublic:
        adapter = self.registry.get(harness_id)
        try:
            auth = await adapter.submit_sign_in(
                self.services, data.model_dump(exclude_none=True)
            )
        except HarnessError as exc:
            raise ServiceError(str(exc), 422, "harness_sign_in_failed") from exc
        if self.on_harness_change is not None:
            self.on_harness_change()
        return _public_auth(auth)

    async def sign_out_harness(self, harness_id: str) -> WorkHarnessAuthPublic:
        adapter = self.registry.get(harness_id)
        auth = await adapter.sign_out(self.services)
        if self.on_harness_change is not None:
            self.on_harness_change()
        return _public_auth(auth)

    # ── Settings ─────────────────────────────────────────────────────────────

    async def get_settings(self) -> WorkSettings:
        raw = await self.services.json_request("Tsuchi", "GET", "/api/work/settings")
        return WorkSettings.model_validate(raw)

    async def update_settings(self, data: WorkSettingsUpdate) -> WorkSettings:
        raw = await self.services.json_request(
            "Tsuchi",
            "PUT",
            "/api/work/settings",
            json=data.model_dump(mode="json", exclude_unset=True),
        )
        return WorkSettings.model_validate(raw)

    # ── Threads, runs, activity & pending requests ───────────────────────────

    async def list_threads(
        self,
        *,
        bucket: str | None = None,
        project_id: UUID | None = None,
        machine_id: UUID | None = None,
        parent_thread_id: UUID | None = None,
        include_subagents: bool = False,
        q: str = "",
        limit: int = 200,
    ) -> list[WorkThread]:
        params: dict[str, Any] = {"limit": limit}
        if bucket:
            params["bucket"] = bucket
        if project_id is not None:
            params["project_id"] = str(project_id)
        if machine_id is not None:
            params["machine_id"] = str(machine_id)
        if parent_thread_id is not None:
            params["parent_thread_id"] = str(parent_thread_id)
        if include_subagents:
            params["include_subagents"] = "true"
        if q:
            params["q"] = q
        rows = await self.services.json_request(
            "Tsuchi", "GET", "/api/work/threads", params=params
        )
        threads = [WorkThread.model_validate(row) for row in rows]
        if parent_thread_id is not None:
            threads = [t for t in threads if t.parent_thread_id == parent_thread_id]
        return threads

    async def get_thread(self, thread_id: UUID) -> WorkThread:
        raw = await self.services.json_request(
            "Tsuchi", "GET", f"/api/work/threads/{thread_id}"
        )
        return WorkThread.model_validate(raw)

    async def get_thread_detail(
        self, thread_id: UUID, *, activity_limit: int = 300
    ) -> WorkThreadDetail:
        thread = await self.get_thread(thread_id)
        project: WorkProject | None = None
        with suppress(ServiceError):
            project = await self.get_project(thread.project_id)
        runs_raw = await self.services.json_request(
            "Tsuchi", "GET", f"/api/work/threads/{thread_id}/runs"
        )
        activity = await self.list_activity(thread_id, tail=True, limit=activity_limit)
        children: list[WorkThread] = []
        with suppress(ServiceError):
            children = await self.list_threads(parent_thread_id=thread_id, limit=200)
        ancestors: list[WorkThread] = []
        seen: set[UUID] = {thread.id}
        parent_id = thread.parent_thread_id
        for _ in range(16):
            if parent_id is None or parent_id in seen:
                break
            seen.add(parent_id)
            try:
                parent = await self.get_thread(parent_id)
            except ServiceError:
                break
            ancestors.append(parent)
            parent_id = parent.parent_thread_id
        ancestors.reverse()
        return WorkThreadDetail(
            thread=thread,
            project=project,
            runs=[WorkRun.model_validate(r) for r in runs_raw],
            activity=activity,
            children=children,
            ancestors=ancestors,
        )

    async def _validate_harness(
        self, machine: WorkMachine | None, harness_id: str, model: str | None
    ) -> str | None:
        if machine is None:
            adapter = self.registry.get(harness_id)
            return (
                model or (await adapter.check_availability(self.services)).default_model
            )
        harnesses = await self.machine_harnesses(machine)
        harness = next((item for item in harnesses if item.id == harness_id), None)
        if harness is None and harness_id in ("kadan", "inkling"):
            harness = next(
                (item for item in harnesses if item.id in ("kadan", "inkling")), None
            )
        name = harness.display_name if harness else harness_id
        if (
            harness_id in ("kadan", "inkling")
            and harness
            and harness.auth.status != "ready"
        ):
            reason = f"{machine.display_name}: {harness.auth.message or 'Kadan is unavailable.'}"
        elif harness is None or not harness.installed:
            reason = f"{name} is not installed on {machine.display_name}."
        elif harness.auth.status != "ready":
            reason = f"{name} is not signed in on {machine.display_name}."
        elif (
            model
            and harness.models
            and model not in {item.id for item in harness.models}
        ):
            reason = f"{name} does not offer {model} on {machine.display_name}."
        else:
            return model or harness.default_model
        ready = ", ".join(
            item.display_name
            for item in harnesses
            if item.installed and item.auth.status == "ready"
        )
        raise ServiceError(
            f"{reason} Ready on {machine.display_name}: {ready or 'none'}.",
            422,
            "harness_unavailable_on_machine",
        )

    async def create_thread(
        self,
        data: WorkThreadCreate,
        *,
        origin_agent_key: str | None = None,
        origin_conversation_id: UUID | None = None,
        origin_run_id: UUID | None = None,
    ) -> tuple[WorkThread, WorkRun | None]:
        project = await self.get_project(data.project_id)
        if data.machine_id is not None and data.machine_id != project.machine_id:
            raise ServiceError(
                "That project is registered on another computer.",
                422,
                "project_machine_mismatch",
            )
        machine = (
            await self.require_online(project.machine_id)
            if project.machine_id
            else None
        )
        resolved_model = await self._validate_harness(machine, data.harness, data.model)

        resolved_title = (data.title or "").strip() or auto_thread_title(
            data.prompt, has_images=bool(data.images)
        )
        resolved_options = dict(data.model_options)
        if resolved_options.get("permission_mode") not in (
            "ask",
            "auto_edit",
            "full_auto",
        ):
            default_mode = "full_auto"
            with suppress(ServiceError):
                default_mode = (await self.get_settings()).default_permission_mode
            resolved_options["permission_mode"] = default_mode
        thread_payload: dict[str, Any] = {
            "client_request_id": data.client_request_id,
            "project_id": str(project.id),
            "title": resolved_title,
            "harness": data.harness,
            "model": resolved_model,
            "model_options": resolved_options,
            "origin_agent_key": origin_agent_key,
            "origin_conversation_id": (
                str(origin_conversation_id) if origin_conversation_id else None
            ),
            "origin_run_id": str(origin_run_id) if origin_run_id else None,
            "origin_participant_id": str(data.origin_participant_id)
            if data.origin_participant_id
            else None,
            "parent_thread_id": str(data.parent_thread_id)
            if data.parent_thread_id
            else None,
            "parent_run_id": str(data.parent_run_id) if data.parent_run_id else None,
            "subagent_role": data.subagent_role,
            "subagent_depth": data.subagent_depth,
        }
        created = WorkThread.model_validate(
            await self.services.json_request(
                "Tsuchi", "POST", "/api/work/threads", json=thread_payload
            )
        )

        run: WorkRun | None = None
        if (data.prompt and data.prompt.strip()) or data.images:
            run_client_id = (
                f"{data.client_request_id}:initial-run"
                if data.client_request_id
                else str(uuid5(created.id, "initial-run"))
            )
            prompt_text = (
                data.prompt or ""
            ).strip() or "Inspect the attached image(s)."
            run = await self.send_message(
                created.id,
                WorkRunCreate(
                    prompt=prompt_text,
                    mode="send",
                    images=data.images,
                    client_request_id=run_client_id,
                ),
            )
            created = await self.get_thread(created.id)
        return created, run

    async def update_thread(
        self, thread_id: UUID, patch: WorkThreadPatch
    ) -> WorkThread:
        payload = patch.model_dump(mode="json", exclude_unset=True)
        if patch.harness is not None or "model" in patch.model_fields_set:
            thread = await self.get_thread(thread_id)
            harness = patch.harness or thread.harness
            changing_harness = harness != thread.harness
            model = (
                patch.model
                if changing_harness or "model" in patch.model_fields_set
                else thread.model
            )
            if changing_harness or model != thread.model:
                machine = (
                    await self.require_online(thread.machine_id)
                    if thread.machine_id
                    else None
                )
                payload["model"] = await self._validate_harness(machine, harness, model)
        raw = await self.services.json_request(
            "Tsuchi", "PUT", f"/api/work/threads/{thread_id}", json=payload
        )
        return WorkThread.model_validate(raw)

    async def delete_thread(self, thread_id: UUID) -> None:
        with suppress(ServiceError):
            thread = await self.get_thread(thread_id)
            adapter = self.registry.get(thread.harness)
            drop = getattr(adapter, "drop_session_state", None)
            if callable(drop):
                drop(thread_id)
        await self.services.json_request(
            "Tsuchi", "DELETE", f"/api/work/threads/{thread_id}"
        )

    async def organize_thread(
        self, thread_id: UUID, req: WorkThreadOrganizeRequest
    ) -> WorkThread:
        if req.action in {"default", "unsettle"}:
            bucket = "default"
            snoozed_until = None
        elif req.action == "settle":
            bucket = "settled"
            snoozed_until = None
        else:
            bucket = "snoozed"
            if req.snoozed_until is not None:
                snoozed_until = req.snoozed_until
            elif req.snooze_minutes is not None:
                snoozed_until = datetime.now(UTC) + timedelta(
                    minutes=req.snooze_minutes
                )
            else:
                snoozed_until = datetime.now(UTC) + timedelta(hours=1)
        payload: dict[str, Any] = {
            "bucket": bucket,
            "snoozed_until": snoozed_until.isoformat() if snoozed_until else None,
        }
        if req.expected_version is not None:
            payload["expected_version"] = req.expected_version
        raw = await self.services.json_request(
            "Tsuchi", "POST", f"/api/work/threads/{thread_id}/organize", json=payload
        )
        return WorkThread.model_validate(raw)

    async def send_message(self, thread_id: UUID, req: WorkRunCreate) -> WorkRun:
        thread = await self.get_thread(thread_id)
        if thread.machine_id is not None:
            await self.require_online(thread.machine_id)
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/work/threads/{thread_id}/runs",
            json=req.model_dump(mode="json", exclude_none=True),
        )
        return WorkRun.model_validate(raw)

    async def interrupt_thread(
        self,
        thread_id: UUID,
        *,
        cascade: bool = True,
        _seen: set[UUID] | None = None,
    ) -> WorkThread:
        seen = _seen if _seen is not None else set()
        seen.add(thread_id)
        runs_raw = await self.services.json_request(
            "Tsuchi", "GET", f"/api/work/threads/{thread_id}/runs"
        )
        runs = [WorkRun.model_validate(r) for r in runs_raw]
        for run in runs:
            if run.status in {"queued", "preparing", "running", "waiting"}:
                with suppress(ServiceError):
                    await self.services.json_request(
                        "Tsuchi", "POST", f"/api/work/runs/{run.id}/cancel"
                    )
        if cascade:
            children: list[WorkThread] = []
            with suppress(ServiceError):
                children = await self.list_threads(
                    parent_thread_id=thread_id, limit=200
                )
            for child in children:
                if child.id in seen:
                    continue
                if (
                    child.run_status in {"queued", "preparing", "running", "waiting"}
                    or child.active_subagent_count > 0
                ):
                    with suppress(ServiceError):
                        await self.interrupt_thread(
                            child.id, cascade=True, _seen=seen
                        )
        return await self.get_thread(thread_id)

    async def respond_pending_request(
        self,
        thread_id: UUID,
        request_id: str,
        req: WorkPendingRespondRequest,
    ) -> WorkThread:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            f"/api/work/threads/{thread_id}/pending-requests/{quote(request_id, safe='')}/respond",
            json=req.model_dump(mode="json", exclude_none=True),
        )
        return WorkThread.model_validate(raw)

    async def list_activity(
        self,
        thread_id: UUID,
        *,
        after_position: int = -1,
        before_position: int | None = None,
        tail: bool = False,
        limit: int = 200,
    ) -> list[WorkActivityItem]:
        params: dict[str, Any] = {"after_position": after_position, "limit": limit}
        if before_position is not None:
            params["before_position"] = before_position
        if tail:
            params["tail"] = "true"
        rows = await self.services.json_request(
            "Tsuchi",
            "GET",
            f"/api/work/threads/{thread_id}/activity",
            params=params,
        )
        items = [WorkActivityItem.model_validate(row) for row in rows]

        # Backwards-compatibility fallback when talking to an older Tsuchi
        # server that ignores `tail` or `before_position` and always returns
        # items from the start (`position > -1 ORDER BY position ASC`).
        if before_position is not None:
            old_tsuchi = bool(items) and (
                any(item.position >= before_position for item in items)
                or (
                    len(items) == limit
                    and items[0].position == 0
                    and items[-1].position < before_position - 1
                )
            )
            if old_tsuchi:
                collected = [item for item in items if item.position < before_position]
                cursor = items[-1].position
                while cursor < before_position - 1:
                    next_rows = await self.services.json_request(
                        "Tsuchi",
                        "GET",
                        f"/api/work/threads/{thread_id}/activity",
                        params={"after_position": cursor, "limit": 500},
                    )
                    batch = [WorkActivityItem.model_validate(row) for row in next_rows]
                    if not batch:
                        break
                    collected.extend(
                        item for item in batch if item.position < before_position
                    )
                    if len(collected) > limit:
                        collected = collected[-limit:]
                    cursor = batch[-1].position
                    if len(batch) < 500 or cursor >= before_position - 1:
                        break
                return collected[-limit:]
            return items

        if (
            tail
            and after_position < 0
            and len(items) == limit
            and items[0].position == 0
        ):
            collected = list(items)
            cursor = items[-1].position
            while True:
                next_rows = await self.services.json_request(
                    "Tsuchi",
                    "GET",
                    f"/api/work/threads/{thread_id}/activity",
                    params={"after_position": cursor, "limit": 500},
                )
                batch = [WorkActivityItem.model_validate(row) for row in next_rows]
                if not batch:
                    break
                collected.extend(batch)
                if len(collected) > limit:
                    collected = collected[-limit:]
                cursor = batch[-1].position
                if len(batch) < 500:
                    break
            return collected[-limit:]

        return items

    async def wake_snoozed(self) -> list[WorkThread]:
        rows = await self.services.json_request(
            "Tsuchi", "POST", "/api/work/threads/wake-snoozed"
        )
        return [WorkThread.model_validate(row) for row in rows]

    async def get_sync_snapshot(
        self,
        machine_id: UUID,
        *,
        include_activity: bool = True,
        upstream: bool = False,
    ) -> WorkSyncSnapshot:
        service = (
            "Kadan"
            if upstream and self.services.settings.kadan_server_url
            else "Tsuchi"
        )
        raw = await self.services.json_request(
            service,
            "GET",
            "/api/work/sync/snapshot",
            params={
                "machine_id": str(machine_id),
                "include_activity": "true" if include_activity else "false",
            },
            timeout=30,
        )
        return WorkSyncSnapshot.model_validate(raw)

    async def sync_machine(
        self, body: WorkSyncRequest, *, upstream: bool = False
    ) -> WorkSyncResponse:
        service = (
            "Kadan"
            if upstream and self.services.settings.kadan_server_url
            else "Tsuchi"
        )
        raw = await self.services.json_request(
            service,
            "POST",
            "/api/work/sync",
            json=body.model_dump(mode="json"),
            timeout=30,
        )
        return WorkSyncResponse.model_validate(raw)

    async def import_sync_snapshot(
        self, body: WorkSyncImportRequest
    ) -> WorkSyncSnapshot:
        raw = await self.services.json_request(
            "Tsuchi",
            "POST",
            "/api/work/sync/import",
            json=body.model_dump(mode="json"),
            timeout=30,
        )
        return WorkSyncSnapshot.model_validate(raw)

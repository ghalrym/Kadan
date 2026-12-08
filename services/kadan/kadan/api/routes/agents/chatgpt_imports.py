"""HTTP API routes for ChatGPT export upload/staging, inspection, and import jobs."""

from __future__ import annotations

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile

from ...chatgpt_import import ChatGptArchiveInspector
from ...config import ServiceError
from ...owner_auth import require_owner_auth
from ...pydantic_models.chatgpt_import import (
    ChatGptArchiveInspection,
    ChatGptImportCategoryProgress,
    ChatGptImportJob,
    ChatGptImportJobCreate,
    ChatGptImportJobStatus,
    ChatGptImportProgress,
    ChatGptImportStartRequest,
)
from ...pydantic_models.resources import AgentKey

router = APIRouter(dependencies=[Depends(require_owner_auth)])


@router.post("/api/agents/{key}/chatgpt-imports/uploads", status_code=201)
async def upload_and_inspect_chatgpt_export(
    key: AgentKey,
    request: Request,
    file: Annotated[UploadFile, File()],
    upload_id: Annotated[UUID | None, Form()] = None,
) -> ChatGptArchiveInspection:
    """Stream a ChatGPT export `.zip` to staged disk storage and inspect it lazily."""
    services = request.app.state.services
    try:
        await services.agent(key)
        staged = await services.chatgpt_imports.staging.stage_upload(
            key, file, upload_id=upload_id
        )
        try:
            return await asyncio.to_thread(
                ChatGptArchiveInspector.inspect,
                staged.path,
                upload_id=staged.upload_id,
                filename=staged.filename,
                size_bytes=staged.size_bytes,
            )
        except Exception:
            services.chatgpt_imports.staging.delete_staged_upload(key, staged.upload_id)
            raise
    finally:
        await file.close()


@router.get("/api/agents/{key}/chatgpt-imports/uploads/{upload_id}")
async def inspect_staged_chatgpt_export(
    key: AgentKey,
    upload_id: UUID,
    request: Request,
) -> ChatGptArchiveInspection:
    """Inspect an already-staged ChatGPT export `.zip`."""
    services = request.app.state.services
    await services.agent(key)
    staged = services.chatgpt_imports.staging.resolve_staged_zip(key, upload_id)
    return await asyncio.to_thread(
        ChatGptArchiveInspector.inspect,
        staged.path,
        upload_id=staged.upload_id,
        filename=staged.filename,
        size_bytes=staged.size_bytes,
    )


@router.delete("/api/agents/{key}/chatgpt-imports/uploads/{upload_id}", status_code=204)
async def discard_staged_chatgpt_export(
    key: AgentKey,
    upload_id: UUID,
    request: Request,
) -> None:
    """Discard an unstarted staged ChatGPT export `.zip`."""
    services = request.app.state.services
    await services.agent(key)
    services.chatgpt_imports.staging.delete_staged_upload(key, upload_id)


@router.post("/api/agents/{key}/chatgpt-imports", status_code=201)
async def start_chatgpt_import_job(
    key: AgentKey,
    value: ChatGptImportStartRequest,
    request: Request,
) -> ChatGptImportJob:
    """Create a durable ChatGPT import job from a staged `.zip` (runs straight to completion)."""
    services = request.app.state.services
    await services.agent(key)
    staged = services.chatgpt_imports.staging.resolve_staged_zip(key, value.upload_id)
    inspection = await asyncio.to_thread(
        ChatGptArchiveInspector.inspect,
        staged.path,
        upload_id=staged.upload_id,
        filename=staged.filename,
        size_bytes=staged.size_bytes,
    )

    selected_dot_room_id = value.selected_dot_room_id
    if "dot_chat" in value.selected_categories:
        valid_room_ids = {room.room_id for room in inspection.dot_rooms}
        if inspection.requires_dot_room_picker:
            if not selected_dot_room_id:
                raise ServiceError(
                    "Choose which room is your Dot chat before starting the import.",
                    422,
                    "dot_room_required",
                )
            if selected_dot_room_id not in valid_room_ids:
                raise ServiceError(
                    "The selected Dot chat room was not found in this export.",
                    422,
                    "invalid_dot_room",
                )
        elif len(inspection.dot_rooms) == 1:
            if selected_dot_room_id is None:
                selected_dot_room_id = inspection.dot_rooms[0].room_id
            elif selected_dot_room_id not in valid_room_ids:
                raise ServiceError(
                    "The selected Dot chat room was not found in this export.",
                    422,
                    "invalid_dot_room",
                )

    initial_progress = ChatGptImportProgress(
        phase="queued",
        categories={
            category: ChatGptImportCategoryProgress(
                status="pending",
                total_items=inspection.categories[category].count,
            )
            for category in value.selected_categories
        },
        message="Queued to start importing.",
    )
    return await services.chatgpt_imports.create_job(
        key,
        ChatGptImportJobCreate(
            id=value.job_id,
            selected_categories=value.selected_categories,
            selected_dot_room_id=selected_dot_room_id,
            staged_zip_path=str(staged.path),
            source_filename=staged.filename,
            progress=initial_progress,
            checkpoint={"upload_id": str(staged.upload_id)},
        ),
    )


@router.get("/api/agents/{key}/chatgpt-imports")
async def list_chatgpt_import_jobs(
    key: AgentKey,
    request: Request,
    status: ChatGptImportJobStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ChatGptImportJob]:
    """List ChatGPT import jobs for an agent, newest first."""
    return await request.app.state.services.chatgpt_imports.list_jobs(
        key, status=status, limit=limit, offset=offset
    )


@router.get("/api/agents/{key}/chatgpt-imports/{job_id}")
async def get_chatgpt_import_job(
    key: AgentKey,
    job_id: UUID,
    request: Request,
) -> ChatGptImportJob:
    """Get a single ChatGPT import job's live status, progress, and completion summary."""
    return await request.app.state.services.chatgpt_imports.get_job(key, job_id)

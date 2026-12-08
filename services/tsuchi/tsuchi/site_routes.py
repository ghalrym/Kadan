from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Response

from .config import StorageError
from .models import (
    AgentKey,
    Site,
    SiteCreate,
    SiteFileEntry,
    SiteRollback,
    SiteSlug,
    SiteStateEntry,
    SiteStateKeyDeleteResult,
    SiteStateKeyPut,
    SiteStatePatch,
    SiteStatePut,
    SiteStateSnapshot,
    SiteUpdate,
    SiteVersion,
    SiteVersionCreate,
    SiteVersionDetail,
)
from .repository import Repository
from .services import FileStorage


def _file_response(data: bytes, media_type: str) -> Response:
    return Response(
        content=data,
        media_type=media_type,
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


def register_site_routes(
    router: APIRouter, repository: Repository, files: FileStorage
) -> None:
    """Register agent-scoped and site-ID-scoped Sites & site_state HTTP routes."""

    # ── Agent-scoped Sites routes ─────────────────────────────────────────────

    @router.get("/agents/{key}/sites", response_model=list[Site])
    def list_agent_sites(key: AgentKey, q: str = ""):
        return repository.list_sites(key, query=q)

    @router.post("/agents/{key}/sites", response_model=Site, status_code=201)
    def create_agent_site(key: AgentKey, value: SiteCreate):
        return files.create_site(key, value)

    @router.get("/agents/{key}/sites/by-slug/{slug}", response_model=Site)
    def get_agent_site_by_slug(key: AgentKey, slug: SiteSlug):
        return repository.get_site_by_slug(slug, agent_key=key)

    @router.get("/agents/{key}/sites/{site_id}", response_model=Site)
    def get_agent_site(key: AgentKey, site_id: UUID):
        return repository.get_site(site_id, agent_key=key)

    @router.put("/agents/{key}/sites/{site_id}", response_model=Site)
    @router.patch("/agents/{key}/sites/{site_id}", response_model=Site)
    def update_agent_site(key: AgentKey, site_id: UUID, value: SiteUpdate):
        return repository.update_site(site_id, value, agent_key=key)

    @router.delete("/agents/{key}/sites/{site_id}", status_code=204)
    def delete_agent_site(key: AgentKey, site_id: UUID):
        files.delete_site(site_id, agent_key=key)

    @router.get(
        "/agents/{key}/sites/{site_id}/versions", response_model=list[SiteVersion]
    )
    def list_agent_site_versions(key: AgentKey, site_id: UUID):
        return repository.list_site_versions(site_id, agent_key=key)

    @router.post(
        "/agents/{key}/sites/{site_id}/versions",
        response_model=SiteVersionDetail,
        status_code=201,
    )
    def publish_agent_site_version(
        key: AgentKey, site_id: UUID, value: SiteVersionCreate
    ):
        return files.publish_site_version(site_id, value, agent_key=key)

    @router.get(
        "/agents/{key}/sites/{site_id}/versions/{version_id}",
        response_model=SiteVersionDetail,
    )
    def get_agent_site_version(key: AgentKey, site_id: UUID, version_id: UUID):
        return repository.get_site_version(site_id, version_id, agent_key=key)

    @router.get(
        "/agents/{key}/sites/{site_id}/versions/{version_id}/files",
        response_model=list[SiteFileEntry],
    )
    def list_agent_site_version_files(key: AgentKey, site_id: UUID, version_id: UUID):
        return repository.get_site_version(site_id, version_id, agent_key=key).files

    @router.get(
        "/agents/{key}/sites/{site_id}/versions/{version_id}/files/{file_path:path}"
    )
    def read_agent_site_version_file(
        key: AgentKey, site_id: UUID, version_id: UUID, file_path: str
    ):
        data, media_type = files.read_site_file(
            site_id, file_path, version_id=version_id, agent_key=key
        )
        return _file_response(data, media_type)

    @router.get(
        "/agents/{key}/sites/{site_id}/files", response_model=list[SiteFileEntry]
    )
    def list_agent_site_current_files(key: AgentKey, site_id: UUID):
        site = repository.get_site(site_id, agent_key=key)
        if site.current_version_id is None:
            raise StorageError("Site has no active version", 404)
        return repository.get_site_version(
            site_id, site.current_version_id, agent_key=key
        ).files

    @router.get("/agents/{key}/sites/{site_id}/files/{file_path:path}")
    def read_agent_site_current_file(key: AgentKey, site_id: UUID, file_path: str):
        data, media_type = files.read_site_file(site_id, file_path, agent_key=key)
        return _file_response(data, media_type)

    @router.post("/agents/{key}/sites/{site_id}/rollback", response_model=Site)
    def rollback_agent_site(key: AgentKey, site_id: UUID, value: SiteRollback):
        return repository.rollback_site(site_id, value, agent_key=key)

    @router.get("/agents/{key}/sites/{site_id}/state", response_model=SiteStateSnapshot)
    def get_agent_site_state(key: AgentKey, site_id: UUID):
        return repository.get_site_state(site_id, agent_key=key)

    @router.put("/agents/{key}/sites/{site_id}/state", response_model=SiteStateSnapshot)
    def put_agent_site_state(key: AgentKey, site_id: UUID, value: SiteStatePut):
        return repository.put_site_state(site_id, value, agent_key=key)

    @router.patch(
        "/agents/{key}/sites/{site_id}/state", response_model=SiteStateSnapshot
    )
    def patch_agent_site_state(key: AgentKey, site_id: UUID, value: SiteStatePatch):
        return repository.patch_site_state(site_id, value, agent_key=key)

    @router.delete(
        "/agents/{key}/sites/{site_id}/state", response_model=SiteStateSnapshot
    )
    def clear_agent_site_state(
        key: AgentKey,
        site_id: UUID,
        expected_revision: Annotated[int | None, Query(ge=0)] = None,
    ):
        return repository.clear_site_state(
            site_id, expected_revision=expected_revision, agent_key=key
        )

    @router.get(
        "/agents/{key}/sites/{site_id}/state/{state_key}",
        response_model=SiteStateEntry,
    )
    def get_agent_site_state_key(key: AgentKey, site_id: UUID, state_key: str):
        return repository.get_site_state_key(site_id, state_key, agent_key=key)

    @router.put(
        "/agents/{key}/sites/{site_id}/state/{state_key}",
        response_model=SiteStateEntry,
    )
    def put_agent_site_state_key(
        key: AgentKey, site_id: UUID, state_key: str, value: SiteStateKeyPut
    ):
        return repository.put_site_state_key(site_id, state_key, value, agent_key=key)

    @router.delete(
        "/agents/{key}/sites/{site_id}/state/{state_key}",
        response_model=SiteStateKeyDeleteResult,
    )
    def delete_agent_site_state_key(
        key: AgentKey,
        site_id: UUID,
        state_key: str,
        expected_revision: Annotated[int | None, Query(ge=0)] = None,
    ):
        return repository.delete_site_state_key(
            site_id,
            state_key,
            expected_revision=expected_revision,
            agent_key=key,
        )

    # ── Global / direct site-ID Sites routes ──────────────────────────────────

    @router.get("/sites", response_model=list[Site])
    def list_sites(agent_key: AgentKey | None = None, q: str = ""):
        return repository.list_sites(agent_key, query=q)

    @router.get("/sites/by-slug/{slug}", response_model=Site)
    def get_site_by_slug(slug: SiteSlug, agent_key: AgentKey | None = None):
        return repository.get_site_by_slug(slug, agent_key=agent_key)

    @router.get("/sites/{site_id}", response_model=Site)
    def get_site(site_id: UUID):
        return repository.get_site(site_id)

    @router.put("/sites/{site_id}", response_model=Site)
    @router.patch("/sites/{site_id}", response_model=Site)
    def update_site(site_id: UUID, value: SiteUpdate):
        return repository.update_site(site_id, value)

    @router.delete("/sites/{site_id}", status_code=204)
    def delete_site(site_id: UUID):
        files.delete_site(site_id)

    @router.get("/sites/{site_id}/versions", response_model=list[SiteVersion])
    def list_site_versions(site_id: UUID):
        return repository.list_site_versions(site_id)

    @router.post(
        "/sites/{site_id}/versions",
        response_model=SiteVersionDetail,
        status_code=201,
    )
    def publish_site_version(site_id: UUID, value: SiteVersionCreate):
        return files.publish_site_version(site_id, value)

    @router.get(
        "/sites/{site_id}/versions/{version_id}", response_model=SiteVersionDetail
    )
    def get_site_version(site_id: UUID, version_id: UUID):
        return repository.get_site_version(site_id, version_id)

    @router.get(
        "/sites/{site_id}/versions/{version_id}/files",
        response_model=list[SiteFileEntry],
    )
    def list_site_version_files(site_id: UUID, version_id: UUID):
        return repository.get_site_version(site_id, version_id).files

    @router.get("/sites/{site_id}/versions/{version_id}/files/{file_path:path}")
    def read_site_version_file(site_id: UUID, version_id: UUID, file_path: str):
        data, media_type = files.read_site_file(
            site_id, file_path, version_id=version_id
        )
        return _file_response(data, media_type)

    @router.get("/sites/{site_id}/files", response_model=list[SiteFileEntry])
    def list_site_current_files(site_id: UUID):
        site = repository.get_site(site_id)
        if site.current_version_id is None:
            raise StorageError("Site has no active version", 404)
        return repository.get_site_version(site_id, site.current_version_id).files

    @router.get("/sites/{site_id}/files/{file_path:path}")
    def read_site_current_file(site_id: UUID, file_path: str):
        data, media_type = files.read_site_file(site_id, file_path)
        return _file_response(data, media_type)

    @router.post("/sites/{site_id}/rollback", response_model=Site)
    def rollback_site(site_id: UUID, value: SiteRollback):
        return repository.rollback_site(site_id, value)

    @router.get("/sites/{site_id}/state", response_model=SiteStateSnapshot)
    def get_site_state(site_id: UUID):
        return repository.get_site_state(site_id)

    @router.put("/sites/{site_id}/state", response_model=SiteStateSnapshot)
    def put_site_state(site_id: UUID, value: SiteStatePut):
        return repository.put_site_state(site_id, value)

    @router.patch("/sites/{site_id}/state", response_model=SiteStateSnapshot)
    def patch_site_state(site_id: UUID, value: SiteStatePatch):
        return repository.patch_site_state(site_id, value)

    @router.delete("/sites/{site_id}/state", response_model=SiteStateSnapshot)
    def clear_site_state(
        site_id: UUID,
        expected_revision: Annotated[int | None, Query(ge=0)] = None,
    ):
        return repository.clear_site_state(site_id, expected_revision=expected_revision)

    @router.get("/sites/{site_id}/state/{state_key}", response_model=SiteStateEntry)
    def get_site_state_key(site_id: UUID, state_key: str):
        return repository.get_site_state_key(site_id, state_key)

    @router.put("/sites/{site_id}/state/{state_key}", response_model=SiteStateEntry)
    def put_site_state_key(site_id: UUID, state_key: str, value: SiteStateKeyPut):
        return repository.put_site_state_key(site_id, state_key, value)

    @router.delete(
        "/sites/{site_id}/state/{state_key}", response_model=SiteStateKeyDeleteResult
    )
    def delete_site_state_key(
        site_id: UUID,
        state_key: str,
        expected_revision: Annotated[int | None, Query(ge=0)] = None,
    ):
        return repository.delete_site_state_key(
            site_id, state_key, expected_revision=expected_revision
        )

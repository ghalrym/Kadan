"""Kadan Sites management API, Tailscale shell, sandboxed content server, and per-site state routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

from ..config import ServiceError
from ..group_chat_oauth import request_mount_prefix
from ..owner_auth import (
    OwnerAuthContext,
    is_public_funnel_request,
    require_owner_auth,
    resolve_owner_auth,
    validate_csrf_for_cookie_request,
)
from ..pydantic_models.resources import AgentKey
from ..pydantic_models.sites import (
    DirectSiteCreate,
    Site,
    SiteCreate,
    SiteFileEntry,
    SiteRollback,
    SiteSessionRequest,
    SiteSessionResponse,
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
from ..sites import (
    DEFAULT_SITE_TOKEN_TTL_SECONDS,
    SITE_ERROR_SECURITY_HEADERS,
    SITE_REDIRECT_SECURITY_HEADERS,
    SITE_SHELL_SECURITY_HEADERS,
    content_type_for_media_type,
    guess_site_media_type,
    has_unsafe_raw_request_path,
    is_html_media_type,
    is_valid_site_slug,
    normalize_site_html,
    render_site_not_found_html,
    render_site_shell_html,
    resolve_bundle_file,
    site_content_headers,
    site_state_broadcaster_for_app,
    site_token_store_for_app,
    validate_site_file_path,
    validate_site_token,
    validate_sites_next_path,
)

router = APIRouter(tags=["Sites"])

_DEFAULT_SSE_POLL_SECONDS = 2.0
_DEFAULT_SSE_KEEPALIVE_SECONDS = 15.0


def _reject_funnel(request: Request) -> None:
    if is_public_funnel_request(request):
        raise ServiceError("Not found.", 404, "not_found")


async def _require_site_owner_auth(request: Request) -> OwnerAuthContext:
    _reject_funnel(request)
    auth = await require_owner_auth(request)
    if auth.auth_method == "loopback":
        validate_csrf_for_cookie_request(request)
    return auth


def _content_error_response(detail: str, code: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        {"detail": detail, "code": code},
        status_code=status_code,
        headers=site_content_headers(is_html=True),
    )


def _signin_redirect_for_sites(canonical_target: str) -> RedirectResponse:
    validated = validate_sites_next_path(canonical_target)
    if validated is None:
        return RedirectResponse(
            url="/", status_code=303, headers=SITE_REDIRECT_SECURITY_HEADERS
        )
    return RedirectResponse(
        url=f"/?next={quote(validated, safe='')}",
        status_code=303,
        headers=SITE_REDIRECT_SECURITY_HEADERS,
    )


def _build_session_response(
    request: Request,
    *,
    site: Site,
    auth: OwnerAuthContext,
    version_id: UUID | None = None,
    ttl_seconds: int | None = None,
) -> SiteSessionResponse:
    store = site_token_store_for_app(request.app)
    effective_ttl = (
        DEFAULT_SITE_TOKEN_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    )
    raw_token, record = store.issue(
        site_id=site.id,
        auth=auth,
        version_id=version_id,
        ttl_seconds=effective_ttl,
    )
    prefix = request_mount_prefix(request)
    content_url = f"{prefix}/api/sites/content/{raw_token}/{site.slug}/"
    expires_in = max(1, round(record.expires_at_mono - record.created_at_mono))
    return SiteSessionResponse(
        token=raw_token,
        site_id=site.id,
        slug=site.slug,
        version_id=record.version_id,
        expires_at=record.expires_at,
        expires_in=expires_in,
        content_url=content_url,
        shell_url=f"/sites/{site.slug}/",
    )


def _parse_since_revision(request: Request, query_since: int | None) -> int | None:
    if query_since is not None:
        return query_since
    raw_header = (request.headers.get("last-event-id") or "").strip()
    if raw_header:
        try:
            parsed = int(raw_header)
        except ValueError:
            return None
        if parsed >= 0:
            return parsed
    return None


def _format_state_sse_event(snapshot: SiteStateSnapshot) -> str:
    payload = json.dumps(snapshot.model_dump(mode="json"), separators=(",", ":"))
    return f"id: {snapshot.revision}\nevent: state\ndata: {payload}\n\n"


async def _is_owner_still_active(request: Request, auth: OwnerAuthContext) -> bool:
    services = request.app.state.services
    try:
        status = await services.owner_auth.status()
    except ServiceError:
        return False
    live_configured = bool(status.get("configured", False))
    live_pw_updated = (
        str(status["password_updated_at"])
        if status.get("password_updated_at") is not None
        else None
    )
    if (
        live_configured != auth.configured
        or live_pw_updated != auth.password_updated_at
    ):
        return False
    if auth.is_local:
        return True
    if not live_configured or auth.session_id is None:
        return False
    try:
        sessions = await services.owner_auth.list_sessions()
    except ServiceError:
        return False
    bound_id = str(auth.session_id)
    return any(
        isinstance(item, Mapping) and str(item.get("id", "")) == bound_id
        for item in sessions
    )


async def _stream_site_state_events(
    request: Request,
    *,
    site_id: UUID,
    auth: OwnerAuthContext,
    agent_key: str | None = None,
    since_revision: int | None = None,
    once: bool = False,
    max_events: int | None = None,
) -> StreamingResponse:
    services = request.app.state.services
    initial = await services.sites.get_state(site_id, agent_key=agent_key)
    broadcaster = site_state_broadcaster_for_app(request.app)
    poll_interval = float(
        getattr(
            request.app.state, "site_state_sse_poll_seconds", _DEFAULT_SSE_POLL_SECONDS
        )
    )
    keepalive_interval = float(
        getattr(
            request.app.state,
            "site_state_sse_keepalive_seconds",
            _DEFAULT_SSE_KEEPALIVE_SECONDS,
        )
    )

    async def event_generator() -> AsyncIterator[str]:
        sent = 0
        last_revision = since_revision if since_revision is not None else -1
        if since_revision is None or initial.revision > since_revision:
            yield _format_state_sse_event(initial)
            last_revision = initial.revision
            sent += 1
            if once or (max_events is not None and sent >= max_events):
                return
        elif once:
            return

        queue = broadcaster.subscribe(site_id)
        loop = asyncio.get_running_loop()
        last_activity = loop.time()
        try:
            while True:
                if await request.is_disconnected():
                    return
                try:
                    await asyncio.wait_for(queue.get(), timeout=poll_interval)
                except TimeoutError:
                    pass

                if await request.is_disconnected():
                    return
                if not await _is_owner_still_active(request, auth):
                    return

                try:
                    latest = await services.sites.get_state(
                        site_id, agent_key=agent_key
                    )
                except ServiceError as error:
                    if error.status == 404:
                        return
                    continue

                if latest.revision != last_revision:
                    yield _format_state_sse_event(latest)
                    last_revision = latest.revision
                    last_activity = loop.time()
                    sent += 1
                    if max_events is not None and sent >= max_events:
                        return
                elif loop.time() - last_activity >= keepalive_interval:
                    yield ": keepalive\n\n"
                    last_activity = loop.time()
        finally:
            broadcaster.unsubscribe(site_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "private, no-store, no-transform",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


# ── Private Tailscale direct shell (/sites/{slug} & /sites/{slug}/...) ───────


@router.api_route("/sites", methods=["GET", "HEAD"], include_in_schema=False)
@router.api_route("/sites/", methods=["GET", "HEAD"], include_in_schema=False)
async def sites_root_redirect(request: Request) -> Response:
    _reject_funnel(request)
    return RedirectResponse(
        url="/", status_code=303, headers=SITE_REDIRECT_SECURITY_HEADERS
    )


@router.api_route("/sites/{slug}", methods=["GET", "HEAD"], include_in_schema=False)
async def site_shell_bare(slug: str, request: Request) -> Response:
    _reject_funnel(request)
    if has_unsafe_raw_request_path(request.scope) or not is_valid_site_slug(slug):
        return JSONResponse(
            {"detail": "Invalid site path.", "code": "invalid_path"},
            status_code=400,
            headers=SITE_ERROR_SECURITY_HEADERS,
        )

    canonical_target = f"/sites/{slug}/"
    if request.url.query:
        canonical_target = f"{canonical_target}?{request.url.query}"
    validated_target = validate_sites_next_path(canonical_target)
    if validated_target is None:
        return JSONResponse(
            {"detail": "Invalid site path.", "code": "invalid_path"},
            status_code=400,
            headers=SITE_ERROR_SECURITY_HEADERS,
        )

    auth = await resolve_owner_auth(request)
    if not auth.authenticated:
        return _signin_redirect_for_sites(validated_target)

    return RedirectResponse(
        url=validated_target,
        status_code=307,
        headers=SITE_REDIRECT_SECURITY_HEADERS,
    )


@router.api_route(
    "/sites/{slug}/{subpath:path}", methods=["GET", "HEAD"], include_in_schema=False
)
async def site_shell(slug: str, subpath: str, request: Request) -> Response:
    _reject_funnel(request)
    if has_unsafe_raw_request_path(request.scope) or not is_valid_site_slug(slug):
        return JSONResponse(
            {"detail": "Invalid site path.", "code": "invalid_path"},
            status_code=400,
            headers=SITE_ERROR_SECURITY_HEADERS,
        )

    cleaned_subpath = ""
    if subpath:
        trailing = subpath.endswith("/")
        trimmed = subpath[:-1] if trailing else subpath
        if trimmed:
            try:
                validated_rel = validate_site_file_path(trimmed)
            except ServiceError:
                return JSONResponse(
                    {"detail": "Invalid site path.", "code": "invalid_path"},
                    status_code=400,
                    headers=SITE_ERROR_SECURITY_HEADERS,
                )
            encoded_rel = "/".join(
                quote(seg, safe="") for seg in validated_rel.split("/")
            )
            cleaned_subpath = f"{encoded_rel}/" if trailing else encoded_rel

    canonical_target = f"/sites/{slug}/{cleaned_subpath}"
    if request.url.query:
        canonical_target = f"{canonical_target}?{request.url.query}"
    validated_target = validate_sites_next_path(canonical_target)
    if validated_target is None:
        return JSONResponse(
            {"detail": "Invalid site path.", "code": "invalid_path"},
            status_code=400,
            headers=SITE_ERROR_SECURITY_HEADERS,
        )

    auth = await resolve_owner_auth(request)
    if not auth.authenticated:
        return _signin_redirect_for_sites(validated_target)

    services = request.app.state.services
    try:
        site = await services.sites.get_site_by_slug(slug)
    except ServiceError as error:
        if error.status == 404:
            return HTMLResponse(
                render_site_not_found_html(slug),
                status_code=404,
                headers=SITE_ERROR_SECURITY_HEADERS,
            )
        raise

    session = _build_session_response(request, site=site, auth=auth)
    iframe_src = f"{session.content_url}{cleaned_subpath}"
    if request.url.query:
        iframe_src = f"{iframe_src}?{request.url.query}"

    body = render_site_shell_html(
        title=site.title,
        slug=site.slug,
        site_id=site.id,
        api_prefix=request_mount_prefix(request),
        iframe_src=iframe_src,
        token_expires_in=session.expires_in,
        subpath=cleaned_subpath,
        query=request.url.query,
    )
    if request.method == "HEAD":
        encoded = body.encode("utf-8")
        return Response(
            content=b"",
            status_code=200,
            media_type="text/html; charset=utf-8",
            headers={
                **SITE_SHELL_SECURITY_HEADERS,
                "Content-Length": str(len(encoded)),
            },
        )
    return HTMLResponse(body, status_code=200, headers=SITE_SHELL_SECURITY_HEADERS)


# ── Sandboxed static content server (/api/sites/content/{token}/{slug}/...) ──


async def _serve_site_content(
    request: Request,
    *,
    site_token: str,
    slug: str,
    asset_path: str,
) -> Response:
    if is_public_funnel_request(request):
        return _content_error_response("Not found.", "not_found", 404)

    if has_unsafe_raw_request_path(request.scope) or not is_valid_site_slug(slug):
        return _content_error_response(
            "Invalid site content path.", "invalid_path", 400
        )

    try:
        record = await validate_site_token(request, site_token)
    except ServiceError as error:
        return _content_error_response(str(error), error.code, error.status)

    services = request.app.state.services
    try:
        site = await services.sites.get_site(record.site_id)
    except ServiceError as error:
        return _content_error_response(str(error), error.code, error.status)

    if site.slug != slug:
        return _content_error_response(
            "This preview token does not match the requested site.",
            "site_scope_mismatch",
            403,
        )

    version_id = record.version_id or site.current_version_id
    if version_id is None:
        return _content_error_response(
            "This site has no published version yet.", "site_no_version", 404
        )

    try:
        version = await services.sites.get_version(site.id, version_id)
    except ServiceError as error:
        return _content_error_response(str(error), error.code, error.status)

    bundle_paths = {entry.path for entry in version.files}
    media_by_path = {entry.path: entry.media_type for entry in version.files}

    try:
        target_path = resolve_bundle_file(
            asset_path, entry_file=version.entry_file, bundle_paths=bundle_paths
        )
    except ServiceError as error:
        return _content_error_response(str(error), error.code, error.status)

    if target_path is None:
        return _content_error_response("Site file not found.", "not_found", 404)

    try:
        raw_bytes, upstream_media = await services.sites.read_file(
            site.id, target_path, version_id=version_id
        )
    except ServiceError as error:
        return _content_error_response(str(error), error.code, error.status)

    media_type = (
        media_by_path.get(target_path)
        or guess_site_media_type(target_path)
        or upstream_media
    )
    is_html = is_html_media_type(media_type)
    payload = raw_bytes
    if is_html:
        prefix = request_mount_prefix(request)
        content_base = f"{prefix}/api/sites/content/{site_token}/{site.slug}/"
        html_text = raw_bytes.decode("utf-8", errors="replace")
        normalized = normalize_site_html(
            html_text,
            content_base=content_base,
            bundle_paths=bundle_paths,
            entry_file=version.entry_file,
        )
        payload = normalized.encode("utf-8")

    headers = site_content_headers(is_html=is_html)
    headers["Content-Length"] = str(len(payload))
    return Response(
        content=b"" if request.method == "HEAD" else payload,
        status_code=200,
        media_type=content_type_for_media_type(media_type),
        headers=headers,
    )


@router.api_route(
    "/api/sites/content/{site_token}/{slug}",
    methods=["GET", "HEAD"],
    include_in_schema=False,
)
async def serve_site_content_root(
    site_token: str, slug: str, request: Request
) -> Response:
    return await _serve_site_content(
        request, site_token=site_token, slug=slug, asset_path=""
    )


@router.api_route(
    "/api/sites/content/{site_token}/{slug}/{asset_path:path}",
    methods=["GET", "HEAD"],
    include_in_schema=False,
)
async def serve_site_content_file(
    site_token: str, slug: str, asset_path: str, request: Request
) -> Response:
    return await _serve_site_content(
        request, site_token=site_token, slug=slug, asset_path=asset_path
    )


# ── Agent-scoped Sites management & state API ────────────────────────────────


@router.get("/api/agents/{key}/sites", response_model=list[Site])
async def list_agent_sites(
    key: AgentKey,
    request: Request,
    q: Annotated[str, Query(max_length=500)] = "",
) -> list[Site]:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.list_sites(key, q=q)


@router.post("/api/agents/{key}/sites", response_model=Site, status_code=201)
async def create_agent_site(key: AgentKey, value: SiteCreate, request: Request) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.create_site(key, value)


@router.get("/api/agents/{key}/sites/by-slug/{slug}", response_model=Site)
async def get_agent_site_by_slug(
    key: AgentKey, slug: SiteSlug, request: Request
) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.get_site_by_slug(slug, agent_key=key)


@router.get("/api/agents/{key}/sites/{site_id}", response_model=Site)
async def get_agent_site(key: AgentKey, site_id: UUID, request: Request) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.get_site(site_id, agent_key=key)


@router.put("/api/agents/{key}/sites/{site_id}", response_model=Site)
@router.patch("/api/agents/{key}/sites/{site_id}", response_model=Site)
async def update_agent_site(
    key: AgentKey, site_id: UUID, value: SiteUpdate, request: Request
) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.update_site(
        site_id, value, agent_key=key
    )


@router.delete("/api/agents/{key}/sites/{site_id}", status_code=204)
async def delete_agent_site(key: AgentKey, site_id: UUID, request: Request) -> None:
    await _require_site_owner_auth(request)
    await request.app.state.services.sites.delete_site(site_id, agent_key=key)
    site_token_store_for_app(request.app).revoke_for_site(site_id)


@router.get(
    "/api/agents/{key}/sites/{site_id}/versions",
    response_model=list[SiteVersion],
)
async def list_agent_site_versions(
    key: AgentKey, site_id: UUID, request: Request
) -> list[SiteVersion]:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.list_versions(site_id, agent_key=key)


@router.post(
    "/api/agents/{key}/sites/{site_id}/versions",
    response_model=SiteVersionDetail,
    status_code=201,
)
async def publish_agent_site_version(
    key: AgentKey,
    site_id: UUID,
    value: SiteVersionCreate,
    request: Request,
) -> SiteVersionDetail:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.publish_version(
        site_id, value, agent_key=key
    )


@router.get(
    "/api/agents/{key}/sites/{site_id}/versions/{version_id}",
    response_model=SiteVersionDetail,
)
async def get_agent_site_version(
    key: AgentKey, site_id: UUID, version_id: UUID, request: Request
) -> SiteVersionDetail:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.get_version(
        site_id, version_id, agent_key=key
    )


@router.get(
    "/api/agents/{key}/sites/{site_id}/versions/{version_id}/files",
    response_model=list[SiteFileEntry],
)
async def list_agent_site_version_files(
    key: AgentKey, site_id: UUID, version_id: UUID, request: Request
) -> list[SiteFileEntry]:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.list_version_files(
        site_id, version_id, agent_key=key
    )


@router.get(
    "/api/agents/{key}/sites/{site_id}/files",
    response_model=list[SiteFileEntry],
)
async def list_agent_site_files(
    key: AgentKey, site_id: UUID, request: Request
) -> list[SiteFileEntry]:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.list_current_files(
        site_id, agent_key=key
    )


@router.post("/api/agents/{key}/sites/{site_id}/rollback", response_model=Site)
async def rollback_agent_site(
    key: AgentKey, site_id: UUID, value: SiteRollback, request: Request
) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.rollback_site(
        site_id, value, agent_key=key
    )


@router.post(
    "/api/agents/{key}/sites/{site_id}/session",
    response_model=SiteSessionResponse,
    status_code=201,
)
async def create_agent_site_session(
    key: AgentKey,
    site_id: UUID,
    request: Request,
    response: Response,
    body: Annotated[SiteSessionRequest | None, Body()] = None,
) -> SiteSessionResponse:
    auth = await _require_site_owner_auth(request)
    services = request.app.state.services
    site = await services.sites.get_site(site_id, agent_key=key)
    version_id = body.version_id if body is not None else None
    if version_id is not None:
        await services.sites.get_version(site.id, version_id, agent_key=key)
    response.headers["Cache-Control"] = "no-store"
    return _build_session_response(
        request,
        site=site,
        auth=auth,
        version_id=version_id,
        ttl_seconds=body.ttl_seconds if body is not None else None,
    )


@router.get(
    "/api/agents/{key}/sites/{site_id}/state",
    response_model=SiteStateSnapshot,
)
async def get_agent_site_state(
    key: AgentKey, site_id: UUID, request: Request, response: Response
) -> SiteStateSnapshot:
    await _require_site_owner_auth(request)
    response.headers["Cache-Control"] = "no-store"
    return await request.app.state.services.sites.get_state(site_id, agent_key=key)


@router.put(
    "/api/agents/{key}/sites/{site_id}/state",
    response_model=SiteStateSnapshot,
)
async def put_agent_site_state(
    key: AgentKey,
    site_id: UUID,
    value: SiteStatePut,
    request: Request,
    response: Response,
) -> SiteStateSnapshot:
    await _require_site_owner_auth(request)
    snapshot = await request.app.state.services.sites.put_state(
        site_id, value, agent_key=key
    )
    site_state_broadcaster_for_app(request.app).publish(site_id, snapshot.revision)
    response.headers["Cache-Control"] = "no-store"
    return snapshot


@router.patch(
    "/api/agents/{key}/sites/{site_id}/state",
    response_model=SiteStateSnapshot,
)
async def patch_agent_site_state(
    key: AgentKey,
    site_id: UUID,
    value: SiteStatePatch,
    request: Request,
    response: Response,
) -> SiteStateSnapshot:
    await _require_site_owner_auth(request)
    snapshot = await request.app.state.services.sites.patch_state(
        site_id, value, agent_key=key
    )
    site_state_broadcaster_for_app(request.app).publish(site_id, snapshot.revision)
    response.headers["Cache-Control"] = "no-store"
    return snapshot


@router.delete(
    "/api/agents/{key}/sites/{site_id}/state",
    response_model=SiteStateSnapshot,
)
async def clear_agent_site_state(
    key: AgentKey,
    site_id: UUID,
    request: Request,
    response: Response,
    expected_revision: Annotated[int | None, Query(ge=0)] = None,
) -> SiteStateSnapshot:
    await _require_site_owner_auth(request)
    snapshot = await request.app.state.services.sites.clear_state(
        site_id, expected_revision=expected_revision, agent_key=key
    )
    site_state_broadcaster_for_app(request.app).publish(site_id, snapshot.revision)
    response.headers["Cache-Control"] = "no-store"
    return snapshot


@router.get("/api/agents/{key}/sites/{site_id}/state/events")
async def stream_agent_site_state_events(
    key: AgentKey,
    site_id: UUID,
    request: Request,
    since_revision: Annotated[int | None, Query(ge=0)] = None,
    once: bool = False,
    max_events: Annotated[int | None, Query(ge=1, le=100)] = None,
) -> StreamingResponse:
    auth = await _require_site_owner_auth(request)
    return await _stream_site_state_events(
        request,
        site_id=site_id,
        auth=auth,
        agent_key=key,
        since_revision=_parse_since_revision(request, since_revision),
        once=once,
        max_events=max_events,
    )


@router.get(
    "/api/agents/{key}/sites/{site_id}/state/{state_key}",
    response_model=SiteStateEntry,
)
async def get_agent_site_state_key(
    key: AgentKey,
    site_id: UUID,
    state_key: str,
    request: Request,
    response: Response,
) -> SiteStateEntry:
    await _require_site_owner_auth(request)
    response.headers["Cache-Control"] = "no-store"
    return await request.app.state.services.sites.get_state_key(
        site_id, state_key, agent_key=key
    )


@router.put(
    "/api/agents/{key}/sites/{site_id}/state/{state_key}",
    response_model=SiteStateEntry,
)
async def put_agent_site_state_key(
    key: AgentKey,
    site_id: UUID,
    state_key: str,
    value: SiteStateKeyPut,
    request: Request,
    response: Response,
) -> SiteStateEntry:
    await _require_site_owner_auth(request)
    entry = await request.app.state.services.sites.put_state_key(
        site_id, state_key, value, agent_key=key
    )
    site_state_broadcaster_for_app(request.app).publish(site_id, entry.revision)
    response.headers["Cache-Control"] = "no-store"
    return entry


@router.delete(
    "/api/agents/{key}/sites/{site_id}/state/{state_key}",
    response_model=SiteStateKeyDeleteResult,
)
async def delete_agent_site_state_key(
    key: AgentKey,
    site_id: UUID,
    state_key: str,
    request: Request,
    response: Response,
    expected_revision: Annotated[int | None, Query(ge=0)] = None,
) -> SiteStateKeyDeleteResult:
    await _require_site_owner_auth(request)
    result = await request.app.state.services.sites.delete_state_key(
        site_id,
        state_key,
        expected_revision=expected_revision,
        agent_key=key,
    )
    site_state_broadcaster_for_app(request.app).publish(site_id, result.revision)
    response.headers["Cache-Control"] = "no-store"
    return result


# ── Direct site-ID management & state API (/api/sites/*) ─────────────────────


@router.get("/api/sites", response_model=list[Site])
async def list_sites(
    request: Request,
    agent_key: AgentKey | None = None,
    q: Annotated[str, Query(max_length=500)] = "",
) -> list[Site]:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.list_sites(agent_key, q=q)


@router.post("/api/sites", response_model=Site, status_code=201)
async def create_site(value: DirectSiteCreate, request: Request) -> Site:
    await _require_site_owner_auth(request)
    payload = SiteCreate.model_validate(value.model_dump(exclude={"agent_key"}))
    return await request.app.state.services.sites.create_site(value.agent_key, payload)


@router.get("/api/sites/by-slug/{slug}", response_model=Site)
async def get_site_by_slug(
    slug: SiteSlug,
    request: Request,
    agent_key: AgentKey | None = None,
) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.get_site_by_slug(
        slug, agent_key=agent_key
    )


@router.get("/api/sites/{site_id}", response_model=Site)
async def get_site(site_id: UUID, request: Request) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.get_site(site_id)


@router.put("/api/sites/{site_id}", response_model=Site)
@router.patch("/api/sites/{site_id}", response_model=Site)
async def update_site(site_id: UUID, value: SiteUpdate, request: Request) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.update_site(site_id, value)


@router.delete("/api/sites/{site_id}", status_code=204)
async def delete_site(site_id: UUID, request: Request) -> None:
    await _require_site_owner_auth(request)
    await request.app.state.services.sites.delete_site(site_id)
    site_token_store_for_app(request.app).revoke_for_site(site_id)


@router.get("/api/sites/{site_id}/versions", response_model=list[SiteVersion])
async def list_site_versions(site_id: UUID, request: Request) -> list[SiteVersion]:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.list_versions(site_id)


@router.post(
    "/api/sites/{site_id}/versions",
    response_model=SiteVersionDetail,
    status_code=201,
)
async def publish_site_version(
    site_id: UUID, value: SiteVersionCreate, request: Request
) -> SiteVersionDetail:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.publish_version(site_id, value)


@router.get(
    "/api/sites/{site_id}/versions/{version_id}",
    response_model=SiteVersionDetail,
)
async def get_site_version(
    site_id: UUID, version_id: UUID, request: Request
) -> SiteVersionDetail:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.get_version(site_id, version_id)


@router.get(
    "/api/sites/{site_id}/versions/{version_id}/files",
    response_model=list[SiteFileEntry],
)
async def list_site_version_files(
    site_id: UUID, version_id: UUID, request: Request
) -> list[SiteFileEntry]:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.list_version_files(
        site_id, version_id
    )


@router.get("/api/sites/{site_id}/files", response_model=list[SiteFileEntry])
async def list_site_files(site_id: UUID, request: Request) -> list[SiteFileEntry]:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.list_current_files(site_id)


@router.post("/api/sites/{site_id}/rollback", response_model=Site)
async def rollback_site(site_id: UUID, value: SiteRollback, request: Request) -> Site:
    await _require_site_owner_auth(request)
    return await request.app.state.services.sites.rollback_site(site_id, value)


@router.post(
    "/api/sites/{site_id}/session",
    response_model=SiteSessionResponse,
    status_code=201,
)
async def create_site_session(
    site_id: UUID,
    request: Request,
    response: Response,
    body: Annotated[SiteSessionRequest | None, Body()] = None,
) -> SiteSessionResponse:
    auth = await _require_site_owner_auth(request)
    services = request.app.state.services
    site = await services.sites.get_site(site_id)
    version_id = body.version_id if body is not None else None
    if version_id is not None:
        await services.sites.get_version(site.id, version_id)
    response.headers["Cache-Control"] = "no-store"
    return _build_session_response(
        request,
        site=site,
        auth=auth,
        version_id=version_id,
        ttl_seconds=body.ttl_seconds if body is not None else None,
    )


@router.get("/api/sites/{site_id}/state", response_model=SiteStateSnapshot)
async def get_site_state(
    site_id: UUID, request: Request, response: Response
) -> SiteStateSnapshot:
    await _require_site_owner_auth(request)
    response.headers["Cache-Control"] = "no-store"
    return await request.app.state.services.sites.get_state(site_id)


@router.put("/api/sites/{site_id}/state", response_model=SiteStateSnapshot)
async def put_site_state(
    site_id: UUID,
    value: SiteStatePut,
    request: Request,
    response: Response,
) -> SiteStateSnapshot:
    await _require_site_owner_auth(request)
    snapshot = await request.app.state.services.sites.put_state(site_id, value)
    site_state_broadcaster_for_app(request.app).publish(site_id, snapshot.revision)
    response.headers["Cache-Control"] = "no-store"
    return snapshot


@router.patch("/api/sites/{site_id}/state", response_model=SiteStateSnapshot)
async def patch_site_state(
    site_id: UUID,
    value: SiteStatePatch,
    request: Request,
    response: Response,
) -> SiteStateSnapshot:
    await _require_site_owner_auth(request)
    snapshot = await request.app.state.services.sites.patch_state(site_id, value)
    site_state_broadcaster_for_app(request.app).publish(site_id, snapshot.revision)
    response.headers["Cache-Control"] = "no-store"
    return snapshot


@router.delete("/api/sites/{site_id}/state", response_model=SiteStateSnapshot)
async def clear_site_state(
    site_id: UUID,
    request: Request,
    response: Response,
    expected_revision: Annotated[int | None, Query(ge=0)] = None,
) -> SiteStateSnapshot:
    await _require_site_owner_auth(request)
    snapshot = await request.app.state.services.sites.clear_state(
        site_id, expected_revision=expected_revision
    )
    site_state_broadcaster_for_app(request.app).publish(site_id, snapshot.revision)
    response.headers["Cache-Control"] = "no-store"
    return snapshot


@router.get("/api/sites/{site_id}/state/events")
async def stream_site_state_events(
    site_id: UUID,
    request: Request,
    since_revision: Annotated[int | None, Query(ge=0)] = None,
    once: bool = False,
    max_events: Annotated[int | None, Query(ge=1, le=100)] = None,
) -> StreamingResponse:
    auth = await _require_site_owner_auth(request)
    return await _stream_site_state_events(
        request,
        site_id=site_id,
        auth=auth,
        since_revision=_parse_since_revision(request, since_revision),
        once=once,
        max_events=max_events,
    )


@router.get("/api/sites/{site_id}/state/{state_key}", response_model=SiteStateEntry)
async def get_site_state_key(
    site_id: UUID, state_key: str, request: Request, response: Response
) -> SiteStateEntry:
    await _require_site_owner_auth(request)
    response.headers["Cache-Control"] = "no-store"
    return await request.app.state.services.sites.get_state_key(site_id, state_key)


@router.put("/api/sites/{site_id}/state/{state_key}", response_model=SiteStateEntry)
async def put_site_state_key(
    site_id: UUID,
    state_key: str,
    value: SiteStateKeyPut,
    request: Request,
    response: Response,
) -> SiteStateEntry:
    await _require_site_owner_auth(request)
    entry = await request.app.state.services.sites.put_state_key(
        site_id, state_key, value
    )
    site_state_broadcaster_for_app(request.app).publish(site_id, entry.revision)
    response.headers["Cache-Control"] = "no-store"
    return entry


@router.delete(
    "/api/sites/{site_id}/state/{state_key}",
    response_model=SiteStateKeyDeleteResult,
)
async def delete_site_state_key(
    site_id: UUID,
    state_key: str,
    request: Request,
    response: Response,
    expected_revision: Annotated[int | None, Query(ge=0)] = None,
) -> SiteStateKeyDeleteResult:
    await _require_site_owner_auth(request)
    result = await request.app.state.services.sites.delete_state_key(
        site_id, state_key, expected_revision=expected_revision
    )
    site_state_broadcaster_for_app(request.app).publish(site_id, result.revision)
    response.headers["Cache-Control"] = "no-store"
    return result

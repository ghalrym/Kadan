"""Global Remote MCP server setup, OAuth 2.1 callback, and tool sync routes."""

from html import escape
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from ..builtin_plugins import BuiltinPluginPatch, BuiltinPluginPublic
from ..config import ServiceError
from ..mcp_presets import T3_CODE_TOOL_GROUPS
from ..owner_auth import PublicEndpointRateLimiter
from ..pydantic_models.mcp import (
    McpConnectResponse,
    McpEventSubscribeRequest,
    McpEventSubscriptionPublic,
    McpOAuthCompleteRequest,
    McpServerCreate,
    McpServerPatch,
    McpServerPublic,
)

router = APIRouter(prefix="/api/mcp")
_WEBHOOK_RATE_LIMITER = PublicEndpointRateLimiter(
    per_client_limit=120,
    global_limit=600,
    window_seconds=60.0,
)


def _first_header_value(value: str | None) -> str | None:
    if not value:
        return None
    first = value.split(",", 1)[0].strip()
    return first or None


def _callback_url(request: Request) -> str:
    # Prefer forwarded browser origin (through reverse proxy or frontend Vite proxy)
    # so OAuth returns to the user's browser URL. Keep the mount prefix, e.g. /kadan.
    path = request.scope.get("root_path", "") + "/api/mcp/oauth/callback"
    fwd_proto = _first_header_value(request.headers.get("x-forwarded-proto"))
    fwd_host = _first_header_value(request.headers.get("x-forwarded-host"))
    if not fwd_proto:
        origin = _first_header_value(request.headers.get("origin"))
        if origin:
            parsed_origin = urlsplit(origin)
            if parsed_origin.scheme in {"http", "https"} and parsed_origin.netloc:
                return f"{parsed_origin.scheme}://{parsed_origin.netloc}{path}"
    proto = fwd_proto or request.url.scheme
    host = fwd_host or _first_header_value(request.headers.get("host"))
    if host:
        return f"{proto}://{host}{path}"
    return str(request.url_for("mcp_oauth_callback"))


def _webhook_base_url(request: Request) -> str:
    """Resolve the public or request-origin base URL for inbound MCP Events webhooks."""
    path = request.scope.get("root_path", "") + "/api/mcp/events"
    fwd_proto = _first_header_value(request.headers.get("x-forwarded-proto"))
    fwd_host = _first_header_value(request.headers.get("x-forwarded-host"))
    proto = fwd_proto or request.url.scheme
    host = fwd_host or _first_header_value(request.headers.get("host"))
    if host:
        return f"{proto}://{host}{path}"
    return str(request.base_url).rstrip("/") + path


@router.get("/presets")
async def mcp_presets() -> dict:
    return {"t3_code": {"tool_groups": T3_CODE_TOOL_GROUPS}}


@router.get("/builtin", response_model=list[BuiltinPluginPublic])
async def list_builtin_plugins(request: Request) -> list[BuiltinPluginPublic]:
    return await request.app.state.services.builtin_plugins.list_plugins(
        include_readiness=True
    )


@router.put("/builtin/{slug}", response_model=BuiltinPluginPublic)
async def update_builtin_plugin(
    request: Request, slug: str, payload: BuiltinPluginPatch
) -> BuiltinPluginPublic:
    return await request.app.state.services.builtin_plugins.update_plugin(slug, payload)


@router.get("/servers", response_model=list[McpServerPublic])
async def list_mcp_servers(request: Request) -> list[McpServerPublic]:
    mcp = request.app.state.services.mcp
    servers = await mcp.list_servers()
    subs_by_server: dict[UUID, list[McpEventSubscriptionPublic]] = {}
    try:
        subs = await mcp.list_event_subscriptions()
    except ServiceError:
        subs = []
    for sub in subs:
        subs_by_server.setdefault(sub.server_id, []).append(sub.to_public())
    return [server.to_public(subs_by_server.get(server.id)) for server in servers]


@router.post("/servers", response_model=McpServerPublic, status_code=201)
async def create_mcp_server(
    request: Request, payload: McpServerCreate
) -> McpServerPublic:
    created = await request.app.state.services.mcp.create_server(payload)
    return created.to_public()


@router.put("/servers/{server_id}", response_model=McpServerPublic)
async def update_mcp_server(
    request: Request, server_id: UUID, payload: McpServerPatch
) -> McpServerPublic:
    updated = await request.app.state.services.mcp.patch_server(server_id, payload)
    return updated.to_public()


@router.delete("/servers/{server_id}", status_code=204)
async def delete_mcp_server(request: Request, server_id: UUID) -> None:
    await request.app.state.services.mcp.delete_server(server_id)


@router.post("/servers/{server_id}/connect", response_model=McpConnectResponse)
async def connect_mcp_server(request: Request, server_id: UUID) -> McpConnectResponse:
    return await request.app.state.services.mcp.connect(
        server_id, _callback_url(request)
    )


@router.post("/servers/{server_id}/refresh", response_model=McpServerPublic)
async def refresh_mcp_server(request: Request, server_id: UUID) -> McpServerPublic:
    synced = await request.app.state.services.mcp.refresh_tools(server_id)
    return synced.to_public()


@router.post("/servers/{server_id}/disconnect", response_model=McpServerPublic)
async def disconnect_mcp_server(request: Request, server_id: UUID) -> McpServerPublic:
    cleared = await request.app.state.services.mcp.disconnect(server_id)
    return cleared.to_public()


@router.post(
    "/servers/{server_id}/events/subscribe",
    response_model=McpEventSubscriptionPublic,
    status_code=201,
)
async def subscribe_mcp_event(
    request: Request, server_id: UUID, payload: McpEventSubscribeRequest
) -> McpEventSubscriptionPublic:
    callback_base = _webhook_base_url(request)
    # Prefer configured Tailscale Funnel public URL when available so remote HTTPS servers can reach Kadan.
    remote_access = getattr(request.app.state.services, "remote_access", None)
    if remote_access is not None and hasattr(remote_access, "get_settings"):
        try:
            ra = await remote_access.get_settings()
            if getattr(ra, "public_url", None):
                root = request.scope.get("root_path", "")
                callback_base = f"{str(ra.public_url).rstrip('/')}{root}/api/mcp/events"
        except ServiceError:
            pass
    sub = await request.app.state.services.mcp.subscribe_event(
        server_id,
        payload.event_name,
        callback_base_url=callback_base,
        filters=payload.filters,
        ttl_seconds=payload.ttl_seconds,
    )
    return sub.to_public()


@router.delete(
    "/servers/{server_id}/events/{subscription_id}",
    status_code=204,
)
async def unsubscribe_mcp_event(
    request: Request, server_id: UUID, subscription_id: UUID
) -> None:
    await request.app.state.services.mcp.unsubscribe_event(server_id, subscription_id)


@router.post("/events/{subscription_id}")
async def receive_mcp_event_webhook(request: Request, subscription_id: UUID):
    client_host = request.client.host if request.client else "unknown"
    allowed, retry_after = _WEBHOOK_RATE_LIMITER.allow(
        f"{client_host}:{subscription_id}"
    )
    if not allowed:
        return JSONResponse(
            {"detail": "Too many webhook requests."},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
    body_bytes = await request.body()
    headers = {k: v for k, v in request.headers.items()}
    return await request.app.state.services.mcp.handle_inbound_webhook(
        subscription_id, headers, body_bytes
    )


@router.post("/oauth/complete", response_model=McpServerPublic)
async def complete_mcp_oauth(
    request: Request, payload: McpOAuthCompleteRequest
) -> McpServerPublic:
    server = await request.app.state.services.mcp.complete_oauth_from_url(
        payload.callback_url
    )
    return server.to_public()


@router.get("/oauth/callback", name="mcp_oauth_callback", response_class=HTMLResponse)
async def mcp_oauth_callback(
    request: Request,
    state: str | None = Query(default=None),
    code: str | None = Query(default=None),
    error: str | None = Query(default=None),
    error_description: str | None = Query(default=None),
) -> HTMLResponse:
    if error:
        detail = error_description or error
        return HTMLResponse(
            _oauth_result_html(False, f"Sign-in was not completed: {detail}"),
            status_code=400,
        )
    if not state or not code:
        return HTMLResponse(
            _oauth_result_html(False, "Missing authorization code or state."),
            status_code=400,
        )
    try:
        server = await request.app.state.services.mcp.complete_oauth(state, code)
    except ServiceError as exc:
        return HTMLResponse(
            _oauth_result_html(False, str(exc)),
            status_code=exc.status if 400 <= exc.status < 600 else 502,
        )
    return HTMLResponse(
        _oauth_result_html(
            True,
            f"{server.name} is now connected ({len(server.tools)} tools available). "
            "You can close this tab and return to Kadan.",
        )
    )


def _oauth_result_html(ok: bool, message: str) -> str:
    title = "Connected to Kadan" if ok else "Connection failed"
    safe_msg = escape(message)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 460px; margin: 72px auto; padding: 24px; line-height: 1.5; }}
    h1 {{ font-size: 1.25rem; margin: 0 0 12px; }}
    a {{ color: inherit; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p>{safe_msg}</p>
  <p><a href="/">Return to Kadan</a></p>
  <script>
    if (window.opener) {{
      try {{ window.opener.postMessage({{ type: "kadan:mcp-oauth", ok: {str(ok).lower()} }}, window.location.origin); }} catch (_) {{}}
    }}
  </script>
</body>
</html>"""

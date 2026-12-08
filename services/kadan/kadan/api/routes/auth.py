"""Owner authentication and remote session management routes."""

from __future__ import annotations

import socket
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from ..config import ServiceError
from ..group_chat_oauth import render_oauth_error_html, request_mount_prefix
from ..owner_auth import (
    HTML_SECURITY_HEADERS,
    MOBILE_SESSION_TTL_SECONDS,
    SESSION_TTL_SECONDS,
    MobilePairingStore,
    OwnerLoginRateLimiter,
    clear_owner_session_cookie,
    client_ip_from_request,
    describe_client_label,
    extract_owner_token_from_headers,
    generate_owner_session_token,
    hash_owner_session_token,
    is_https_request,
    is_oauth_authorize_next_path,
    is_public_funnel_request,
    read_bounded_body,
    render_owner_not_configured_html,
    render_owner_signin_html,
    require_owner_auth,
    require_work_access,
    resolve_owner_auth,
    sanitize_next_path,
    set_owner_session_cookie,
    validate_csrf_for_cookie_request,
)
from ..sites import site_token_store_for_app

MAX_LOGIN_FORM_BODY_BYTES = 16 * 1024

router = APIRouter(prefix="/api/auth", tags=["Auth"])


class OwnerAuthStatusResponse(BaseModel):
    configured: bool
    authenticated: bool
    is_local: bool
    can_setup: bool
    session_id: UUID | None = None
    password_updated_at: str | None = None


class OwnerSetupRequest(BaseModel):
    password: str = Field(min_length=1, max_length=1024)


class OwnerLoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=1024)
    label: str | None = Field(default=None, max_length=200)


class OwnerPasswordChangeRequest(BaseModel):
    current_password: str | None = Field(default=None, max_length=1024)
    new_password: str = Field(min_length=1, max_length=1024)
    revoke_other_sessions: bool = True


class OwnerSessionSummary(BaseModel):
    id: UUID
    label: str
    client_ip: str | None = None
    created_at: str
    last_used_at: str
    expires_at: str | None
    current: bool = False


class WorkDeviceTokenRequest(BaseModel):
    machine_id: UUID
    label: str | None = Field(default=None, max_length=200)
    password: str | None = Field(default=None, min_length=1, max_length=1024)


class WorkDeviceTokenResponse(BaseModel):
    token: str
    session_id: UUID
    machine_id: UUID


class MobileAuthTokenResponse(BaseModel):
    token: str
    session_id: UUID
    configured: bool = True
    authenticated: bool = True
    password_updated_at: str | None = None


class MobilePairingCodeResponse(BaseModel):
    code: str
    expires_at: str
    host_name: str
    tailscale_url: str | None = None


class MobilePairingRedeemRequest(BaseModel):
    code: str = Field(min_length=8, max_length=256)
    label: str | None = Field(default=None, max_length=200)


@router.post(
    "/work-device-token", response_model=WorkDeviceTokenResponse, status_code=201
)
async def mint_work_device_token(
    request: Request, body: WorkDeviceTokenRequest, response: Response
) -> WorkDeviceTokenResponse:
    if is_public_funnel_request(request):
        raise ServiceError("This request is unavailable here.", 404, "not_found")
    auth = await resolve_owner_auth(request)
    owner_auth = request.app.state.services.owner_auth
    if auth.authenticated:
        await require_work_access(request)
        if auth.is_local and auth.auth_method != "local_token":
            validate_csrf_for_cookie_request(request)
    else:
        validate_csrf_for_cookie_request(request)
        if body.password is None:
            raise ServiceError(
                "Sign in to Kadan to connect this computer.", 401, "auth_required"
            )
        limiter = _rate_limiter(request)
        key = _rate_limit_key(request)
        if limiter.check(key) is not None:
            raise ServiceError(
                "Too many wrong password attempts. Wait a few minutes and try again.",
                429,
                "rate_limited",
            )
        verified = await owner_auth.verify_password(body.password)
        if not verified.get("valid"):
            limiter.record_failure(key)
            raise ServiceError(
                "Incorrect password. Try again.", 401, "invalid_credentials"
            )
        limiter.record_success(key)
    token = generate_owner_session_token()
    session = await owner_auth.create_session(
        token_hash=hash_owner_session_token(token),
        label=describe_client_label(request, body.label or "Kadan Work"),
        client_ip=client_ip_from_request(request),
        expires_at=None,
        kind="work_device",
        machine_id=body.machine_id,
    )
    response.headers["Cache-Control"] = "no-store"
    return WorkDeviceTokenResponse(
        token=token, session_id=UUID(str(session["id"])), machine_id=body.machine_id
    )


def _rate_limiter(request: Request) -> OwnerLoginRateLimiter:
    limiter = getattr(request.app.state, "owner_login_rate_limiter", None)
    if limiter is None:
        limiter = OwnerLoginRateLimiter()
        request.app.state.owner_login_rate_limiter = limiter
    return limiter


def _pairing_store(request: Request) -> MobilePairingStore:
    store = getattr(request.app.state, "mobile_pairing_store", None)
    if store is None:
        store = MobilePairingStore()
        request.app.state.mobile_pairing_store = store
    return store


async def _host_display_name(request: Request) -> str:
    services = getattr(request.app.state, "services", None)
    work = getattr(services, "work", None)
    if work is not None:
        try:
            machines = await work.list_machines()
            for machine in machines:
                if isinstance(machine, dict) and machine.get("role") == "host":
                    name = str(machine.get("display_name") or "").strip()
                    if name:
                        return name
        except (ServiceError, AttributeError, TypeError):
            pass
    return socket.gethostname().strip() or "Kadan computer"


async def _saved_tailscale_url(request: Request) -> str | None:
    services = getattr(request.app.state, "services", None)
    remote_access = getattr(services, "remote_access", None)
    if remote_access is None:
        return None
    try:
        saved = await remote_access.get_settings()
    except (ServiceError, AttributeError, TypeError):
        return None
    if not isinstance(saved, dict):
        return None
    if saved.get("tailscale_serve_enabled") or saved.get("tailscale_funnel_enabled"):
        url = str(saved.get("tailnet_url") or "").strip()
        if url:
            return url
    return None


def _rate_limit_key(request: Request) -> str:
    return client_ip_from_request(request) or "unknown"


@router.get("/status", response_model=OwnerAuthStatusResponse)
async def get_auth_status(request: Request) -> OwnerAuthStatusResponse:
    auth = await resolve_owner_auth(request)
    return OwnerAuthStatusResponse(
        configured=auth.configured,
        authenticated=auth.authenticated,
        is_local=auth.is_local,
        can_setup=auth.is_local,
        session_id=auth.session_id,
        password_updated_at=auth.password_updated_at
        if (auth.authenticated or auth.is_local)
        else None,
    )


@router.post("/setup", response_model=OwnerAuthStatusResponse, status_code=201)
async def setup_owner_password(
    request: Request, body: OwnerSetupRequest
) -> OwnerAuthStatusResponse:
    auth = await resolve_owner_auth(request)
    if not auth.is_local:
        raise ServiceError(
            "An owner password can only be created on the computer running Kadan.",
            403,
            "local_only",
        )
    if auth.auth_method != "local_token":
        validate_csrf_for_cookie_request(request)
    record = await request.app.state.services.owner_auth.set_password(
        password=body.password,
        fail_if_configured=True,
        revoke_other_sessions=True,
    )
    site_token_store_for_app(request.app).revoke_all()
    return OwnerAuthStatusResponse(
        configured=True,
        authenticated=True,
        is_local=True,
        can_setup=True,
        session_id=None,
        password_updated_at=record.get("password_updated_at"),
    )


@router.post("/login")
async def login_owner(request: Request, body: OwnerLoginRequest) -> JSONResponse:
    limiter = _rate_limiter(request)
    rl_key = _rate_limit_key(request)
    retry_after = limiter.check(rl_key)
    if retry_after is not None:
        return JSONResponse(
            {
                "detail": "Too many wrong password attempts. Wait a few minutes and try again.",
                "code": "rate_limited",
            },
            status_code=429,
            headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
        )

    services = request.app.state.services
    result = await services.owner_auth.verify_password(body.password)
    if not result.get("configured"):
        return JSONResponse(
            {
                "detail": "Remote sign-in isn't set up yet. Open Kadan on the computer running it and create an owner password in Settings.",
                "code": "auth_not_configured",
            },
            status_code=403,
            headers={"Cache-Control": "no-store"},
        )
    if not result.get("valid"):
        limiter.record_failure(rl_key)
        return JSONResponse(
            {
                "detail": "Incorrect password. Try again.",
                "code": "invalid_credentials",
            },
            status_code=401,
            headers={"Cache-Control": "no-store"},
        )

    limiter.record_success(rl_key)
    raw_token = generate_owner_session_token()
    expires_at = datetime.now(UTC) + timedelta(seconds=SESSION_TTL_SECONDS)
    session = await services.owner_auth.create_session(
        token_hash=hash_owner_session_token(raw_token),
        label=describe_client_label(request, body.label),
        client_ip=client_ip_from_request(request),
        expires_at=expires_at,
    )
    status_record = await services.owner_auth.status()
    payload = OwnerAuthStatusResponse(
        configured=True,
        authenticated=True,
        is_local=False,
        can_setup=False,
        session_id=UUID(str(session["id"])),
        password_updated_at=status_record.get("password_updated_at"),
    )
    response = JSONResponse(
        payload.model_dump(mode="json"),
        status_code=200,
        headers={"Cache-Control": "no-store"},
    )
    set_owner_session_cookie(response, raw_token, secure=is_https_request(request))
    return response


@router.post("/mobile-login")
async def login_mobile_owner(request: Request, body: OwnerLoginRequest) -> JSONResponse:
    """Authenticate a native mobile app and issue a revocable Bearer session token."""
    if is_public_funnel_request(request):
        raise ServiceError("This request is unavailable here.", 404, "not_found")
    limiter = _rate_limiter(request)
    rl_key = _rate_limit_key(request)
    retry_after = limiter.check(rl_key)
    if retry_after is not None:
        return JSONResponse(
            {
                "detail": "Too many wrong password attempts. Wait a few minutes and try again.",
                "code": "rate_limited",
            },
            status_code=429,
            headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
        )

    services = request.app.state.services
    result = await services.owner_auth.verify_password(body.password)
    if not result.get("configured"):
        return JSONResponse(
            {
                "detail": "Remote sign-in isn't set up yet. Open Kadan on the computer running it and create an owner password in Settings.",
                "code": "auth_not_configured",
            },
            status_code=403,
            headers={"Cache-Control": "no-store"},
        )
    if not result.get("valid"):
        limiter.record_failure(rl_key)
        return JSONResponse(
            {
                "detail": "Incorrect password. Try again.",
                "code": "invalid_credentials",
            },
            status_code=401,
            headers={"Cache-Control": "no-store"},
        )

    limiter.record_success(rl_key)
    raw_token = generate_owner_session_token()
    expires_at = datetime.now(UTC) + timedelta(seconds=MOBILE_SESSION_TTL_SECONDS)
    session = await services.owner_auth.create_session(
        token_hash=hash_owner_session_token(raw_token),
        label=describe_client_label(request, body.label),
        client_ip=client_ip_from_request(request),
        expires_at=expires_at,
        kind="mobile_device",
    )
    status_record = await services.owner_auth.status()
    payload = MobileAuthTokenResponse(
        token=raw_token,
        session_id=UUID(str(session["id"])),
        password_updated_at=status_record.get("password_updated_at"),
    )
    return JSONResponse(
        payload.model_dump(mode="json"),
        status_code=200,
        headers={"Cache-Control": "no-store"},
    )


@router.post("/pair", response_model=MobilePairingCodeResponse, status_code=201)
async def create_mobile_pairing_code(
    request: Request, response: Response
) -> MobilePairingCodeResponse:
    """Issue a short-lived, single-use pairing code for connecting a phone via QR."""
    if is_public_funnel_request(request):
        raise ServiceError("This request is unavailable here.", 404, "not_found")
    auth = await require_owner_auth(request)
    if auth.is_local and auth.auth_method != "local_token":
        validate_csrf_for_cookie_request(request)
    status_record = await request.app.state.services.owner_auth.status()
    if not status_record.get("configured"):
        raise ServiceError(
            "Create a Kadan password before connecting a phone.",
            409,
            "auth_not_configured",
        )
    code, expires_at = _pairing_store(request).issue()
    host_name = await _host_display_name(request)
    tailscale_url = await _saved_tailscale_url(request)
    response.headers["Cache-Control"] = "no-store"
    return MobilePairingCodeResponse(
        code=code,
        expires_at=expires_at.isoformat(),
        host_name=host_name,
        tailscale_url=tailscale_url,
    )


@router.post("/pair/redeem")
async def redeem_mobile_pairing_code(
    request: Request, body: MobilePairingRedeemRequest
) -> JSONResponse:
    """Exchange a single-use QR pairing code for a mobile Bearer session token."""
    if is_public_funnel_request(request):
        raise ServiceError("This request is unavailable here.", 404, "not_found")
    limiter = _rate_limiter(request)
    rl_key = _rate_limit_key(request)
    retry_after = limiter.check(rl_key)
    if retry_after is not None:
        return JSONResponse(
            {
                "detail": "Too many failed attempts. Wait a few minutes and try again.",
                "code": "rate_limited",
            },
            status_code=429,
            headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
        )
    services = request.app.state.services
    status_record = await services.owner_auth.status()
    if not status_record.get("configured"):
        return JSONResponse(
            {
                "detail": "Remote sign-in isn't set up yet. Open Kadan on the computer running it and create an owner password in Settings.",
                "code": "auth_not_configured",
            },
            status_code=403,
            headers={"Cache-Control": "no-store"},
        )
    if not _pairing_store(request).redeem(body.code):
        limiter.record_failure(rl_key)
        return JSONResponse(
            {
                "detail": "That pairing code expired or was already used. Show a new code on your computer and try again.",
                "code": "invalid_pairing_code",
            },
            status_code=401,
            headers={"Cache-Control": "no-store"},
        )

    limiter.record_success(rl_key)
    raw_token = generate_owner_session_token()
    expires_at = datetime.now(UTC) + timedelta(seconds=MOBILE_SESSION_TTL_SECONDS)
    session = await services.owner_auth.create_session(
        token_hash=hash_owner_session_token(raw_token),
        label=describe_client_label(request, body.label),
        client_ip=client_ip_from_request(request),
        expires_at=expires_at,
        kind="mobile_device",
    )
    payload = MobileAuthTokenResponse(
        token=raw_token,
        session_id=UUID(str(session["id"])),
        password_updated_at=status_record.get("password_updated_at"),
    )
    return JSONResponse(
        payload.model_dump(mode="json"),
        status_code=200,
        headers={"Cache-Control": "no-store"},
    )


@router.post("/login-form")
async def login_owner_form(request: Request) -> Response:
    """Form-based sign-in endpoint used by browser redirects such as OAuth consent."""
    try:
        validate_csrf_for_cookie_request(request)
    except ServiceError as error:
        return HTMLResponse(
            render_oauth_error_html("Security check failed", str(error)),
            status_code=403,
            headers=HTML_SECURITY_HEADERS,
        )

    try:
        raw_bytes = await read_bounded_body(
            request, max_bytes=MAX_LOGIN_FORM_BODY_BYTES
        )
    except ServiceError as error:
        return HTMLResponse(
            render_oauth_error_html("Sign-in request rejected", str(error)),
            status_code=error.status,
            headers=HTML_SECURITY_HEADERS,
        )

    raw = raw_bytes.decode("utf-8", errors="replace")
    parsed = parse_qs(raw, keep_blank_values=True)
    password = parsed.get("password", [""])[-1]
    prefix = request_mount_prefix(request)
    next_path = sanitize_next_path(parsed.get("next", ["/"])[-1])
    action_url = f"{prefix}/api/auth/login-form"

    # On public Tailscale Funnel traffic, login-form is strictly scoped to returning
    # to the Group Chat OAuth approval screen — never to arbitrary Kadan routes.
    if is_public_funnel_request(request) and not is_oauth_authorize_next_path(
        next_path, mount_prefix=prefix
    ):
        return HTMLResponse(
            render_oauth_error_html(
                "Sign-in link unavailable",
                "This public sign-in screen can only be used while connecting an external agent to Group Chat.",
            ),
            status_code=400,
            headers=HTML_SECURITY_HEADERS,
        )

    limiter = _rate_limiter(request)
    rl_key = _rate_limit_key(request)
    retry_after = limiter.check(rl_key)
    if retry_after is not None:
        return HTMLResponse(
            render_owner_signin_html(
                action_url=action_url,
                next_path=next_path,
                error_message="Too many wrong password attempts. Wait a few minutes and try again.",
            ),
            status_code=429,
            headers={**HTML_SECURITY_HEADERS, "Retry-After": str(retry_after)},
        )

    services = request.app.state.services
    result = await services.owner_auth.verify_password(password)
    if not result.get("configured"):
        return HTMLResponse(
            render_owner_not_configured_html(),
            status_code=403,
            headers=HTML_SECURITY_HEADERS,
        )
    if not result.get("valid"):
        limiter.record_failure(rl_key)
        return HTMLResponse(
            render_owner_signin_html(
                action_url=action_url,
                next_path=next_path,
                error_message="Incorrect password. Try again.",
            ),
            status_code=401,
            headers=HTML_SECURITY_HEADERS,
        )

    limiter.record_success(rl_key)
    raw_token = generate_owner_session_token()
    expires_at = datetime.now(UTC) + timedelta(seconds=SESSION_TTL_SECONDS)
    await services.owner_auth.create_session(
        token_hash=hash_owner_session_token(raw_token),
        label=describe_client_label(request),
        client_ip=client_ip_from_request(request),
        expires_at=expires_at,
    )
    response = RedirectResponse(url=next_path, status_code=303)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    set_owner_session_cookie(response, raw_token, secure=is_https_request(request))
    return response


@router.post("/logout")
async def logout_owner(request: Request) -> JSONResponse:
    headers = {k.lower(): v for k, v in request.headers.items()}
    raw_token, method = extract_owner_token_from_headers(headers)
    if method == "cookie":
        validate_csrf_for_cookie_request(request)
    if raw_token:
        services = request.app.state.services
        try:
            session = await services.owner_auth.resolve_session(
                hash_owner_session_token(raw_token), touch=False
            )
            if session is not None:
                sid = UUID(str(session["id"]))
                await services.owner_auth.revoke_session(sid)
                site_token_store_for_app(request.app).revoke_for_session(sid)
        except (ServiceError, ValueError, KeyError):
            pass
    response = JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})
    clear_owner_session_cookie(response, secure=is_https_request(request))
    return response


@router.post("/password", response_model=OwnerAuthStatusResponse)
async def change_owner_password(
    request: Request, body: OwnerPasswordChangeRequest
) -> OwnerAuthStatusResponse:
    auth = await require_owner_auth(request)
    limiter = _rate_limiter(request)
    rl_key = _rate_limit_key(request)
    if not auth.is_local:
        retry_after = limiter.check(rl_key)
        if retry_after is not None:
            raise ServiceError(
                "Too many wrong password attempts. Wait a few minutes and try again.",
                429,
                "rate_limited",
            )
    try:
        record = await request.app.state.services.owner_auth.set_password(
            password=body.new_password,
            current_password=body.current_password,
            require_current=not auth.is_local,
            fail_if_configured=False,
            revoke_other_sessions=body.revoke_other_sessions,
            keep_session_id=auth.session_id,
        )
    except ServiceError as error:
        if error.code == "invalid_credentials" and not auth.is_local:
            limiter.record_failure(rl_key)
        raise

    if not auth.is_local:
        limiter.record_success(rl_key)
    if body.revoke_other_sessions:
        _pairing_store(request).clear()
    site_token_store_for_app(request.app).revoke_all()
    return OwnerAuthStatusResponse(
        configured=True,
        authenticated=True,
        is_local=auth.is_local,
        can_setup=auth.is_local,
        session_id=auth.session_id,
        password_updated_at=record.get("password_updated_at"),
    )


@router.delete("/password")
async def delete_owner_password(request: Request) -> JSONResponse:
    auth = await resolve_owner_auth(request)
    if not auth.is_local:
        raise ServiceError(
            "Removing the owner password is only allowed on the computer running Kadan.",
            403,
            "local_only",
        )
    if auth.auth_method != "local_token":
        validate_csrf_for_cookie_request(request)
    result = await request.app.state.services.owner_auth.delete_password()
    _pairing_store(request).clear()
    site_token_store_for_app(request.app).revoke_all()
    response = JSONResponse(
        {"configured": False, "revoked": int(result.get("revoked", 0))},
        headers={"Cache-Control": "no-store"},
    )
    clear_owner_session_cookie(response, secure=is_https_request(request))
    return response


@router.get("/sessions", response_model=list[OwnerSessionSummary])
async def list_owner_sessions(request: Request) -> list[OwnerSessionSummary]:
    auth = await require_owner_auth(request)
    rows = await request.app.state.services.owner_auth.list_sessions()
    return [
        OwnerSessionSummary(
            id=UUID(str(row["id"])),
            label=str(row["label"]),
            client_ip=row.get("client_ip"),
            created_at=str(row["created_at"]),
            last_used_at=str(row["last_used_at"]),
            expires_at=row["expires_at"],
            current=(
                auth.session_id is not None and str(row["id"]) == str(auth.session_id)
            ),
        )
        for row in rows
    ]


@router.delete("/sessions/{session_id}", status_code=204)
async def revoke_owner_session(request: Request, session_id: UUID) -> Response:
    auth = await require_owner_auth(request)
    await request.app.state.services.owner_auth.revoke_session(session_id)
    site_token_store_for_app(request.app).revoke_for_session(session_id)
    response = Response(status_code=204)
    if auth.session_id == session_id:
        clear_owner_session_cookie(response, secure=is_https_request(request))
    return response


@router.delete("/sessions")
async def revoke_all_owner_sessions(
    request: Request, keep_current: bool = False
) -> JSONResponse:
    auth = await require_owner_auth(request)
    except_id = auth.session_id if keep_current else None
    result = await request.app.state.services.owner_auth.revoke_all_sessions(
        except_session_id=except_id
    )
    site_token_store_for_app(request.app).revoke_all_remote(except_session_id=except_id)
    response = JSONResponse(
        {"revoked": int(result.get("revoked", 0))},
        headers={"Cache-Control": "no-store"},
    )
    if auth.session_id is not None and not keep_current:
        clear_owner_session_cookie(response, secure=is_https_request(request))
    return response

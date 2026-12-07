"""Combined API owner authentication middleware for remote Kadan access.

This module stays self-contained (no hard imports from kadan/tsuchi) so
services/api unit tests and deployments work independently of mounted sub-apps.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import os
import posixpath
import re
from collections.abc import Mapping
from http.cookies import CookieError, SimpleCookie
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

from fastapi import FastAPI
from fastapi.responses import JSONResponse

OWNER_SESSION_COOKIE = "kadan_session"
OWNER_TOKEN_PREFIX = "kdn_own_"
LOCAL_AUTH_TOKEN_HEADER = "x-kadan-local-token"
LOCAL_AUTH_TOKEN_ENV = "KADAN_LOCAL_AUTH_TOKEN"
PUBLIC_FUNNEL_HEADER = "tailscale-funnel-request"
SESSION_TTL_SECONDS = 30 * 86400

LOOPBACK_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})
FORWARDING_HEADERS = frozenset(
    {
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "forwarded",
        "x-real-ip",
        "cf-connecting-ip",
        "tailscale-user-login",
        "tailscale-user-name",
        "tailscale-cap",
        PUBLIC_FUNNEL_HEADER,
    }
)
STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

# Exact paths that stay reachable remotely without an owner session (Tailnet/LAN).
_EXEMPT_EXACT_PATHS = frozenset(
    {
        "/kadan/api/health",
        "/tsuchi/api/health",
        "/hikari/health",
        "/kadan/api/auth/status",
        "/kadan/api/auth/login",
        "/kadan/api/auth/mobile-login",
        "/kadan/api/auth/pair/redeem",
        "/kadan/api/auth/login-form",
        "/kadan/api/auth/logout",
        "/kadan/api/group-chat/oauth/register",
        "/kadan/api/group-chat/oauth/token",
        "/kadan/api/group-chat/oauth/.well-known/oauth-authorization-server",
        "/kadan/api/group-chat/oauth/.well-known/openid-configuration",
        "/kadan/mcp/group-chat",
    }
)

# Path prefixes that publish OAuth/OIDC discovery metadata without an owner session.
_EXEMPT_PREFIXES = (
    "/.well-known/oauth-protected-resource",
    "/.well-known/oauth-authorization-server",
    "/.well-known/openid-configuration",
    "/kadan/.well-known/oauth-protected-resource",
    "/kadan/.well-known/oauth-authorization-server",
    "/kadan/.well-known/openid-configuration",
)

# Strict public-internet (Tailscale Funnel) allowlist.
# Everything outside this surface (SPA, health probes, /tsuchi/*, /hikari/*,
# /hikari/v1/workers, /kadan/api/agents*, /kadan/api/auth/login, etc.) is refused
# on Funnel traffic even if an owner session cookie or local token is presented.
_FUNNEL_WELL_KNOWN_EXACT = frozenset(
    {
        "/kadan/api/group-chat/oauth/.well-known/oauth-authorization-server",
        "/kadan/api/group-chat/oauth/.well-known/openid-configuration",
    }
)
_FUNNEL_EXACT_METHODS: dict[str, frozenset[str]] = {
    "/kadan/mcp/group-chat": frozenset({"GET", "POST", "DELETE", "OPTIONS"}),
    "/kadan/api/group-chat/oauth/register": frozenset({"POST"}),
    "/kadan/api/group-chat/oauth/token": frozenset({"POST"}),
    "/kadan/api/group-chat/oauth/authorize": frozenset({"GET", "POST"}),
    "/kadan/api/auth/login-form": frozenset({"POST"}),
}
_FUNNEL_DISCOVERY_METHODS = frozenset({"GET", "HEAD"})

# Group Chat OAuth authorize route enforces owner auth itself so browsers receive
# a friendly HTML sign-in page instead of a raw JSON 401.
_DELEGATED_OWNER_AUTH_PATH = "/kadan/api/group-chat/oauth/authorize"
_MCP_EVENT_WEBHOOK_RE = re.compile(
    r"^/kadan/api/mcp/events/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
# Opaque-origin sandboxed site iframes load relative static assets without
# SameSite=Lax cookies; Kadan's content handler validates the single-site token.
# Always blocked on public Tailscale Funnel.
_SITES_CONTENT_PATH_RE = re.compile(r"^/kadan/api/sites/content/[A-Za-z0-9_-]+/.+$")
_SITE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_NEXT_PATH_LENGTH = 4096
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_MULTI_SLASH_RE = re.compile(r"/+")


def _normalize_scope_headers(scope: Mapping[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw_name, raw_value in scope.get("headers") or ():
        name = raw_name.decode("latin1").lower()
        value = raw_value.decode("latin1")
        if name in headers:
            if name == "cookie":
                headers[name] = f"{headers[name]}; {value}"
            else:
                headers[name] = f"{headers[name]}, {value}"
        else:
            headers[name] = value
    return headers


def _extract_host_hostname(host_header: str | None) -> str:
    if not host_header:
        return ""
    value = host_header.split(",", 1)[0].strip().lower()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        if end != -1:
            return value[1:end]
        return value
    if value.count(":") == 1:
        return value.rsplit(":", 1)[0]
    return value


def _is_loopback_ip(host: str | None) -> bool:
    if not host:
        return False
    cleaned = host.strip()
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def is_public_funnel_headers(headers: Mapping[str, str]) -> bool:
    """True when a request arrived over Tailscale Funnel (public internet)."""
    raw = headers.get(PUBLIC_FUNNEL_HEADER)
    if raw is None:
        return False
    for part in raw.split(","):
        value = part.strip().lower()
        if value and value not in {"?0", "0", "false", "no", "off"}:
            return True
    return False


def is_public_funnel_scope(scope: Mapping[str, Any]) -> bool:
    return is_public_funnel_headers(_normalize_scope_headers(scope))


def is_trusted_local_scope(
    scope: Mapping[str, Any],
    *,
    local_auth_token: str | None = None,
) -> tuple[bool, str | None]:
    """Return (is_local, method) for an ASGI HTTP or WebSocket scope.

    Requests arriving through reverse proxies or Tailscale Funnel (any forwarding
    header or non-loopback Host header) are always treated as remote even when
    the proxy connects over 127.0.0.1.
    """
    headers = _normalize_scope_headers(scope)
    if is_public_funnel_headers(headers):
        return False, None

    expected_token = (
        local_auth_token
        if local_auth_token is not None
        else os.environ.get(LOCAL_AUTH_TOKEN_ENV, "").strip()
    )
    supplied_token = headers.get(LOCAL_AUTH_TOKEN_HEADER, "").strip()
    if (
        expected_token
        and supplied_token
        and hmac.compare_digest(supplied_token, expected_token)
    ):
        return True, "local_token"

    if any(name in headers for name in FORWARDING_HEADERS):
        return False, None

    client = scope.get("client")
    client_host = (
        client[0] if isinstance(client, (tuple, list)) and len(client) >= 1 else None
    )
    hostname = _extract_host_hostname(headers.get("host"))

    if client_host == "testclient":
        if not hostname or hostname in LOOPBACK_HOSTNAMES or hostname == "testserver":
            return True, "loopback"
        return False, None

    if not _is_loopback_ip(client_host):
        return False, None

    if hostname and hostname not in LOOPBACK_HOSTNAMES:
        return False, None

    return True, "loopback"


def _extract_owner_token(headers: Mapping[str, str]) -> tuple[str | None, str | None]:
    auth_header = headers.get("authorization", "")
    if auth_header:
        scheme, _, value = auth_header.partition(" ")
        token = value.strip()
        if scheme.lower() == "bearer" and token.startswith(OWNER_TOKEN_PREFIX):
            return token, "bearer"

    cookie_header = headers.get("cookie", "")
    if cookie_header:
        jar: SimpleCookie = SimpleCookie()
        try:
            jar.load(cookie_header)
        except (CookieError, ValueError):
            jar = SimpleCookie()
        morsel = jar.get(OWNER_SESSION_COOKIE)
        if morsel is not None:
            token = morsel.value.strip()
            if token.startswith(OWNER_TOKEN_PREFIX):
                return token, "cookie"
    return None, None


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _origin_of(url: str) -> str:
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        return ""
    try:
        port = parsed.port
    except ValueError:
        return ""
    host = parsed.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    default_port = 443 if scheme == "https" else 80
    if port is not None and port != default_port:
        return f"{scheme}://{host}:{port}"
    return f"{scheme}://{host}"


def _expected_origin_from_scope(
    scope: Mapping[str, Any], headers: Mapping[str, str]
) -> str:
    fwd_proto = (
        (headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
    )
    if fwd_proto in {"http", "https"}:
        proto = fwd_proto
    elif is_public_funnel_headers(headers):
        proto = "https"
    else:
        raw_scheme = str(scope.get("scheme") or "http").lower()
        if raw_scheme == "wss":
            proto = "https"
        elif raw_scheme == "ws":
            proto = "http"
        else:
            proto = raw_scheme
    host = (headers.get("x-forwarded-host") or "").split(",", 1)[0].strip()
    if not host:
        host = (headers.get("host") or "").split(",", 1)[0].strip()
    if not host:
        return ""
    return _origin_of(f"{proto}://{host}")


def _check_csrf(
    scope: Mapping[str, Any],
    headers: Mapping[str, str],
    *,
    is_websocket: bool = False,
) -> tuple[bool, str | None]:
    if not is_websocket:
        method = str(scope.get("method") or "GET").upper()
        if method not in STATE_CHANGING_METHODS:
            return True, None

    sec_fetch_site = (headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        return False, "csrf_cross_site"

    expected = _expected_origin_from_scope(scope, headers)
    if not expected:
        return True, None

    origin = (headers.get("origin") or "").strip()
    if origin:
        if origin.lower() == "null" and sec_fetch_site == "same-origin":
            return True, None
        if _origin_of(origin) != expected:
            return False, "csrf_origin_mismatch"
        return True, None

    if not is_websocket:
        referer = (headers.get("referer") or "").strip()
        if referer and _origin_of(referer) != expected:
            return False, "csrf_origin_mismatch"

    return True, None


def _matches_prefix(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(f"{prefix}/")


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _has_unsafe_path(path: str) -> bool:
    for candidate in (path, unquote(path)):
        if "\x00" in candidate or "\\" in candidate or _has_control_chars(candidate):
            return True
        if any(segment == ".." for segment in candidate.split("/")):
            return True
    return False


def _has_non_canonical_sites_path(path: str) -> bool:
    """True when a /sites or /kadan/api/sites path contains double slashes or dot segments."""
    for candidate in (path, unquote(path)):
        if "//" in candidate:
            return True
        if any(segment in {".", ".."} for segment in candidate.split("/")):
            return True
    return False


def _is_sites_path(normalized_path: str) -> bool:
    return _matches_prefix(normalized_path, "/sites")


def _is_sites_surface_path(normalized_path: str) -> bool:
    return (
        _matches_prefix(normalized_path, "/sites")
        or _matches_prefix(normalized_path, "/kadan/sites")
        or _matches_prefix(normalized_path, "/kadan/api/sites")
    )


def _is_sites_content_path(
    normalized_path: str, *, scope_type: str, method: str
) -> bool:
    return (
        scope_type == "http"
        and method.upper() in {"GET", "HEAD"}
        and bool(_SITES_CONTENT_PATH_RE.match(normalized_path))
    )


def validate_sites_next_path(next_path: str | None) -> str | None:
    """Return next_path when it is a safe relative /sites/{slug}[/...] path, else None."""
    if not next_path or not isinstance(next_path, str):
        return None
    if next_path != next_path.strip():
        return None
    if (
        len(next_path) > _MAX_NEXT_PATH_LENGTH
        or not next_path.startswith("/sites/")
        or next_path.startswith("//")
        or "\\" in next_path
        or "\x00" in next_path
        or _has_control_chars(next_path)
    ):
        return None

    parsed = urlsplit(next_path)
    if parsed.scheme or parsed.netloc:
        return None

    raw_path = parsed.path
    decoded_path = unquote(raw_path)
    if (
        not raw_path.startswith("/sites/")
        or not decoded_path.startswith("/sites/")
        or "//" in raw_path
        or "//" in decoded_path
        or "\\" in decoded_path
        or "\x00" in decoded_path
        or _has_control_chars(decoded_path)
    ):
        return None

    raw_segments = raw_path.split("/")
    decoded_segments = decoded_path.split("/")
    if any(seg in {".", ".."} for seg in raw_segments) or any(
        seg in {".", ".."} for seg in decoded_segments
    ):
        return None

    slug = raw_segments[2] if len(raw_segments) > 2 else ""
    decoded_slug = decoded_segments[2] if len(decoded_segments) > 2 else ""
    if (
        not slug
        or slug != decoded_slug
        or ".." in slug
        or not _SITE_SLUG_RE.match(slug)
    ):
        return None

    return next_path


def _is_safe_sites_redirect_location(location: str) -> bool:
    """Ensure redirects emitted from delegated /sites/* routes cannot open-redirect."""
    if not location or location != location.strip():
        return False
    if (
        len(location) > _MAX_NEXT_PATH_LENGTH
        or not location.startswith("/")
        or location.startswith("//")
        or "\\" in location
        or "\x00" in location
        or _has_control_chars(location)
    ):
        return False

    parsed = urlsplit(location)
    if parsed.scheme or parsed.netloc:
        return False

    raw_path = parsed.path
    decoded_path = unquote(raw_path)
    if (
        not raw_path.startswith("/")
        or not decoded_path.startswith("/")
        or "//" in raw_path
        or "//" in decoded_path
        or "\\" in decoded_path
        or "\x00" in decoded_path
        or _has_control_chars(decoded_path)
    ):
        return False

    if any(seg in {".", ".."} for seg in raw_path.split("/")) or any(
        seg in {".", ".."} for seg in decoded_path.split("/")
    ):
        return False

    if (
        _is_sites_path(_normalize_path(raw_path))
        and validate_sites_next_path(location) is None
    ):
        return False

    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        if key.lower() == "next" and validate_sites_next_path(value) is None:
            return False

    return True


def _normalize_path(path: str) -> str:
    if not path:
        return "/"
    collapsed = _MULTI_SLASH_RE.sub("/", path)
    if not collapsed.startswith("/"):
        collapsed = f"/{collapsed}"
    normalized = posixpath.normpath(collapsed)
    # posixpath.normpath("//foo") can preserve a leading double slash on POSIX.
    normalized = _MULTI_SLASH_RE.sub("/", normalized)
    trimmed = normalized.rstrip("/")
    return trimmed or "/"


def _is_funnel_allowed_request(
    normalized_path: str, *, scope_type: str, method: str
) -> bool:
    """Allow only Group Chat MCP, OAuth 2.1, discovery, OAuth owner login-form, and signed MCP event webhooks on Funnel."""
    if scope_type != "http":
        return False
    upper_method = method.upper()
    if upper_method == "POST" and _MCP_EVENT_WEBHOOK_RE.match(normalized_path):
        return True
    allowed_methods = _FUNNEL_EXACT_METHODS.get(normalized_path)
    if allowed_methods is not None:
        return upper_method in allowed_methods
    if upper_method in _FUNNEL_DISCOVERY_METHODS:
        if normalized_path in _FUNNEL_WELL_KNOWN_EXACT:
            return True
        if any(_matches_prefix(normalized_path, prefix) for prefix in _EXEMPT_PREFIXES):
            return True
    return False


def _is_exempt_path(path: str, *, scope_type: str, method: str = "GET") -> bool:
    normalized = _normalize_path(path)
    if normalized in _EXEMPT_EXACT_PATHS:
        return True
    if scope_type == "http" and _MCP_EVENT_WEBHOOK_RE.match(normalized):
        return True
    if _is_sites_content_path(normalized, scope_type=scope_type, method=method):
        return True
    if any(_matches_prefix(normalized, prefix) for prefix in _EXEMPT_PREFIXES):
        return True
    # Hikari workers authenticate with HIKARI_WORKER_TOKEN inside /v1/workers.
    return scope_type == "websocket" and normalized == "/hikari/v1/workers"


def _is_protected_service_path(path: str, service_prefixes: tuple[str, ...]) -> bool:
    normalized = _normalize_path(path)
    return any(_matches_prefix(normalized, prefix) for prefix in service_prefixes)


def _iso_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


class OwnerAuthMiddleware:
    """Protect remote Combined API requests with owner session authentication."""

    def __init__(
        self,
        app,
        *,
        tsuchi_app: FastAPI | None = None,
        service_names: tuple[str, ...] = ("tsuchi", "hikari", "kadan"),
    ):
        self.app = app
        self.tsuchi_app = tsuchi_app
        base_prefixes = tuple(f"/{name.strip('/')}" for name in service_names)
        if "/kadan" in base_prefixes and "/sites" not in base_prefixes:
            self.service_prefixes = (*base_prefixes, "/sites")
        else:
            self.service_prefixes = base_prefixes

    def _repository(self) -> Any | None:
        if self.tsuchi_app is None:
            return None
        return getattr(self.tsuchi_app.state, "repository", None)

    async def _read_status(self) -> tuple[bool, str | None]:
        repo = self._repository()
        if repo is None or not hasattr(repo, "get_owner_auth_status"):
            return False, None
        record = await asyncio.to_thread(repo.get_owner_auth_status)
        return (
            bool(getattr(record, "configured", False)),
            _iso_or_none(getattr(record, "password_updated_at", None)),
        )

    async def _resolve_session(self, token_hash: str) -> dict[str, Any] | None:
        repo = self._repository()
        if repo is None or not hasattr(repo, "resolve_owner_session"):
            return None
        session = await asyncio.to_thread(
            repo.resolve_owner_session,
            token_hash,
            touch=True,
            extend_ttl_seconds=SESSION_TTL_SECONDS,
        )
        if session is None:
            return None
        return {
            "id": str(getattr(session, "id", "")),
            "label": str(getattr(session, "label", "")),
        }

    def _set_scope_auth(self, scope: dict[str, Any], payload: dict[str, Any]) -> None:
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["owner_auth"] = payload

    async def _reject_http(
        self,
        scope,
        receive,
        send,
        *,
        status_code: int,
        detail: str,
        code: str,
    ) -> None:
        response = JSONResponse(
            {"detail": detail, "code": code},
            status_code=status_code,
            headers={"Cache-Control": "no-store"},
        )
        await response(scope, receive, send)

    async def _reject_websocket(self, send, *, code: int, reason: str) -> None:
        await send({"type": "websocket.close", "code": code, "reason": reason})

    def _guard_sites_redirect_send(self, scope, receive, send):
        """Defense-in-depth open-redirect guard for redirects returned by /sites/* routes."""
        blocked_redirect = False

        async def guarded_send(message):
            nonlocal blocked_redirect
            if blocked_redirect:
                return
            if message["type"] == "http.response.start":
                status = int(message.get("status", 200))
                if status in _REDIRECT_STATUS_CODES:
                    locations = [
                        raw_value.decode("latin1").strip()
                        for raw_name, raw_value in (message.get("headers") or ())
                        if raw_name.decode("latin1").lower() == "location"
                    ]
                    if len(locations) != 1 or not _is_safe_sites_redirect_location(
                        locations[0]
                    ):
                        blocked_redirect = True
                        await self._reject_http(
                            scope,
                            receive,
                            send,
                            status_code=400,
                            detail="Invalid redirect target.",
                            code="invalid_redirect",
                        )
                        return
            await send(message)

        return guarded_send

    async def __call__(self, scope, receive, send):
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "/")
        if _has_unsafe_path(path):
            if scope_type == "websocket":
                await self._reject_websocket(send, code=4400, reason="Invalid path.")
            else:
                await self._reject_http(
                    scope,
                    receive,
                    send,
                    status_code=400,
                    detail="Invalid request path.",
                    code="invalid_path",
                )
            return

        normalized_path = _normalize_path(path)
        headers = _normalize_scope_headers(scope)
        method = str(scope.get("method") or "GET").upper()

        # Public Tailscale Funnel traffic is strictly isolated to the Group Chat
        # MCP + OAuth 2.1 surface (plus the owner login-form used during consent).
        # Sites (/sites/*, /kadan/sites/*, /kadan/api/sites/*) are never exposed on Funnel.
        if is_public_funnel_headers(headers) and not _is_funnel_allowed_request(
            normalized_path, scope_type=scope_type, method=method
        ):
            if scope_type == "websocket":
                await self._reject_websocket(
                    send,
                    code=4403,
                    reason="Not available over public access.",
                )
            else:
                await self._reject_http(
                    scope,
                    receive,
                    send,
                    status_code=404,
                    detail="Not found.",
                    code="not_found",
                )
            return

        # Reject non-canonical double slashes or dot segments on Sites paths so
        # they cannot bypass content/delegation boundaries or build protocol-relative URLs.
        if _is_sites_surface_path(normalized_path) and _has_non_canonical_sites_path(
            path
        ):
            if scope_type == "websocket":
                await self._reject_websocket(send, code=4400, reason="Invalid path.")
            else:
                await self._reject_http(
                    scope,
                    receive,
                    send,
                    status_code=400,
                    detail="Invalid request path.",
                    code="invalid_path",
                )
            return

        if not _is_protected_service_path(normalized_path, self.service_prefixes):
            await self.app(scope, receive, send)
            return

        is_local, local_method = is_trusted_local_scope(scope)
        exempt = _is_exempt_path(normalized_path, scope_type=scope_type, method=method)
        delegated_authorize = (
            scope_type == "http"
            and normalized_path == _DELEGATED_OWNER_AUTH_PATH
            and method in {"GET", "POST"}
        )
        delegated_sites = (
            scope_type == "http"
            and _is_sites_path(normalized_path)
            and method in {"GET", "HEAD"}
        )
        delegated_owner_auth = delegated_authorize or delegated_sites
        downstream_send = (
            self._guard_sites_redirect_send(scope, receive, send)
            if delegated_sites
            else send
        )

        # Fast-path exempt routes without touching SQLite when not needed.
        if exempt and normalized_path != "/kadan/api/auth/status":
            await self.app(scope, receive, send)
            return

        if is_local:
            configured, updated_at = await self._read_status()
            self._set_scope_auth(
                scope,
                {
                    "authenticated": True,
                    "is_local": True,
                    "configured": configured,
                    "session_id": None,
                    "auth_method": local_method,
                    "password_updated_at": updated_at,
                },
            )
            await self.app(scope, receive, downstream_send)
            return

        # Remote request: resolve status + session.
        configured, updated_at = await self._read_status()
        raw_token, token_method = _extract_owner_token(headers)
        session = None
        if configured and raw_token:
            session = await self._resolve_session(_hash_token(raw_token))

        if session is not None:
            auth_payload = {
                "authenticated": True,
                "is_local": False,
                "configured": True,
                "session_id": session["id"],
                "auth_method": token_method,
                "password_updated_at": updated_at,
            }
            self._set_scope_auth(scope, auth_payload)

            if not exempt and not delegated_owner_auth and token_method == "cookie":
                ok, err_code = _check_csrf(
                    scope, headers, is_websocket=(scope_type == "websocket")
                )
                if not ok:
                    if scope_type == "websocket":
                        await self._reject_websocket(
                            send, code=4403, reason="Cross-site request blocked."
                        )
                    else:
                        await self._reject_http(
                            scope,
                            receive,
                            send,
                            status_code=403,
                            detail="This request was blocked for security reasons. Reload Kadan and try again.",
                            code=err_code or "csrf_origin_mismatch",
                        )
                    return

            await self.app(scope, receive, downstream_send)
            return

        # Unauthenticated remote request.
        self._set_scope_auth(
            scope,
            {
                "authenticated": False,
                "is_local": False,
                "configured": configured,
                "session_id": None,
                "auth_method": None,
                "password_updated_at": None,
            },
        )
        if exempt or delegated_owner_auth:
            await self.app(scope, receive, downstream_send)
            return

        if scope_type == "websocket":
            await self._reject_websocket(send, code=4401, reason="Sign in required.")
            return

        if not configured:
            await self._reject_http(
                scope,
                receive,
                send,
                status_code=401,
                detail=(
                    "Remote sign-in isn't set up yet. Open Kadan on the computer "
                    "running it and create an owner password in Settings."
                ),
                code="auth_not_configured",
            )
            return

        await self._reject_http(
            scope,
            receive,
            send,
            status_code=401,
            detail="Sign in with your Kadan owner password to continue.",
            code="auth_required",
        )

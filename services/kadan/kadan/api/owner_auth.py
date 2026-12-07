"""Owner authentication helpers, local/remote trust checks, rate limiting, and consent gate HTML."""

from __future__ import annotations

import hashlib
import hmac
import html
import ipaddress
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.cookies import CookieError, SimpleCookie
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import Request, Response

from .config import ServiceError

OWNER_SESSION_COOKIE = "kadan_session"
OWNER_TOKEN_PREFIX = "kdn_own_"
LOCAL_AUTH_TOKEN_HEADER = "x-kadan-local-token"
LOCAL_AUTH_TOKEN_ENV = "KADAN_LOCAL_AUTH_TOKEN"
PUBLIC_FUNNEL_HEADER = "tailscale-funnel-request"
MOBILE_PLATFORM_HEADER = "x-kadan-mobile-platform"
SESSION_TTL_SECONDS = 30 * 86400
MOBILE_SESSION_TTL_SECONDS = 90 * 86400
PAIRING_CODE_TTL_SECONDS = 5 * 60
MAX_NEXT_PATH_LENGTH = 4096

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

HTML_SECURITY_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    ),
}


def html_security_headers(*, form_action_origins: Sequence[str] = ()) -> dict[str, str]:
    """Build security headers for HTML auth/consent screens, optionally allowing a validated redirect origin."""
    allowed_origins: list[str] = []
    for raw in form_action_origins:
        normalized = _origin_of(raw)
        if normalized and normalized not in allowed_origins:
            allowed_origins.append(normalized)
    if not allowed_origins:
        return dict(HTML_SECURITY_HEADERS)
    form_action = " ".join(["'self'", *allowed_origins])
    return {
        **HTML_SECURITY_HEADERS,
        "Content-Security-Policy": (
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            f"form-action {form_action}; frame-ancestors 'none'; base-uri 'none'"
        ),
    }


@dataclass(frozen=True, slots=True)
class OwnerAuthContext:
    authenticated: bool
    is_local: bool
    configured: bool
    session_id: UUID | None = None
    auth_method: str | None = None
    password_updated_at: str | None = None


def hash_owner_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_owner_session_token() -> str:
    return f"{OWNER_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"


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


def extract_host_hostname(host_header: str | None) -> str:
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


def is_loopback_ip(host: str | None) -> bool:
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


def extract_owner_token_from_headers(
    headers: Mapping[str, str],
) -> tuple[str | None, str | None]:
    """Return (raw_token, method) from Authorization Bearer (kdn_own_*) or kadan_session cookie."""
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


def is_public_funnel_headers(headers: Mapping[str, str]) -> bool:
    """True when a request arrived over Tailscale Funnel (public internet)."""
    raw = headers.get(PUBLIC_FUNNEL_HEADER)
    if raw is None:
        return False
    value = raw.split(",", 1)[0].strip().lower()
    return bool(value) and value not in {"?0", "0", "false", "no", "off"}


def is_public_funnel_scope(scope: Mapping[str, Any]) -> bool:
    return is_public_funnel_headers(_normalize_scope_headers(scope))


def is_public_funnel_request(request: Request) -> bool:
    return is_public_funnel_scope(request.scope)


def is_trusted_local_scope(
    scope: Mapping[str, Any],
    *,
    local_auth_token: str | None = None,
) -> tuple[bool, str | None]:
    """Return (is_local, method) for an ASGI HTTP or WebSocket scope.

    Requests arriving via a reverse proxy / Tailscale Funnel (forwarding headers or
    non-loopback Host header) are always classified as remote, even when the local
    proxy connects over 127.0.0.1.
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
    hostname = extract_host_hostname(headers.get("host"))

    # Starlette's in-process TestClient uses ("testclient", 50000) and Host: testserver.
    # Real TCP sockets always have an IP address as client_host.
    if client_host == "testclient":
        if not hostname or hostname in LOOPBACK_HOSTNAMES or hostname == "testserver":
            return True, "loopback"
        return False, None

    if not is_loopback_ip(client_host):
        return False, None

    if hostname and hostname not in LOOPBACK_HOSTNAMES:
        return False, None

    return True, "loopback"


def is_https_request(request: Request) -> bool:
    fwd_proto = (
        (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip()
    )
    if fwd_proto:
        return fwd_proto.lower() == "https"
    if is_public_funnel_request(request):
        return True
    return request.url.scheme == "https"


def client_ip_from_request(request: Request) -> str | None:
    fwd = (request.headers.get("x-forwarded-for") or "").split(",", 1)[0].strip()
    if fwd:
        return fwd[:128]
    real_ip = (request.headers.get("x-real-ip") or "").strip()
    if real_ip:
        return real_ip[:128]
    if request.client and request.client.host:
        return str(request.client.host)[:128]
    return None


def describe_client_label(request: Request, explicit_label: str | None = None) -> str:
    if explicit_label and explicit_label.strip():
        return explicit_label.strip()[:200]
    mobile_platform = (
        (request.headers.get(MOBILE_PLATFORM_HEADER) or "").strip().lower()
    )
    ua = (request.headers.get("user-agent") or "").lower()
    if mobile_platform == "ios":
        return "Kadan on iPad" if "ipad" in ua else "Kadan on iPhone"
    if mobile_platform == "android":
        return "Kadan on Android"
    if mobile_platform:
        return "Kadan Mobile"
    if request.headers.get("x-kadan-desktop-version"):
        return "Kadan Desktop"
    if not ua:
        return "Remote browser"

    if "edg/" in ua or "edge/" in ua:
        browser = "Edge"
    elif "firefox/" in ua:
        browser = "Firefox"
    elif "chrome/" in ua or "crios/" in ua:
        browser = "Chrome"
    elif "safari/" in ua:
        browser = "Safari"
    else:
        browser = "Browser"

    if "iphone" in ua:
        device = "iPhone"
    elif "ipad" in ua:
        device = "iPad"
    elif "android" in ua:
        device = "Android"
    elif "windows" in ua:
        device = "Windows"
    elif "mac os x" in ua or "macintosh" in ua:
        device = "Mac"
    elif "linux" in ua:
        device = "Linux"
    else:
        device = None

    return f"{browser} on {device}" if device else browser


def sanitize_next_path(next_path: str | None, *, default: str = "/") -> str:
    if not next_path:
        return default
    cleaned = next_path.strip()
    if (
        len(cleaned) > MAX_NEXT_PATH_LENGTH
        or not cleaned.startswith("/")
        or cleaned.startswith("//")
        or "\\" in cleaned
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned)
    ):
        return default
    parsed = urlsplit(cleaned)
    if parsed.scheme or parsed.netloc:
        return default
    return cleaned


def is_oauth_authorize_next_path(next_path: str, *, mount_prefix: str = "") -> bool:
    """True only when next_path targets Kadan's Group Chat OAuth authorize route."""
    sanitized = sanitize_next_path(next_path, default="")
    if not sanitized:
        return False
    parsed = urlsplit(sanitized)
    path = parsed.path.rstrip("/") or "/"
    expected = f"{mount_prefix.rstrip('/')}/api/group-chat/oauth/authorize"
    return path == expected


async def read_bounded_body(request: Request, *, max_bytes: int) -> bytes:
    """Read an HTTP request body up to max_bytes, rejecting oversized payloads with 413."""
    raw_len = (request.headers.get("content-length") or "").strip()
    if raw_len:
        try:
            declared = int(raw_len)
        except ValueError as error:
            raise ServiceError(
                "Invalid Content-Length header.", 400, "invalid_request"
            ) from error
        if declared < 0:
            raise ServiceError("Invalid Content-Length header.", 400, "invalid_request")
        if declared > max_bytes:
            raise ServiceError("Request body is too large.", 413, "payload_too_large")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError("Request body is too large.", 413, "payload_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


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


def expected_request_origin(request: Request) -> str:
    """Compute the expected origin strictly from scheme/forwarded-proto and host headers.

    Never reads the untrusted Origin header as the expected origin.
    """
    fwd_proto = (
        (request.headers.get("x-forwarded-proto") or "")
        .split(",", 1)[0]
        .strip()
        .lower()
    )
    if fwd_proto in {"http", "https"}:
        proto = fwd_proto
    elif is_public_funnel_request(request):
        proto = "https"
    else:
        proto = request.url.scheme.lower()
    host = (request.headers.get("x-forwarded-host") or "").split(",", 1)[0].strip()
    if not host:
        host = (request.headers.get("host") or "").split(",", 1)[0].strip()
    if not host:
        return ""
    return _origin_of(f"{proto}://{host}")


def validate_csrf_for_cookie_request(
    request: Request, *, require_origin_or_fetch_metadata: bool = False
) -> None:
    """Defense-in-depth CSRF check for cookie-authenticated state-changing requests."""
    if request.method.upper() not in STATE_CHANGING_METHODS:
        return
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        raise ServiceError(
            "This request was blocked for security reasons. Reload Kadan and try again.",
            403,
            "csrf_cross_site",
        )
    expected_origin = expected_request_origin(request)
    if not expected_origin:
        return
    origin = (request.headers.get("origin") or "").strip()
    if origin:
        if origin.lower() == "null" and sec_fetch_site == "same-origin":
            return
        if _origin_of(origin) != expected_origin:
            raise ServiceError(
                "This request was blocked for security reasons. Reload Kadan and try again.",
                403,
                "csrf_origin_mismatch",
            )
        return
    referer = (request.headers.get("referer") or "").strip()
    if referer:
        if _origin_of(referer) != expected_origin:
            raise ServiceError(
                "This request was blocked for security reasons. Reload Kadan and try again.",
                403,
                "csrf_origin_mismatch",
            )
        return
    if require_origin_or_fetch_metadata and sec_fetch_site != "same-origin":
        raise ServiceError(
            "This request was blocked for security reasons. Reload Kadan and try again.",
            403,
            "csrf_origin_missing",
        )


def set_owner_session_cookie(
    response: Response, raw_token: str, *, secure: bool
) -> None:
    response.set_cookie(
        key=OWNER_SESSION_COOKIE,
        value=raw_token,
        max_age=SESSION_TTL_SECONDS,
        path="/",
        httponly=True,
        samesite="lax",
        secure=secure,
    )


def clear_owner_session_cookie(response: Response, *, secure: bool = False) -> None:
    response.delete_cookie(
        key=OWNER_SESSION_COOKIE,
        path="/",
        httponly=True,
        samesite="lax",
        secure=secure,
    )


class OwnerLoginRateLimiter:
    """Thread-safe sliding-window rate limiter for failed owner login attempts."""

    def __init__(
        self,
        *,
        per_client_limit: int = 10,
        global_limit: int = 30,
        window_seconds: float = 900.0,
        max_clients: int = 4096,
    ):
        self.per_client_limit = per_client_limit
        self.global_limit = global_limit
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self._lock = threading.Lock()
        self._per_client: dict[str, deque[float]] = defaultdict(deque)
        self._global: deque[float] = deque()

    def _prune(self, bucket: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _evict_if_full(self, now: float) -> None:
        if len(self._per_client) < self.max_clients:
            return
        stale = [
            k
            for k, bucket in self._per_client.items()
            if (self._prune(bucket, now) or True) and not bucket
        ]
        for k in stale:
            self._per_client.pop(k, None)
        while len(self._per_client) >= self.max_clients:
            oldest_key = min(
                self._per_client,
                key=lambda k: self._per_client[k][-1] if self._per_client[k] else 0.0,
            )
            self._per_client.pop(oldest_key, None)

    def check(self, key: str) -> int | None:
        """Return Retry-After seconds if rate-limited, else None."""
        now = time.monotonic()
        with self._lock:
            self._prune(self._global, now)
            if len(self._global) >= self.global_limit:
                retry = int(self.window_seconds - (now - self._global[0])) + 1
                return max(1, retry)
            bucket = self._per_client.get(key)
            if bucket is not None:
                self._prune(bucket, now)
                if not bucket:
                    self._per_client.pop(key, None)
                elif len(bucket) >= self.per_client_limit:
                    retry = int(self.window_seconds - (now - bucket[0])) + 1
                    return max(1, retry)
        return None

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune(self._global, now)
            self._global.append(now)
            if key not in self._per_client:
                self._evict_if_full(now)
            bucket = self._per_client[key]
            self._prune(bucket, now)
            bucket.append(now)

    def record_success(self, key: str) -> None:
        with self._lock:
            self._per_client.pop(key, None)


class MobilePairingStore:
    """Thread-safe, short-lived, single-use pairing code store for mobile devices."""

    def __init__(
        self,
        *,
        ttl_seconds: float = PAIRING_CODE_TTL_SECONDS,
        max_codes: int = 16,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_codes = max_codes
        self._lock = threading.Lock()
        self._codes: dict[str, float] = {}

    def _prune(self, now: float) -> None:
        expired = [digest for digest, exp in self._codes.items() if exp <= now]
        for digest in expired:
            self._codes.pop(digest, None)

    def issue(self) -> tuple[str, datetime]:
        code = secrets.token_urlsafe(24)
        digest = hash_owner_session_token(code)
        now_mono = time.monotonic()
        expires_at = datetime.now(UTC) + timedelta(seconds=self.ttl_seconds)
        with self._lock:
            self._prune(now_mono)
            while len(self._codes) >= self.max_codes:
                oldest = next(iter(self._codes))
                self._codes.pop(oldest, None)
            self._codes[digest] = now_mono + self.ttl_seconds
        return code, expires_at

    def redeem(self, code: str) -> bool:
        cleaned = code.strip()
        if not cleaned:
            return False
        candidate = hash_owner_session_token(cleaned)
        now_mono = time.monotonic()
        with self._lock:
            self._prune(now_mono)
            matched: str | None = None
            for stored in self._codes:
                if hmac.compare_digest(stored, candidate):
                    matched = stored
            if matched is None:
                return False
            self._codes.pop(matched, None)
            return True

    def clear(self) -> None:
        with self._lock:
            self._codes.clear()


class PublicEndpointRateLimiter:
    """Thread-safe, memory-bounded per-client + global sliding-window rate limiter."""

    def __init__(
        self,
        *,
        per_client_limit: int,
        global_limit: int,
        window_seconds: float = 60.0,
        max_clients: int = 4096,
    ):
        self.per_client_limit = per_client_limit
        self.global_limit = global_limit
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self._lock = threading.Lock()
        self._per_client: dict[str, deque[float]] = {}
        self._global: deque[float] = deque()

    def _prune(self, bucket: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _evict_if_full(self, now: float) -> None:
        if len(self._per_client) < self.max_clients:
            return
        for key in list(self._per_client):
            bucket = self._per_client[key]
            self._prune(bucket, now)
            if not bucket:
                self._per_client.pop(key, None)
        while len(self._per_client) >= self.max_clients:
            oldest_key = min(
                self._per_client,
                key=lambda k: self._per_client[k][-1] if self._per_client[k] else 0.0,
            )
            self._per_client.pop(oldest_key, None)

    def check(self, key: str) -> int | None:
        """Return Retry-After seconds if key or global bucket is over limit, else None."""
        now = time.monotonic()
        with self._lock:
            self._prune(self._global, now)
            if len(self._global) >= self.global_limit:
                return max(1, int(self.window_seconds - (now - self._global[0])) + 1)
            bucket = self._per_client.get(key)
            if bucket is not None:
                self._prune(bucket, now)
                if not bucket:
                    self._per_client.pop(key, None)
                elif len(bucket) >= self.per_client_limit:
                    return max(1, int(self.window_seconds - (now - bucket[0])) + 1)
        return None

    def record(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune(self._global, now)
            self._global.append(now)
            if key not in self._per_client:
                self._evict_if_full(now)
                self._per_client[key] = deque()
            bucket = self._per_client[key]
            self._prune(bucket, now)
            bucket.append(now)

    def allow(self, key: str) -> tuple[bool, int]:
        """Check and consume one slot; returns (allowed, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            self._prune(self._global, now)
            if len(self._global) >= self.global_limit:
                retry = max(1, int(self.window_seconds - (now - self._global[0])) + 1)
                return False, retry
            bucket = self._per_client.get(key)
            if bucket is not None:
                self._prune(bucket, now)
                if not bucket:
                    self._per_client.pop(key, None)
                    bucket = None
                elif len(bucket) >= self.per_client_limit:
                    retry = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                    return False, retry
            if bucket is None:
                self._evict_if_full(now)
                bucket = deque()
                self._per_client[key] = bucket
            self._global.append(now)
            bucket.append(now)
            return True, 0


async def resolve_owner_auth(request: Request) -> OwnerAuthContext:
    """Resolve owner authentication context for the current request.

    Uses the Combined API middleware context when available, otherwise resolves
    directly against Tsuchi via LocalServices (e.g., standalone Kadan app or unit tests).
    """
    scope_state = request.scope.get("state")
    if isinstance(scope_state, dict):
        cached = scope_state.get("owner_auth")
        if isinstance(cached, OwnerAuthContext):
            return cached
        if isinstance(cached, Mapping) and "authenticated" in cached:
            raw_sid = cached.get("session_id")
            parsed_sid: UUID | None = None
            if raw_sid:
                try:
                    parsed_sid = UUID(str(raw_sid))
                except ValueError:
                    parsed_sid = None
            return OwnerAuthContext(
                authenticated=bool(cached.get("authenticated")),
                is_local=bool(cached.get("is_local")),
                configured=bool(cached.get("configured")),
                session_id=parsed_sid,
                auth_method=(
                    str(cached["auth_method"])
                    if cached.get("auth_method") is not None
                    else None
                ),
                password_updated_at=(
                    str(cached["password_updated_at"])
                    if cached.get("password_updated_at") is not None
                    else None
                ),
            )

    services = getattr(request.app.state, "services", None)
    local_token = (
        getattr(services.settings, "local_auth_token", None)
        if services is not None
        else None
    )
    is_local, local_method = is_trusted_local_scope(
        request.scope, local_auth_token=local_token
    )

    configured = False
    password_updated_at: str | None = None
    session_id: UUID | None = None
    auth_method: str | None = local_method

    if services is not None:
        try:
            status = await services.owner_auth.status()
            configured = bool(status.get("configured", False))
            password_updated_at = status.get("password_updated_at")
        except ServiceError:
            configured = False

    if is_local:
        return OwnerAuthContext(
            authenticated=True,
            is_local=True,
            configured=configured,
            session_id=None,
            auth_method=local_method,
            password_updated_at=password_updated_at,
        )

    headers = _normalize_scope_headers(request.scope)
    raw_token, token_method = extract_owner_token_from_headers(headers)
    if raw_token and services is not None and configured:
        try:
            session = await services.owner_auth.resolve_session(
                hash_owner_session_token(raw_token),
                touch=True,
                extend_ttl_seconds=SESSION_TTL_SECONDS,
            )
            if session is not None:
                session_id = UUID(str(session["id"]))
                auth_method = token_method
                return OwnerAuthContext(
                    authenticated=True,
                    is_local=False,
                    configured=configured,
                    session_id=session_id,
                    auth_method=auth_method,
                    password_updated_at=password_updated_at,
                )
        except (ServiceError, ValueError, KeyError):
            pass

    return OwnerAuthContext(
        authenticated=False,
        is_local=False,
        configured=configured,
        session_id=None,
        auth_method=None,
        password_updated_at=None,
    )


async def require_owner_auth(request: Request) -> OwnerAuthContext:
    """Reusable owner auth guard for Kadan routes (including Group Chat OAuth consent)."""
    auth = await resolve_owner_auth(request)
    if not auth.authenticated:
        if not auth.configured:
            raise ServiceError(
                "Remote sign-in isn't set up yet. Open Kadan on the computer running it and create an owner password in Settings.",
                401,
                "auth_not_configured",
            )
        raise ServiceError(
            "Sign in with your Kadan owner password to continue.",
            401,
            "auth_required",
        )
    if auth.auth_method == "cookie":
        validate_csrf_for_cookie_request(request)
    return auth


async def require_work_access(
    request: Request,
    *,
    machine_id: UUID | None = None,
    allow_any_device: bool = False,
) -> dict | None:
    """Require owner access and bind a device's presence and command calls to its ID."""
    raw, method = extract_owner_token_from_headers(request.headers)
    auth = await require_owner_auth(request)
    if raw is None or (auth.is_local and method != "bearer"):
        return None
    session = await request.app.state.services.owner_auth.resolve_session(
        hash_owner_session_token(raw), touch=False
    )
    if session is None:
        raise ServiceError("Sign in to Kadan to continue.", 401, "auth_required")
    if session.get("kind") != "work_device":
        return None
    if method != "bearer":
        raise ServiceError("Sign in to Kadan to continue.", 401, "auth_required")
    if allow_any_device:
        return session
    if machine_id is None or str(session.get("machine_id")) != str(machine_id):
        raise ServiceError(
            "This sign-in belongs to another computer.", 403, "machine_access_denied"
        )
    return session


def render_owner_signin_html(
    *,
    action_url: str,
    next_path: str,
    title: str = "Sign in to Kadan",
    subtitle: str = "Enter your Kadan owner password to continue.",
    error_message: str | None = None,
) -> str:
    safe_action = html.escape(action_url, quote=True)
    safe_next = html.escape(sanitize_next_path(next_path), quote=True)
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    error_html = (
        f'<div class="error" role="alert">{html.escape(error_message)}</div>'
        if error_message
        else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #111116;
      --card: #18181f;
      --border: #2c2c38;
      --text: #f3f3f7;
      --muted: #a1a1b3;
      --accent: #7c6cf6;
      --accent-hover: #6c5ce7;
      --danger: #f87171;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      padding: 24px;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .card {{
      width: 100%;
      max-width: 420px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 28px;
      box-shadow: 0 20px 60px rgba(0,0,0,0.45);
    }}
    h1 {{ margin: 0 0 8px; font-size: 22px; }}
    p {{ margin: 0 0 20px; color: var(--muted); line-height: 1.5; font-size: 14px; }}
    .error {{
      margin-bottom: 16px;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid rgba(248, 113, 113, 0.4);
      background: rgba(248, 113, 113, 0.12);
      color: #fecaca;
      font-size: 13px;
    }}
    label {{
      display: block;
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    input[type="password"] {{
      width: 100%;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #121218;
      color: var(--text);
      font-size: 14px;
      margin-bottom: 16px;
    }}
    button {{
      width: 100%;
      padding: 11px 16px;
      border-radius: 10px;
      border: none;
      background: var(--accent);
      color: #fff;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }}
    button:hover {{ background: var(--accent-hover); }}
  </style>
</head>
<body>
  <main class="card">
    <h1>{safe_title}</h1>
    <p>{safe_subtitle}</p>
    {error_html}
    <form method="post" action="{safe_action}">
      <input type="hidden" name="next" value="{safe_next}" />
      <label for="owner-password">Owner password</label>
      <input id="owner-password" name="password" type="password" autocomplete="current-password" required autofocus />
      <button type="submit">Sign in</button>
    </form>
  </main>
</body>
</html>"""


def render_owner_not_configured_html() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Remote sign-in isn't set up</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #111116;
      --card: #18181f;
      --border: #2c2c38;
      --text: #f3f3f7;
      --muted: #a1a1b3;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      padding: 24px;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .card {
      width: 100%;
      max-width: 440px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 28px;
      box-shadow: 0 20px 60px rgba(0,0,0,0.45);
    }
    h1 { margin: 0 0 10px; font-size: 21px; }
    p { margin: 0; color: var(--muted); line-height: 1.55; font-size: 14px; }
  </style>
</head>
<body>
  <main class="card">
    <h1>Set up an owner password first</h1>
    <p>Before connecting apps or signing in remotely, open Kadan on the computer running it, go to <strong>Settings &rarr; Remote access</strong>, and create an owner password.</p>
  </main>
</body>
</html>"""

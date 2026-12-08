"""Sites capability tokens, path validation, HTML normalization, shell rendering, and state pub/sub."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import json
import mimetypes
import re
import secrets
import threading
import time
from collections import defaultdict
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from uuid import UUID

from fastapi import Request

from .config import ServiceError
from .owner_auth import (
    OwnerAuthContext,
    is_public_funnel_request,
    is_trusted_local_scope,
)

SITE_TOKEN_PREFIX = "kdn_site_"
DEFAULT_SITE_TOKEN_TTL_SECONDS = 900
MIN_SITE_TOKEN_TTL_SECONDS = 60
MAX_SITE_TOKEN_TTL_SECONDS = 1800
DEFAULT_MAX_SITE_TOKENS = 2048

SITE_SANDBOX_FLAGS = (
    "allow-scripts allow-forms allow-downloads allow-popups allow-modals"
)
SITE_CONTENT_CSP = (
    f"sandbox {SITE_SANDBOX_FLAGS}; frame-ancestors 'self'; object-src 'none'"
)
SITE_SHELL_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "frame-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
)
SITE_ERROR_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; "
    "frame-ancestors 'none'; base-uri 'none'"
)

SITE_SHELL_SECURITY_HEADERS: dict[str, str] = {
    "Cache-Control": "private, no-store",
    "Pragma": "no-cache",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": SITE_SHELL_CSP,
}

SITE_REDIRECT_SECURITY_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

SITE_ERROR_SECURITY_HEADERS: dict[str, str] = {
    "Cache-Control": "private, no-store",
    "Pragma": "no-cache",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": SITE_ERROR_CSP,
}

KADAN_SITE_BRIDGE_CHANNEL = "kadan:site-state:v1"

SITE_MAX_PATH_LENGTH = 512
SITE_MAX_PATH_DEPTH = 32
SITE_MAX_SEGMENT_BYTES = 255
_MAX_NEXT_PATH_LENGTH = 4096

_SITE_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")
_SITE_NEXT_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SITE_TOKEN_RE = re.compile(r"^kdn_site_[A-Za-z0-9_-]{16,128}$")

WINDOWS_RESERVED_DEVICE_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(10)),
        *(f"LPT{i}" for i in range(10)),
        "COM\u00b9",
        "COM\u00b2",
        "COM\u00b3",
        "LPT\u00b9",
        "LPT\u00b2",
        "LPT\u00b3",
    }
)
WINDOWS_FORBIDDEN_CHARS = frozenset('<>:"|?*')

DETERMINISTIC_WEB_MIME_TYPES: dict[str, str] = {
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".cjs": "application/javascript",
    ".json": "application/json",
    ".webmanifest": "application/manifest+json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".wasm": "application/wasm",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".xml": "application/xml",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}

_UTF8_MEDIA_TYPES = frozenset(
    {
        "text/html",
        "text/css",
        "text/plain",
        "text/markdown",
        "text/csv",
        "application/javascript",
        "application/json",
        "application/manifest+json",
        "application/xml",
        "image/svg+xml",
    }
)

# ── Security headers & MIME helpers ──────────────────────────────────────────


def site_content_headers(*, is_html: bool = False) -> dict[str, str]:
    """Return defense-in-depth headers applied to every sandboxed site content response."""
    headers = {
        "Content-Security-Policy": SITE_CONTENT_CSP,
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "private, no-store",
    }
    if is_html:
        headers["Pragma"] = "no-cache"
    return headers


def guess_site_media_type(path: str) -> str:
    """Return a deterministic web MIME type independent of host OS registry."""
    lower = path.lower()
    dot = lower.rfind(".")
    if dot != -1:
        ext = lower[dot:]
        if ext in DETERMINISTIC_WEB_MIME_TYPES:
            return DETERMINISTIC_WEB_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(path, strict=False)
    return guessed or "application/octet-stream"


def content_type_for_media_type(media_type: str) -> str:
    base = media_type.split(";", 1)[0].strip().lower() or "application/octet-stream"
    if base in _UTF8_MEDIA_TYPES or base.startswith("text/"):
        return f"{base}; charset=utf-8"
    return base


def is_html_media_type(media_type: str) -> bool:
    base = media_type.split(";", 1)[0].strip().lower()
    return base == "text/html"


# ── Path & open-redirect validation ──────────────────────────────────────────


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def is_valid_site_slug(slug: str) -> bool:
    return bool(isinstance(slug, str) and _SITE_SLUG_RE.fullmatch(slug))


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
        or not _SITE_NEXT_SLUG_RE.match(slug)
    ):
        return None

    return next_path


def has_unsafe_raw_request_path(scope: Mapping[str, Any]) -> bool:
    """Detect traversal, backslashes, NULs, control chars, or double slashes on raw request paths."""
    raw_bytes = scope.get("raw_path")
    candidates: list[str] = []
    if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
        raw_text = bytes(raw_bytes).decode("latin1")
        candidates.append(raw_text)
        once = unquote(raw_text)
        candidates.append(once)
        candidates.append(unquote(once))
    path = scope.get("path")
    if isinstance(path, str) and path:
        candidates.append(path)
        once_path = unquote(path)
        candidates.append(once_path)
        candidates.append(unquote(once_path))

    for candidate in candidates:
        if (
            "\x00" in candidate
            or "\\" in candidate
            or "//" in candidate
            or _has_control_chars(candidate)
        ):
            return True
        if any(segment in {".", ".."} for segment in candidate.split("/")):
            return True
    return False


def validate_site_file_path(raw_path: str) -> str:
    """Validate and return a POSIX-normalized relative path safe on Linux and Windows."""
    if not isinstance(raw_path, str) or not raw_path:
        raise ServiceError("Site file path cannot be empty.", 400, "invalid_path")
    if len(raw_path) > SITE_MAX_PATH_LENGTH:
        raise ServiceError(
            f"Site file path exceeds the {SITE_MAX_PATH_LENGTH}-character limit.",
            400,
            "invalid_path",
        )
    if "\x00" in raw_path:
        raise ServiceError("Invalid site file path.", 400, "invalid_path")
    if _has_control_chars(raw_path):
        raise ServiceError("Invalid site file path.", 400, "invalid_path")
    if "\\" in raw_path:
        raise ServiceError("Invalid site file path.", 400, "invalid_path")
    if raw_path.startswith("/") or raw_path.endswith("/"):
        raise ServiceError("Invalid site file path.", 400, "invalid_path")

    segments = raw_path.split("/")
    if len(segments) > SITE_MAX_PATH_DEPTH:
        raise ServiceError("Site file path is too deep.", 400, "invalid_path")

    for segment in segments:
        if not segment or segment in {".", ".."}:
            raise ServiceError("Invalid site file path.", 400, "invalid_path")
        if len(segment.encode("utf-8")) > SITE_MAX_SEGMENT_BYTES:
            raise ServiceError(
                "Site file path segment is too long.", 400, "invalid_path"
            )
        if any(ch in WINDOWS_FORBIDDEN_CHARS for ch in segment):
            raise ServiceError("Invalid site file path.", 400, "invalid_path")
        if segment.endswith((" ", ".")):
            raise ServiceError("Invalid site file path.", 400, "invalid_path")
        base_name = segment.split(".", 1)[0].rstrip(" ").upper()
        if base_name in WINDOWS_RESERVED_DEVICE_NAMES:
            raise ServiceError("Invalid site file path.", 400, "invalid_path")

    return "/".join(segments)


def resolve_bundle_file(
    asset_path: str,
    *,
    entry_file: str,
    bundle_paths: AbstractSet[str],
) -> str | None:
    """Resolve an incoming URL subpath to an exact file path inside a version bundle."""
    if not asset_path:
        return entry_file if entry_file in bundle_paths else None

    directory_only = asset_path.endswith("/")
    cleaned = asset_path[:-1] if directory_only else asset_path
    if not cleaned:
        return entry_file if entry_file in bundle_paths else None

    validated = validate_site_file_path(cleaned)
    if not directory_only and validated in bundle_paths:
        return validated

    nested_index = f"{validated}/index.html"
    if nested_index in bundle_paths:
        return nested_index

    return None


# ── Session-bound site capability tokens ─────────────────────────────────────


def hash_site_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_site_token() -> str:
    return f"{SITE_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"


@dataclass(frozen=True, slots=True)
class SiteTokenRecord:
    token_hash: str
    site_id: UUID
    version_id: UUID | None
    is_local: bool
    session_id: UUID | None
    password_updated_at: str | None
    configured_at_issue: bool
    created_at_mono: float
    expires_at_mono: float
    expires_at: datetime


class SiteTokenStore:
    """Thread-safe, memory-bounded store of short-lived site capability tokens."""

    def __init__(
        self,
        *,
        default_ttl_seconds: int = DEFAULT_SITE_TOKEN_TTL_SECONDS,
        max_tokens: int = DEFAULT_MAX_SITE_TOKENS,
    ):
        self.default_ttl_seconds = default_ttl_seconds
        self.max_tokens = max_tokens
        self._lock = threading.Lock()
        self._tokens: dict[str, SiteTokenRecord] = {}

    def _prune(self, now_mono: float) -> None:
        expired = [
            digest
            for digest, rec in self._tokens.items()
            if rec.expires_at_mono <= now_mono
        ]
        for digest in expired:
            self._tokens.pop(digest, None)

    def issue(
        self,
        *,
        site_id: UUID,
        auth: OwnerAuthContext,
        version_id: UUID | None = None,
        ttl_seconds: int | None = None,
    ) -> tuple[str, SiteTokenRecord]:
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        ttl = max(MIN_SITE_TOKEN_TTL_SECONDS, min(MAX_SITE_TOKEN_TTL_SECONDS, int(ttl)))
        raw_token = generate_site_token()
        digest = hash_site_token(raw_token)
        now_mono = time.monotonic()
        expires_at = datetime.now(UTC) + timedelta(seconds=ttl)
        record = SiteTokenRecord(
            token_hash=digest,
            site_id=site_id,
            version_id=version_id,
            is_local=auth.is_local,
            session_id=auth.session_id,
            password_updated_at=auth.password_updated_at,
            configured_at_issue=auth.configured,
            created_at_mono=now_mono,
            expires_at_mono=now_mono + ttl,
            expires_at=expires_at,
        )
        with self._lock:
            self._prune(now_mono)
            while len(self._tokens) >= self.max_tokens:
                oldest_key = min(
                    self._tokens, key=lambda key: self._tokens[key].created_at_mono
                )
                self._tokens.pop(oldest_key, None)
            self._tokens[digest] = record
        return raw_token, record

    def lookup(self, raw_token: str) -> SiteTokenRecord | None:
        if not raw_token or not _SITE_TOKEN_RE.fullmatch(raw_token):
            return None
        candidate = hash_site_token(raw_token)
        now_mono = time.monotonic()
        with self._lock:
            self._prune(now_mono)
            matched_key: str | None = None
            for stored_hash in self._tokens:
                if hmac.compare_digest(stored_hash, candidate):
                    matched_key = stored_hash
            if matched_key is None:
                return None
            record = self._tokens[matched_key]
            if record.expires_at_mono <= now_mono:
                self._tokens.pop(matched_key, None)
                return None
            return record

    def revoke_hash(self, token_hash: str) -> bool:
        with self._lock:
            return self._tokens.pop(token_hash, None) is not None

    def revoke_token(self, raw_token: str) -> bool:
        if not raw_token:
            return False
        return self.revoke_hash(hash_site_token(raw_token))

    def revoke_for_session(self, session_id: UUID) -> int:
        with self._lock:
            keys = [
                digest
                for digest, rec in self._tokens.items()
                if rec.session_id == session_id
            ]
            for digest in keys:
                self._tokens.pop(digest, None)
            return len(keys)

    def revoke_for_site(self, site_id: UUID) -> int:
        with self._lock:
            keys = [
                digest for digest, rec in self._tokens.items() if rec.site_id == site_id
            ]
            for digest in keys:
                self._tokens.pop(digest, None)
            return len(keys)

    def revoke_all_remote(self, *, except_session_id: UUID | None = None) -> int:
        with self._lock:
            keys = [
                digest
                for digest, rec in self._tokens.items()
                if not rec.is_local
                and (except_session_id is None or rec.session_id != except_session_id)
            ]
            for digest in keys:
                self._tokens.pop(digest, None)
            return len(keys)

    def revoke_all(self) -> int:
        with self._lock:
            count = len(self._tokens)
            self._tokens.clear()
            return count


def site_token_store_for_app(app: Any) -> SiteTokenStore:
    store = getattr(app.state, "site_token_store", None)
    if store is None:
        store = SiteTokenStore()
        app.state.site_token_store = store
    return store


async def validate_site_token(request: Request, raw_token: str) -> SiteTokenRecord:
    """Validate a site capability token against expiry, local trust, and live owner auth state."""
    if is_public_funnel_request(request):
        raise ServiceError("Not found.", 404, "not_found")

    store = site_token_store_for_app(request.app)
    record = store.lookup(raw_token)
    if record is None:
        raise ServiceError(
            "This site preview link has expired or is no longer valid. Reload the page to continue.",
            401,
            "site_token_invalid",
        )

    # Check scope["state"]["owner_auth"] first if middleware or caller populated it.
    scope_state = request.scope.get("state")
    cached_auth = (
        scope_state.get("owner_auth") if isinstance(scope_state, dict) else None
    )
    if isinstance(cached_auth, Mapping) and "configured" in cached_auth:
        cached_configured = bool(cached_auth.get("configured"))
        cached_pw_updated = (
            str(cached_auth["password_updated_at"])
            if cached_auth.get("password_updated_at") is not None
            else None
        )
        if cached_configured != record.configured_at_issue:
            store.revoke_hash(record.token_hash)
            raise ServiceError(
                "Sign in again to view this site.", 401, "site_token_revoked"
            )
        if cached_pw_updated != record.password_updated_at:
            store.revoke_hash(record.token_hash)
            raise ServiceError(
                "Sign in again to view this site.", 401, "site_token_revoked"
            )

    services = getattr(request.app.state, "services", None)
    local_token = (
        getattr(services.settings, "local_auth_token", None)
        if services is not None
        else None
    )

    if record.is_local:
        is_local_req, _ = is_trusted_local_scope(
            request.scope, local_auth_token=local_token
        )
        if not is_local_req:
            raise ServiceError(
                "This site link can only be used on the computer running Kadan.",
                401,
                "site_token_scope_mismatch",
            )

    # Always verify live owner-auth status (and session liveness for remote tokens) against Tsuchi.
    if services is None:
        raise ServiceError(
            "Kadan could not verify access right now.", 503, "service_unavailable"
        )
    try:
        status = await services.owner_auth.status()
    except ServiceError as error:
        raise ServiceError(
            "Kadan could not verify access right now.", 503, "service_unavailable"
        ) from error

    live_configured = bool(status.get("configured", False))
    live_pw_updated = (
        str(status["password_updated_at"])
        if status.get("password_updated_at") is not None
        else None
    )
    if (
        live_configured != record.configured_at_issue
        or live_pw_updated != record.password_updated_at
    ):
        store.revoke_hash(record.token_hash)
        raise ServiceError(
            "Sign in again to view this site.", 401, "site_token_revoked"
        )

    if not record.is_local:
        if not live_configured or record.session_id is None:
            store.revoke_hash(record.token_hash)
            raise ServiceError(
                "Sign in again to view this site.", 401, "site_token_revoked"
            )
        try:
            active_sessions = await services.owner_auth.list_sessions()
        except ServiceError as error:
            raise ServiceError(
                "Kadan could not verify access right now.", 503, "service_unavailable"
            ) from error
        bound_id = str(record.session_id)
        if not any(
            isinstance(item, Mapping) and str(item.get("id", "")) == bound_id
            for item in active_sessions
        ):
            store.revoke_for_session(record.session_id)
            raise ServiceError(
                "Your sign-in session ended. Sign in again to view this site.",
                401,
                "site_token_revoked",
            )

    return record


# ── In-process state change broadcaster for SSE ──────────────────────────────


class SiteStateBroadcaster:
    """In-process pub/sub notifying connected SSE streams immediately on site state writes."""

    def __init__(self) -> None:
        self._subscribers: dict[UUID, set[asyncio.Queue[int]]] = defaultdict(set)

    def subscribe(self, site_id: UUID) -> asyncio.Queue[int]:
        queue: asyncio.Queue[int] = asyncio.Queue(maxsize=32)
        self._subscribers[site_id].add(queue)
        return queue

    def unsubscribe(self, site_id: UUID, queue: asyncio.Queue[int]) -> None:
        listeners = self._subscribers.get(site_id)
        if listeners is None:
            return
        listeners.discard(queue)
        if not listeners:
            self._subscribers.pop(site_id, None)

    def publish(self, site_id: UUID, revision: int) -> None:
        listeners = self._subscribers.get(site_id)
        if not listeners:
            return
        for queue in list(listeners):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(revision)
            except asyncio.QueueFull:
                pass


def site_state_broadcaster_for_app(app: Any) -> SiteStateBroadcaster:
    broadcaster = getattr(app.state, "site_state_broadcaster", None)
    if broadcaster is None:
        broadcaster = SiteStateBroadcaster()
        app.state.site_state_broadcaster = broadcaster
    return broadcaster


# ── window.kadanSite client script & safe HTML normalization ─────────────────

KADAN_SITE_CLIENT_SCRIPT = f"""(function(){{
  if (typeof window === "undefined" || window.kadanSite) return;
  var CHANNEL = {json.dumps(KADAN_SITE_BRIDGE_CHANNEL)};
  var pending = Object.create(null);
  var listeners = [];
  var seq = 0;
  var subscribed = false;
  var lastSnapshot = null;
  var lastMeta = {{ revision: 0, updatedAt: null }};

  function callParent(op, payload) {{
    return new Promise(function(resolve, reject) {{
      if (!window.parent || window.parent === window) {{
        reject(new Error("Kadan site state bridge is unavailable."));
        return;
      }}
      var id = "ks_" + (++seq) + "_" + Math.random().toString(36).slice(2, 8);
      var timer = setTimeout(function() {{
        delete pending[id];
        reject(new Error("Timed out waiting for Kadan site state."));
      }}, 15000);
      pending[id] = {{ resolve: resolve, reject: reject, timer: timer }};
      var msg = Object.assign({{ channel: CHANNEL, kind: "request", id: id, op: op }}, payload || {{}});
      window.parent.postMessage(msg, "*");
    }});
  }}

  window.addEventListener("message", function(event) {{
    if (event.source !== window.parent) return;
    var data = event.data;
    if (!data || typeof data !== "object" || data.channel !== CHANNEL) return;
    if (data.kind === "response" && typeof data.id === "string") {{
      var entry = pending[data.id];
      if (!entry) return;
      delete pending[data.id];
      clearTimeout(entry.timer);
      if (data.ok) {{
        entry.resolve(data.result);
      }} else {{
        var err = new Error(typeof data.error === "string" ? data.error : "Site state request failed.");
        if (typeof data.code === "string") err.code = data.code;
        entry.reject(err);
      }}
      return;
    }}
    if (data.kind === "event" && data.event === "state" && data.values && typeof data.values === "object") {{
      lastSnapshot = data.values;
      lastMeta = {{
        revision: typeof data.revision === "number" ? data.revision : lastMeta.revision,
        updatedAt: typeof data.updated_at === "string" ? data.updated_at : null
      }};
      var snapshotCopy = Object.assign({{}}, lastSnapshot);
      var metaCopy = Object.assign({{}}, lastMeta);
      listeners.slice().forEach(function(fn) {{
        try {{ fn(snapshotCopy, metaCopy); }} catch (_err) {{}}
      }});
    }}
  }});

  var api = Object.freeze({{
    get: function(key) {{
      if (typeof key !== "string" || !key) {{
        return Promise.reject(new TypeError("State key must be a non-empty string."));
      }}
      return callParent("get", {{ key: key }});
    }},
    getAll: function() {{
      return callParent("getAll");
    }},
    set: function(key, value) {{
      if (typeof key !== "string" || !key) {{
        return Promise.reject(new TypeError("State key must be a non-empty string."));
      }}
      return callParent("set", {{ key: key, value: value }});
    }},
    patch: function(partial) {{
      if (!partial || typeof partial !== "object" || Array.isArray(partial)) {{
        return Promise.reject(new TypeError("patch() requires a plain object."));
      }}
      return callParent("patch", {{ partial: partial }});
    }},
    delete: function(key) {{
      if (typeof key !== "string" || !key) {{
        return Promise.reject(new TypeError("State key must be a non-empty string."));
      }}
      return callParent("delete", {{ key: key }});
    }},
    subscribe: function(callback) {{
      if (typeof callback !== "function") {{
        throw new TypeError("subscribe() requires a callback function.");
      }}
      listeners.push(callback);
      if (lastSnapshot !== null) {{
        try {{ callback(Object.assign({{}}, lastSnapshot), Object.assign({{}}, lastMeta)); }} catch (_err) {{}}
      }}
      if (!subscribed) {{
        subscribed = true;
        callParent("subscribe").catch(function() {{}});
      }}
      return function unsubscribe() {{
        var idx = listeners.indexOf(callback);
        if (idx !== -1) listeners.splice(idx, 1);
      }};
    }}
  }});

  Object.defineProperty(window, "kadanSite", {{
    value: api,
    writable: false,
    configurable: false,
    enumerable: true
  }});
}})();"""

_URL_ATTRS = frozenset({"src", "href", "poster"})
_SRCSET_ATTRS = frozenset({"srcset", "imagesrcset"})

_ATTR_RE = re.compile(
    r"""(?P<prefix>\s+)(?P<name>[A-Za-z_:][A-Za-z0-9_.:-]*)(?P<eq>\s*=\s*)(?:(?P<quote>["'])(?P<qval>.*?)(?P=quote)|(?P<uval>[^\s"'=<>`]+))""",
    re.DOTALL,
)
_TAG_NAME_RE = re.compile(r"^<(?P<name>[A-Za-z][A-Za-z0-9:-]*)(?=[\s/>])")
_RAW_END_PATTERNS = {
    "script": re.compile(r"</script\b[^>]*>", re.IGNORECASE),
    "style": re.compile(r"</style\b[^>]*>", re.IGNORECASE),
}


def _rewrite_root_relative_url(
    raw_url: str,
    *,
    content_base: str,
    bundle_paths: AbstractSet[str],
    entry_file: str,
    allow_directory_index: bool,
) -> str:
    stripped = raw_url.strip()
    if not stripped.startswith("/") or stripped.startswith("//"):
        return raw_url

    parsed = urlsplit(stripped)
    if parsed.scheme or parsed.netloc:
        return raw_url

    rel = parsed.path.lstrip("/")
    if not rel:
        if allow_directory_index and entry_file in bundle_paths:
            return urlunsplit(("", "", content_base, parsed.query, parsed.fragment))
        return raw_url

    had_trailing_slash = rel.endswith("/")
    cleaned = rel[:-1] if had_trailing_slash else rel
    if not cleaned:
        return raw_url

    decoded_cleaned = unquote(cleaned)
    try:
        validated = validate_site_file_path(decoded_cleaned)
    except ServiceError:
        return raw_url

    matched = (not had_trailing_slash and validated in bundle_paths) or (
        allow_directory_index and f"{validated}/index.html" in bundle_paths
    )

    if not matched:
        return raw_url

    encoded_rel = "/".join(quote(seg, safe="") for seg in validated.split("/"))
    if had_trailing_slash:
        encoded_rel = f"{encoded_rel}/"
    new_path = f"{content_base}{encoded_rel}"
    return urlunsplit(("", "", new_path, parsed.query, parsed.fragment))


def _rewrite_srcset_value(
    raw_srcset: str,
    *,
    content_base: str,
    bundle_paths: AbstractSet[str],
    entry_file: str,
) -> str:
    parts = raw_srcset.split(",")
    rewritten: list[str] = []
    for part in parts:
        leading = part[: len(part) - len(part.lstrip())]
        trimmed = part.strip()
        if not trimmed:
            rewritten.append(part)
            continue
        tokens = trimmed.split(None, 1)
        url_token = tokens[0]
        descriptor = f" {tokens[1]}" if len(tokens) > 1 else ""
        updated_url = _rewrite_root_relative_url(
            url_token,
            content_base=content_base,
            bundle_paths=bundle_paths,
            entry_file=entry_file,
            allow_directory_index=False,
        )
        rewritten.append(f"{leading}{updated_url}{descriptor}")
    return ",".join(rewritten)


def _rewrite_start_tag(
    tag_text: str,
    *,
    content_base: str,
    bundle_paths: AbstractSet[str],
    entry_file: str,
) -> str:
    match = _TAG_NAME_RE.match(tag_text)
    if match is None:
        return tag_text
    tag_name = match.group("name").lower()
    open_end = match.end()
    # Keep closing '>' or '/>' intact.
    if tag_text.endswith("/>"):
        body = tag_text[open_end:-2]
        suffix = "/>"
    else:
        body = tag_text[open_end:-1]
        suffix = ">"

    def replace_attr(attr_match: re.Match[str]) -> str:
        prefix = attr_match.group("prefix")
        name = attr_match.group("name")
        eq = attr_match.group("eq")
        quote_ch = attr_match.group("quote")
        raw_val = (
            attr_match.group("qval")
            if quote_ch is not None
            else attr_match.group("uval")
        )
        lower_name = name.lower()
        if lower_name not in _URL_ATTRS and lower_name not in _SRCSET_ATTRS:
            return attr_match.group(0)

        decoded_val = html.unescape(raw_val)
        if lower_name in _SRCSET_ATTRS:
            updated = _rewrite_srcset_value(
                decoded_val,
                content_base=content_base,
                bundle_paths=bundle_paths,
                entry_file=entry_file,
            )
        else:
            updated = _rewrite_root_relative_url(
                decoded_val,
                content_base=content_base,
                bundle_paths=bundle_paths,
                entry_file=entry_file,
                allow_directory_index=(
                    lower_name == "href" and tag_name in {"a", "area"}
                ),
            )
        if updated == decoded_val:
            return attr_match.group(0)

        escaped = html.escape(updated, quote=True)
        if quote_ch is not None:
            return f"{prefix}{name}{eq}{quote_ch}{escaped}{quote_ch}"
        return f'{prefix}{name}{eq}"{escaped}"'

    new_body = _ATTR_RE.sub(replace_attr, body)
    return f"{tag_text[:open_end]}{new_body}{suffix}"


def _find_tag_end(text: str, start: int) -> int:
    """Find the closing '>' of an HTML tag starting at index `start`, respecting quotes."""
    quote_ch: str | None = None
    idx = start + 1
    length = len(text)
    while idx < length:
        ch = text[idx]
        if quote_ch is not None:
            if ch == quote_ch:
                quote_ch = None
        elif ch in {'"', "'"}:
            quote_ch = ch
        elif ch == ">":
            return idx
        idx += 1
    return -1


def normalize_site_html(
    html_text: str,
    *,
    content_base: str,
    bundle_paths: AbstractSet[str],
    entry_file: str = "index.html",
) -> str:
    """Rewrite safe root-relative bundle asset URLs and inject read-only window.kadanSite."""
    normalized_base = content_base if content_base.endswith("/") else f"{content_base}/"
    script_tag = f"<script>{KADAN_SITE_CLIENT_SCRIPT}</script>"

    output: list[str] = []
    pos = 0
    length = len(html_text)
    injected = False
    html_open_insert_idx: int | None = None
    doctype_insert_idx: int | None = None

    while pos < length:
        lt = html_text.find("<", pos)
        if lt == -1:
            output.append(html_text[pos:])
            break
        if lt > pos:
            output.append(html_text[pos:lt])

        # HTML comment: emit verbatim.
        if html_text.startswith("<!--", lt):
            end_comment = html_text.find("-->", lt + 4)
            if end_comment == -1:
                output.append(html_text[lt:])
                break
            output.append(html_text[lt : end_comment + 3])
            pos = end_comment + 3
            continue

        # Doctype, declaration, or processing instruction: emit verbatim.
        if html_text.startswith("<!", lt) or html_text.startswith("<?", lt):
            gt = html_text.find(">", lt + 2)
            if gt == -1:
                output.append(html_text[lt:])
                break
            chunk = html_text[lt : gt + 1]
            output.append(chunk)
            if doctype_insert_idx is None and chunk.lower().startswith("<!doctype"):
                doctype_insert_idx = len(output)
            pos = gt + 1
            continue

        # Closing tag: emit verbatim.
        if html_text.startswith("</", lt):
            gt = html_text.find(">", lt + 2)
            if gt == -1:
                output.append(html_text[lt:])
                break
            output.append(html_text[lt : gt + 1])
            pos = gt + 1
            continue

        tag_match = _TAG_NAME_RE.match(html_text[lt : lt + 64])
        if tag_match is None:
            output.append("<")
            pos = lt + 1
            continue

        gt = _find_tag_end(html_text, lt)
        if gt == -1:
            output.append(html_text[lt:])
            break

        tag_text = html_text[lt : gt + 1]
        tag_name = tag_match.group("name").lower()
        rewritten_tag = _rewrite_start_tag(
            tag_text,
            content_base=normalized_base,
            bundle_paths=bundle_paths,
            entry_file=entry_file,
        )
        output.append(rewritten_tag)
        pos = gt + 1

        if not injected and tag_name == "head" and not tag_text.endswith("/>"):
            output.append(script_tag)
            injected = True
        elif html_open_insert_idx is None and tag_name == "html":
            html_open_insert_idx = len(output)

        # Skip raw text content inside <script> and <style> verbatim.
        if tag_name in _RAW_END_PATTERNS and not tag_text.endswith("/>"):
            end_match = _RAW_END_PATTERNS[tag_name].search(html_text, pos)
            if end_match is None:
                output.append(html_text[pos:])
                break
            output.append(html_text[pos : end_match.end()])
            pos = end_match.end()

    if not injected:
        if html_open_insert_idx is not None:
            output.insert(html_open_insert_idx, f"<head>{script_tag}</head>")
        elif doctype_insert_idx is not None:
            output.insert(doctype_insert_idx, script_tag)
        else:
            output.insert(0, script_tag)

    return "".join(output)


# ── Trusted parent shell HTML renderer ───────────────────────────────────────


def _safe_inline_json(value: Any) -> str:
    """Serialize JSON safe to embed directly inside a <script> block."""
    raw = json.dumps(value, separators=(",", ":"))
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_site_shell_html(
    *,
    title: str,
    slug: str,
    site_id: UUID,
    api_prefix: str,
    iframe_src: str,
    token_expires_in: int,
    subpath: str = "",
    query: str = "",
) -> str:
    """Render the minimal trusted parent shell page hosting a sandboxed site iframe."""
    safe_title = html.escape(title or slug)
    safe_iframe_src = html.escape(iframe_src, quote=True)
    config_json = _safe_inline_json(
        {
            "channel": KADAN_SITE_BRIDGE_CHANNEL,
            "siteId": str(site_id),
            "slug": slug,
            "apiPrefix": api_prefix,
            "subpath": subpath,
            "query": query,
            "expiresIn": max(MIN_SITE_TOKEN_TTL_SECONDS, int(token_expires_in)),
        }
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <title>{safe_title}</title>
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #111116;
    }}
    #kadan-site-frame {{
      display: block;
      width: 100%;
      height: 100%;
      height: 100dvh;
      border: 0;
      background: transparent;
    }}
  </style>
</head>
<body>
  <iframe
    id="kadan-site-frame"
    title="{safe_title}"
    sandbox="{SITE_SANDBOX_FLAGS}"
    referrerpolicy="no-referrer"
    src="{safe_iframe_src}"
  ></iframe>
  <script>
  (function() {{
    var cfg = {config_json};
    var frame = document.getElementById("kadan-site-frame");
    var stateBase = cfg.apiPrefix + "/api/sites/" + encodeURIComponent(cfg.siteId) + "/state";
    var sessionUrl = cfg.apiPrefix + "/api/sites/" + encodeURIComponent(cfg.siteId) + "/session";
    var lastRevision = -1;
    var eventSource = null;
    var pollTimer = null;
    var refreshTimer = null;
    var tokenExpiresAt = Date.now() + cfg.expiresIn * 1000;
    var latestContentBase = null;

    function redirectToSignIn() {{
      if (frame) frame.src = "about:blank";
      var current = window.location.pathname + window.location.search;
      window.location.replace("/?next=" + encodeURIComponent(current));
    }}

    function postToFrame(payload) {{
      if (!frame || !frame.contentWindow) return;
      frame.contentWindow.postMessage(payload, "*");
    }}

    function emitStateSnapshot(snapshot, force) {{
      if (!snapshot || typeof snapshot !== "object") return;
      var rev = typeof snapshot.revision === "number" ? snapshot.revision : 0;
      if (!force && rev === lastRevision) return;
      lastRevision = rev;
      postToFrame({{
        channel: cfg.channel,
        kind: "event",
        event: "state",
        values: snapshot.values || {{}},
        revision: rev,
        updated_at: snapshot.updated_at || null
      }});
    }}

    async function apiFetch(url, options) {{
      var res = await fetch(url, Object.assign({{ credentials: "same-origin" }}, options || {{}}));
      if (res.status === 401) {{
        redirectToSignIn();
        throw new Error("Sign in required.");
      }}
      return res;
    }}

    async function fetchSnapshot() {{
      var res = await apiFetch(stateBase, {{ method: "GET" }});
      if (!res.ok) throw new Error("Could not load site state.");
      var snap = await res.json();
      emitStateSnapshot(snap);
      return snap;
    }}

    function startPolling() {{
      if (pollTimer !== null) return;
      pollTimer = setInterval(function() {{
        fetchSnapshot().catch(function() {{}});
      }}, 5000);
    }}

    function stopPolling() {{
      if (pollTimer !== null) {{
        clearInterval(pollTimer);
        pollTimer = null;
      }}
    }}

    function connectEvents() {{
      if (typeof EventSource !== "function") {{
        startPolling();
        return;
      }}
      if (eventSource) {{
        eventSource.close();
        eventSource = null;
      }}
      var url = stateBase + "/events" + (lastRevision >= 0 ? ("?since_revision=" + lastRevision) : "");
      var es = new EventSource(url, {{ withCredentials: true }});
      eventSource = es;
      es.addEventListener("state", function(ev) {{
        stopPolling();
        try {{
          emitStateSnapshot(JSON.parse(ev.data));
        }} catch (_err) {{}}
      }});
      es.onerror = function() {{
        startPolling();
      }};
    }}

    async function refreshSessionToken(reloadIfExpired) {{
      var expired = Date.now() >= tokenExpiresAt - 5000;
      try {{
        var res = await apiFetch(sessionUrl, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: "{{}}"
        }});
        if (!res.ok) return;
        var data = await res.json();
        var nextExpiresIn = typeof data.expires_in === "number" ? data.expires_in : cfg.expiresIn;
        tokenExpiresAt = Date.now() + nextExpiresIn * 1000;
        if (typeof data.content_url === "string" && data.content_url) {{
          latestContentBase = data.content_url;
          if (reloadIfExpired && expired && frame) {{
            var nextSrc = latestContentBase + (cfg.subpath || "");
            if (cfg.query) nextSrc += "?" + cfg.query;
            frame.src = nextSrc;
          }}
        }}
        scheduleTokenRefresh(nextExpiresIn);
      }} catch (_err) {{
        scheduleTokenRefresh(60);
      }}
    }}

    function scheduleTokenRefresh(expiresInSec) {{
      if (refreshTimer !== null) clearTimeout(refreshTimer);
      var delayMs = Math.max(30, Math.floor(expiresInSec * 0.75)) * 1000;
      refreshTimer = setTimeout(function() {{
        refreshSessionToken(false);
      }}, delayMs);
    }}

    document.addEventListener("visibilitychange", function() {{
      if (document.visibilityState === "visible" && Date.now() >= tokenExpiresAt - 60000) {{
        refreshSessionToken(true);
      }}
    }});

    window.addEventListener("message", async function(event) {{
      if (!frame || event.source !== frame.contentWindow) return;
      var msg = event.data;
      if (!msg || typeof msg !== "object" || msg.channel !== cfg.channel || msg.kind !== "request") return;
      var id = msg.id;
      if (typeof id !== "string" || !id) return;

      try {{
        if (msg.op === "get") {{
          if (typeof msg.key !== "string" || !msg.key) throw new Error("Invalid key.");
          var res = await apiFetch(stateBase + "/" + encodeURIComponent(msg.key), {{ method: "GET" }});
          if (res.status === 404) {{
            postToFrame({{ channel: cfg.channel, kind: "response", id: id, ok: true, result: null }});
            return;
          }}
          if (!res.ok) throw new Error("Failed to read state key.");
          var entry = await res.json();
          postToFrame({{ channel: cfg.channel, kind: "response", id: id, ok: true, result: entry.value, revision: entry.revision }});
          return;
        }}
        if (msg.op === "getAll") {{
          var snap = await fetchSnapshot();
          postToFrame({{ channel: cfg.channel, kind: "response", id: id, ok: true, result: snap.values || {{}}, revision: snap.revision }});
          return;
        }}
        if (msg.op === "set") {{
          if (typeof msg.key !== "string" || !msg.key) throw new Error("Invalid key.");
          var putRes = await apiFetch(stateBase + "/" + encodeURIComponent(msg.key), {{
            method: "PUT",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ value: msg.value }})
          }});
          if (!putRes.ok) throw new Error("Failed to save state key.");
          var saved = await putRes.json();
          postToFrame({{ channel: cfg.channel, kind: "response", id: id, ok: true, result: saved.value, revision: saved.revision }});
          fetchSnapshot().catch(function() {{}});
          return;
        }}
        if (msg.op === "patch") {{
          if (!msg.partial || typeof msg.partial !== "object" || Array.isArray(msg.partial)) {{
            throw new Error("Invalid patch payload.");
          }}
          var patchRes = await apiFetch(stateBase, {{
            method: "PATCH",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ values: msg.partial }})
          }});
          if (!patchRes.ok) throw new Error("Failed to update site state.");
          var patched = await patchRes.json();
          emitStateSnapshot(patched);
          postToFrame({{ channel: cfg.channel, kind: "response", id: id, ok: true, result: patched.values || {{}}, revision: patched.revision }});
          return;
        }}
        if (msg.op === "delete") {{
          if (typeof msg.key !== "string" || !msg.key) throw new Error("Invalid key.");
          var delRes = await apiFetch(stateBase + "/" + encodeURIComponent(msg.key), {{ method: "DELETE" }});
          if (!delRes.ok) throw new Error("Failed to delete state key.");
          var deleted = await delRes.json();
          postToFrame({{ channel: cfg.channel, kind: "response", id: id, ok: true, result: Boolean(deleted.deleted), revision: deleted.revision }});
          fetchSnapshot().catch(function() {{}});
          return;
        }}
        if (msg.op === "subscribe") {{
          var current = await fetchSnapshot();
          emitStateSnapshot(current, true);
          if (!eventSource) connectEvents();
          postToFrame({{ channel: cfg.channel, kind: "response", id: id, ok: true, result: current.values || {{}}, revision: current.revision }});
          return;
        }}
        throw new Error("Unsupported site state operation.");
      }} catch (err) {{
        postToFrame({{
          channel: cfg.channel,
          kind: "response",
          id: id,
          ok: false,
          error: err && err.message ? String(err.message) : "Site state request failed."
        }});
      }}
    }});

    connectEvents();
    scheduleTokenRefresh(cfg.expiresIn);
  }})();
  </script>
</body>
</html>"""


def render_site_not_found_html(slug: str) -> str:
    safe_slug = html.escape(slug)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Site not found</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #111116;
      --card: #18181f;
      --border: #2c2c38;
      --text: #f3f3f7;
      --muted: #a1a1b3;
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
      max-width: 440px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 28px;
    }}
    h1 {{ margin: 0 0 10px; font-size: 20px; }}
    p {{ margin: 0; color: var(--muted); line-height: 1.55; font-size: 14px; }}
  </style>
</head>
<body>
  <main class="card">
    <h1>Site not found</h1>
    <p>There is no Kadan site named <strong>{safe_slug}</strong>. Open Kadan to see your available sites.</p>
  </main>
</body>
</html>"""

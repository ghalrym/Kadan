"""Unit tests for Combined API OwnerAuthMiddleware."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from uuid import uuid4

import pytest
from combined.mounting import create_app
from combined.owner_auth import (
    LOCAL_AUTH_TOKEN_ENV,
    LOCAL_AUTH_TOKEN_HEADER,
    OWNER_SESSION_COOKIE,
    PUBLIC_FUNNEL_HEADER,
    is_public_funnel_scope,
    is_trusted_local_scope,
)
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


@dataclass
class _StatusRecord:
    configured: bool
    password_updated_at: str | None = None


@dataclass
class _SessionRecord:
    id: str
    label: str = "Remote browser"


class _FakeRepo:
    def __init__(self, *, configured: bool = False):
        self.configured = configured
        self.password_updated_at = "2026-11-28T00:00:00+00:00" if configured else None
        self.sessions: dict[str, _SessionRecord] = {}

    def add_session(self, raw_token: str, label: str = "Chrome on Linux") -> str:
        sid = str(uuid4())
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        self.sessions[token_hash] = _SessionRecord(id=sid, label=label)
        return sid

    def get_owner_auth_status(self) -> _StatusRecord:
        return _StatusRecord(
            configured=self.configured,
            password_updated_at=self.password_updated_at,
        )

    def resolve_owner_session(
        self,
        token_hash: str,
        *,
        touch: bool = True,
        extend_ttl_seconds: int | None = None,
    ) -> _SessionRecord | None:
        _ = (touch, extend_ttl_seconds)
        return self.sessions.get(token_hash)


def _build_combined(repo: _FakeRepo):
    tsuchi = FastAPI()
    tsuchi.state.repository = repo

    @tsuchi.get("/api/health")
    def tsuchi_health():
        return {"status": "ok"}

    @tsuchi.get("/api/agents")
    def tsuchi_agents():
        return [{"key": "kadan"}]

    hikari = FastAPI()

    @hikari.get("/health")
    def hikari_health():
        return {"status": "ok"}

    @hikari.get("/v1/models")
    def hikari_models():
        return {"data": []}

    @hikari.websocket("/v1/workers")
    async def hikari_workers(ws: WebSocket):
        await ws.accept()
        await ws.send_json({"worker": "connected"})
        await ws.close()

    kadan = FastAPI()

    @kadan.get("/api/health")
    def kadan_health():
        return {"status": "ok"}

    @kadan.get("/api/auth/status")
    def auth_status(request: Request):
        return request.scope.get("state", {}).get("owner_auth", {})

    @kadan.post("/api/auth/login")
    def auth_login():
        return {"ok": True}

    @kadan.post("/api/auth/login-form")
    def auth_login_form():
        return {"ok": True}

    @kadan.get("/api/agents")
    def kadan_agents(request: Request):
        return {"agents": [], "auth": request.scope.get("state", {}).get("owner_auth")}

    @kadan.post("/api/agents")
    def kadan_create_agent():
        return {"created": True}

    @kadan.get("/api/work/machines")
    @kadan.get("/api/work/projects")
    @kadan.get("/api/work/threads")
    @kadan.get("/api/work/machines/{machine_id}/filesystem/browse")
    def work():
        return {"work": True}

    @kadan.post("/mcp/group-chat")
    def mcp_group_chat():
        return {"jsonrpc": "2.0", "result": {}}

    @kadan.post("/api/mcp/events/{subscription_id}")
    def mcp_event_webhook(subscription_id: str):
        return {"ok": True, "subscription_id": subscription_id}

    @kadan.get("/.well-known/oauth-protected-resource/{resource_path:path}")
    def prm(resource_path: str):
        return {"resource_path": resource_path}

    @kadan.get("/.well-known/oauth-authorization-server")
    @kadan.get("/.well-known/oauth-authorization-server/{issuer_path:path}")
    def asm(issuer_path: str = ""):
        return {"issuer_path": issuer_path}

    @kadan.post("/api/group-chat/oauth/register")
    def oauth_register():
        return {"client_id": "kdn_gcl_1"}

    @kadan.post("/api/group-chat/oauth/token")
    def oauth_token():
        return {"access_token": "kdn_gco_1"}

    @kadan.get("/api/group-chat/oauth/authorize")
    @kadan.post("/api/group-chat/oauth/authorize")
    def oauth_authorize(request: Request):
        return {
            "delegated": True,
            "auth": request.scope.get("state", {}).get("owner_auth"),
        }

    @kadan.websocket("/api/agents/kadan/calls")
    async def agent_call_ws(ws: WebSocket):
        await ws.accept()
        await ws.send_json({"call": "ok"})
        await ws.close()

    return create_app({"tsuchi": tsuchi, "hikari": hikari, "kadan": kadan})


def test_local_vs_remote_classification():
    assert is_trusted_local_scope(
        {"client": ("127.0.0.1", 12345), "headers": [(b"host", b"127.0.0.1:8000")]}
    ) == (True, "loopback")
    assert is_trusted_local_scope(
        {"client": ("::1", 12345), "headers": [(b"host", b"localhost:8000")]}
    ) == (True, "loopback")
    # Forwarding headers force remote classification even from 127.0.0.1 (Tailscale Funnel / reverse proxy).
    assert is_trusted_local_scope(
        {
            "client": ("127.0.0.1", 12345),
            "headers": [
                (b"host", b"127.0.0.1:8000"),
                (b"x-forwarded-for", b"203.0.113.5"),
            ],
        }
    ) == (False, None)
    # Non-loopback Host header forces remote classification.
    assert is_trusted_local_scope(
        {"client": ("127.0.0.1", 12345), "headers": [(b"host", b"kadan.tail.ts.net")]}
    ) == (False, None)
    # LAN IP is remote.
    assert is_trusted_local_scope(
        {
            "client": ("192.168.1.44", 12345),
            "headers": [(b"host", b"192.168.1.10:8000")],
        }
    ) == (False, None)
    # Valid local auth token is trusted local even with extra headers.
    assert is_trusted_local_scope(
        {
            "client": ("127.0.0.1", 12345),
            "headers": [
                (b"host", b"kadan.local:8000"),
                (LOCAL_AUTH_TOKEN_HEADER.encode(), b"secret-token"),
            ],
        },
        local_auth_token="secret-token",
    ) == (True, "local_token")


def test_remote_unconfigured_blocks_all_services_but_allows_exempt_paths():
    repo = _FakeRepo(configured=False)
    app = _build_combined(repo)
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-Proto": "https"}

    with TestClient(app) as client:
        # Local loopback works seamlessly without credentials.
        assert client.get("/kadan/api/agents").status_code == 200
        assert client.get("/tsuchi/api/agents").status_code == 200
        assert client.get("/hikari/v1/models").status_code == 200

        # Remote unconfigured gets 401 auth_not_configured across all 3 services.
        for path in ("/kadan/api/agents", "/tsuchi/api/agents", "/hikari/v1/models"):
            res = client.get(path, headers=remote)
            assert res.status_code == 401
            assert res.json()["code"] == "auth_not_configured"

        # Exempt health, auth, MCP, and OAuth discovery/register/token endpoints stay accessible.
        assert client.get("/kadan/api/health", headers=remote).status_code == 200
        assert client.get("/tsuchi/api/health", headers=remote).status_code == 200
        assert client.get("/hikari/health", headers=remote).status_code == 200
        assert client.post("/kadan/api/auth/login", headers=remote).status_code == 200
        assert client.post("/kadan/mcp/group-chat", headers=remote).status_code == 200
        assert (
            client.get(
                "/.well-known/oauth-protected-resource/kadan/mcp/group-chat",
                headers=remote,
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/kadan/api/group-chat/oauth/register", headers=remote
            ).status_code
            == 200
        )
        assert (
            client.post("/kadan/api/group-chat/oauth/token", headers=remote).status_code
            == 200
        )

        # Auth status reports unconfigured + unauthenticated.
        st = client.get("/kadan/api/auth/status", headers=remote)
        assert st.status_code == 200
        assert st.json()["authenticated"] is False
        assert st.json()["configured"] is False

        # OAuth authorize delegates to Kadan route with unauthenticated owner_auth context.
        authz = client.get("/kadan/api/group-chat/oauth/authorize", headers=remote)
        assert authz.status_code == 200
        assert authz.json()["auth"]["authenticated"] is False


def test_remote_cookie_bearer_csrf_and_local_token(monkeypatch):
    monkeypatch.setenv(LOCAL_AUTH_TOKEN_ENV, "desktop-secret-123")
    repo = _FakeRepo(configured=True)
    raw_token = "kdn_own_valid_remote_session_token"
    sid = repo.add_session(raw_token)
    app = _build_combined(repo)
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-Proto": "https"}

    with TestClient(app) as client:
        # Missing token -> 401 auth_required.
        unauth = client.get("/kadan/api/agents", headers=remote)
        assert unauth.status_code == 401
        assert unauth.json()["code"] == "auth_required"

        # Valid cookie authenticates across all services.
        cookie_headers = {**remote, "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}"}
        res = client.get("/kadan/api/agents", headers=cookie_headers)
        assert res.status_code == 200
        assert res.json()["auth"]["authenticated"] is True
        assert res.json()["auth"]["session_id"] == sid
        assert (
            client.get("/tsuchi/api/agents", headers=cookie_headers).status_code == 200
        )
        assert (
            client.get("/hikari/v1/models", headers=cookie_headers).status_code == 200
        )

        # Valid Bearer kdn_own_ token authenticates too.
        bearer_headers = {**remote, "Authorization": f"Bearer {raw_token}"}
        assert (
            client.post("/kadan/api/agents", headers=bearer_headers).status_code == 200
        )

        # Cookie POST with mismatched Origin is blocked by CSRF protection.
        bad_origin = client.post(
            "/kadan/api/agents",
            headers={**cookie_headers, "Origin": "https://evil.example"},
        )
        assert bad_origin.status_code == 403
        assert bad_origin.json()["code"] == "csrf_origin_mismatch"

        # Cookie POST with Sec-Fetch-Site: cross-site is blocked.
        cross_site = client.post(
            "/kadan/api/agents",
            headers={**cookie_headers, "Sec-Fetch-Site": "cross-site"},
        )
        assert cross_site.status_code == 403
        assert cross_site.json()["code"] == "csrf_cross_site"

        # Cookie POST with matching Origin succeeds.
        good_origin = client.post(
            "/kadan/api/agents",
            headers={**cookie_headers, "Origin": "https://kadan.tail.ts.net"},
        )
        assert good_origin.status_code == 200

        # Local auth token bypasses remote check (for desktop host supervisor).
        local_tok = client.get(
            "/kadan/api/agents",
            headers={**remote, LOCAL_AUTH_TOKEN_HEADER: "desktop-secret-123"},
        )
        assert local_tok.status_code == 200
        assert local_tok.json()["auth"]["is_local"] is True


def test_websocket_auth_and_hikari_workers_exemption():
    repo = _FakeRepo(configured=True)
    raw_token = "kdn_own_ws_token"
    repo.add_session(raw_token)
    app = _build_combined(repo)
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-Proto": "https"}

    with TestClient(app) as client:
        # Unauthenticated remote WebSocket to Kadan call endpoint is rejected.
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect("/kadan/api/agents/kadan/calls", headers=remote),
        ):
            pass

        # Authenticated remote WebSocket with matching origin succeeds.
        with client.websocket_connect(
            "/kadan/api/agents/kadan/calls",
            headers={
                **remote,
                "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
                "Origin": "https://kadan.tail.ts.net",
            },
        ) as ws:
            assert ws.receive_json() == {"call": "ok"}

        # Cross-origin cookie WebSocket is rejected.
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/kadan/api/agents/kadan/calls",
                headers={
                    **remote,
                    "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
                    "Origin": "https://evil.example",
                },
            ),
        ):
            pass

        # /hikari/v1/workers stays reachable for worker token auth.
        with client.websocket_connect("/hikari/v1/workers", headers=remote) as ws:
            assert ws.receive_json() == {"worker": "connected"}


def test_tailscale_funnel_isolates_public_surface_and_blocks_non_mcp_routes(
    tmp_path, monkeypatch
):
    (tmp_path / "index.html").write_text("<html>kadan-spa</html>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log('hi')", encoding="utf-8")
    monkeypatch.setenv("KADAN_FRONTEND_DIR", str(tmp_path))
    monkeypatch.setenv(LOCAL_AUTH_TOKEN_ENV, "desktop-secret-123")

    # Funnel header is always detected as public and never trusted local, even with local token.
    funnel_scope = {
        "client": ("127.0.0.1", 12345),
        "headers": [
            (b"host", b"127.0.0.1:8000"),
            (PUBLIC_FUNNEL_HEADER.encode(), b"?1"),
            (LOCAL_AUTH_TOKEN_HEADER.encode(), b"desktop-secret-123"),
        ],
    }
    assert is_public_funnel_scope(funnel_scope) is True
    assert is_trusted_local_scope(
        funnel_scope, local_auth_token="desktop-secret-123"
    ) == (False, None)

    repo = _FakeRepo(configured=True)
    raw_token = "kdn_own_valid_funnel_session"
    sid = repo.add_session(raw_token)
    app = _build_combined(repo)

    funnel = {
        "Host": "kadan.tail.ts.net",
        "X-Forwarded-Proto": "https",
        "Tailscale-Funnel-Request": "?1",
    }
    funnel_authed = {
        **funnel,
        "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
        "Origin": "https://kadan.tail.ts.net",
        LOCAL_AUTH_TOKEN_HEADER: "desktop-secret-123",
    }

    with TestClient(app) as client:
        # Allowed public MCP + OAuth + discovery + login-form endpoints work over Funnel.
        assert (
            client.get(
                "/.well-known/oauth-protected-resource/kadan/mcp/group-chat",
                headers=funnel,
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/.well-known/oauth-authorization-server/kadan/api/group-chat/oauth",
                headers=funnel,
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/kadan/.well-known/oauth-protected-resource/kadan/mcp/group-chat",
                headers=funnel,
            ).status_code
            == 200
        )
        assert client.post("/kadan/mcp/group-chat", headers=funnel).status_code == 200
        assert (
            client.post(
                "/kadan/api/group-chat/oauth/register", headers=funnel
            ).status_code
            == 200
        )
        assert (
            client.post("/kadan/api/group-chat/oauth/token", headers=funnel).status_code
            == 200
        )
        assert (
            client.post("/kadan/api/auth/login-form", headers=funnel).status_code == 200
        )

        # OAuth authorize delegates cleanly and sees owner session over Funnel.
        authz_unauth = client.get(
            "/kadan/api/group-chat/oauth/authorize", headers=funnel
        )
        assert authz_unauth.status_code == 200
        assert authz_unauth.json()["auth"]["authenticated"] is False

        authz_authed = client.get(
            "/kadan/api/group-chat/oauth/authorize", headers=funnel_authed
        )
        assert authz_authed.status_code == 200
        assert authz_authed.json()["auth"]["authenticated"] is True
        assert authz_authed.json()["auth"]["session_id"] == sid
        assert authz_authed.json()["auth"]["is_local"] is False

        # Non-MCP / non-OAuth routes are strictly refused on Funnel EVEN WITH owner cookie or local token!
        blocked_gets = (
            "/",
            "/server",
            "/group-chat",
            "/assets/app.js",
            "/kadan/api/health",
            "/tsuchi/api/health",
            "/hikari/health",
            "/kadan/api/auth/status",
            "/kadan/api/agents",
            "/tsuchi/api/agents",
            "/hikari/v1/models",
            "/kadan/api/group-chat/oauth/register",
            "/kadan/api/auth/login-form",
        )
        for path in blocked_gets:
            res = client.get(path, headers=funnel_authed)
            assert res.status_code == 404, (
                f"Expected 404 for GET {path} on Funnel, got {res.status_code}"
            )
            assert res.headers.get("cache-control") == "no-store"

        for path in (
            "/kadan/api/auth/login",
            "/kadan/api/agents",
            "/.well-known/oauth-authorization-server",
        ):
            res = client.post(path, headers=funnel_authed)
            assert res.status_code == 404, (
                f"Expected 404 for POST {path} on Funnel, got {res.status_code}"
            )

        work_paths = (
            "/kadan/api/work/machines",
            "/kadan/api/work/projects",
            "/kadan/api/work/threads",
            f"/kadan/api/work/machines/{uuid4()}/filesystem/browse",
        )
        for credentials in (
            {"Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}"},
            {"Authorization": f"Bearer {raw_token}"},
            {"Authorization": "Bearer kdn_gco_external_agent"},
        ):
            headers = {**funnel, **credentials}
            assert (
                client.post("/kadan/mcp/group-chat", headers=headers).status_code == 200
            )
            for path in work_paths:
                res = client.get(path, headers=headers)
                assert res.status_code == 404, path
                assert res.headers["cache-control"] == "no-store"

        # ALL WebSockets (including /hikari/v1/workers!) are refused on Funnel.
        for ws_path in ("/hikari/v1/workers", "/kadan/api/agents/kadan/calls"):
            with (
                pytest.raises(WebSocketDisconnect),
                client.websocket_connect(ws_path, headers=funnel_authed),
            ):
                pass

        # Tailnet (without Tailscale-Funnel-Request) still serves SPA and owner-authed APIs normally.
        tailnet_authed = {
            "Host": "kadan.tail.ts.net",
            "X-Forwarded-Proto": "https",
            "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
        }
        for path in work_paths:
            assert client.get(path, headers=tailnet_authed).json() == {"work": True}
        assert client.get("/", headers=tailnet_authed).status_code == 200
        assert (
            client.get("/kadan/api/agents", headers=tailnet_authed).status_code == 200
        )
        with client.websocket_connect(
            "/hikari/v1/workers", headers=tailnet_authed
        ) as ws:
            assert ws.receive_json() == {"worker": "connected"}


def test_path_normalization_blocks_double_slash_and_traversal_bypasses():
    import asyncio

    repo = _FakeRepo(configured=True)
    app = _build_combined(repo)
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-Proto": "https"}
    funnel = {**remote, "Tailscale-Funnel-Request": "?1"}

    async def _raw_status(path: str, headers: dict[str, str]) -> int:
        status = 0
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("latin1"),
            "query_string": b"",
            "headers": [
                (k.lower().encode("latin1"), v.encode("latin1"))
                for k, v in headers.items()
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]

        await app(scope, receive, send)
        return status

    # Raw wire double-slash cannot bypass protected service path matching or Funnel isolation.
    assert asyncio.run(_raw_status("//kadan/api/agents", remote)) == 401
    assert asyncio.run(_raw_status("//tsuchi/api/agents", remote)) == 401
    assert asyncio.run(_raw_status("//kadan/api/agents", funnel)) == 404

    # Dot-dot traversal segments are rejected outright with 400 on both Tailnet and Funnel.
    for bad_path in (
        "/kadan/mcp/group-chat/../api/agents",
        "/.well-known/oauth-protected-resource/../../kadan/api/agents",
    ):
        assert asyncio.run(_raw_status(bad_path, remote)) == 400
        assert asyncio.run(_raw_status(bad_path, funnel)) == 400

    with TestClient(app) as client:
        # Subpaths under /kadan/mcp/group-chat are NOT exempt from owner auth or allowed on Funnel.
        assert (
            client.get("/kadan/mcp/group-chat/extra", headers=remote).status_code == 401
        )
        assert (
            client.get("/kadan/mcp/group-chat/extra", headers=funnel).status_code == 404
        )
        # Guided Tailscale remote-access management routes are never reachable over Funnel.
        for method, path in (
            ("GET", "/kadan/api/remote-access/status"),
            ("POST", "/kadan/api/remote-access/tailscale/login"),
            ("POST", "/kadan/api/remote-access/tailscale/sharing"),
        ):
            assert client.request(method, path, headers=funnel).status_code == 404
            assert client.request(method, path, headers=remote).status_code == 401

        # Signed MCP Events webhook route allows POST with a strict UUID segment only.
        valid_sub = "12345678-1234-4234-8234-1234567890ab"
        assert (
            client.post(
                f"/kadan/api/mcp/events/{valid_sub}", headers=funnel
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/kadan/api/mcp/events/{valid_sub}", headers=remote
            ).status_code
            == 200
        )
        assert (
            client.get(f"/kadan/api/mcp/events/{valid_sub}", headers=funnel).status_code
            == 404
        )
        assert (
            client.post("/kadan/api/mcp/events/not-a-uuid", headers=funnel).status_code
            == 404
        )
        assert (
            client.post("/kadan/api/mcp/events/not-a-uuid", headers=remote).status_code
            == 401
        )
        # Mobile login and QR pairing redeem stay reachable on Tailnet/LAN, blocked on Funnel.
        for path in ("/kadan/api/auth/mobile-login", "/kadan/api/auth/pair/redeem"):
            assert client.post(path, headers=funnel).status_code == 404
            assert client.post(path, headers=remote).status_code != 401

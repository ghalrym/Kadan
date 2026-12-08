"""Unit tests for Combined API OwnerAuthMiddleware."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from urllib.parse import quote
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
    validate_sites_next_path,
)
from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.responses import RedirectResponse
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

    @kadan.post("/api/auth/mobile-login")
    def auth_mobile_login():
        return {"ok": True}

    @kadan.post("/api/auth/pair/redeem")
    def auth_pair_redeem():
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

    @kadan.api_route("/sites/{slug}", methods=["GET", "HEAD"])
    @kadan.api_route("/sites/{slug}/{rest:path}", methods=["GET", "HEAD"])
    def site_shell(slug: str, request: Request, rest: str = ""):
        auth = request.scope.get("state", {}).get("owner_auth")
        forced_redirect = request.query_params.get("_test_redirect")
        if forced_redirect is not None:
            response = RedirectResponse(url=forced_redirect, status_code=303)
            if request.query_params.get("_test_dup_location") == "1":
                response.headers.append("Location", f"/sites/{slug}/")
            return response
        if request.query_params.get("_test_not_modified") == "1":
            return Response(status_code=304)
        if request.query_params.get("_test_signin_redirect") == "1" and not (
            auth and auth.get("authenticated")
        ):
            target = request.url.path
            if request.url.query:
                target = f"{target}?{request.url.query}"
            return RedirectResponse(
                url=f"/?next={quote(target, safe='')}", status_code=303
            )
        return {
            "slug": slug,
            "rest": rest,
            "root_path": request.scope.get("root_path"),
            "auth": auth,
        }

    @kadan.post("/sites/{slug}")
    def site_shell_post(slug: str):
        return {"posted": slug}

    @kadan.get("/api/sites")
    @kadan.post("/api/sites")
    def sites_collection():
        return {"sites": []}

    @kadan.get("/api/sites/{site_id}/state")
    @kadan.post("/api/sites/{site_id}/state")
    def site_state(site_id: str):
        return {"site_id": site_id, "state": {}}

    @kadan.post("/api/sites/{site_id}/session")
    def site_session(site_id: str):
        return {"site_id": site_id, "token": "kdn_site_issued_token"}

    @kadan.api_route(
        "/api/sites/content/{site_token}/{asset_path:path}",
        methods=["GET", "HEAD", "POST", "DELETE"],
    )
    def site_content(site_token: str, asset_path: str):
        return {"site_token": site_token, "asset_path": asset_path}

    @kadan.get("/api/sites/content")
    @kadan.get("/api/sites/content/{site_token}")
    def site_content_bare(site_token: str = ""):
        return {"site_token": site_token}

    @kadan.websocket("/sites/{slug}/ws")
    async def site_shell_ws(ws: WebSocket, slug: str):
        await ws.accept()
        await ws.send_json({"slug": slug})
        await ws.close()

    @kadan.websocket("/api/sites/{site_id}/state/ws")
    async def site_state_ws(ws: WebSocket, site_id: str):
        await ws.accept()
        await ws.send_json({"site_id": site_id})
        await ws.close()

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
            funnel_res = client.post(path, headers=funnel)
            assert funnel_res.status_code == 404
            assert funnel_res.headers.get("cache-control") == "no-store"
            assert client.post(path, headers=remote).status_code == 200


async def _raw_asgi_response(
    app,
    path: str,
    headers: dict[str, str],
    *,
    method: str = "GET",
    raw_path: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    status = 0
    response_headers: dict[str, str] = {}
    body_chunks: list[bytes] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": raw_path if raw_path is not None else path.encode("latin1"),
        "query_string": b"",
        "headers": [
            (k.lower().encode("latin1"), v.encode("latin1")) for k, v in headers.items()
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
            for raw_k, raw_v in message.get("headers") or ():
                response_headers[raw_k.decode("latin1").lower()] = raw_v.decode(
                    "latin1"
                )
        elif message["type"] == "http.response.body":
            body_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status, response_headers, b"".join(body_chunks)


def test_sites_trusted_local_and_tailnet_auth_flows(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<html>kadan-spa</html>", encoding="utf-8")
    monkeypatch.setenv("KADAN_FRONTEND_DIR", str(tmp_path))
    monkeypatch.setenv(LOCAL_AUTH_TOKEN_ENV, "desktop-secret-123")

    repo = _FakeRepo(configured=True)
    raw_token = "kdn_own_sites_tailnet_session"
    sid = repo.add_session(raw_token)
    app = _build_combined(repo)
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-Proto": "https"}
    cookie_headers = {**remote, "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}"}
    bearer_headers = {**remote, "Authorization": f"Bearer {raw_token}"}
    local_token_headers = {**remote, LOCAL_AUTH_TOKEN_HEADER: "desktop-secret-123"}

    with TestClient(app) as client:
        # Trusted local loopback reaches /sites/* and /kadan/api/sites/* with local auth.
        local_site = client.get("/sites/groceries/items")
        assert local_site.status_code == 200
        assert local_site.json()["slug"] == "groceries"
        assert local_site.json()["rest"] == "items"
        assert local_site.json()["root_path"] == "/kadan"
        assert local_site.json()["auth"]["authenticated"] is True
        assert local_site.json()["auth"]["is_local"] is True
        assert client.get("/kadan/api/sites").status_code == 200
        assert client.get("/kadan/api/sites/site-1/state").status_code == 200

        # Trusted local token also authenticates /sites/* cleanly.
        tok_site = client.get("/sites/groceries/", headers=local_token_headers)
        assert tok_site.status_code == 200
        assert tok_site.json()["auth"]["authenticated"] is True
        assert tok_site.json()["auth"]["is_local"] is True

        # Tailnet authenticated (cookie & Bearer) reaches /sites/* and /kadan/api/sites/*.
        authed_site = client.get("/sites/groceries/weekly", headers=cookie_headers)
        assert authed_site.status_code == 200
        assert authed_site.json()["slug"] == "groceries"
        assert authed_site.json()["rest"] == "weekly"
        assert authed_site.json()["auth"]["authenticated"] is True
        assert authed_site.json()["auth"]["is_local"] is False
        assert authed_site.json()["auth"]["session_id"] == sid
        assert client.get("/kadan/api/sites", headers=cookie_headers).status_code == 200
        assert (
            client.post(
                "/kadan/api/sites/site-1/state",
                headers={**cookie_headers, "Origin": "https://kadan.tail.ts.net"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/kadan/api/sites/site-1/state", headers=bearer_headers
            ).status_code
            == 200
        )

        # Cookie CSRF still blocks cross-site state changes on /kadan/api/sites/* and /sites/*.
        bad_state = client.post(
            "/kadan/api/sites/site-1/state",
            headers={**cookie_headers, "Origin": "https://evil.example"},
        )
        assert bad_state.status_code == 403
        assert bad_state.json()["code"] == "csrf_origin_mismatch"
        bad_site_post = client.post(
            "/sites/groceries",
            headers={**cookie_headers, "Sec-Fetch-Site": "cross-site"},
        )
        assert bad_site_post.status_code == 403
        assert bad_site_post.json()["code"] == "csrf_cross_site"

        # Tailnet unauthenticated GET/HEAD /sites/* delegates to Kadan (not raw JSON 401).
        unauth_site = client.get("/sites/groceries/weekly", headers=remote)
        assert unauth_site.status_code == 200
        assert unauth_site.json()["auth"] == {
            "authenticated": False,
            "is_local": False,
            "configured": True,
            "session_id": None,
            "auth_method": None,
            "password_updated_at": None,
        }
        assert client.head("/sites/groceries/", headers=remote).status_code == 200

        # Friendly Tailnet browser sign-in redirect returning strictly to /sites/{slug}/...
        signin_redir = client.get(
            "/sites/groceries/weekly?_test_signin_redirect=1",
            headers=remote,
            follow_redirects=False,
        )
        assert signin_redir.status_code == 303
        assert (
            signin_redir.headers["location"]
            == "/?next=%2Fsites%2Fgroceries%2Fweekly%3F_test_signin_redirect%3D1"
        )

        # Unauthenticated non-GET/HEAD on /sites/*, /kadan/sites/*, and /kadan/api/sites/* stay 401.
        assert client.post("/sites/groceries", headers=remote).status_code == 401
        assert client.get("/kadan/sites/groceries", headers=remote).status_code == 401
        for api_path in (
            "/kadan/api/sites",
            "/kadan/api/sites/site-1/state",
            "/kadan/api/sites/site-1/session",
        ):
            res = client.get(api_path, headers=remote)
            assert res.status_code == 401, api_path
            assert res.json()["code"] == "auth_required"

        # Unauthenticated remote WebSockets to /sites/* and /kadan/api/sites/* are rejected.
        for ws_path in ("/sites/groceries/ws", "/kadan/api/sites/site-1/state/ws"):
            with (
                pytest.raises(WebSocketDisconnect),
                client.websocket_connect(ws_path, headers=remote),
            ):
                pass

    # Unconfigured remote owner password still delegates GET /sites/* so Kadan can render
    # friendly setup guidance instead of a raw JSON 401.
    unconfigured_app = _build_combined(_FakeRepo(configured=False))
    with TestClient(unconfigured_app) as client:
        unconf_site = client.get("/sites/groceries/", headers=remote)
        assert unconf_site.status_code == 200
        assert unconf_site.json()["auth"]["authenticated"] is False
        assert unconf_site.json()["auth"]["configured"] is False
        unconf_api = client.get("/kadan/api/sites", headers=remote)
        assert unconf_api.status_code == 401
        assert unconf_api.json()["code"] == "auth_not_configured"


def test_sites_opaque_origin_content_passthrough(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<html>kadan-spa</html>", encoding="utf-8")
    monkeypatch.setenv("KADAN_FRONTEND_DIR", str(tmp_path))

    repo = _FakeRepo(configured=True)
    app = _build_combined(repo)
    # Sandboxed opaque-origin iframe omits SameSite=Lax cookies and sends Origin: null.
    iframe_headers = {
        "Host": "kadan.tail.ts.net",
        "X-Forwarded-Proto": "https",
        "Origin": "null",
        "Sec-Fetch-Site": "cross-site",
    }

    with TestClient(app) as client:
        for asset_path in (
            "groceries/index.html",
            "groceries/",
            "groceries/assets/app.js",
            "groceries/sub/page.html",
        ):
            res = client.get(
                f"/kadan/api/sites/content/kdn_site_cap_123/{asset_path}",
                headers=iframe_headers,
            )
            assert res.status_code == 200, asset_path
            assert res.json() == {
                "site_token": "kdn_site_cap_123",
                "asset_path": asset_path,
            }

        assert (
            client.head(
                "/kadan/api/sites/content/kdn_site_cap_123/groceries/assets/app.js",
                headers=iframe_headers,
            ).status_code
            == 200
        )

        # Bare content prefix or token-only path without asset path requires owner auth.
        for bare_path in (
            "/kadan/api/sites/content",
            "/kadan/api/sites/content/kdn_site_cap_123",
            "/kadan/api/sites/content/kdn_site_cap_123/",
        ):
            res = client.get(bare_path, headers=iframe_headers)
            assert res.status_code == 401, bare_path

        # State-changing methods on content paths are NEVER exempt from owner auth.
        for method in ("POST", "DELETE"):
            res = client.request(
                method,
                "/kadan/api/sites/content/kdn_site_cap_123/groceries/index.html",
                headers=iframe_headers,
            )
            assert res.status_code == 401, method


def test_sites_strict_tailscale_funnel_404_isolation(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<html>kadan-spa</html>", encoding="utf-8")
    monkeypatch.setenv("KADAN_FRONTEND_DIR", str(tmp_path))
    monkeypatch.setenv(LOCAL_AUTH_TOKEN_ENV, "desktop-secret-123")

    repo = _FakeRepo(configured=True)
    raw_token = "kdn_own_valid_funnel_sites_token"
    repo.add_session(raw_token)
    app = _build_combined(repo)

    funnel_variants = (
        {
            "Host": "kadan.tail.ts.net",
            "X-Forwarded-Proto": "https",
            "Tailscale-Funnel-Request": "?1",
        },
        {
            "Host": "kadan.tail.ts.net",
            "X-Forwarded-Proto": "https",
            "Tailscale-Funnel-Request": "?1",
            "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
            "Origin": "https://kadan.tail.ts.net",
            LOCAL_AUTH_TOKEN_HEADER: "desktop-secret-123",
        },
        {
            "Host": "kadan.tail.ts.net",
            "X-Forwarded-Proto": "https",
            "Tailscale-Funnel-Request": "?1",
            "Authorization": f"Bearer {raw_token}",
        },
        {
            "Host": "kadan.tail.ts.net",
            "X-Forwarded-Proto": "https",
            "Tailscale-Funnel-Request": "?0, ?1",
            "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
        },
    )

    blocked_requests = (
        ("GET", "/sites"),
        ("GET", "/sites/"),
        ("GET", "/sites/groceries"),
        ("GET", "/sites/groceries/"),
        ("GET", "/sites/groceries/sub/page"),
        ("HEAD", "/sites/groceries/"),
        ("POST", "/sites/groceries"),
        ("GET", "/kadan/sites/groceries"),
        ("GET", "/kadan/api/sites"),
        ("POST", "/kadan/api/sites"),
        ("GET", "/kadan/api/sites/site-1/state"),
        ("POST", "/kadan/api/sites/site-1/state"),
        ("POST", "/kadan/api/sites/site-1/session"),
        ("GET", "/kadan/api/sites/content/kdn_site_valid_tok/groceries/index.html"),
        ("HEAD", "/kadan/api/sites/content/kdn_site_valid_tok/groceries/assets/app.js"),
    )

    with TestClient(app) as client:
        for headers in funnel_variants:
            for method, path in blocked_requests:
                res = client.request(method, path, headers=headers)
                assert res.status_code == 404, (
                    f"Expected 404 on Funnel for {method} {path}, got {res.status_code}"
                )
                assert res.headers.get("cache-control") == "no-store"

        # WebSockets to Sites routes are also refused on Funnel.
        for ws_path in ("/sites/groceries/ws", "/kadan/api/sites/site-1/state/ws"):
            with (
                pytest.raises(WebSocketDisconnect),
                client.websocket_connect(ws_path, headers=funnel_variants[1]),
            ):
                pass

    # Normalized / double-slash / dot-segment variants on Funnel MUST still return 404 no-store.
    funnel_headers = funnel_variants[1]
    for raw_variant in (
        "//sites/groceries",
        "/sites//groceries",
        "/sites/groceries//sub",
        "/sites/./groceries",
        "//kadan/sites/groceries",
        "//kadan/api/sites",
        "/kadan/api/sites//site-1/state",
        "//kadan/api/sites/content/kdn_site_valid_tok/groceries/index.html",
        "/kadan/api/sites/content//kdn_site_valid_tok/groceries/index.html",
        "/kadan/api/sites/content/kdn_site_valid_tok//groceries/index.html",
    ):
        status, resp_headers, _ = asyncio.run(
            _raw_asgi_response(app, raw_variant, funnel_headers)
        )
        assert status == 404, f"Expected 404 on Funnel for {raw_variant}, got {status}"
        assert resp_headers.get("cache-control") == "no-store"


def test_sites_path_traversal_and_double_slash_rejection(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<html>kadan-spa</html>", encoding="utf-8")
    monkeypatch.setenv("KADAN_FRONTEND_DIR", str(tmp_path))

    repo = _FakeRepo(configured=True)
    raw_token = "kdn_own_traversal_test"
    repo.add_session(raw_token)
    app = _build_combined(repo)

    local_headers = {"Host": "127.0.0.1:8000"}
    tailnet_headers = {
        "Host": "kadan.tail.ts.net",
        "X-Forwarded-Proto": "https",
        "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
    }
    funnel_headers = {**tailnet_headers, "Tailscale-Funnel-Request": "?1"}

    # Path traversal, backslash, NUL, and control characters return 400 everywhere.
    unsafe_paths = (
        "/sites/../kadan/api/agents",
        "/sites/groceries/../../kadan/api/agents",
        "/sites/%2e%2e/kadan/api/agents",
        "/sites/groceries\\evil",
        "/sites/groceries%5cevil",
        "/sites/groceries\x00",
        "/sites/groceries\r\nX-Inject: 1",
        "/kadan/api/sites/content/kdn_site_tok/../../agents",
        "/kadan/api/sites/content/kdn_site_tok/%2e%2e/secret",
    )
    for bad_path in unsafe_paths:
        for env_name, hdrs in (
            ("local", local_headers),
            ("tailnet", tailnet_headers),
            ("funnel", funnel_headers),
        ):
            status, resp_headers, _ = asyncio.run(
                _raw_asgi_response(
                    app,
                    bad_path,
                    hdrs,
                    raw_path=bad_path.encode("latin1", errors="ignore"),
                )
            )
            assert status == 400, (
                f"Expected 400 on {env_name} for {bad_path!r}, got {status}"
            )
            assert resp_headers.get("cache-control") == "no-store"

    # Double-slash and dot-segment variants on Sites paths return 400 on local & Tailnet
    # (and 404 on Funnel, already verified above).
    non_canonical_paths = (
        "//sites/groceries",
        "/sites//groceries",
        "/sites/groceries//sub",
        "/sites/%2f%2fevil.example",
        "/sites/./groceries",
        "/sites/groceries/./index.html",
        "//kadan/sites/groceries",
        "//kadan/api/sites",
        "/kadan/api/sites//site-1/state",
        "//kadan/api/sites/content/kdn_site_tok/groceries/index.html",
        "/kadan/api/sites/content//kdn_site_tok/groceries/index.html",
        "/kadan/api/sites/content/kdn_site_tok/./groceries/index.html",
    )
    for bad_path in non_canonical_paths:
        for env_name, hdrs in (("local", local_headers), ("tailnet", tailnet_headers)):
            status, resp_headers, _ = asyncio.run(
                _raw_asgi_response(app, bad_path, hdrs)
            )
            assert status == 400, (
                f"Expected 400 on {env_name} for {bad_path!r}, got {status}"
            )
            assert resp_headers.get("cache-control") == "no-store"


def test_sites_open_redirect_prevention():
    # Direct validator checks for strict /sites/{slug}[/...] return paths.
    for valid in (
        "/sites/groceries",
        "/sites/groceries/",
        "/sites/groceries/sub/page?tab=open&sort=asc#top",
        "/sites/app_2-demo/assets/my%20file.js",
        "/sites/v1.2/index.html",
    ):
        assert validate_sites_next_path(valid) == valid, valid

    for invalid in (
        None,
        "",
        "/",
        "/sites",
        "/sites/",
        " /sites/groceries",
        "/sites/groceries ",
        "//sites/groceries",
        "/sites//groceries",
        "/sites/groceries//sub",
        "https://evil.example/sites/groceries",
        "http://evil.example/sites/groceries",
        "//evil.example/sites/groceries",
        "/\\evil.example/sites/groceries",
        "/sites/groceries\\evil",
        "/sites/groceries%5cevil",
        "/sites/../kadan/api/agents",
        "/sites/./groceries",
        "/sites/groceries/../../kadan/api/agents",
        "/sites/%2e%2e/kadan/api/agents",
        "/sites/%252e%252e/kadan/api/agents",
        "/sites/%2f%2fevil.example",
        "/sites/groceries\r\nLocation: https://evil.example",
        "/sites/groceries\x00",
        "javascript:alert(1)",
        "/kadan/api/agents",
        "/sites/a..b",
        "/sites/user@evil.example",
        "/sites/http:evil",
    ):
        assert validate_sites_next_path(invalid) is None, f"Should reject {invalid!r}"

    # End-to-end redirect guard on delegated /sites/* responses.
    repo = _FakeRepo(configured=True)
    app = _build_combined(repo)
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-Proto": "https"}

    with TestClient(app) as client:
        # Legitimate redirects and 304 responses pass cleanly.
        for safe_target in (
            "/sites/groceries/",
            "/sites/groceries/items?view=list",
            "/?next=%2Fsites%2Fgroceries%2F",
            "/kadan/api/auth/login?next=%2Fsites%2Fgroceries%2Fsub%3Fa%3D1",
            "/#sites",
        ):
            res = client.get(
                "/sites/groceries",
                params={"_test_redirect": safe_target},
                headers=remote,
                follow_redirects=False,
            )
            assert res.status_code == 303, safe_target
            assert res.headers["location"] == safe_target

        not_mod = client.get(
            "/sites/groceries",
            params={"_test_not_modified": "1"},
            headers=remote,
            follow_redirects=False,
        )
        assert not_mod.status_code == 304

        # Open-redirect and invalid next targets are blocked with 400 no-store.
        for evil_target in (
            "https://evil.example/phish",
            "//evil.example/sites/groceries/",
            "/\\evil.example",
            "/?next=https://evil.example",
            "/?next=//evil.example",
            "/?next=/kadan/api/agents",
            "/?next=/sites/../kadan/api/agents",
            "/?next=/sites/",
            "/sites/",
            "/%2f%2fevil.example",
        ):
            res = client.get(
                "/sites/groceries",
                params={"_test_redirect": evil_target},
                headers=remote,
                follow_redirects=False,
            )
            assert res.status_code == 400, (
                f"Expected 400 for redirect {evil_target!r}, got {res.status_code}"
            )
            assert res.json()["code"] == "invalid_redirect"
            assert res.headers.get("cache-control") == "no-store"
            assert "location" not in res.headers

        # Duplicate Location headers are also rejected.
        dup = client.get(
            "/sites/groceries",
            params={
                "_test_redirect": "/sites/groceries/",
                "_test_dup_location": "1",
            },
            headers=remote,
            follow_redirects=False,
        )
        assert dup.status_code == 400
        assert dup.json()["code"] == "invalid_redirect"
        assert dup.headers.get("cache-control") == "no-store"

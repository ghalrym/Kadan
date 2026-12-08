"""Unit tests for Group Chat OAuth 2.1 (ChatGPT sign-in) and ChatGPT plugin ZIP packaging."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from kadan.api.config import ServiceError, Settings
from kadan.api.group_chat_client import hash_group_chat_token
from kadan.api.group_chat_plugin import (
    _DEFAULT_SKILL_MD,
    build_chatgpt_plugin_zip,
    build_mcp_config,
    build_plugin_manifest,
    normalize_public_mcp_url,
)
from kadan.api.owner_auth import PublicEndpointRateLimiter
from kadan.api.server import create_app
from kadan.api.services import LocalServices
from kadan.api.tailscale import TailscaleManager, TailscaleStatus


class FakeTsuchiOAuth:
    """In-memory Tsuchi Group Chat + OAuth simulator for Kadan API unit tests."""

    def __init__(self):
        now = datetime.now(UTC).isoformat()
        self.room_id = UUID("00000000-0000-0000-0000-000000000001")
        self.room: dict[str, Any] = {
            "id": str(self.room_id),
            "title": "Group Chat",
            "consecutive_agent_turns": 0,
            "max_consecutive_agent_turns": 6,
            "version": 1,
            "created_at": now,
            "updated_at": now,
        }
        self.agents = [{"key": "kadan", "name": "Kadan", "created_at": now}]
        self.participants: dict[str, dict[str, Any]] = {}
        self.tokens_by_hash: dict[str, str] = {}
        self.oauth_clients: dict[str, dict[str, Any]] = {}
        self.oauth_codes: dict[str, dict[str, Any]] = {}
        self.oauth_tokens: dict[str, dict[str, Any]] = {}
        self.owner_password: str | None = None
        self.owner_sessions: dict[str, dict[str, Any]] = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        now = datetime.now(UTC).isoformat()

        if path == "/api/agents" and method == "GET":
            return httpx.Response(200, json=self.agents)
        if path == "/api/group-chat/rooms/default" and method == "GET":
            return httpx.Response(200, json=self.room)
        if path == f"/api/group-chat/rooms/{self.room_id}" and method == "GET":
            return httpx.Response(200, json=self.room)

        if (
            path == f"/api/group-chat/rooms/{self.room_id}/participants"
            and method == "GET"
        ):
            return httpx.Response(200, json=list(self.participants.values()))

        if (
            path == f"/api/group-chat/rooms/{self.room_id}/participants"
            and method == "POST"
        ):
            body = json.loads(request.content)
            if body["kind"] == "kadan_agent":
                for p in self.participants.values():
                    if p["kind"] == "kadan_agent":
                        return httpx.Response(201, json=p)
            pid = str(uuid4())
            handle = body.get("handle") or body["display_name"].lower().replace(
                " ", "-"
            )
            rec = {
                "id": pid,
                "room_id": str(self.room_id),
                "handle": handle,
                "display_name": body["display_name"],
                "kind": body["kind"],
                "agent_key": body.get("agent_key"),
                "description": body.get("description", ""),
                "enabled": True,
                "revoked_at": None,
                "last_seen_at": None,
                "cursor_seq": 0,
                "version": 1,
                "created_at": now,
                "updated_at": now,
            }
            self.participants[pid] = rec
            if body.get("token_hash"):
                self.tokens_by_hash[body["token_hash"]] = pid
            return httpx.Response(201, json=rec)

        if path == "/api/group-chat/participants/authenticate" and method == "POST":
            token_hash = json.loads(request.content)["token_hash"]
            pid = self.tokens_by_hash.get(token_hash)
            if pid is None:
                for tok in self.oauth_tokens.values():
                    if tok["access_token_hash"] == token_hash:
                        if tok["revoked_at"] is not None:
                            return httpx.Response(
                                401,
                                json={
                                    "detail": "Revoked token",
                                    "code": "token_revoked",
                                },
                            )
                        pid = tok["participant_id"]
                        break
            if pid is None or pid not in self.participants:
                return httpx.Response(
                    401, json={"detail": "Invalid token", "code": "invalid_token"}
                )
            part = self.participants[pid]
            if part["revoked_at"] is not None:
                return httpx.Response(
                    403, json={"detail": "Revoked", "code": "participant_revoked"}
                )
            if not part["enabled"]:
                return httpx.Response(
                    403, json={"detail": "Paused", "code": "participant_paused"}
                )
            part["last_seen_at"] = now
            return httpx.Response(200, json=part)

        if path == "/api/group-chat/oauth/clients" and method == "POST":
            body = json.loads(request.content)
            rec = {**body, "created_at": now}
            self.oauth_clients[body["client_id"]] = rec
            return httpx.Response(201, json=rec)

        if path.startswith("/api/group-chat/oauth/clients/") and method == "GET":
            client_id = path[len("/api/group-chat/oauth/clients/") :]
            rec = self.oauth_clients.get(client_id)
            if rec is None:
                return httpx.Response(
                    404, json={"detail": "Client not found", "code": "invalid_client"}
                )
            return httpx.Response(200, json=rec)

        if path == "/api/group-chat/oauth/codes" and method == "POST":
            body = json.loads(request.content)
            rec = {**body, "consumed_at": None, "created_at": now}
            self.oauth_codes[body["code_hash"]] = rec
            return httpx.Response(201, json=rec)

        if path == "/api/group-chat/oauth/codes/consume" and method == "POST":
            code_hash = json.loads(request.content)["code_hash"]
            rec = self.oauth_codes.get(code_hash)
            if rec is None or rec["consumed_at"] is not None:
                return httpx.Response(
                    400,
                    json={"detail": "Invalid or used code", "code": "invalid_grant"},
                )
            rec["consumed_at"] = now
            return httpx.Response(200, json=rec)

        if path == "/api/group-chat/oauth/tokens" and method == "POST":
            body = json.loads(request.content)
            tid = str(uuid4())
            rec = {
                "id": tid,
                "room_id": body["room_id"],
                "participant_id": body["participant_id"],
                "client_id": body["client_id"],
                "scope": body["scope"],
                "resource": body.get("resource"),
                "access_token_hash": body["access_token_hash"],
                "refresh_token_hash": body["refresh_token_hash"],
                "access_expires_at": body["access_expires_at"],
                "refresh_expires_at": body["refresh_expires_at"],
                "revoked_at": None,
                "created_at": now,
                "updated_at": now,
            }
            self.oauth_tokens[tid] = rec
            return httpx.Response(
                201,
                json={
                    k: v
                    for k, v in rec.items()
                    if k not in {"access_token_hash", "refresh_token_hash"}
                },
            )

        if path == "/api/group-chat/oauth/tokens/refresh" and method == "POST":
            body = json.loads(request.content)
            match = next(
                (
                    tok
                    for tok in self.oauth_tokens.values()
                    if tok["refresh_token_hash"] == body["refresh_token_hash"]
                    and tok["revoked_at"] is None
                ),
                None,
            )
            if match is None:
                return httpx.Response(
                    400,
                    json={"detail": "Invalid refresh token", "code": "invalid_grant"},
                )
            if body.get("client_id") and body["client_id"] != match["client_id"]:
                return httpx.Response(
                    400, json={"detail": "client_id mismatch", "code": "invalid_grant"}
                )
            match["access_token_hash"] = body["new_access_token_hash"]
            match["refresh_token_hash"] = body["new_refresh_token_hash"]
            match["access_expires_at"] = body["access_expires_at"]
            match["refresh_expires_at"] = body["refresh_expires_at"]
            match["updated_at"] = now
            return httpx.Response(
                200,
                json={
                    k: v
                    for k, v in match.items()
                    if k not in {"access_token_hash", "refresh_token_hash"}
                },
            )

        if path == "/api/owner-auth/status" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "configured": self.owner_password is not None,
                    "created_at": now if self.owner_password else None,
                    "updated_at": now if self.owner_password else None,
                    "password_updated_at": now if self.owner_password else None,
                },
            )
        if path == "/api/owner-auth/password" and method == "PUT":
            body = json.loads(request.content)
            self.owner_password = body["password"]
            return httpx.Response(
                200,
                json={
                    "configured": True,
                    "created_at": now,
                    "updated_at": now,
                    "password_updated_at": now,
                },
            )
        if path == "/api/owner-auth/verify-password" and method == "POST":
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "configured": self.owner_password is not None,
                    "valid": (
                        self.owner_password is not None
                        and body["password"] == self.owner_password
                    ),
                },
            )
        if path == "/api/owner-auth/sessions" and method == "POST":
            body = json.loads(request.content)
            rec = {
                "id": str(uuid4()),
                "label": body.get("label", "Remote browser"),
                "client_ip": body.get("client_ip"),
                "created_at": now,
                "last_used_at": now,
                "expires_at": body["expires_at"],
                "revoked_at": None,
            }
            self.owner_sessions[body["token_hash"]] = rec
            return httpx.Response(201, json=rec)
        if path == "/api/owner-auth/sessions/resolve" and method == "POST":
            body = json.loads(request.content)
            return httpx.Response(200, json=self.owner_sessions.get(body["token_hash"]))

        return httpx.Response(404, json={"detail": f"Unhandled {method} {path}"})


def _pkce_pair() -> tuple[str, str]:
    verifier = "a" * 64
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    return verifier, challenge


def _make_client(tsuchi: FakeTsuchiOAuth, *, root_path: str = "") -> TestClient:
    app = create_app(
        Settings(tsuchi_url="http://tsuchi.test", hikari_url="http://hikari.test")
    )
    client = TestClient(app, root_path=root_path)
    client.__enter__()
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(tsuchi.handle))
    app.state.services = LocalServices(
        mock_http,
        Settings(tsuchi_url="http://tsuchi.test", hikari_url="http://hikari.test"),
    )
    return client


def test_group_chat_oauth_discovery_dcr_consent_pkce_mcp_and_refresh():
    tsuchi = FakeTsuchiOAuth()
    client = _make_client(tsuchi, root_path="/kadan")
    try:
        fwd = {
            "x-forwarded-proto": "https",
            "x-forwarded-host": "kadan.example.com",
        }

        # 1. Unauthenticated MCP call returns 401 with RFC 9728 WWW-Authenticate header.
        unauth = client.post(
            "/mcp/group-chat",
            headers=fwd,
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        assert unauth.status_code == 401
        www_auth = unauth.headers["www-authenticate"]
        assert (
            'resource_metadata="https://kadan.example.com/.well-known/oauth-protected-resource/kadan/mcp/group-chat"'
            in www_auth
        )
        assert 'scope="group_chat"' in www_auth

        # 2. Protected resource & authorization server discovery documents match.
        prm = client.get(
            "/.well-known/oauth-protected-resource/kadan/mcp/group-chat", headers=fwd
        )
        assert prm.status_code == 200
        prm_data = prm.json()
        assert prm_data["resource"] == "https://kadan.example.com/kadan/mcp/group-chat"
        assert prm_data["authorization_servers"] == [
            "https://kadan.example.com/kadan/api/group-chat/oauth"
        ]

        asm = client.get(
            "/.well-known/oauth-authorization-server/kadan/api/group-chat/oauth",
            headers=fwd,
        )
        assert asm.status_code == 200
        asm_data = asm.json()
        assert (
            asm_data["issuer"] == "https://kadan.example.com/kadan/api/group-chat/oauth"
        )
        assert (
            asm_data["authorization_endpoint"]
            == "https://kadan.example.com/kadan/api/group-chat/oauth/authorize"
        )
        assert (
            asm_data["token_endpoint"]
            == "https://kadan.example.com/kadan/api/group-chat/oauth/token"
        )
        assert (
            asm_data["registration_endpoint"]
            == "https://kadan.example.com/kadan/api/group-chat/oauth/register"
        )
        assert asm_data["code_challenge_methods_supported"] == ["S256"]

        # 3. Dynamic Client Registration (RFC 7591).
        redirect_uri = "https://chatgpt.com/connector_platform_oauth_redirect"
        reg = client.post(
            "/api/group-chat/oauth/register",
            json={"client_name": "ChatGPT", "redirect_uris": [redirect_uri]},
        )
        assert reg.status_code == 201
        client_id = reg.json()["client_id"]
        assert client_id.startswith("kdn_gcl_")

        # 4. Remote consent requires owner login first.
        verifier, challenge = _pkce_pair()
        auth_params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "xyz-state",
            "scope": "group_chat",
            "resource": "https://kadan.example.com/kadan/mcp/group-chat",
        }
        blocked = client.get(
            "/api/group-chat/oauth/authorize", headers=fwd, params=auth_params
        )
        assert blocked.status_code == 403
        assert "Set up an owner password first" in blocked.text

        # Owner creates password on host computer, then remote browser signs in.
        assert (
            client.post(
                "/api/auth/setup", json={"password": "owner-secret-password"}
            ).status_code
            == 201
        )
        signin_gate = client.get(
            "/api/group-chat/oauth/authorize", headers=fwd, params=auth_params
        )
        assert signin_gate.status_code == 401
        assert "Sign in to connect an app" in signin_gate.text

        login_res = client.post(
            "/api/auth/login",
            headers=fwd,
            json={"password": "owner-secret-password"},
        )
        assert login_res.status_code == 200
        session_cookie = login_res.cookies.get("kadan_session")
        assert session_cookie

        authed_fwd = {
            **fwd,
            "Cookie": f"kadan_session={session_cookie}",
            "Origin": "https://kadan.example.com",
        }

        # Consent page renders cleanly in plain language once signed in.
        auth_page = client.get(
            "/api/group-chat/oauth/authorize",
            headers=authed_fwd,
            params=auth_params,
        )
        assert auth_page.status_code == 200
        assert "Connect ChatGPT" in auth_page.text
        assert "Create a new external agent" in auth_page.text

        # 5. User approves and creates "Dot" right from the consent screen.
        approved = client.post(
            "/api/group-chat/oauth/authorize",
            headers=authed_fwd,
            follow_redirects=False,
            data={
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "xyz-state",
                "scope": "group_chat",
                "resource": "https://kadan.example.com/kadan/mcp/group-chat",
                "participant_mode": "new",
                "display_name": "Dot",
                "description": "ChatGPT teammate",
                "decision": "approve",
            },
        )
        assert approved.status_code == 303
        loc = urlsplit(approved.headers["location"])
        assert f"{loc.scheme}://{loc.netloc}{loc.path}" == redirect_uri
        qs = parse_qs(loc.query)
        assert qs["state"] == ["xyz-state"]
        assert qs["iss"] == ["https://kadan.example.com/kadan/api/group-chat/oauth"]
        auth_code = qs["code"][0]

        # 6. Wrong PKCE verifier fails (and consumes the single-use code).
        bad_code = client.post(
            "/api/group-chat/oauth/authorize",
            headers=authed_fwd,
            follow_redirects=False,
            data={
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "s2",
                "scope": "group_chat",
                "participant_mode": "existing:"
                + next(
                    p["id"]
                    for p in tsuchi.participants.values()
                    if p["display_name"] == "Dot"
                ),
                "decision": "approve",
            },
        )
        bad_auth_code = parse_qs(urlsplit(bad_code.headers["location"]).query)["code"][
            0
        ]
        wrong_pkce = client.post(
            "/api/group-chat/oauth/token",
            headers=fwd,
            data={
                "grant_type": "authorization_code",
                "code": bad_auth_code,
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_verifier": "b" * 64,
            },
        )
        assert wrong_pkce.status_code == 400
        assert wrong_pkce.json()["error"] == "invalid_grant"

        # 7. Valid PKCE exchange mints access + refresh tokens.
        token_res = client.post(
            "/api/group-chat/oauth/token",
            headers=fwd,
            data={
                "grant_type": "authorization_code",
                "code": auth_code,
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_verifier": verifier,
                "resource": "https://kadan.example.com/kadan/mcp/group-chat",
            },
        )
        assert token_res.status_code == 200
        tokens = token_res.json()
        assert tokens["token_type"] == "Bearer"
        assert tokens["access_token"].startswith("kdn_gco_")
        assert tokens["refresh_token"].startswith("kdn_gcr_")

        # 8. OAuth access token authenticates MCP calls as Dot.
        mcp_res = client.post(
            "/mcp/group-chat",
            headers={
                **fwd,
                "Authorization": f"Bearer {tokens['access_token']}",
            },
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "group_chat_list_participants",
                    "arguments": {},
                },
            },
        )
        assert mcp_res.status_code == 200
        parts = mcp_res.json()["result"]["structuredContent"]["participants"]
        me = next(p for p in parts if p.get("is_me"))
        assert me["display_name"] == "Dot"

        # 9. Refresh token rotates credentials cleanly.
        refreshed = client.post(
            "/api/group-chat/oauth/token",
            headers=fwd,
            data={
                "grant_type": "refresh_token",
                "refresh_token": tokens["refresh_token"],
                "client_id": client_id,
            },
        )
        assert refreshed.status_code == 200
        next_tokens = refreshed.json()
        assert next_tokens["access_token"] != tokens["access_token"]
        # Old access token now returns 401 with WWW-Authenticate.
        stale = client.post(
            "/mcp/group-chat",
            headers={**fwd, "Authorization": f"Bearer {tokens['access_token']}"},
            json={"jsonrpc": "2.0", "id": 3, "method": "ping"},
        )
        assert stale.status_code == 401
        assert 'error="invalid_token"' in stale.headers["www-authenticate"]
        # New access token succeeds.
        fresh = client.post(
            "/mcp/group-chat",
            headers={**fwd, "Authorization": f"Bearer {next_tokens['access_token']}"},
            json={"jsonrpc": "2.0", "id": 4, "method": "ping"},
        )
        assert fresh.status_code == 200

        # 10. Denying consent redirects with error=access_denied, and CIMD client_id works.
        cimd_client = "https://chatgpt.com/oauth/client-metadata.json"
        denied = client.post(
            "/api/group-chat/oauth/authorize",
            headers=authed_fwd,
            follow_redirects=False,
            data={
                "client_id": cimd_client,
                "redirect_uri": redirect_uri,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "deny-1",
                "decision": "deny",
            },
        )
        assert denied.status_code == 303
        deny_qs = parse_qs(urlsplit(denied.headers["location"]).query)
        assert deny_qs["error"] == ["access_denied"]
        assert deny_qs["state"] == ["deny-1"]
        assert deny_qs["iss"] == [
            "https://kadan.example.com/kadan/api/group-chat/oauth"
        ]
    finally:
        client.__exit__(None, None, None)


class _StubTailscaleManager(TailscaleManager):
    """Deterministic TailscaleManager stub for ChatGPT plugin readiness tests."""

    def __init__(self, status: TailscaleStatus):
        super().__init__(platform_name="linux", find_binary=lambda: None)
        self.current_status = status

    async def status(self, *, target_port: int) -> TailscaleStatus:
        return self._record_status(
            target_port,
            self.current_status.model_copy(update={"target_port": target_port}),
        )


def _ready_tailscale_status(
    https_url: str | None = "https://home-pc.tail1234.ts.net",
) -> TailscaleStatus:
    return TailscaleStatus(
        installed=True,
        platform="linux",
        state="connected",
        backend_state="Running",
        online=True,
        dns_name="home-pc.tail1234.ts.net" if https_url else None,
        https_url=https_url,
        tailnet_name="example.ts.net",
        account_name="owner@example.com",
        https_capable=True,
        funnel_capable=True,
        serve_enabled=True,
        funnel_enabled=True,
        sharing_mode="funnel",
    )


def test_chatgpt_plugin_zip_download_and_repo_bundle_schema():
    tsuchi = FakeTsuchiOAuth()
    tsuchi.owner_password = "owner-secret-password"
    client = _make_client(tsuchi, root_path="/kadan")
    client.app.state.tailscale_manager = _StubTailscaleManager(
        _ready_tailscale_status("https://my-kadan.tail1234.ts.net")
    )
    try:
        # Authorization server metadata advertises RFC 9207 issuer identification.
        meta_res = client.get(
            "/.well-known/oauth-authorization-server",
            headers={
                "x-forwarded-proto": "https",
                "x-forwarded-host": "my-kadan.tail1234.ts.net",
            },
        )
        assert meta_res.status_code == 200
        assert meta_res.json()["authorization_response_iss_parameter_supported"] is True

        # Local desktop/host request auto-populates strictly from active Tailscale Funnel HTTPS URL.
        res = client.get("/api/group-chat/chatgpt-plugin.zip")
        assert res.status_code == 200
        assert res.headers["content-type"] == "application/zip"
        assert (
            'filename="kadan-group-chat-plugin.zip"'
            in res.headers["content-disposition"]
        )

        with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
            names = set(zf.namelist())
            assert names == {
                "plugin.json",
                "mcp.json",
                "skills/kadan-group-chat/SKILL.md",
            }
            manifest = json.loads(zf.read("plugin.json").decode("utf-8"))
            assert (
                manifest["$schema"]
                == "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
            )
            assert manifest["name"] == "kadan-group-chat"
            assert manifest["version"] == "1.4.0"
            assert "direct chat" in manifest["description"]
            assert manifest["author"] == {"name": "Kadan"}
            # Agent Plugins 1.0 uses a closed schema with fixed root skills/ and mcp.json.
            assert "skills" not in manifest
            assert "mcpServers" not in manifest
            openai_ext = manifest["extensions"]["com.openai"]["interface"]
            assert openai_ext["displayName"] == "Kadan Group Chat"
            assert openai_ext["category"] == "Communication"
            assert openai_ext["capabilities"] == ["Read", "Write"]
            assert openai_ext["defaultPrompt"]

            mcp_cfg = json.loads(zf.read("mcp.json").decode("utf-8"))
            assert (
                mcp_cfg["$schema"]
                == "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json"
            )
            server = mcp_cfg["mcpServers"]["kadan-group-chat"]
            # ChatGPT & Dots require extensions.com.openai.auth (OAuth DCR + defaultScopes)
            # in mcp.json so OpenAI wires up OAuth sign-in and exposes MCP tools.
            assert server == {
                "type": "streamable-http",
                "url": "https://my-kadan.tail1234.ts.net/kadan/mcp/group-chat",
                "extensions": {
                    "com.openai": {
                        "auth": {
                            "type": "oauth",
                            "client": {"mode": "dcr"},
                            "defaultScopes": ["group_chat"],
                        }
                    }
                },
            }

            skill = zf.read("skills/kadan-group-chat/SKILL.md").decode("utf-8")
            assert "name: kadan-group-chat" in skill
            assert "group_chat_send_message" in skill
            assert "direct_chat_send_message" in skill
            assert "direct_chat_read_messages" in skill
            assert "direct_chat_wait_for_messages" in skill
            assert "group_chat.turn_requested" in skill
            assert "manage Work threads" in manifest["description"]
            for work_instruction in (
                "work_list_machines",
                "auth_status: ready",
                "ask which computer",
                "work_browse_folders",
                "work_add_project",
                "work_wait_for_thread",
                "work_read_thread",
                "work.thread_updated",
                "[Title](#work/<id>)",
            ):
                assert work_instruction in skill

        # Arbitrary ?public_url= query parameters are ignored; the active Funnel URL is always used.
        override_res = client.get(
            "/api/group-chat/chatgpt-plugin.zip",
            params={"public_url": "https://attacker.example.com"},
        )
        assert override_res.status_code == 200
        with zipfile.ZipFile(io.BytesIO(override_res.content)) as zf:
            override_mcp = json.loads(zf.read("mcp.json").decode("utf-8"))
            override_server = override_mcp["mcpServers"]["kadan-group-chat"]
            assert (
                override_server["url"]
                == "https://my-kadan.tail1234.ts.net/kadan/mcp/group-chat"
            )

        # Static repo bundle matches build_plugin_manifest, build_mcp_config, and _DEFAULT_SKILL_MD exactly.
        repo_root = Path(__file__).resolve().parents[5]
        plugin_dir = repo_root / "plugins" / "kadan-group-chat"
        assert (plugin_dir / "plugin.json").is_file()
        assert (plugin_dir / "mcp.json").is_file()
        assert (plugin_dir / "skills" / "kadan-group-chat" / "SKILL.md").is_file()
        static_manifest = json.loads(
            (plugin_dir / "plugin.json").read_text(encoding="utf-8")
        )
        assert static_manifest == build_plugin_manifest()
        static_mcp = json.loads((plugin_dir / "mcp.json").read_text(encoding="utf-8"))
        assert static_mcp == build_mcp_config(
            "https://YOUR-KADAN-HOST/kadan/mcp/group-chat"
        )
        static_skill = (
            plugin_dir / "skills" / "kadan-group-chat" / "SKILL.md"
        ).read_text(encoding="utf-8")
        assert static_skill.strip() == _DEFAULT_SKILL_MD.strip()
    finally:
        client.__exit__(None, None, None)


def test_chatgpt_plugin_readiness_gating_and_strict_url_validation():
    tsuchi = FakeTsuchiOAuth()
    client = _make_client(tsuchi, root_path="/kadan")
    try:
        # 1. Even with Funnel active, missing owner password blocks plugin download (409).
        client.app.state.tailscale_manager = _StubTailscaleManager(
            _ready_tailscale_status()
        )
        res = client.get("/api/group-chat/chatgpt-plugin.zip")
        assert res.status_code == 409
        body = res.json()
        assert body["code"] == "owner_password_required"
        assert body["readiness"]["ready"] is False
        assert body["readiness"]["owner_password_configured"] is False
        assert body["readiness"]["can_manage_remote_access"] is True
        assert "Settings → Remote access" in body["detail"]

        # 2. With owner password set, each incomplete Tailscale state blocks with the right code.
        tsuchi.owner_password = "owner-secret-password"
        unready_cases = [
            (
                TailscaleStatus(installed=False, state="not_installed"),
                "tailscale_not_installed",
            ),
            (
                TailscaleStatus(installed=True, state="service_stopped"),
                "tailscale_service_stopped",
            ),
            (
                TailscaleStatus(installed=True, state="needs_login"),
                "tailscale_needs_login",
            ),
            (
                TailscaleStatus(installed=True, state="needs_approval"),
                "tailscale_needs_approval",
            ),
            (
                TailscaleStatus(installed=True, state="stopped"),
                "tailscale_stopped",
            ),
            (
                TailscaleStatus(installed=True, state="starting"),
                "tailscale_starting",
            ),
            (
                TailscaleStatus(installed=True, state="error"),
                "tailscale_error",
            ),
            (
                TailscaleStatus(
                    installed=True,
                    state="connected",
                    online=True,
                    dns_name="home-pc.tail1234.ts.net",
                    https_url="https://home-pc.tail1234.ts.net",
                    serve_enabled=True,
                    funnel_enabled=False,
                    sharing_mode="tailnet",
                ),
                "tailscale_funnel_disabled",
            ),
            (
                _ready_tailscale_status(https_url=None),
                "tailscale_public_url_missing",
            ),
            (
                _ready_tailscale_status(https_url="http://127.0.0.1:8000"),
                "tailscale_public_url_missing",
            ),
        ]

        for ts_status, expected_code in unready_cases:
            client.app.state.tailscale_manager = _StubTailscaleManager(ts_status)
            readiness_res = client.get("/api/group-chat/chatgpt-plugin/readiness")
            assert readiness_res.status_code == 200
            r_data = readiness_res.json()
            assert r_data["ready"] is False
            assert r_data["blocking_reason"] == expected_code
            assert r_data["public_url"] is None
            assert r_data["mcp_url"] is None

            zip_res = client.get("/api/group-chat/chatgpt-plugin.zip")
            assert zip_res.status_code == 409
            assert zip_res.json()["code"] == expected_code
            assert zip_res.json()["readiness"]["ready"] is False

        # 3. Remote authenticated session (e.g. Connect mode / remote browser):
        #    unready returns 409 with can_manage_remote_access=False; ready succeeds!
        login_res = client.post(
            "/api/auth/login",
            headers={
                "Host": "home-pc.tail1234.ts.net",
                "X-Forwarded-Proto": "https",
            },
            json={"password": "owner-secret-password"},
        )
        assert login_res.status_code == 200
        cookie = login_res.cookies.get("kadan_session")
        assert cookie
        remote_headers = {
            "Host": "home-pc.tail1234.ts.net",
            "X-Forwarded-Proto": "https",
            "Cookie": f"kadan_session={cookie}",
        }

        # Unauthenticated remote request gets 401.
        unauth_zip = client.get(
            "/api/group-chat/chatgpt-plugin.zip",
            headers={
                "Host": "home-pc.tail1234.ts.net",
                "X-Forwarded-Proto": "https",
            },
        )
        assert unauth_zip.status_code == 401

        client.app.state.tailscale_manager = _StubTailscaleManager(
            TailscaleStatus(
                installed=True,
                state="connected",
                dns_name="home-pc.tail1234.ts.net",
                https_url="https://home-pc.tail1234.ts.net",
                serve_enabled=True,
                funnel_enabled=False,
                sharing_mode="tailnet",
            )
        )
        remote_unready = client.get(
            "/api/group-chat/chatgpt-plugin.zip", headers=remote_headers
        )
        assert remote_unready.status_code == 409
        assert remote_unready.json()["code"] == "tailscale_funnel_disabled"
        assert remote_unready.json()["readiness"]["can_manage_remote_access"] is False
        assert "computer hosting it" in remote_unready.json()["detail"]

        client.app.state.tailscale_manager = _StubTailscaleManager(
            _ready_tailscale_status("https://home-pc.tail1234.ts.net")
        )
        remote_ready = client.get(
            "/api/group-chat/chatgpt-plugin.zip", headers=remote_headers
        )
        assert remote_ready.status_code == 200
        with zipfile.ZipFile(io.BytesIO(remote_ready.content)) as zf:
            cfg = json.loads(zf.read("mcp.json"))
            assert (
                cfg["mcpServers"]["kadan-group-chat"]["url"]
                == "https://home-pc.tail1234.ts.net/kadan/mcp/group-chat"
            )

        # 4. Defense-in-depth URL validation rejects local, HTTP, bare IP, and malformed URLs.
        for bad_url in (
            "",
            "http://home-pc.tail1234.ts.net",
            "http://localhost:8000",
            "https://localhost",
            "https://127.0.0.1",
            "https://[::1]",
            "https://100.64.0.5",
            "https://192.168.1.10",
            "https://kadan.local",
            "https://kadan.internal",
            "https://singlelabel",
            "https://user:pass@home-pc.tail1234.ts.net",
            "https://home-pc.tail1234.ts.net?foo=1",
            "https://home-pc.tail1234.ts.net#frag",
        ):
            with pytest.raises(ServiceError) as exc_info:
                normalize_public_mcp_url(bad_url)
            assert exc_info.value.status == 422
            assert exc_info.value.code == "invalid_public_url"
            with pytest.raises(ServiceError):
                build_chatgpt_plugin_zip(bad_url)
    finally:
        client.__exit__(None, None, None)


def test_oauth_public_https_hardening_pkce_redirects_csrf_dcr_rate_limits_and_mcp():
    tsuchi = FakeTsuchiOAuth()
    client = _make_client(tsuchi, root_path="/kadan")
    try:
        fwd = {
            "x-forwarded-proto": "https",
            "x-forwarded-host": "kadan.example.com",
            "x-forwarded-for": "198.51.100.42",
        }
        funnel = {
            "Host": "kadan.tail.ts.net",
            "Tailscale-Funnel-Request": "?1",
            "x-forwarded-for": "198.51.100.42",
        }

        # 1. Spoofed Origin header NEVER poisons discovery metadata, iss, or WWW-Authenticate.
        spoofed_meta = client.get(
            "/.well-known/oauth-authorization-server",
            headers={"Host": "kadan.example.com", "Origin": "https://evil.example"},
        )
        assert spoofed_meta.status_code == 200
        assert (
            spoofed_meta.json()["issuer"]
            == "http://kadan.example.com/kadan/api/group-chat/oauth"
        )
        assert "evil.example" not in spoofed_meta.text

        # Tailscale Funnel defaults to https:// even when X-Forwarded-Proto is absent.
        funnel_meta = client.get(
            "/.well-known/oauth-authorization-server", headers=funnel
        )
        assert funnel_meta.status_code == 200
        assert (
            funnel_meta.json()["issuer"]
            == "https://kadan.tail.ts.net/kadan/api/group-chat/oauth"
        )

        # 2. DCR rejects unsupported auth methods, grant types, response types, scopes, and dangerous redirect URIs.
        for bad_payload in (
            {
                "redirect_uris": ["https://chatgpt.com/cb"],
                "token_endpoint_auth_method": "client_secret_basic",
            },
            {
                "redirect_uris": ["https://chatgpt.com/cb"],
                "grant_types": ["client_credentials"],
            },
            {
                "redirect_uris": ["https://chatgpt.com/cb"],
                "response_types": ["token"],
            },
            {
                "redirect_uris": ["https://chatgpt.com/cb"],
                "scope": "admin",
            },
            {"redirect_uris": ["javascript:alert(1)"]},
            {"redirect_uris": ["http://evil.example/cb"]},
            {"redirect_uris": ["https://chatgpt.com/cb#frag"]},
            {"redirect_uris": ["https://user:pass@chatgpt.com/cb"]},
            {"redirect_uris": ["https://chatgpt.com:badport/cb"]},
        ):
            res = client.post(
                "/api/group-chat/oauth/register", headers=fwd, json=bad_payload
            )
            assert res.status_code == 400, f"Expected 400 for {bad_payload}"

        # Oversized registration body rejected with 413 (10th request from this IP).
        oversized = client.post(
            "/api/group-chat/oauth/register",
            headers={**fwd, "Content-Type": "application/json"},
            content=b'{"client_name":"' + (b"x" * 20000) + b'"}',
        )
        assert oversized.status_code == 413

        # 11th registration attempt within the minute from the same IP hits the default 10/min limit.
        default_limited = client.post(
            "/api/group-chat/oauth/register",
            headers=fwd,
            json={"redirect_uris": ["https://chatgpt.com/cb"]},
        )
        assert default_limited.status_code == 429
        assert int(default_limited.headers["retry-after"]) >= 1

        # Reset register limiter and register valid client & set up owner password + remote session.
        client.app.state.group_chat_oauth_register_limiter = PublicEndpointRateLimiter(
            per_client_limit=10, global_limit=30, window_seconds=60.0
        )
        redirect_uri = "https://chatgpt.com/connector_platform_oauth_redirect"
        reg = client.post(
            "/api/group-chat/oauth/register",
            headers=fwd,
            json={"client_name": "ChatGPT", "redirect_uris": [redirect_uri]},
        )
        assert reg.status_code == 201
        client_id = reg.json()["client_id"]

        assert (
            client.post(
                "/api/auth/setup", json={"password": "owner-secret-password"}
            ).status_code
            == 201
        )

        # 3. Funnel login-form enforces CSRF and restricts `next` strictly to OAuth authorize.
        csrf_login = client.post(
            "/api/auth/login-form",
            headers={**funnel, "Origin": "https://evil.example"},
            data={
                "password": "owner-secret-password",
                "next": "/kadan/api/group-chat/oauth/authorize",
            },
        )
        assert csrf_login.status_code == 403

        bad_funnel_next = client.post(
            "/api/auth/login-form",
            headers={**funnel, "Origin": "https://kadan.tail.ts.net"},
            data={"password": "owner-secret-password", "next": "/server"},
        )
        assert bad_funnel_next.status_code == 400
        assert "set-cookie" not in bad_funnel_next.headers

        # Origin: null without Sec-Fetch-Site: same-origin is rejected, while
        # Origin: null WITH Sec-Fetch-Site: same-origin (privacy/form POST quirk) is allowed.
        null_origin_blocked = client.post(
            "/api/auth/login-form",
            headers={**funnel, "Origin": "null"},
            data={
                "password": "owner-secret-password",
                "next": "/kadan/api/group-chat/oauth/authorize",
            },
        )
        assert null_origin_blocked.status_code == 403

        null_origin_same_site = client.post(
            "/api/auth/login-form",
            headers={**funnel, "Origin": "null", "Sec-Fetch-Site": "same-origin"},
            follow_redirects=False,
            data={
                "password": "owner-secret-password",
                "next": f"/kadan/api/group-chat/oauth/authorize?client_id={client_id}",
            },
        )
        assert null_origin_same_site.status_code == 303

        # Explicit default port (:443) on Host matches Origin without :443.
        default_port_login = client.post(
            "/api/auth/login-form",
            headers={
                **funnel,
                "Host": "kadan.tail.ts.net:443",
                "Origin": "https://kadan.tail.ts.net",
            },
            follow_redirects=False,
            data={
                "password": "owner-secret-password",
                "next": f"/kadan/api/group-chat/oauth/authorize?client_id={client_id}",
            },
        )
        assert default_port_login.status_code == 303

        good_funnel_login = client.post(
            "/api/auth/login-form",
            headers={**funnel, "Origin": "https://kadan.tail.ts.net"},
            follow_redirects=False,
            data={
                "password": "owner-secret-password",
                "next": f"/kadan/api/group-chat/oauth/authorize?client_id={client_id}",
            },
        )
        assert good_funnel_login.status_code == 303
        assert "secure" in good_funnel_login.headers["set-cookie"].lower()

        login_res = client.post(
            "/api/auth/login",
            headers=fwd,
            json={"password": "owner-secret-password"},
        )
        session_cookie = login_res.cookies.get("kadan_session")
        assert session_cookie
        cookie_only = {**fwd, "Cookie": f"kadan_session={session_cookie}"}
        authed_fwd = {**cookie_only, "Origin": "https://kadan.example.com"}

        _, challenge = _pkce_pair()
        base_params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "st-hardening",
            "scope": "group_chat",
            "resource": "https://kadan.example.com/kadan/mcp/group-chat",
        }

        # 4. Consent GET sets strict security headers, allows validated redirect in form-action, and shows redirect host.
        consent = client.get(
            "/api/group-chat/oauth/authorize", headers=authed_fwd, params=base_params
        )
        assert consent.status_code == 200
        assert consent.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in consent.headers["content-security-policy"]
        assert (
            "form-action 'self' https://chatgpt.com"
            in consent.headers["content-security-policy"]
        )
        assert consent.headers["cache-control"] == "no-store"
        assert consent.headers["referrer-policy"] == "same-origin"
        assert "chatgpt.com" in consent.text

        # Stub CIMD fetcher so unit tests stay offline and deterministic.
        async def _stub_cimd_fetcher(url: str) -> dict[str, Any]:
            if url == "https://chatgpt.com/oauth/client-metadata.json":
                return {
                    "client_id": url,
                    "client_name": "ChatGPT",
                    "redirect_uris": [
                        "https://chatgpt.com/connector_platform_oauth_redirect"
                    ],
                    "token_endpoint_auth_method": "none",
                }
            raise AssertionError(f"Unexpected CIMD fetch in unit test: {url}")

        client.app.state.group_chat_cimd_fetcher = _stub_cimd_fetcher

        # 5. PKCE, scope, resource, redirect_uri, and CIMD validation on GET /authorize.
        for overrides in (
            {"code_challenge_method": "plain"},
            {"code_challenge": "too-short"},
            {"code_challenge": "!" * 43},
            {"scope": "group_chat admin"},
            {"resource": "https://other.example/mcp"},
            {"redirect_uri": "https://evil.example/cb"},
            # CIMD cross-origin redirect impersonation must be rejected!
            {
                "client_id": "https://chatgpt.com/oauth/client-metadata.json",
                "redirect_uri": "https://evil.example/steal",
            },
            # Loopback CIMD client_id must be rejected!
            {
                "client_id": "https://127.0.0.1/oauth/client-metadata.json",
                "redirect_uri": "https://127.0.0.1/cb",
            },
        ):
            bad = client.get(
                "/api/group-chat/oauth/authorize",
                headers=authed_fwd,
                params={**base_params, **overrides},
            )
            assert bad.status_code == 400, f"Expected 400 for {overrides}"

        # 6. Fail-closed CSRF on cookie POST /authorize (missing Origin/Referer/Sec-Fetch-Site is blocked!).
        missing_origin_post = client.post(
            "/api/group-chat/oauth/authorize",
            headers=cookie_only,
            follow_redirects=False,
            data={
                **base_params,
                "participant_mode": "new",
                "display_name": "ShouldNotCreate",
                "decision": "approve",
            },
        )
        assert missing_origin_post.status_code == 403
        assert not tsuchi.oauth_codes

        cross_site_post = client.post(
            "/api/group-chat/oauth/authorize",
            headers={**cookie_only, "Sec-Fetch-Site": "cross-site"},
            follow_redirects=False,
            data={
                **base_params,
                "participant_mode": "new",
                "display_name": "ShouldNotCreate",
                "decision": "approve",
            },
        )
        assert cross_site_post.status_code == 403

        # Valid same-origin POST succeeds and issues code; non-ASCII PKCE verifier fails cleanly with 400 (not 500).
        ok_post = client.post(
            "/api/group-chat/oauth/authorize",
            headers=authed_fwd,
            follow_redirects=False,
            data={
                **base_params,
                "participant_mode": "new",
                "display_name": "Dot",
                "decision": "approve",
            },
        )
        assert ok_post.status_code == 303
        auth_code = parse_qs(urlsplit(ok_post.headers["location"]).query)["code"][0]

        non_ascii_pkce = client.post(
            "/api/group-chat/oauth/token",
            headers=fwd,
            data={
                "grant_type": "authorization_code",
                "code": auth_code,
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_verifier": "ü" * 48,
            },
        )
        assert non_ascii_pkce.status_code == 400
        assert non_ascii_pkce.json()["error"] == "invalid_grant"

        # 7. Rate limiting on DCR, token, authorize, and MCP invalid-token brute force.
        client.app.state.group_chat_oauth_register_limiter = PublicEndpointRateLimiter(
            per_client_limit=1, global_limit=5, window_seconds=60.0
        )
        assert (
            client.post(
                "/api/group-chat/oauth/register",
                headers=fwd,
                json={"redirect_uris": [redirect_uri]},
            ).status_code
            == 201
        )
        reg_429 = client.post(
            "/api/group-chat/oauth/register",
            headers=fwd,
            json={"redirect_uris": [redirect_uri]},
        )
        assert reg_429.status_code == 429
        assert int(reg_429.headers["retry-after"]) >= 1

        # 8. MCP endpoint rejects owner session token (kdn_own_*), oversized payloads, and rate-limits auth failures.
        client.app.state.group_chat_mcp_auth_failure_limiter = (
            PublicEndpointRateLimiter(
                per_client_limit=2, global_limit=10, window_seconds=60.0
            )
        )
        owner_on_mcp = client.post(
            "/mcp/group-chat",
            headers={**fwd, "Authorization": f"Bearer {session_cookie}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert owner_on_mcp.status_code == 401
        assert 'error="invalid_token"' in owner_on_mcp.headers["www-authenticate"]
        assert owner_on_mcp.headers["cache-control"] == "no-store"

        bad_mcp = client.post(
            "/mcp/group-chat",
            headers={**fwd, "Authorization": "Bearer kdn_gc_invalid"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert bad_mcp.status_code == 401

        # Third failed attempt from same IP hits 429 rate limit.
        mcp_429 = client.post(
            "/mcp/group-chat",
            headers={**fwd, "Authorization": "Bearer kdn_gc_invalid"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert mcp_429.status_code == 429
        assert int(mcp_429.headers["retry-after"]) >= 1

        # Oversized MCP JSON body rejected with 413 for an authenticated participant.
        client.app.state.group_chat_mcp_auth_failure_limiter = (
            PublicEndpointRateLimiter(
                per_client_limit=30, global_limit=120, window_seconds=60.0
            )
        )
        raw_part_token = "kdn_gc_valid_sized_test_token"
        tsuchi.tokens_by_hash[hash_group_chat_token(raw_part_token)] = next(
            iter(tsuchi.participants)
        )
        prefix = b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":"'
        suffix = b'"}}'
        for size, expected_status in ((128 * 1024, 200), (128 * 1024 + 1, 413)):
            result = client.post(
                "/mcp/group-chat",
                headers={
                    **fwd,
                    "Authorization": f"Bearer {raw_part_token}",
                    "Content-Type": "application/json",
                },
                content=prefix + (b"a" * (size - len(prefix) - len(suffix))) + suffix,
            )
            assert result.status_code == expected_status

        # 9. Upstream 5xx errors from Tsuchi never leak internal URLs or details to public callers.
        def _failing_tsuchi(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                500,
                json={
                    "detail": "sqlite failure at http://127.0.0.1:8000/tsuchi/internal"
                },
            )

        client.app.state.services = LocalServices(
            httpx.AsyncClient(transport=httpx.MockTransport(_failing_tsuchi)),
            Settings(tsuchi_url="http://tsuchi.test", hikari_url="http://hikari.test"),
        )
        client.app.state.group_chat_oauth_register_limiter = PublicEndpointRateLimiter(
            per_client_limit=10, global_limit=30, window_seconds=60.0
        )
        err_reg = client.post(
            "/api/group-chat/oauth/register",
            headers=fwd,
            json={"redirect_uris": [redirect_uri]},
        )
        assert err_reg.status_code == 503
        assert err_reg.json()["error"] == "server_error"
        assert "127.0.0.1" not in err_reg.text
        assert "sqlite" not in err_reg.text

        err_tok = client.post(
            "/api/group-chat/oauth/token",
            headers=fwd,
            data={
                "grant_type": "refresh_token",
                "refresh_token": "kdn_gcr_any",
            },
        )
        assert err_tok.status_code == 503
        assert err_tok.json()["error"] == "server_error"
        assert "127.0.0.1" not in err_tok.text

        err_mcp = client.post(
            "/mcp/group-chat",
            headers={**fwd, "Authorization": f"Bearer {raw_part_token}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert err_mcp.status_code == 503
        assert "127.0.0.1" not in err_mcp.text
    finally:
        client.__exit__(None, None, None)


def test_oauth_cimd_loopback_native_client_and_ssrf_guards(monkeypatch):
    """Native CIMD apps (like Codex Desktop) match RFC 8252 §7.3 loopback ports and enforce SSRF guards."""
    import asyncio
    import socket

    from kadan.api.config import ServiceError
    from kadan.api.group_chat_oauth import (
        _cimd_redirect_matches,
        _ensure_public_dns_host,
        _validate_cimd_document,
    )

    # RFC 8252 §7.3 dynamic loopback port matching rules.
    assert _cimd_redirect_matches(
        "http://127.0.0.1:54321/callback", "http://127.0.0.1/callback"
    )
    assert _cimd_redirect_matches(
        "http://localhost:43123/callback", "http://localhost/callback"
    )
    assert not _cimd_redirect_matches(
        "http://127.0.0.1:54321/other", "http://127.0.0.1/callback"
    )
    assert not _cimd_redirect_matches(
        "http://localhost:54321/callback", "http://127.0.0.1/callback"
    )
    assert not _cimd_redirect_matches(
        "http://127.0.0.1:54321/callback", "http://127.0.0.1:9999/callback"
    )
    assert not _cimd_redirect_matches(
        "https://chatgpt.com:8443/callback", "https://chatgpt.com/callback"
    )

    # CIMD document validation rejects mismatched client_id and confidential auth methods.
    codex_client_id = "https://chatgpt.com/oauth/codex/client.json"
    with pytest.raises(ServiceError) as bad_id_err:
        _validate_cimd_document(
            codex_client_id,
            "http://127.0.0.1:54321/callback",
            {
                "client_id": "https://other.example/client.json",
                "redirect_uris": ["http://127.0.0.1/callback"],
                "token_endpoint_auth_method": "none",
            },
        )
    assert bad_id_err.value.code == "invalid_client"

    with pytest.raises(ServiceError) as bad_auth_err:
        _validate_cimd_document(
            codex_client_id,
            "http://127.0.0.1:54321/callback",
            {
                "client_id": codex_client_id,
                "redirect_uris": ["http://127.0.0.1/callback"],
                "token_endpoint_auth_method": "client_secret_basic",
            },
        )
    assert bad_auth_err.value.code == "invalid_client"

    # SSRF guard rejects private, loopback, link-local, CGNAT, and IPv4-mapped private DNS answers.
    for private_ip in (
        "127.0.0.1",
        "10.0.0.5",
        "169.254.169.254",
        "100.64.0.1",
        "::ffff:127.0.0.1",
        "fe80::1%eth0",
    ):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, family=0, type=0, _ip=private_ip: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (_ip, port))
            ],
        )
        with pytest.raises(ServiceError) as ssrf_err:
            asyncio.run(_ensure_public_dns_host("metadata.example.com", 443))
        assert ssrf_err.value.code == "invalid_client"

    # End-to-end OAuth authorize + token exchange for a Codex-style native CIMD client.
    tsuchi = FakeTsuchiOAuth()
    client = _make_client(tsuchi, root_path="/kadan")
    try:
        codex_doc = {
            "client_id": codex_client_id,
            "client_uri": "https://chatgpt.com/codex",
            "application_type": "native",
            "redirect_uris": [
                "http://127.0.0.1/callback",
                "http://localhost/callback",
            ],
            "token_endpoint_auth_method": "none",
            "token_endpoint_auth_methods_supported": ["none"],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "client_name": "Codex",
        }

        async def _codex_cimd_fetcher(url: str) -> dict[str, Any]:
            assert url == codex_client_id
            return codex_doc

        client.app.state.group_chat_cimd_fetcher = _codex_cimd_fetcher

        assert (
            client.post(
                "/api/auth/setup", json={"password": "owner-secret-password"}
            ).status_code
            == 201
        )
        funnel = {
            "Host": "kadan.tail.ts.net",
            "Tailscale-Funnel-Request": "?1",
            "X-Forwarded-For": "198.51.100.20",
        }
        login_res = client.post(
            "/api/auth/login",
            headers={**funnel, "Origin": "https://kadan.tail.ts.net"},
            json={"password": "owner-secret-password"},
        )
        assert login_res.status_code == 200
        session_cookie = login_res.cookies.get("kadan_session")
        assert session_cookie
        authed_funnel = {
            **funnel,
            "Cookie": f"kadan_session={session_cookie}",
            "Origin": "https://kadan.tail.ts.net",
        }

        verifier, challenge = _pkce_pair()
        loopback_redirect = "http://127.0.0.1:54321/callback"
        params = {
            "response_type": "code",
            "client_id": codex_client_id,
            "redirect_uri": loopback_redirect,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "codex-state",
            "scope": "group_chat",
        }

        consent = client.get(
            "/api/group-chat/oauth/authorize", headers=authed_funnel, params=params
        )
        assert consent.status_code == 200
        assert "Codex" in consent.text
        assert (
            "form-action 'self' http://127.0.0.1:54321"
            in consent.headers["content-security-policy"]
        )

        # Undeclared loopback path is rejected even for a valid CIMD document.
        bad_path = client.get(
            "/api/group-chat/oauth/authorize",
            headers=authed_funnel,
            params={**params, "redirect_uri": "http://127.0.0.1:54321/wrong"},
        )
        assert bad_path.status_code == 400

        approve = client.post(
            "/api/group-chat/oauth/authorize",
            headers=authed_funnel,
            follow_redirects=False,
            data={
                **params,
                "participant_mode": "new",
                "display_name": "Codex",
                "decision": "approve",
            },
        )
        assert approve.status_code == 303
        loc = urlsplit(approve.headers["location"])
        assert loc.scheme == "http"
        assert loc.netloc == "127.0.0.1:54321"
        assert loc.path == "/callback"
        auth_code = parse_qs(loc.query)["code"][0]

        tok = client.post(
            "/api/group-chat/oauth/token",
            headers=funnel,
            data={
                "grant_type": "authorization_code",
                "code": auth_code,
                "client_id": codex_client_id,
                "redirect_uri": loopback_redirect,
                "code_verifier": verifier,
            },
        )
        assert tok.status_code == 200
        access_token = tok.json()["access_token"]
        assert access_token.startswith("kdn_gco_")

        # The issued OAuth token authenticates against /mcp/group-chat.
        tools = client.post(
            "/mcp/group-chat",
            headers={**funnel, "Authorization": f"Bearer {access_token}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert tools.status_code == 200
        tool_names = {t["name"] for t in tools.json()["result"]["tools"]}
        assert "group_chat_send_message" in tool_names
        assert "direct_chat_send_message" in tool_names
    finally:
        client.__exit__(None, None, None)

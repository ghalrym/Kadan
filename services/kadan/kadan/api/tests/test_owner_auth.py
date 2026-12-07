"""Unit tests for Kadan owner authentication routes, CSRF, rate limiting, and OAuth consent gating."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import httpx
from fastapi.testclient import TestClient

from kadan.api.config import Settings
from kadan.api.owner_auth import (
    OWNER_SESSION_COOKIE,
    OwnerLoginRateLimiter,
    sanitize_next_path,
)
from kadan.api.server import create_app
from kadan.api.services import LocalServices


class _InMemoryOwnerTsuchi:
    """In-memory Tsuchi simulator for Kadan owner auth & Group Chat consent tests."""

    def __init__(self):
        now = datetime.now(UTC).isoformat()
        self.password: str | None = None
        self.password_updated_at: str | None = None
        self.sessions: dict[str, dict[str, Any]] = {}
        self.room_id = UUID("00000000-0000-0000-0000-000000000001")
        self.room = {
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
        self.oauth_clients: dict[str, dict[str, Any]] = {}
        self.oauth_codes: dict[str, dict[str, Any]] = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        now = datetime.now(UTC).isoformat()

        if path == "/api/owner-auth/status" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "configured": self.password is not None,
                    "created_at": self.password_updated_at,
                    "updated_at": self.password_updated_at,
                    "password_updated_at": self.password_updated_at,
                },
            )
        if path == "/api/owner-auth/password" and method == "PUT":
            body = json.loads(request.content)
            pw = body["password"]
            if len(pw) < 8:
                return httpx.Response(
                    422,
                    json={
                        "detail": "Use a password that is at least 8 characters long.",
                        "code": "password_too_short",
                    },
                )
            if body.get("fail_if_configured") and self.password is not None:
                return httpx.Response(
                    409,
                    json={
                        "detail": "Owner password already set.",
                        "code": "owner_auth_already_configured",
                    },
                )
            if body.get("require_current") and (
                self.password is None or body.get("current_password") != self.password
            ):
                return httpx.Response(
                    401,
                    json={
                        "detail": "Current password is incorrect.",
                        "code": "invalid_credentials",
                    },
                )
            self.password = pw
            self.password_updated_at = now
            if body.get("revoke_other_sessions"):
                keep = body.get("keep_session_id")
                for rec in self.sessions.values():
                    if keep is None or rec["id"] != keep:
                        rec["revoked_at"] = now
            return httpx.Response(
                200,
                json={
                    "configured": True,
                    "created_at": now,
                    "updated_at": now,
                    "password_updated_at": now,
                },
            )
        if path == "/api/owner-auth/password" and method == "DELETE":
            revoked = sum(1 for r in self.sessions.values() if r["revoked_at"] is None)
            for rec in self.sessions.values():
                rec["revoked_at"] = now
            self.password = None
            self.password_updated_at = None
            return httpx.Response(200, json={"revoked": revoked})
        if path == "/api/owner-auth/verify-password" and method == "POST":
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "configured": self.password is not None,
                    "valid": (
                        self.password is not None and body["password"] == self.password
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
                "kind": body.get("kind", "browser"),
                "machine_id": body.get("machine_id"),
                "revoked_at": None,
            }
            self.sessions[body["token_hash"]] = rec
            return httpx.Response(201, json=rec)
        if path == "/api/owner-auth/sessions/resolve" and method == "POST":
            body = json.loads(request.content)
            rec = self.sessions.get(body["token_hash"])
            if rec is None or rec["revoked_at"] is not None:
                return httpx.Response(200, json=None)
            return httpx.Response(200, json=rec)
        if path == "/api/owner-auth/sessions" and method == "GET":
            active = [r for r in self.sessions.values() if r["revoked_at"] is None]
            return httpx.Response(200, json=active)
        if path == "/api/owner-auth/sessions" and method == "DELETE":
            except_id = request.url.params.get("except_session_id")
            revoked = 0
            for rec in self.sessions.values():
                if rec["revoked_at"] is None and rec["id"] != except_id:
                    rec["revoked_at"] = now
                    revoked += 1
            return httpx.Response(200, json={"revoked": revoked})
        if path.startswith("/api/owner-auth/sessions/") and method == "DELETE":
            sid = path.rsplit("/", 1)[-1]
            for rec in self.sessions.values():
                if rec["id"] == sid:
                    rec["revoked_at"] = now
            return httpx.Response(204)

        # Group chat OAuth minimal support for consent gating tests
        if path == "/api/agents" and method == "GET":
            return httpx.Response(200, json=self.agents)
        if path == "/api/group-chat/rooms/default" and method == "GET":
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
            pid = str(uuid4())
            rec = {
                "id": pid,
                "room_id": str(self.room_id),
                "handle": body["display_name"].lower(),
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
            return httpx.Response(201, json=rec)
        if path == "/api/group-chat/oauth/clients" and method == "POST":
            body = json.loads(request.content)
            self.oauth_clients[body["client_id"]] = body
            return httpx.Response(201, json=body)
        if path.startswith("/api/group-chat/oauth/clients/") and method == "GET":
            cid = path.rsplit("/", 1)[-1]
            rec = self.oauth_clients.get(cid)
            if rec is None:
                return httpx.Response(404, json={"detail": "Not found"})
            return httpx.Response(200, json=rec)
        if path == "/api/group-chat/oauth/codes" and method == "POST":
            body = json.loads(request.content)
            self.oauth_codes[body["code_hash"]] = body
            return httpx.Response(201, json=body)

        return httpx.Response(404, json={"detail": f"Unhandled {method} {path}"})


def _make_client(tsuchi: _InMemoryOwnerTsuchi, *, root_path: str = "") -> TestClient:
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


def test_sanitize_next_path_prevents_open_redirects():
    assert sanitize_next_path("/kadan/api/group-chat/oauth/authorize?client_id=1") == (
        "/kadan/api/group-chat/oauth/authorize?client_id=1"
    )
    assert sanitize_next_path("https://evil.example/phish") == "/"
    assert sanitize_next_path("//evil.example/phish") == "/"
    assert sanitize_next_path("/ok\r\nSet-Cookie: bad=1") == "/"
    assert sanitize_next_path(r"/\evil.example") == "/"


def test_owner_auth_setup_login_sessions_password_change_and_logout():
    tsuchi = _InMemoryOwnerTsuchi()
    client = _make_client(tsuchi)
    remote = {
        "Host": "kadan.tail.ts.net",
        "X-Forwarded-Proto": "https",
        "X-Forwarded-For": "203.0.113.10",
    }
    try:
        # Initial status: local is authenticated + can_setup; remote is neither.
        local_st = client.get("/api/auth/status").json()
        assert local_st["configured"] is False
        assert local_st["authenticated"] is True
        assert local_st["is_local"] is True
        assert local_st["can_setup"] is True

        remote_st = client.get("/api/auth/status", headers=remote).json()
        assert remote_st["configured"] is False
        assert remote_st["authenticated"] is False
        assert remote_st["can_setup"] is False

        # Remote cannot set up owner password.
        remote_setup = client.post(
            "/api/auth/setup", headers=remote, json={"password": "strong-password-1"}
        )
        assert remote_setup.status_code == 403
        assert remote_setup.json()["code"] == "local_only"

        # Local setup succeeds.
        setup = client.post("/api/auth/setup", json={"password": "strong-password-1"})
        assert setup.status_code == 201
        assert setup.json()["configured"] is True

        # Remote login with wrong password returns 401.
        bad_login = client.post(
            "/api/auth/login", headers=remote, json={"password": "wrong-password"}
        )
        assert bad_login.status_code == 401
        assert bad_login.json()["code"] == "invalid_credentials"

        # Remote login with right password sets HttpOnly + SameSite=Lax + Secure cookie on HTTPS.
        login = client.post(
            "/api/auth/login",
            headers=remote,
            json={"password": "strong-password-1", "label": "Work Laptop"},
        )
        assert login.status_code == 200
        set_cookie = login.headers["set-cookie"]
        assert f"{OWNER_SESSION_COOKIE}=kdn_own_" in set_cookie
        assert "httponly" in set_cookie.lower()
        assert "samesite=lax" in set_cookie.lower()
        assert "secure" in set_cookie.lower()
        raw_token = login.cookies[OWNER_SESSION_COOKIE]
        sid_1 = login.json()["session_id"]

        # Create a second remote session.
        login_2 = client.post(
            "/api/auth/login",
            headers=remote,
            json={"password": "strong-password-1", "label": "Phone"},
        )
        assert login_2.status_code == 200
        sid_2 = login_2.json()["session_id"]

        # List sessions shows both and marks current session accurately.
        authed_remote = {
            **remote,
            "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
            "Origin": "https://kadan.tail.ts.net",
        }
        listed = client.get("/api/auth/sessions", headers=authed_remote).json()
        assert len(listed) == 2
        by_id = {s["id"]: s for s in listed}
        assert by_id[sid_1]["current"] is True
        assert by_id[sid_2]["current"] is False

        # CSRF check blocks cross-origin cookie POST even when X-Forwarded-Proto is absent (direct LAN HTTP!).
        lan_cookie = {
            "Host": "192.168.1.50:8000",
            "Cookie": f"{OWNER_SESSION_COOKIE}={raw_token}",
            "Origin": "http://evil.example",
        }
        csrf_blocked = client.post(
            "/api/auth/password",
            headers=lan_cookie,
            json={
                "current_password": "strong-password-1",
                "new_password": "new-password-2",
            },
        )
        assert csrf_blocked.status_code == 403
        assert csrf_blocked.json()["code"] == "csrf_origin_mismatch"

        # Remote password change requires current password and revokes other sessions.
        missing_cur = client.post(
            "/api/auth/password",
            headers=authed_remote,
            json={"new_password": "new-password-2", "revoke_other_sessions": True},
        )
        assert missing_cur.status_code == 401

        changed = client.post(
            "/api/auth/password",
            headers=authed_remote,
            json={
                "current_password": "strong-password-1",
                "new_password": "new-password-2",
                "revoke_other_sessions": True,
            },
        )
        assert changed.status_code == 200
        remaining = client.get("/api/auth/sessions", headers=authed_remote).json()
        assert [s["id"] for s in remaining] == [sid_1]

        # Logout revokes current session and clears cookie.
        out = client.post("/api/auth/logout", headers=authed_remote)
        assert out.status_code == 200
        assert (
            client.get("/api/auth/sessions", headers=authed_remote).status_code == 401
        )

        # Remote cannot delete owner password; local can.
        assert client.delete("/api/auth/password", headers=remote).status_code == 403
        deleted = client.delete("/api/auth/password")
        assert deleted.status_code == 200
        assert deleted.json()["configured"] is False
    finally:
        client.__exit__(None, None, None)


def test_owner_login_rate_limiter_enforces_429():
    tsuchi = _InMemoryOwnerTsuchi()
    client = _make_client(tsuchi)
    client.app.state.owner_login_rate_limiter = OwnerLoginRateLimiter(
        per_client_limit=2, global_limit=5, window_seconds=300
    )
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-For": "198.51.100.7"}
    try:
        assert (
            client.post(
                "/api/auth/setup", json={"password": "my-secret-pass"}
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/auth/login", headers=remote, json={"password": "bad"}
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/auth/login", headers=remote, json={"password": "bad"}
            ).status_code
            == 401
        )
        limited = client.post(
            "/api/auth/login", headers=remote, json={"password": "my-secret-pass"}
        )
        assert limited.status_code == 429
        assert limited.json()["code"] == "rate_limited"
        assert int(limited.headers["retry-after"]) >= 1
    finally:
        client.__exit__(None, None, None)


def test_group_chat_oauth_consent_form_signin_redirect_flow():
    tsuchi = _InMemoryOwnerTsuchi()
    client = _make_client(tsuchi, root_path="/kadan")
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-Proto": "https"}
    try:
        assert (
            client.post(
                "/api/auth/setup", json={"password": "owner-pass-99"}
            ).status_code
            == 201
        )
        redirect_uri = "https://chatgpt.com/connector_platform_oauth_redirect"
        reg = client.post(
            "/api/group-chat/oauth/register",
            json={"client_name": "ChatGPT", "redirect_uris": [redirect_uri]},
        )
        client_id = reg.json()["client_id"]
        verifier = "v" * 64
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "st-1",
            "scope": "group_chat",
        }

        # Direct unauthenticated POST cannot bypass consent gate or issue codes.
        unauth_post = client.post(
            "/api/group-chat/oauth/authorize",
            headers=remote,
            follow_redirects=False,
            data={
                **params,
                "participant_mode": "new",
                "display_name": "Attacker",
                "decision": "approve",
            },
        )
        assert unauth_post.status_code == 401
        assert not tsuchi.oauth_codes
        assert not tsuchi.participants

        # GET renders HTML sign-in page pointing to /kadan/api/auth/login-form.
        gate = client.get(
            "/api/group-chat/oauth/authorize", headers=remote, params=params
        )
        assert gate.status_code == 401
        assert 'action="/kadan/api/auth/login-form"' in gate.text

        # Submitting /api/auth/login-form sets session cookie and redirects back to authorize URL.
        next_target = (
            f"/kadan/api/group-chat/oauth/authorize?response_type=code&client_id={client_id}"
            f"&redirect_uri={redirect_uri}&code_challenge={challenge}"
            f"&code_challenge_method=S256&state=st-1&scope=group_chat"
        )
        form_login = client.post(
            "/api/auth/login-form",
            headers=remote,
            follow_redirects=False,
            data={"password": "owner-pass-99", "next": next_target},
        )
        assert form_login.status_code == 303
        assert form_login.headers["location"] == next_target
        cookie_val = form_login.cookies[OWNER_SESSION_COOKIE]

        # Now consent GET renders 200 and consent POST issues an authorization code.
        authed_headers = {
            **remote,
            "Cookie": f"{OWNER_SESSION_COOKIE}={cookie_val}",
            "Origin": "https://kadan.tail.ts.net",
        }
        consent = client.get(
            "/api/group-chat/oauth/authorize", headers=authed_headers, params=params
        )
        assert consent.status_code == 200
        assert "Connect ChatGPT" in consent.text

        approved = client.post(
            "/api/group-chat/oauth/authorize",
            headers=authed_headers,
            follow_redirects=False,
            data={
                **params,
                "participant_mode": "new",
                "display_name": "Helper",
                "decision": "approve",
            },
        )
        assert approved.status_code == 303
        qs = parse_qs(urlsplit(approved.headers["location"]).query)
        assert qs["code"][0].startswith("kdn_gcc_")
    finally:
        client.__exit__(None, None, None)


def test_work_device_token_endpoint_stores_a_durable_hashed_session():
    tsuchi = _InMemoryOwnerTsuchi()
    tsuchi.password = "work-owner-password"
    remote = {"Host": "kadan.tail.ts.net", "X-Forwarded-For": "198.51.100.7"}
    machine_id = str(uuid4())
    client = _make_client(tsuchi)
    try:
        denied = client.post(
            "/api/auth/work-device-token",
            headers=remote,
            json={"machine_id": machine_id, "password": "wrong"},
        )
        assert denied.status_code == 401
        response = client.post(
            "/api/auth/work-device-token",
            headers=remote,
            json={"machine_id": machine_id, "password": tsuchi.password},
        )
        assert response.status_code == 201
        body = response.json()
        assert body["machine_id"] == machine_id
        stored = tsuchi.sessions[hashlib.sha256(body["token"].encode()).hexdigest()]
        assert stored["id"] == body["session_id"]
        assert stored["expires_at"] is None
        assert stored["kind"] == "work_device"
        assert stored["machine_id"] == machine_id
    finally:
        client.__exit__(None, None, None)


def test_mobile_login_and_single_use_qr_pairing_flow():
    tsuchi = _InMemoryOwnerTsuchi()
    tsuchi.password = "mobile-owner-password"
    remote = {
        "Host": "kadan.tail.ts.net",
        "X-Forwarded-For": "198.51.100.42",
        "X-Kadan-Mobile-Platform": "ios",
    }
    funnel = {**remote, "Tailscale-Funnel-Request": "?1"}
    client = _make_client(tsuchi)
    try:
        # Mobile password login returns a revocable mobile_device Bearer token.
        bad = client.post(
            "/api/auth/mobile-login",
            headers=remote,
            json={"password": "wrong-password"},
        )
        assert bad.status_code == 401

        assert (
            client.post(
                "/api/auth/mobile-login",
                headers=funnel,
                json={"password": tsuchi.password},
            ).status_code
            == 404
        )

        logged_in = client.post(
            "/api/auth/mobile-login",
            headers=remote,
            json={"password": tsuchi.password},
        )
        assert logged_in.status_code == 200
        mobile_body = logged_in.json()
        assert mobile_body["token"].startswith("kdn_own_")
        stored = tsuchi.sessions[
            hashlib.sha256(mobile_body["token"].encode()).hexdigest()
        ]
        assert stored["kind"] == "mobile_device"
        assert stored["label"] == "Kadan on iPhone"

        # Local desktop issues a short-lived single-use QR pairing code.
        issued = client.post("/api/auth/pair")
        assert issued.status_code == 201
        pair_body = issued.json()
        assert len(pair_body["code"]) >= 20
        assert pair_body["host_name"]

        # Public Funnel cannot issue or redeem pairing codes.
        assert client.post("/api/auth/pair", headers=funnel).status_code == 404
        assert (
            client.post(
                "/api/auth/pair/redeem",
                headers=funnel,
                json={"code": pair_body["code"]},
            ).status_code
            == 404
        )

        # Phone redeems the code once and receives a mobile Bearer token.
        redeemed = client.post(
            "/api/auth/pair/redeem",
            headers={**remote, "X-Kadan-Mobile-Platform": "android"},
            json={"code": pair_body["code"]},
        )
        assert redeemed.status_code == 200
        redeemed_body = redeemed.json()
        assert redeemed_body["token"].startswith("kdn_own_")
        paired = tsuchi.sessions[
            hashlib.sha256(redeemed_body["token"].encode()).hexdigest()
        ]
        assert paired["kind"] == "mobile_device"
        assert paired["label"] == "Kadan on Android"

        # Single-use: redeeming the same code a second time fails.
        replay = client.post(
            "/api/auth/pair/redeem",
            headers=remote,
            json={"code": pair_body["code"]},
        )
        assert replay.status_code == 401
        assert replay.json()["code"] == "invalid_pairing_code"

        # Changing the password invalidates any pending pairing codes.
        second = client.post("/api/auth/pair").json()
        changed = client.post(
            "/api/auth/password",
            json={"new_password": "new-mobile-password", "revoke_other_sessions": True},
        )
        assert changed.status_code == 200
        after_change = client.post(
            "/api/auth/pair/redeem",
            headers=remote,
            json={"code": second["code"]},
        )
        assert after_change.status_code == 401
    finally:
        client.__exit__(None, None, None)

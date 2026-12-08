"""Unit tests for Tsuchi owner authentication and session storage."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi.testclient import TestClient
from tsuchi.config import Settings
from tsuchi.main import create_app
from tsuchi.models import (
    OwnerPasswordUpdate,
    OwnerSessionInput,
    WorkMachineHeartbeat,
    WorkMachineRegister,
)
from tsuchi.owner_passwords import hash_password, verify_password
from tsuchi.repository import Repository


def _hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_scrypt_password_hashing_and_verification():
    first = hash_password("correct horse battery staple")
    second = hash_password("correct horse battery staple")
    assert first != second  # Unique random salt per hash
    assert first.startswith("scrypt$16384$8$1$")
    assert verify_password("correct horse battery staple", first) is True
    assert verify_password("wrong password", first) is False
    assert verify_password("", first) is False
    assert verify_password("correct horse battery staple", "malformed") is False
    assert verify_password("correct horse battery staple", "pbkdf2$1$2$3$a$b") is False


def test_owner_auth_password_lifecycle_and_routes(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        # Initially unconfigured
        status = client.get("/api/owner-auth/status")
        assert status.status_code == 200
        assert status.json()["configured"] is False
        assert "password_hash" not in status.json()

        # Verify fails cleanly when unconfigured
        verify_unconf = client.post(
            "/api/owner-auth/verify-password", json={"password": "any-password"}
        )
        assert verify_unconf.status_code == 200
        assert verify_unconf.json() == {"valid": False, "configured": False}

        # Policy rejects short or blank passwords
        short = client.put(
            "/api/owner-auth/password",
            json={"password": "short", "fail_if_configured": True},
        )
        assert short.status_code == 422
        assert short.json()["code"] == "password_too_short"

        blank = client.put(
            "/api/owner-auth/password",
            json={"password": "        ", "fail_if_configured": True},
        )
        assert blank.status_code == 422
        assert blank.json()["code"] == "password_blank"

        # Initial setup succeeds
        created = client.put(
            "/api/owner-auth/password",
            json={"password": "my-strong-owner-pass", "fail_if_configured": True},
        )
        assert created.status_code == 200
        body = created.json()
        assert body["configured"] is True
        assert body["password_updated_at"] is not None
        assert "password_hash" not in body

        # Duplicate setup with fail_if_configured returns 409
        dup = client.put(
            "/api/owner-auth/password",
            json={"password": "another-strong-pass", "fail_if_configured": True},
        )
        assert dup.status_code == 409
        assert dup.json()["code"] == "owner_auth_already_configured"

        # Verify password checks against stored scrypt hash
        ok = client.post(
            "/api/owner-auth/verify-password",
            json={"password": "my-strong-owner-pass"},
        )
        assert ok.status_code == 200
        assert ok.json() == {"valid": True, "configured": True}

        bad = client.post(
            "/api/owner-auth/verify-password",
            json={"password": "wrong-owner-pass"},
        )
        assert bad.status_code == 200
        assert bad.json() == {"valid": False, "configured": True}

        # Confirm password is hashed at rest in SQLite, never plaintext
        with sqlite3.connect(tmp_path / "tsuchi.sqlite3") as db:
            stored = db.execute(
                "SELECT password_hash FROM owner_auth WHERE id = 1"
            ).fetchone()[0]
        assert "my-strong-owner-pass" not in stored
        assert stored.startswith("scrypt$")

        # Changing password with require_current rejects wrong current password
        wrong_change = client.put(
            "/api/owner-auth/password",
            json={
                "password": "updated-owner-pass-2",
                "current_password": "wrong-password",
                "require_current": True,
            },
        )
        assert wrong_change.status_code == 401
        assert wrong_change.json()["code"] == "invalid_credentials"

        # Changing password with valid current password succeeds
        good_change = client.put(
            "/api/owner-auth/password",
            json={
                "password": "updated-owner-pass-2",
                "current_password": "my-strong-owner-pass",
                "require_current": True,
            },
        )
        assert good_change.status_code == 200
        assert (
            client.post(
                "/api/owner-auth/verify-password",
                json={"password": "updated-owner-pass-2"},
            ).json()["valid"]
            is True
        )

        # Deleting password unconfigures owner auth
        deleted = client.delete("/api/owner-auth/password")
        assert deleted.status_code == 200
        assert client.get("/api/owner-auth/status").json()["configured"] is False


def test_owner_sessions_create_resolve_list_and_revoke(tmp_path, monkeypatch):
    import tsuchi.repository as repo_mod

    monkeypatch.setattr(repo_mod, "hash_password", lambda password: f"stub:{password}")
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        expires = (datetime.now(UTC) + timedelta(days=30)).isoformat()
        hash_a = _hash_token("kdn_own_session_a")
        hash_b = _hash_token("kdn_own_session_b")
        hash_expired = _hash_token("kdn_own_session_expired")

        s_a = client.post(
            "/api/owner-auth/sessions",
            json={
                "token_hash": hash_a,
                "label": "Chrome on Linux",
                "client_ip": "192.168.1.25",
                "expires_at": expires,
            },
        )
        assert s_a.status_code == 201
        session_a = s_a.json()
        assert "token_hash" not in session_a
        assert session_a["label"] == "Chrome on Linux"

        s_b = client.post(
            "/api/owner-auth/sessions",
            json={
                "token_hash": hash_b,
                "label": "Kadan Desktop",
                "client_ip": "100.64.0.12",
                "expires_at": expires,
            },
        )
        assert s_b.status_code == 201
        session_b = s_b.json()

        # Expired session cannot resolve and is excluded from active list
        past = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
        client.post(
            "/api/owner-auth/sessions",
            json={
                "token_hash": hash_expired,
                "label": "Old phone",
                "expires_at": past,
            },
        )
        assert (
            client.post(
                "/api/owner-auth/sessions/resolve",
                json={"token_hash": hash_expired},
            ).json()
            is None
        )

        # Active sessions resolve and appear in list
        resolved_a = client.post(
            "/api/owner-auth/sessions/resolve",
            json={"token_hash": hash_a},
        )
        assert resolved_a.status_code == 200
        assert resolved_a.json()["id"] == session_a["id"]

        listed = client.get("/api/owner-auth/sessions").json()
        assert {item["id"] for item in listed} == {session_a["id"], session_b["id"]}
        assert all("token_hash" not in item for item in listed)

        # Password change with keep_session_id revokes other sessions only
        client.put(
            "/api/owner-auth/password",
            json={
                "password": "initial-owner-password",
                "revoke_other_sessions": True,
                "keep_session_id": session_a["id"],
            },
        )
        assert (
            client.post(
                "/api/owner-auth/sessions/resolve", json={"token_hash": hash_a}
            ).json()["id"]
            == session_a["id"]
        )
        assert (
            client.post(
                "/api/owner-auth/sessions/resolve", json={"token_hash": hash_b}
            ).json()
            is None
        )

        # Create another session, revoke one, then revoke all
        hash_c = _hash_token("kdn_own_session_c")
        session_c = client.post(
            "/api/owner-auth/sessions",
            json={"token_hash": hash_c, "label": "Safari", "expires_at": expires},
        ).json()
        assert (
            client.delete(f"/api/owner-auth/sessions/{session_c['id']}").status_code
            == 204
        )
        assert (
            client.post(
                "/api/owner-auth/sessions/resolve", json={"token_hash": hash_c}
            ).json()
            is None
        )

        revoked_all = client.delete("/api/owner-auth/sessions")
        assert revoked_all.status_code == 200
        assert revoked_all.json()["revoked"] == 1
        assert client.get("/api/owner-auth/sessions").json() == []


def test_password_change_and_removal_revoke_work_device_tokens(tmp_path, monkeypatch):
    import tsuchi.repository as repo_mod

    monkeypatch.setattr(repo_mod, "hash_password", lambda password: f"stub:{password}")
    repository = Repository(tmp_path)
    repository.initialize()
    machine = repository.register_work_machine(
        WorkMachineRegister(id=uuid4(), role="remote", os="windows", hostname="laptop")
    )
    expires_at = datetime.now(UTC) + timedelta(days=1)

    def create_device_session(name):
        return repository.create_owner_session(
            OwnerSessionInput(
                kind="work_device", machine_id=machine.id, token_hash=_hash_token(name)
            )
        )

    repository.set_owner_password(OwnerPasswordUpdate(password="initial passphrase"))
    device = create_device_session("device")
    browser = repository.create_owner_session(
        OwnerSessionInput(token_hash=_hash_token("browser"), expires_at=expires_at)
    )
    repository.set_owner_password(
        OwnerPasswordUpdate(password="new passphrase", revoke_other_sessions=False)
    )
    assert repository.resolve_owner_session(_hash_token("device")) == device
    repository.set_owner_password(
        OwnerPasswordUpdate(password="next passphrase", keep_session_id=browser.id)
    )
    assert repository.resolve_owner_session(_hash_token("device")) is None
    assert repository.resolve_owner_session(_hash_token("browser")) == browser
    assert repository.get_work_machine(machine.id).status == "offline"

    repository.heartbeat_work_machine(machine.id, WorkMachineHeartbeat())
    next_device = create_device_session("next device")
    repository.set_owner_password(
        OwnerPasswordUpdate(password="last passphrase", keep_session_id=next_device.id)
    )
    assert repository.resolve_owner_session(_hash_token("next device")) is None
    assert repository.resolve_owner_session(_hash_token("browser")) is None

    repository.heartbeat_work_machine(machine.id, WorkMachineHeartbeat())
    create_device_session("final device")
    repository.create_owner_session(
        OwnerSessionInput(token_hash=_hash_token("last browser"), expires_at=expires_at)
    )
    assert repository.delete_owner_password().revoked == 2
    assert repository.resolve_owner_session(_hash_token("final device")) is None
    assert repository.resolve_owner_session(_hash_token("last browser")) is None
    assert repository.get_work_machine(machine.id).status == "offline"


def test_mobile_device_sessions_and_legacy_schema_upgrade(tmp_path, monkeypatch):
    import tsuchi.repository as repo_mod

    monkeypatch.setattr(repo_mod, "hash_password", lambda password: f"stub:{password}")
    repository = Repository(tmp_path)
    repository.initialize()

    # Simulate an existing DB created before 'mobile_device' existed in the CHECK constraint.
    with repository.connect(write=True) as db:
        db.execute("DROP TABLE owner_sessions")
        db.execute(
            """CREATE TABLE owner_sessions (
                id TEXT PRIMARY KEY,
                token_hash TEXT NOT NULL UNIQUE,
                label TEXT NOT NULL,
                client_ip TEXT,
                created_at TEXT NOT NULL,
                last_used_at TEXT NOT NULL,
                expires_at TEXT,
                revoked_at TEXT,
                kind TEXT NOT NULL DEFAULT 'browser' CHECK(kind IN ('browser', 'work_device')),
                machine_id TEXT REFERENCES work_machines(id) ON DELETE SET NULL,
                CHECK(kind != 'browser' OR expires_at IS NOT NULL)
            )"""
        )

    upgraded = Repository(tmp_path)
    upgraded.initialize()

    expires = datetime.now(UTC) + timedelta(days=90)
    mobile = upgraded.create_owner_session(
        OwnerSessionInput(
            kind="mobile_device",
            label="Kadan on iPhone",
            token_hash=_hash_token("mobile_phone_1"),
            expires_at=expires,
        )
    )
    assert mobile.kind == "mobile_device"
    assert mobile.label == "Kadan on iPhone"
    assert upgraded.list_owner_sessions(kind="mobile_device") == [mobile]

    # Password change with revoke_other_sessions revokes mobile sessions unless kept.
    upgraded.set_owner_password(OwnerPasswordUpdate(password="first-mobile-pass"))
    upgraded.set_owner_password(
        OwnerPasswordUpdate(password="second-mobile-pass", revoke_other_sessions=True)
    )
    assert upgraded.resolve_owner_session(_hash_token("mobile_phone_1")) is None

"""Tsuchi client for owner authentication and session management."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

if TYPE_CHECKING:
    from .services import LocalServices


class OwnerAuthClient:
    def __init__(self, services: LocalServices):
        self.services = services

    async def status(self) -> dict[str, Any]:
        return await self.services.json_request(
            "Tsuchi", "GET", "/api/owner-auth/status"
        )

    async def set_password(
        self,
        *,
        password: str,
        current_password: str | None = None,
        require_current: bool = False,
        fail_if_configured: bool = False,
        revoke_other_sessions: bool = True,
        keep_session_id: UUID | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "password": password,
            "current_password": current_password,
            "require_current": require_current,
            "fail_if_configured": fail_if_configured,
            "revoke_other_sessions": revoke_other_sessions,
            "keep_session_id": str(keep_session_id) if keep_session_id else None,
        }
        return await self.services.json_request(
            "Tsuchi", "PUT", "/api/owner-auth/password", json=payload
        )

    async def delete_password(self) -> dict[str, Any]:
        return await self.services.json_request(
            "Tsuchi", "DELETE", "/api/owner-auth/password"
        )

    async def verify_password(self, password: str) -> dict[str, Any]:
        return await self.services.json_request(
            "Tsuchi",
            "POST",
            "/api/owner-auth/verify-password",
            json={"password": password},
        )

    async def create_session(
        self,
        *,
        token_hash: str,
        label: str,
        client_ip: str | None,
        expires_at: datetime | None,
        kind: Literal["browser", "work_device", "mobile_device"] = "browser",
        machine_id: UUID | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "token_hash": token_hash,
            "label": label,
            "client_ip": client_ip,
            "expires_at": expires_at.isoformat() if expires_at else None,
        }
        if kind != "browser":
            payload["kind"] = kind
        if machine_id is not None:
            payload["machine_id"] = str(machine_id)
        return await self.services.json_request(
            "Tsuchi",
            "POST",
            "/api/owner-auth/sessions",
            json=payload,
        )

    async def resolve_session(
        self,
        token_hash: str,
        *,
        touch: bool = True,
        extend_ttl_seconds: int | None = None,
    ) -> dict[str, Any] | None:
        return await self.services.json_request(
            "Tsuchi",
            "POST",
            "/api/owner-auth/sessions/resolve",
            json={
                "token_hash": token_hash,
                "touch": touch,
                "extend_ttl_seconds": extend_ttl_seconds,
            },
        )

    async def list_sessions(self) -> list[dict[str, Any]]:
        result = await self.services.json_request(
            "Tsuchi", "GET", "/api/owner-auth/sessions"
        )
        return list(result) if isinstance(result, list) else []

    async def revoke_machine_sessions(self, machine_id: UUID) -> dict[str, Any]:
        return await self.services.json_request(
            "Tsuchi", "DELETE", f"/api/owner-auth/machines/{machine_id}/sessions"
        )

    async def revoke_session(self, session_id: UUID) -> None:
        await self.services.json_request(
            "Tsuchi", "DELETE", f"/api/owner-auth/sessions/{session_id}"
        )

    async def revoke_all_sessions(
        self, *, except_session_id: UUID | None = None
    ) -> dict[str, Any]:
        params = (
            {"except_session_id": str(except_session_id)}
            if except_session_id is not None
            else None
        )
        return await self.services.json_request(
            "Tsuchi", "DELETE", "/api/owner-auth/sessions", params=params
        )

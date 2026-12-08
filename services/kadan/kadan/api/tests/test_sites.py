"""Unit tests for Kadan Sites API, capability tokens, Tailscale shell, sandboxed content server, and per-site state."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from kadan.api.config import Settings
from kadan.api.owner_auth import OWNER_SESSION_COOKIE, PUBLIC_FUNNEL_HEADER
from kadan.api.server import create_app
from kadan.api.services import LocalServices
from kadan.api.sites import (
    KADAN_SITE_BRIDGE_CHANNEL,
    SITE_CONTENT_CSP,
    SITE_SANDBOX_FLAGS,
    SITE_TOKEN_PREFIX,
    SiteTokenStore,
    guess_site_media_type,
    normalize_site_html,
    validate_sites_next_path,
)


class _InMemorySitesTsuchi:
    """In-memory Tsuchi simulator for Sites, version bundles, site_state, and owner_auth."""

    def __init__(self) -> None:
        now = datetime.now(UTC).isoformat()
        self.password: str | None = None
        self.password_updated_at: str | None = None
        self.sessions: dict[str, dict[str, Any]] = {}
        self.agents: set[str] = {"kadan", "work"}
        self.sites: dict[str, dict[str, Any]] = {}
        self.versions: dict[str, dict[str, dict[str, Any]]] = {}
        self.version_blobs: dict[tuple[str, str], dict[str, bytes]] = {}
        self.state_values: dict[str, dict[str, dict[str, Any]]] = {}
        self.state_meta: dict[str, dict[str, Any]] = {}
        self._pw_counter = 0
        self._now_fallback = now

    def _next_timestamp(self) -> str:
        self._pw_counter += 1
        return (
            datetime.now(UTC) + timedelta(microseconds=self._pw_counter)
        ).isoformat()

    def _find_site(
        self, site_id: str, *, agent_key: str | None = None
    ) -> dict[str, Any] | None:
        site = self.sites.get(site_id)
        if site is None:
            return None
        if agent_key is not None and site["agent_key"] != agent_key:
            return None
        return site

    def _site_payload(self, site: dict[str, Any]) -> dict[str, Any]:
        sid = site["id"]
        cur_vid = site["current_version_id"]
        cur_ver = None
        if cur_vid is not None:
            v = self.versions.get(sid, {}).get(cur_vid)
            if v is not None:
                cur_ver = {k: val for k, val in v.items() if k != "files"}
        return {
            **site,
            "current_version": cur_ver,
            "state_revision": self.state_meta.get(sid, {}).get("revision", 0),
        }

    def _create_version(
        self,
        site_id: str,
        *,
        files: list[dict[str, Any]],
        entry_file: str,
        summary: str,
        source: str,
        activate: bool,
    ) -> dict[str, Any]:
        now = self._next_timestamp()
        site_versions = self.versions.setdefault(site_id, {})
        ver_num = (
            max((v["version_number"] for v in site_versions.values()), default=0) + 1
        )
        ver_id = str(uuid4())
        entries: list[dict[str, Any]] = []
        blobs: dict[str, bytes] = {}
        total_bytes = 0
        for item in files:
            path = item["path"]
            if item.get("content") is not None:
                raw = item["content"].encode("utf-8")
            else:
                raw = base64.b64decode(item["content_base64"])
            total_bytes += len(raw)
            blobs[path] = raw
            entries.append(
                {
                    "path": path,
                    "size_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "media_type": guess_site_media_type(path),
                }
            )
        entries.sort(key=lambda e: e["path"])
        version = {
            "id": ver_id,
            "site_id": site_id,
            "version_number": ver_num,
            "summary": summary,
            "entry_file": entry_file,
            "file_count": len(entries),
            "total_bytes": total_bytes,
            "source": source,
            "created_at": now,
            "files": entries,
        }
        site_versions[ver_id] = version
        self.version_blobs[(site_id, ver_id)] = blobs
        if activate:
            self.sites[site_id]["current_version_id"] = ver_id
            self.sites[site_id]["updated_at"] = now
        return version

    def _state_snapshot(self, site_id: str) -> dict[str, Any]:
        meta = self.state_meta.setdefault(site_id, {"revision": 0, "updated_at": None})
        items = self.state_values.setdefault(site_id, {})
        values = {k: v["value"] for k, v in items.items()}
        entries = list(items.values())
        return {
            "site_id": site_id,
            "revision": meta["revision"],
            "updated_at": meta["updated_at"],
            "values": values,
            "entries": entries,
            "key_count": len(entries),
            "total_bytes": sum(e["size_bytes"] for e in entries),
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        now = self._next_timestamp()

        # ── Owner Auth ───────────────────────────────────────────────────────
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
                        "detail": "Password must be at least 8 characters.",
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
            revoked = sum(
                1 for rec in self.sessions.values() if rec["revoked_at"] is None
            )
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
                "expires_at": body.get("expires_at"),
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
            active = [
                rec for rec in self.sessions.values() if rec["revoked_at"] is None
            ]
            return httpx.Response(200, json=active)
        if path == "/api/owner-auth/sessions" and method == "DELETE":
            keep = request.url.params.get("except_session_id")
            count = 0
            for rec in self.sessions.values():
                if rec["revoked_at"] is None and (keep is None or rec["id"] != keep):
                    rec["revoked_at"] = now
                    count += 1
            return httpx.Response(200, json={"revoked": count})
        m_rev = re.fullmatch(r"/api/owner-auth/sessions/([^/]+)", path)
        if m_rev and method == "DELETE":
            sid = m_rev.group(1)
            for rec in self.sessions.values():
                if rec["id"] == sid:
                    rec["revoked_at"] = now
            return httpx.Response(204)

        # ── Sites routes (normalize agent-scoped vs direct) ──────────────────
        agent_key: str | None = None
        sub = path
        m_agent = re.match(r"^/api/agents/([^/]+)(/sites.*)$", path)
        if m_agent:
            agent_key = unquote(m_agent.group(1))
            if agent_key not in self.agents:
                return httpx.Response(
                    404, json={"detail": f"Agent '{agent_key}' not found"}
                )
            sub = "/api" + m_agent.group(2)

        if sub == "/api/sites" and method == "GET":
            q = request.url.params.get("q", "").lower()
            filter_agent = agent_key or request.url.params.get("agent_key")
            matched = [
                self._site_payload(s)
                for s in self.sites.values()
                if (filter_agent is None or s["agent_key"] == filter_agent)
                and (
                    not q
                    or q in s["title"].lower()
                    or q in s["slug"].lower()
                    or q in s["description"].lower()
                )
            ]
            return httpx.Response(200, json=matched)

        if sub == "/api/sites" and method == "POST":
            assert agent_key is not None
            body = json.loads(request.content)
            slug = body["slug"]
            if any(s["slug"] == slug for s in self.sites.values()):
                return httpx.Response(
                    409, json={"detail": f"Site slug '{slug}' already exists"}
                )
            site_id = str(uuid4())
            site = {
                "id": site_id,
                "agent_key": agent_key,
                "slug": slug,
                "title": body["title"],
                "description": body.get("description", ""),
                "current_version_id": None,
                "created_at": now,
                "updated_at": now,
            }
            self.sites[site_id] = site
            self.state_meta[site_id] = {"revision": 0, "updated_at": None}
            self.state_values[site_id] = {}
            if body.get("files"):
                self._create_version(
                    site_id,
                    files=body["files"],
                    entry_file=body.get("entry_file", "index.html"),
                    summary=body.get("summary", ""),
                    source=body.get("source", "agent"),
                    activate=True,
                )
            return httpx.Response(201, json=self._site_payload(site))

        m_slug = re.fullmatch(r"/api/sites/by-slug/([^/]+)", sub)
        if m_slug and method == "GET":
            slug = unquote(m_slug.group(1))
            filter_agent = agent_key or request.url.params.get("agent_key")
            for s in self.sites.values():
                if s["slug"] == slug and (
                    filter_agent is None or s["agent_key"] == filter_agent
                ):
                    return httpx.Response(200, json=self._site_payload(s))
            return httpx.Response(404, json={"detail": "Site not found"})

        m_site = re.fullmatch(r"/api/sites/([^/]+)", sub)
        if m_site:
            site = self._find_site(m_site.group(1), agent_key=agent_key)
            if site is None:
                return httpx.Response(404, json={"detail": "Site not found"})
            if method == "GET":
                return httpx.Response(200, json=self._site_payload(site))
            if method in {"PUT", "PATCH"}:
                body = json.loads(request.content)
                if "slug" in body and body["slug"] is not None:
                    if any(
                        s["slug"] == body["slug"] and s["id"] != site["id"]
                        for s in self.sites.values()
                    ):
                        return httpx.Response(409, json={"detail": "Slug taken"})
                    site["slug"] = body["slug"]
                if "title" in body and body["title"] is not None:
                    site["title"] = body["title"]
                if "description" in body and body["description"] is not None:
                    site["description"] = body["description"]
                site["updated_at"] = now
                return httpx.Response(200, json=self._site_payload(site))
            if method == "DELETE":
                sid = site["id"]
                self.sites.pop(sid, None)
                self.versions.pop(sid, None)
                self.state_meta.pop(sid, None)
                self.state_values.pop(sid, None)
                return httpx.Response(204)

        m_vers = re.fullmatch(r"/api/sites/([^/]+)/versions", sub)
        if m_vers:
            site = self._find_site(m_vers.group(1), agent_key=agent_key)
            if site is None:
                return httpx.Response(404, json={"detail": "Site not found"})
            if method == "GET":
                vers = sorted(
                    self.versions.get(site["id"], {}).values(),
                    key=lambda v: v["version_number"],
                    reverse=True,
                )
                return httpx.Response(
                    200,
                    json=[
                        {k: val for k, val in v.items() if k != "files"} for v in vers
                    ],
                )
            if method == "POST":
                body = json.loads(request.content)
                created = self._create_version(
                    site["id"],
                    files=body["files"],
                    entry_file=body.get("entry_file", "index.html"),
                    summary=body.get("summary", ""),
                    source=body.get("source", "agent"),
                    activate=body.get("activate", True),
                )
                return httpx.Response(201, json=created)

        m_ver = re.fullmatch(r"/api/sites/([^/]+)/versions/([^/]+)", sub)
        if m_ver and method == "GET":
            site = self._find_site(m_ver.group(1), agent_key=agent_key)
            if site is None:
                return httpx.Response(404, json={"detail": "Site not found"})
            ver = self.versions.get(site["id"], {}).get(m_ver.group(2))
            if ver is None:
                return httpx.Response(404, json={"detail": "Version not found"})
            return httpx.Response(200, json=ver)

        m_vfiles = re.fullmatch(r"/api/sites/([^/]+)/versions/([^/]+)/files", sub)
        if m_vfiles and method == "GET":
            site = self._find_site(m_vfiles.group(1), agent_key=agent_key)
            if site is None:
                return httpx.Response(404, json={"detail": "Site not found"})
            ver = self.versions.get(site["id"], {}).get(m_vfiles.group(2))
            if ver is None:
                return httpx.Response(404, json={"detail": "Version not found"})
            return httpx.Response(200, json=ver["files"])

        m_vfile = re.fullmatch(r"/api/sites/([^/]+)/versions/([^/]+)/files/(.+)", sub)
        if m_vfile and method == "GET":
            site = self._find_site(m_vfile.group(1), agent_key=agent_key)
            if site is None:
                return httpx.Response(404, json={"detail": "Site not found"})
            rel = unquote(m_vfile.group(3))
            blobs = self.version_blobs.get((site["id"], m_vfile.group(2)), {})
            if rel not in blobs:
                return httpx.Response(404, json={"detail": "File not found"})
            return httpx.Response(
                200,
                content=blobs[rel],
                headers={"Content-Type": guess_site_media_type(rel)},
            )

        m_cfiles = re.fullmatch(r"/api/sites/([^/]+)/files", sub)
        if m_cfiles and method == "GET":
            site = self._find_site(m_cfiles.group(1), agent_key=agent_key)
            if site is None or site["current_version_id"] is None:
                return httpx.Response(404, json={"detail": "No active version"})
            ver = self.versions[site["id"]][site["current_version_id"]]
            return httpx.Response(200, json=ver["files"])

        m_cfile = re.fullmatch(r"/api/sites/([^/]+)/files/(.+)", sub)
        if m_cfile and method == "GET":
            site = self._find_site(m_cfile.group(1), agent_key=agent_key)
            if site is None or site["current_version_id"] is None:
                return httpx.Response(404, json={"detail": "No active version"})
            rel = unquote(m_cfile.group(2))
            blobs = self.version_blobs.get((site["id"], site["current_version_id"]), {})
            if rel not in blobs:
                return httpx.Response(404, json={"detail": "File not found"})
            return httpx.Response(
                200,
                content=blobs[rel],
                headers={"Content-Type": guess_site_media_type(rel)},
            )

        m_rb = re.fullmatch(r"/api/sites/([^/]+)/rollback", sub)
        if m_rb and method == "POST":
            site = self._find_site(m_rb.group(1), agent_key=agent_key)
            if site is None:
                return httpx.Response(404, json={"detail": "Site not found"})
            body = json.loads(request.content)
            vers = self.versions.get(site["id"], {})
            target = None
            if body.get("version_id"):
                target = vers.get(body["version_id"])
            elif body.get("version_number") is not None:
                for v in vers.values():
                    if v["version_number"] == body["version_number"]:
                        target = v
                        break
            if target is None:
                return httpx.Response(404, json={"detail": "Version not found"})
            site["current_version_id"] = target["id"]
            site["updated_at"] = now
            return httpx.Response(200, json=self._site_payload(site))

        # ── site_state routes ────────────────────────────────────────────────
        m_state = re.fullmatch(r"/api/sites/([^/]+)/state", sub)
        if m_state:
            site = self._find_site(m_state.group(1), agent_key=agent_key)
            if site is None:
                return httpx.Response(404, json={"detail": "Site not found"})
            sid = site["id"]
            meta = self.state_meta.setdefault(sid, {"revision": 0, "updated_at": None})
            items = self.state_values.setdefault(sid, {})
            if method == "GET":
                return httpx.Response(200, json=self._state_snapshot(sid))
            if method == "PUT":
                body = json.loads(request.content)
                exp = body.get("expected_revision")
                if exp is not None and exp != meta["revision"]:
                    return httpx.Response(
                        409,
                        json={
                            "detail": "State revision conflict",
                            "code": "version_conflict",
                        },
                    )
                items.clear()
                for k, v in body.get("values", {}).items():
                    encoded = json.dumps(v).encode("utf-8")
                    items[k] = {
                        "key": k,
                        "value": v,
                        "size_bytes": len(encoded),
                        "updated_at": now,
                    }
                meta["revision"] += 1
                meta["updated_at"] = now
                return httpx.Response(200, json=self._state_snapshot(sid))
            if method == "PATCH":
                body = json.loads(request.content)
                exp = body.get("expected_revision")
                if exp is not None and exp != meta["revision"]:
                    return httpx.Response(
                        409,
                        json={
                            "detail": "State revision conflict",
                            "code": "version_conflict",
                        },
                    )
                for k in body.get("delete_keys", []):
                    items.pop(k, None)
                for k, v in body.get("values", {}).items():
                    encoded = json.dumps(v).encode("utf-8")
                    items[k] = {
                        "key": k,
                        "value": v,
                        "size_bytes": len(encoded),
                        "updated_at": now,
                    }
                meta["revision"] += 1
                meta["updated_at"] = now
                return httpx.Response(200, json=self._state_snapshot(sid))
            if method == "DELETE":
                exp_raw = request.url.params.get("expected_revision")
                if exp_raw is not None and int(exp_raw) != meta["revision"]:
                    return httpx.Response(
                        409,
                        json={
                            "detail": "State revision conflict",
                            "code": "version_conflict",
                        },
                    )
                items.clear()
                meta["revision"] += 1
                meta["updated_at"] = now
                return httpx.Response(200, json=self._state_snapshot(sid))

        m_skey = re.fullmatch(r"/api/sites/([^/]+)/state/([^/]+)", sub)
        if m_skey:
            site = self._find_site(m_skey.group(1), agent_key=agent_key)
            if site is None:
                return httpx.Response(404, json={"detail": "Site not found"})
            sid = site["id"]
            skey = unquote(m_skey.group(2))
            meta = self.state_meta.setdefault(sid, {"revision": 0, "updated_at": None})
            items = self.state_values.setdefault(sid, {})
            if method == "GET":
                entry = items.get(skey)
                if entry is None:
                    return httpx.Response(
                        404, json={"detail": f"State key '{skey}' not found"}
                    )
                return httpx.Response(
                    200, json={**entry, "site_id": sid, "revision": meta["revision"]}
                )
            if method == "PUT":
                body = json.loads(request.content)
                exp = body.get("expected_revision")
                if exp is not None and exp != meta["revision"]:
                    return httpx.Response(
                        409,
                        json={
                            "detail": "State revision conflict",
                            "code": "version_conflict",
                        },
                    )
                val = body["value"]
                encoded = json.dumps(val).encode("utf-8")
                items[skey] = {
                    "key": skey,
                    "value": val,
                    "size_bytes": len(encoded),
                    "updated_at": now,
                }
                meta["revision"] += 1
                meta["updated_at"] = now
                return httpx.Response(
                    200,
                    json={**items[skey], "site_id": sid, "revision": meta["revision"]},
                )
            if method == "DELETE":
                exp_raw = request.url.params.get("expected_revision")
                if exp_raw is not None and int(exp_raw) != meta["revision"]:
                    return httpx.Response(
                        409,
                        json={
                            "detail": "State revision conflict",
                            "code": "version_conflict",
                        },
                    )
                existed = items.pop(skey, None) is not None
                if existed:
                    meta["revision"] += 1
                    meta["updated_at"] = now
                return httpx.Response(
                    200,
                    json={
                        "site_id": sid,
                        "key": skey,
                        "deleted": existed,
                        "revision": meta["revision"],
                        "updated_at": meta["updated_at"],
                    },
                )

        return httpx.Response(
            404, json={"detail": f"Unhandled mock route: {method} {path}"}
        )


def _make_client(
    tsuchi: _InMemorySitesTsuchi, *, root_path: str = ""
) -> tuple[Any, TestClient]:
    settings = Settings(
        tsuchi_url="http://tsuchi.test", hikari_url="http://hikari.test"
    )
    app = create_app(settings)
    transport = httpx.MockTransport(tsuchi.handle)
    async_client = httpx.AsyncClient(transport=transport)
    app.state.services = LocalServices(async_client, settings)
    app.state.site_token_store = SiteTokenStore()
    return app, TestClient(app, root_path=root_path, raise_server_exceptions=True)


def _remote_headers(
    *,
    host: str = "mybox.tailnet.ts.net",
    cookie: str | None = None,
    origin: str | None = None,
    sec_fetch_site: str | None = None,
) -> dict[str, str]:
    headers = {
        "Host": host,
        "X-Forwarded-For": "100.64.0.42",
        "X-Forwarded-Proto": "https",
    }
    if cookie:
        headers["Cookie"] = f"{OWNER_SESSION_COOKIE}={cookie}"
    if origin is not None:
        headers["Origin"] = origin
    if sec_fetch_site is not None:
        headers["Sec-Fetch-Site"] = sec_fetch_site
    return headers


def _setup_password_and_login(
    client: TestClient, password: str = "super-secret-pass"
) -> tuple[str, str]:
    setup = client.post("/api/auth/setup", json={"password": password})
    assert setup.status_code == 201
    login = client.post(
        "/api/auth/login",
        json={"password": password, "label": "Phone Safari"},
        headers=_remote_headers(),
    )
    assert login.status_code == 200
    cookie = login.cookies.get(OWNER_SESSION_COOKIE)
    assert cookie
    session_id = login.json()["session_id"]
    return cookie, session_id


def _create_sample_site(
    client: TestClient,
    *,
    slug: str = "groceries",
    title: str = "Weekly Groceries",
    agent_key: str = "kadan",
    files: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    bundle = files or [
        {
            "path": "index.html",
            "content": (
                "<!doctype html><html><head><title>Groceries</title>"
                '<link rel="stylesheet" href="/assets/app.css?v=1">'
                '<script type="module" src="/assets/app.js"></script>'
                "</head><body>"
                '<img src="/img/logo.svg" srcset="/img/a.png 1x, /img/b.png 2x">'
                '<a href="/docs">Docs</a><a href="/">Home</a>'
                '<a href="/missing/page">Missing</a>'
                "<script>const raw = 'src=\"/assets/app.js\"';</script>"
                "</body></html>"
            ),
        },
        {"path": "assets/app.css", "content": "body { color: #fff; }"},
        {"path": "assets/app.js", "content": "console.log('site-authored-js');"},
        {"path": "img/logo.svg", "content": "<svg></svg>"},
        {
            "path": "img/a.png",
            "content_base64": base64.b64encode(b"\x89PNG\r\n\x1a\nA").decode("ascii"),
        },
        {
            "path": "img/b.png",
            "content_base64": base64.b64encode(b"\x89PNG\r\n\x1a\nB").decode("ascii"),
        },
        {
            "path": "docs/index.html",
            "content": '<html><head></head><body><h1>Docs</h1><script src="/assets/app.js"></script></body></html>',
        },
    ]
    res = client.post(
        f"/api/agents/{agent_key}/sites",
        json={
            "slug": slug,
            "title": title,
            "description": "Shared shopping list",
            "summary": "Initial release",
            "files": bundle,
        },
    )
    assert res.status_code == 201, res.text
    return res.json()


def _assert_content_security_headers(
    res: httpx.Response, *, expect_html: bool = False
) -> None:
    assert res.headers.get("content-security-policy") == SITE_CONTENT_CSP
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("referrer-policy") == "no-referrer"
    assert res.headers.get("cache-control") == "private, no-store"
    if expect_html:
        assert res.headers.get("content-type", "").startswith("text/html")


async def _raw_asgi_call(
    app: Any,
    *,
    path: str,
    raw_path: bytes,
    headers: dict[str, str] | None = None,
    method: str = "GET",
    root_path: str = "",
    state: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    status = 0
    resp_headers: dict[str, str] = {}
    body = bytearray()
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": raw_path,
        "root_path": root_path,
        "query_string": b"",
        "headers": [
            (k.lower().encode("latin1"), v.encode("latin1"))
            for k, v in (headers or {}).items()
        ],
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 8000),
    }
    if state is not None:
        scope["state"] = state

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
            for k, v in message.get("headers") or ():
                resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
        elif message["type"] == "http.response.body":
            body.extend(message.get("body") or b"")

    await app(scope, receive, send)
    return status, resp_headers, bytes(body)


# ── 1. Management API & Owner Auth / CSRF / Funnel isolation ─────────────────


def test_sites_management_crud_versions_rollback_and_delete():
    tsuchi = _InMemorySitesTsuchi()
    _, client = _make_client(tsuchi)

    # Create via direct /api/sites
    direct = client.post(
        "/api/sites",
        json={
            "slug": "budget",
            "title": "Monthly Budget",
            "files": [
                {
                    "path": "index.html",
                    "content": "<html><head></head><body>v1</body></html>",
                }
            ],
        },
    )
    assert direct.status_code == 201
    site_id = direct.json()["id"]
    v1_id = direct.json()["current_version_id"]

    # List & search
    listed = client.get("/api/sites", params={"q": "budget"})
    assert listed.status_code == 200
    assert [s["slug"] for s in listed.json()] == ["budget"]

    # Read by ID & by slug (direct and agent-scoped)
    assert client.get(f"/api/sites/{site_id}").json()["title"] == "Monthly Budget"
    assert client.get("/api/sites/by-slug/budget").json()["id"] == site_id
    assert client.get(f"/api/agents/kadan/sites/{site_id}").status_code == 200
    assert client.get("/api/agents/kadan/sites/by-slug/budget").status_code == 200

    # Update metadata
    updated = client.patch(
        f"/api/sites/{site_id}", json={"title": "Family Budget", "description": "2026"}
    )
    assert updated.status_code == 200
    assert updated.json()["title"] == "Family Budget"

    # Publish v2
    v2 = client.post(
        f"/api/sites/{site_id}/versions",
        json={
            "summary": "Add charts",
            "files": [
                {
                    "path": "index.html",
                    "content": "<html><head></head><body>v2</body></html>",
                }
            ],
        },
    )
    assert v2.status_code == 201
    v2_id = v2.json()["id"]
    assert v2.json()["version_number"] == 2

    versions = client.get(f"/api/sites/{site_id}/versions")
    assert versions.status_code == 200
    assert [v["version_number"] for v in versions.json()] == [2, 1]

    v2_detail = client.get(f"/api/sites/{site_id}/versions/{v2_id}")
    assert v2_detail.status_code == 200
    assert [f["path"] for f in v2_detail.json()["files"]] == ["index.html"]

    assert client.get(f"/api/sites/{site_id}/files").status_code == 200
    assert client.get(f"/api/sites/{site_id}/versions/{v1_id}/files").status_code == 200

    # Rollback to v1
    rolled = client.post(f"/api/sites/{site_id}/rollback", json={"version_number": 1})
    assert rolled.status_code == 200
    assert rolled.json()["current_version_id"] == v1_id

    # Mint session, then delete site -> token immediately revoked
    sess = client.post(f"/api/sites/{site_id}/session")
    assert sess.status_code == 201
    token = sess.json()["token"]
    assert client.get(f"/api/sites/content/{token}/budget/").status_code == 200

    deleted = client.delete(f"/api/sites/{site_id}")
    assert deleted.status_code == 204
    after_delete = client.get(f"/api/sites/content/{token}/budget/")
    assert after_delete.status_code == 401
    _assert_content_security_headers(after_delete)


def test_sites_api_enforces_owner_auth_csrf_and_funnel_isolation():
    tsuchi = _InMemorySitesTsuchi()
    _, client = _make_client(tsuchi)
    site = _create_sample_site(client)
    site_id = site["id"]
    cookie, _ = _setup_password_and_login(client)

    # Unauthenticated remote caller blocked with 401
    assert client.get("/api/sites", headers=_remote_headers()).status_code == 401
    assert (
        client.post(
            f"/api/sites/{site_id}/session", headers=_remote_headers()
        ).status_code
        == 401
    )
    assert (
        client.get(f"/api/sites/{site_id}/state", headers=_remote_headers()).status_code
        == 401
    )

    # Authenticated remote GET succeeds
    assert (
        client.get("/api/sites", headers=_remote_headers(cookie=cookie)).status_code
        == 200
    )

    # Cross-site cookie POST blocked by CSRF
    cross_site = client.post(
        f"/api/sites/{site_id}/session",
        headers=_remote_headers(
            cookie=cookie,
            origin="https://evil.example",
            sec_fetch_site="cross-site",
        ),
    )
    assert cross_site.status_code == 403
    assert cross_site.json()["code"] == "csrf_cross_site"

    # Sandboxed iframe opaque-origin POST on loopback blocked by CSRF
    opaque_csrf = client.put(
        f"/api/sites/{site_id}/state/theme",
        json={"value": "dark"},
        headers={"Origin": "null", "Sec-Fetch-Site": "cross-site"},
    )
    assert opaque_csrf.status_code == 403

    # Same-origin cookie POST succeeds
    same_origin = client.post(
        f"/api/sites/{site_id}/session",
        headers=_remote_headers(
            cookie=cookie,
            origin="https://mybox.tailnet.ts.net",
            sec_fetch_site="same-origin",
        ),
    )
    assert same_origin.status_code == 201
    token = same_origin.json()["token"]

    # Public Tailscale Funnel is strictly 404 everywhere on Sites surface
    funnel = {PUBLIC_FUNNEL_HEADER: "1", "Host": "mybox.tailnet.ts.net"}
    assert client.get("/api/sites", headers=funnel).status_code == 404
    assert client.get("/sites/groceries/", headers=funnel).status_code == 404
    assert client.get(f"/api/sites/{site_id}/state", headers=funnel).status_code == 404
    funnel_content = client.get(
        f"/api/sites/content/{token}/groceries/", headers=funnel
    )
    assert funnel_content.status_code == 404
    _assert_content_security_headers(funnel_content)


# ── 2. Capability token scoping, version pinning, expiry, and revocation ─────


def test_capability_token_scoping_version_pinning_and_expiry(monkeypatch):
    tsuchi = _InMemorySitesTsuchi()
    app, client = _make_client(tsuchi, root_path="/kadan")
    site_a = _create_sample_site(client, slug="alpha", title="Alpha")
    site_b = _create_sample_site(client, slug="beta", title="Beta")

    v1_id = site_a["current_version_id"]
    v2 = client.post(
        f"/api/sites/{site_a['id']}/versions",
        json={
            "summary": "v2",
            "files": [
                {
                    "path": "index.html",
                    "content": "<html><head></head><body>V2 LIVE</body></html>",
                }
            ],
        },
    ).json()
    assert v2["version_number"] == 2

    # Unpinned session serves latest active v2 and includes mounted root_path
    sess_live = client.post(f"/api/sites/{site_a['id']}/session")
    assert sess_live.status_code == 201
    assert sess_live.headers["cache-control"] == "no-store"
    live_data = sess_live.json()
    assert live_data["token"].startswith(SITE_TOKEN_PREFIX)
    assert (
        live_data["content_url"]
        == f"/kadan/api/sites/content/{live_data['token']}/alpha/"
    )
    assert live_data["shell_url"] == "/sites/alpha/"

    res_live = client.get(f"/api/sites/content/{live_data['token']}/alpha/")
    assert res_live.status_code == 200
    assert "V2 LIVE" in res_live.text

    # Pinned v1 session serves historical snapshot v1
    sess_v1 = client.post(
        f"/api/sites/{site_a['id']}/session",
        json={"version_id": v1_id, "ttl_seconds": 60},
    )
    assert sess_v1.status_code == 201
    v1_token = sess_v1.json()["token"]
    res_v1 = client.get(f"/api/sites/content/{v1_token}/alpha/")
    assert res_v1.status_code == 200
    assert "Groceries" in res_v1.text
    assert "V2 LIVE" not in res_v1.text

    # Cross-site version pinning rejected with 404
    bad_pin = client.post(
        f"/api/sites/{site_a['id']}/session",
        json={"version_id": site_b["current_version_id"]},
    )
    assert bad_pin.status_code == 404

    # Token scoped strictly to site A cannot read site B's slug
    cross_slug = client.get(f"/api/sites/content/{live_data['token']}/beta/")
    assert cross_slug.status_code == 403
    assert cross_slug.json()["code"] == "site_scope_mismatch"
    _assert_content_security_headers(cross_slug)

    # Local-minted token cannot be used from a remote request
    remote_reuse = client.get(
        f"/api/sites/content/{live_data['token']}/alpha/", headers=_remote_headers()
    )
    assert remote_reuse.status_code == 401
    assert remote_reuse.json()["code"] == "site_token_scope_mismatch"

    # Expiry invalidates token
    import kadan.api.sites as sites_mod

    real_mono = sites_mod.time.monotonic
    monkeypatch.setattr(sites_mod.time, "monotonic", lambda: real_mono() + 120.0)
    expired = client.get(f"/api/sites/content/{v1_token}/alpha/")
    assert expired.status_code == 401
    assert expired.json()["code"] == "site_token_invalid"
    _assert_content_security_headers(expired)
    assert app.state.site_token_store.lookup(v1_token) is None


def test_capability_tokens_revoked_on_logout_session_revoke_password_change_and_removal():
    tsuchi = _InMemorySitesTsuchi()
    _, client = _make_client(tsuchi)
    site = _create_sample_site(client, slug="tracker")
    site_id = site["id"]

    # Create two remote owner sessions (phone + tablet)
    cookie1, sid1 = _setup_password_and_login(client, "initial-password-1")
    login2 = client.post(
        "/api/auth/login",
        json={"password": "initial-password-1", "label": "Tablet"},
        headers=_remote_headers(),
    )
    assert login2.status_code == 200
    cookie2 = login2.cookies.get(OWNER_SESSION_COOKIE)
    assert cookie2
    sid2 = login2.json()["session_id"]

    # Mint site tokens from both remote sessions
    tok1 = client.post(
        f"/api/sites/{site_id}/session",
        headers=_remote_headers(cookie=cookie1, origin="https://mybox.tailnet.ts.net"),
    ).json()["token"]
    tok2 = client.post(
        f"/api/sites/{site_id}/session",
        headers=_remote_headers(cookie=cookie2, origin="https://mybox.tailnet.ts.net"),
    ).json()["token"]

    assert (
        client.get(
            f"/api/sites/content/{tok1}/tracker/", headers=_remote_headers()
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/api/sites/content/{tok2}/tracker/", headers=_remote_headers()
        ).status_code
        == 200
    )

    # 1. Logout session 1 -> tok1 invalidated immediately, tok2 still works
    logout = client.post(
        "/api/auth/logout",
        headers=_remote_headers(cookie=cookie1, origin="https://mybox.tailnet.ts.net"),
    )
    assert logout.status_code == 200
    assert (
        client.get(
            f"/api/sites/content/{tok1}/tracker/", headers=_remote_headers()
        ).status_code
        == 401
    )
    assert (
        client.get(
            f"/api/sites/content/{tok2}/tracker/", headers=_remote_headers()
        ).status_code
        == 200
    )

    # 2. Out-of-band Tsuchi session revocation (bypassing Kadan /api/auth) invalidates live token
    login3 = client.post(
        "/api/auth/login",
        json={"password": "initial-password-1", "label": "Phone 2"},
        headers=_remote_headers(),
    )
    cookie3 = login3.cookies.get(OWNER_SESSION_COOKIE)
    sid3 = login3.json()["session_id"]
    tok3 = client.post(
        f"/api/sites/{site_id}/session",
        headers=_remote_headers(cookie=cookie3, origin="https://mybox.tailnet.ts.net"),
    ).json()["token"]
    assert (
        client.get(
            f"/api/sites/content/{tok3}/tracker/", headers=_remote_headers()
        ).status_code
        == 200
    )
    for rec in tsuchi.sessions.values():
        if rec["id"] == sid3:
            rec["revoked_at"] = datetime.now(UTC).isoformat()
    revoked_oob = client.get(
        f"/api/sites/content/{tok3}/tracker/", headers=_remote_headers()
    )
    assert revoked_oob.status_code == 401
    assert revoked_oob.json()["code"] == "site_token_revoked"

    # 3. Revoke session 2 via Kadan API -> tok2 invalidated
    assert sid1 != sid2
    rev = client.delete(f"/api/auth/sessions/{sid2}")
    assert rev.status_code == 204
    assert (
        client.get(
            f"/api/sites/content/{tok2}/tracker/", headers=_remote_headers()
        ).status_code
        == 401
    )

    # 4. Password change invalidates active tokens (even if revoke_other_sessions=False)
    login4 = client.post(
        "/api/auth/login",
        json={"password": "initial-password-1", "label": "Phone 3"},
        headers=_remote_headers(),
    )
    cookie4 = login4.cookies.get(OWNER_SESSION_COOKIE)
    tok4 = client.post(
        f"/api/sites/{site_id}/session",
        headers=_remote_headers(cookie=cookie4, origin="https://mybox.tailnet.ts.net"),
    ).json()["token"]
    assert (
        client.get(
            f"/api/sites/content/{tok4}/tracker/", headers=_remote_headers()
        ).status_code
        == 200
    )
    pw_change = client.post(
        "/api/auth/password",
        json={
            "current_password": "initial-password-1",
            "new_password": "new-password-2222",
            "revoke_other_sessions": False,
        },
        headers=_remote_headers(cookie=cookie4, origin="https://mybox.tailnet.ts.net"),
    )
    assert pw_change.status_code == 200
    assert (
        client.get(
            f"/api/sites/content/{tok4}/tracker/", headers=_remote_headers()
        ).status_code
        == 401
    )

    # 5. Password removal invalidates active local & remote tokens
    tok5 = client.post(
        f"/api/sites/{site_id}/session",
        headers=_remote_headers(cookie=cookie4, origin="https://mybox.tailnet.ts.net"),
    ).json()["token"]
    local_tok = client.post(f"/api/sites/{site_id}/session").json()["token"]
    assert client.get(f"/api/sites/content/{local_tok}/tracker/").status_code == 200
    assert client.delete("/api/auth/password").status_code == 200
    assert (
        client.get(
            f"/api/sites/content/{tok5}/tracker/", headers=_remote_headers()
        ).status_code
        == 401
    )
    assert client.get(f"/api/sites/content/{local_tok}/tracker/").status_code == 401


@pytest.mark.anyio
async def test_capability_token_checks_scope_state_owner_auth():
    tsuchi = _InMemorySitesTsuchi()
    app, client = _make_client(tsuchi)
    site = _create_sample_site(client, slug="scope-test")
    _setup_password_and_login(client)
    local_tok = client.post(f"/api/sites/{site['id']}/session").json()["token"]

    # Mutated scope["state"]["owner_auth"] password_updated_at revokes token
    status, headers, body = await _raw_asgi_call(
        app,
        path=f"/api/sites/content/{local_tok}/scope-test/",
        raw_path=f"/api/sites/content/{local_tok}/scope-test/".encode(),
        state={
            "owner_auth": {
                "authenticated": True,
                "is_local": True,
                "configured": True,
                "password_updated_at": "2099-01-01T00:00:00+00:00",
            }
        },
    )
    assert status == 401
    assert json.loads(body)["code"] == "site_token_revoked"
    assert headers["content-security-policy"] == SITE_CONTENT_CSP


# ── 3. Private Tailscale direct shell & sign-in redirect safety ──────────────


def test_tailscale_shell_redirects_unauthenticated_and_normalizes_trailing_slash():
    tsuchi = _InMemorySitesTsuchi()
    _, client = _make_client(tsuchi, root_path="/kadan")
    site = _create_sample_site(
        client,
        slug="groceries",
        title='Groceries </script><script>alert("xss")</script>',
    )
    cookie, _ = _setup_password_and_login(client)

    # Unauthenticated remote GET /sites/groceries -> 303 to /?next=/sites/groceries/
    unauth_bare = client.get(
        "/sites/groceries", headers=_remote_headers(), follow_redirects=False
    )
    assert unauth_bare.status_code == 303
    assert unauth_bare.headers["cache-control"] == "no-store"
    assert unauth_bare.headers["x-frame-options"] == "DENY"
    parsed_loc = urlsplit(unauth_bare.headers["location"])
    assert parsed_loc.path == "/"
    assert parse_qs(parsed_loc.query)["next"] == ["/sites/groceries/"]

    # Unauthenticated nested route preserves subpath + query in validated next param
    unauth_nested = client.get(
        "/sites/groceries/docs/guide?tab=2",
        headers=_remote_headers(),
        follow_redirects=False,
    )
    assert unauth_nested.status_code == 303
    assert unauth_nested.headers["x-frame-options"] == "DENY"
    assert parse_qs(urlsplit(unauth_nested.headers["location"]).query)["next"] == [
        "/sites/groceries/docs/guide?tab=2"
    ]

    # Authenticated bare /sites/groceries normalizes to trailing slash
    auth_bare = client.get(
        "/sites/groceries?sort=asc",
        headers=_remote_headers(cookie=cookie),
        follow_redirects=False,
    )
    assert auth_bare.status_code == 307
    assert auth_bare.headers["location"] == "/sites/groceries/?sort=asc"
    assert auth_bare.headers["cache-control"] == "no-store"
    assert auth_bare.headers["x-frame-options"] == "DENY"

    # Authenticated shell renders minimal trusted parent page with zero site-authored JS
    shell = client.get("/sites/groceries/", headers=_remote_headers(cookie=cookie))
    assert shell.status_code == 200
    assert shell.headers["x-frame-options"] == "DENY"
    assert shell.headers["cache-control"] == "private, no-store"
    assert shell.headers["x-content-type-options"] == "nosniff"
    assert shell.headers["referrer-policy"] == "no-referrer"
    assert "frame-ancestors 'none'" in shell.headers["content-security-policy"]
    assert "frame-src 'self'" in shell.headers["content-security-policy"]

    # Zero site-authored JS in parent shell, sandbox iframe present, XSS title safely escaped
    assert "site-authored-js" not in shell.text
    assert '</script><script>alert("xss")' not in shell.text
    assert f'sandbox="{SITE_SANDBOX_FLAGS}"' in shell.text
    assert KADAN_SITE_BRIDGE_CHANNEL in shell.text
    assert site["id"] in shell.text
    assert "/api/sites/" in shell.text
    assert "/session" in shell.text

    # Extract minted token from iframe src and confirm it loads the site content!
    src_match = re.search(
        r'src="/kadan/api/sites/content/(kdn_site_[A-Za-z0-9_-]+)/groceries/"',
        shell.text,
    )
    assert src_match is not None
    minted_token = src_match.group(1)
    iframe_res = client.get(
        f"/api/sites/content/{minted_token}/groceries/", headers=_remote_headers()
    )
    assert iframe_res.status_code == 200
    _assert_content_security_headers(iframe_res, expect_html=True)

    # HEAD on shell succeeds without body
    head_res = client.head("/sites/groceries/", headers=_remote_headers(cookie=cookie))
    assert head_res.status_code == 200
    assert head_res.content == b""

    # Nonexistent site slug returns clean 404 HTML with security headers
    missing = client.get("/sites/no-such-site/", headers=_remote_headers(cookie=cookie))
    assert missing.status_code == 404
    assert missing.headers["x-frame-options"] == "DENY"
    assert "Site not found" in missing.text


def test_validate_sites_next_path_blocks_open_redirects():
    assert validate_sites_next_path("/sites/groceries/") == "/sites/groceries/"
    assert (
        validate_sites_next_path("/sites/groceries/docs?tab=1")
        == "/sites/groceries/docs?tab=1"
    )
    for bad in (
        None,
        "",
        "/",
        "/kadan/api/sites",
        "https://evil.example/sites/groceries/",
        "//evil.example/sites/groceries/",
        "/sites//groceries/",
        "/sites/groceries/../../etc/passwd",
        "/sites/groceries/%2e%2e/secret",
        "/sites/groceries\\evil",
        "/sites/bad..slug/",
        "/sites/groceries/\r\nLocation: https://evil.example",
        " /sites/groceries/",
    ):
        assert validate_sites_next_path(bad) is None


# ── 4. Sandboxed content server, HTML normalization, window.kadanSite & traversal ──


def test_content_server_html_normalization_kadan_site_injection_and_nested_routes():
    tsuchi = _InMemorySitesTsuchi()
    _, client = _make_client(tsuchi, root_path="/kadan")
    site = _create_sample_site(client, slug="groceries")
    token = client.post(f"/api/sites/{site['id']}/session").json()["token"]
    base = f"/kadan/api/sites/content/{token}/groceries/"

    # Root HTML
    res = client.get(f"/api/sites/content/{token}/groceries/")
    assert res.status_code == 200
    _assert_content_security_headers(res, expect_html=True)

    # Root-relative assets in bundle are rewritten to content base
    assert f'href="{base}assets/app.css?v=1"' in res.text
    assert f'src="{base}assets/app.js"' in res.text
    assert f'src="{base}img/logo.svg"' in res.text
    assert f'srcset="{base}img/a.png 1x, {base}img/b.png 2x"' in res.text
    assert f'href="{base}docs"' in res.text
    assert f'href="{base}"' in res.text

    # Nonexistent root-relative paths and <script> string literals are NOT rewritten
    assert 'href="/missing/page"' in res.text
    assert """const raw = 'src="/assets/app.js"';""" in res.text

    # Read-only window.kadanSite client script injected cleanly after <head>
    assert 'Object.defineProperty(window, "kadanSite"' in res.text
    assert "writable: false" in res.text
    assert "window.parent.postMessage" in res.text
    for method_name in ("get:", "getAll:", "set:", "patch:", "delete:", "subscribe:"):
        assert method_name in res.text
    assert res.text.index('Object.defineProperty(window, "kadanSite"') < res.text.index(
        f'src="{base}assets/app.js"'
    )

    # Nested directory index.html works with and without trailing slash
    for nested_url in (
        f"/api/sites/content/{token}/groceries/docs",
        f"/api/sites/content/{token}/groceries/docs/",
    ):
        nested = client.get(nested_url)
        assert nested.status_code == 200
        _assert_content_security_headers(nested, expect_html=True)
        assert "<h1>Docs</h1>" in nested.text
        assert f'src="{base}assets/app.js"' in nested.text
        assert 'Object.defineProperty(window, "kadanSite"' in nested.text

    # Static non-HTML assets serve deterministic MIME types without script injection
    js_res = client.get(f"/api/sites/content/{token}/groceries/assets/app.js")
    assert js_res.status_code == 200
    _assert_content_security_headers(js_res)
    assert js_res.headers["content-type"].startswith("application/javascript")
    assert "kadanSite" not in js_res.text

    css_res = client.get(f"/api/sites/content/{token}/groceries/assets/app.css")
    assert css_res.status_code == 200
    assert css_res.headers["content-type"].startswith("text/css")

    png_res = client.get(f"/api/sites/content/{token}/groceries/img/a.png")
    assert png_res.status_code == 200
    assert png_res.headers["content-type"] == "image/png"
    assert png_res.content == b"\x89PNG\r\n\x1a\nA"

    # HEAD on static file returns headers + Content-Length + empty body
    head_js = client.head(f"/api/sites/content/{token}/groceries/assets/app.js")
    assert head_js.status_code == 200
    _assert_content_security_headers(head_js)
    assert head_js.content == b""
    assert int(head_js.headers["content-length"]) == len(js_res.content)

    # Missing file returns 404 with security headers
    not_found = client.get(f"/api/sites/content/{token}/groceries/nope.txt")
    assert not_found.status_code == 404
    _assert_content_security_headers(not_found)


def test_normalize_site_html_edge_cases():
    bundle = {"index.html", "assets/main.js", "style.css"}
    base = "/kadan/api/sites/content/kdn_site_tok/demo/"

    # HTML without <head>, with comments containing <head>, external & protocol-relative URLs
    raw = (
        "<!doctype html><!-- <head>fake</head> --><html><body>"
        '<img src="https://example.com/a.png">'
        '<script src="//cdn.example.com/lib.js"></script>'
        '<script src="/assets/main.js"></script>'
        '<link href="./style.css">'
        "</body></html>"
    )
    out = normalize_site_html(raw, content_base=base, bundle_paths=bundle)
    assert "<!-- <head>fake</head> -->" in out
    assert 'src="https://example.com/a.png"' in out
    assert 'src="//cdn.example.com/lib.js"' in out
    assert f'src="{base}assets/main.js"' in out
    assert 'href="./style.css"' in out
    assert out.count('Object.defineProperty(window, "kadanSite"') == 1


@pytest.mark.anyio
async def test_content_server_and_shell_reject_traversal_and_unsafe_paths():
    tsuchi = _InMemorySitesTsuchi()
    app, client = _make_client(tsuchi)
    site = _create_sample_site(client, slug="groceries")
    token = client.post(f"/api/sites/{site['id']}/session").json()["token"]

    unsafe_suffixes = [
        b"../secret.txt",
        b"%2e%2e/secret.txt",
        b"%252e%252e/secret.txt",
        b"assets/../../secret.txt",
        b"assets\\app.js",
        b"assets%5capp.js",
        b"assets//app.js",
        b"CON.txt",
        b"NUL",
        b"COM1.html",
        b"file.",
        b"bad:name.txt",
    ]
    for suffix in unsafe_suffixes:
        raw_path = f"/api/sites/content/{token}/groceries/".encode() + suffix
        path = unquote(raw_path.decode("latin1"))
        status, headers, _ = await _raw_asgi_call(app, path=path, raw_path=raw_path)
        assert status == 400, f"Expected 400 for {suffix!r}, got {status}"
        assert headers["content-security-policy"] == SITE_CONTENT_CSP
        assert headers["x-content-type-options"] == "nosniff"

    # Traversal on /sites/{slug}/... shell route also rejected strictly
    shell_status, shell_headers, _ = await _raw_asgi_call(
        app,
        path="/sites/groceries/../secret",
        raw_path=b"/sites/groceries/%2e%2e/secret",
    )
    assert shell_status == 400
    assert shell_headers["x-frame-options"] == "DENY"


# ── 5. Scoped per-site state CRUD & revision SSE sync ────────────────────────


def test_site_state_crud_optimistic_concurrency_and_agent_scoped_routes():
    tsuchi = _InMemorySitesTsuchi()
    _, client = _make_client(tsuchi)
    site = _create_sample_site(client, slug="checklist")
    sid = site["id"]

    # Initial empty snapshot
    init = client.get(f"/api/sites/{sid}/state")
    assert init.status_code == 200
    assert init.headers["cache-control"] == "no-store"
    assert init.json()["revision"] == 0
    assert init.json()["values"] == {}

    # Put single key (including JSON null value)
    put_key = client.put(
        f"/api/sites/{sid}/state/milk", json={"value": {"bought": True}}
    )
    assert put_key.status_code == 200
    assert put_key.json()["revision"] == 1
    assert put_key.json()["value"] == {"bought": True}

    put_null = client.put(f"/api/sites/{sid}/state/note", json={"value": None})
    assert put_null.status_code == 200
    assert put_null.json()["value"] is None
    assert put_null.json()["revision"] == 2

    # Get single key
    got = client.get(f"/api/sites/{sid}/state/milk")
    assert got.status_code == 200
    assert got.json()["value"] == {"bought": True}

    # Patch state with expected_revision check
    conflict = client.patch(
        f"/api/sites/{sid}/state",
        json={"values": {"eggs": 12}, "expected_revision": 0},
    )
    assert conflict.status_code == 409

    patched = client.patch(
        f"/api/sites/{sid}/state",
        json={"values": {"eggs": 12}, "delete_keys": ["note"], "expected_revision": 2},
    )
    assert patched.status_code == 200
    assert patched.json()["revision"] == 3
    assert patched.json()["values"] == {"milk": {"bought": True}, "eggs": 12}

    # Delete single key via agent-scoped route
    deleted_key = client.delete(f"/api/agents/kadan/sites/{sid}/state/eggs")
    assert deleted_key.status_code == 200
    assert deleted_key.json()["deleted"] is True
    assert deleted_key.json()["revision"] == 4

    # Replace whole state
    replaced = client.put(
        f"/api/sites/{sid}/state",
        json={"values": {"bread": False}, "expected_revision": 4},
    )
    assert replaced.status_code == 200
    assert replaced.json()["revision"] == 5
    assert replaced.json()["values"] == {"bread": False}

    # Clear all state
    cleared = client.delete(f"/api/sites/{sid}/state", params={"expected_revision": 5})
    assert cleared.status_code == 200
    assert cleared.json()["revision"] == 6
    assert cleared.json()["values"] == {}


def test_site_state_sse_initial_snapshot_and_live_revision_sync():
    tsuchi = _InMemorySitesTsuchi()
    app, client = _make_client(tsuchi)
    app.state.site_state_sse_poll_seconds = 0.05
    site = _create_sample_site(client, slug="sync-list")
    sid = site["id"]

    client.put(f"/api/sites/{sid}/state/item1", json={"value": "apples"})

    # One-shot SSE emits initial snapshot
    sse = client.get(f"/api/sites/{sid}/state/events", params={"once": "true"})
    assert sse.status_code == 200
    assert sse.headers["content-type"].startswith("text/event-stream")
    assert "id: 1" in sse.text
    assert "event: state" in sse.text
    assert '"apples"' in sse.text

    # Passing Last-Event-ID at current revision with once=true yields empty stream
    sse_caught_up = client.get(
        f"/api/sites/{sid}/state/events",
        params={"once": "true"},
        headers={"Last-Event-ID": "1"},
    )
    assert sse_caught_up.status_code == 200
    assert sse_caught_up.text == ""


@pytest.mark.anyio
async def test_site_state_sse_streams_live_updates_across_clients():
    tsuchi = _InMemorySitesTsuchi()
    app, client = _make_client(tsuchi)
    app.state.site_state_sse_poll_seconds = 0.2
    site = _create_sample_site(client, slug="live-sync")
    sid = site["id"]

    received: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    disconnect = asyncio.Event()
    status_code = 0

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            text = (message.get("body") or b"").decode("utf-8")
            for line in text.splitlines():
                if line.startswith("data: "):
                    await received.put(json.loads(line[6:]))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/api/sites/{sid}/state/events",
        "raw_path": f"/api/sites/{sid}/state/events".encode(),
        "root_path": "",
        "query_string": b"max_events=2",
        "headers": [(b"host", b"127.0.0.1:8000")],
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 8000),
    }

    sse_task = asyncio.create_task(app(scope, receive, send))
    first = await asyncio.wait_for(received.get(), timeout=2.0)
    assert status_code == 200
    assert first["revision"] == 0

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as async_client:
        write_res = await async_client.put(
            f"/api/sites/{sid}/state/checked", json={"value": True}
        )
        assert write_res.status_code == 200

    second = await asyncio.wait_for(received.get(), timeout=2.0)
    assert second["revision"] == 1
    assert second["values"] == {"checked": True}
    await asyncio.wait_for(sse_task, timeout=2.0)


def test_sites_root_redirect_and_invalid_token_formats():
    tsuchi = _InMemorySitesTsuchi()
    _, client = _make_client(tsuchi)
    _create_sample_site(client, slug="demo")

    for root_url in ("/sites", "/sites/"):
        res = client.get(root_url, follow_redirects=False)
        assert res.status_code == 303
        assert res.headers["location"] == "/"
        assert res.headers["cache-control"] == "no-store"
        assert res.headers["x-frame-options"] == "DENY"

    # Malformed or unknown tokens rejected with defense-in-depth headers
    for bad_token in (
        "not-a-site-token",
        "kdn_site_short",
        f"{SITE_TOKEN_PREFIX}{'a' * 40}",
    ):
        res = client.get(f"/api/sites/content/{bad_token}/demo/")
        assert res.status_code == 401
        assert res.json()["code"] == "site_token_invalid"
        _assert_content_security_headers(res)

    # Bare /api/sites/content/{token}/{slug} (without trailing slash) also serves entry_file
    site = client.get("/api/sites/by-slug/demo").json()
    token = client.post(f"/api/sites/{site['id']}/session").json()["token"]
    bare = client.get(f"/api/sites/content/{token}/demo")
    assert bare.status_code == 200
    _assert_content_security_headers(bare, expect_html=True)
    assert 'Object.defineProperty(window, "kadanSite"' in bare.text


@pytest.mark.anyio
async def test_site_state_sse_closes_when_remote_session_revoked():
    tsuchi = _InMemorySitesTsuchi()
    app, client = _make_client(tsuchi)
    app.state.site_state_sse_poll_seconds = 0.05
    site = _create_sample_site(client, slug="revoke-sse")
    sid = site["id"]
    cookie, session_id = _setup_password_and_login(client)

    received: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    disconnect = asyncio.Event()

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            text = (message.get("body") or b"").decode("utf-8")
            for line in text.splitlines():
                if line.startswith("data: "):
                    await received.put(json.loads(line[6:]))

    headers = _remote_headers(cookie=cookie)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/api/sites/{sid}/state/events",
        "raw_path": f"/api/sites/{sid}/state/events".encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            (k.lower().encode("latin1"), v.encode("latin1")) for k, v in headers.items()
        ],
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 8000),
    }

    sse_task = asyncio.create_task(app(scope, receive, send))
    first = await asyncio.wait_for(received.get(), timeout=2.0)
    assert first["revision"] == 0

    # Revoke remote session -> SSE stream exits cleanly
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as async_client:
        rev = await async_client.delete(f"/api/auth/sessions/{session_id}")
        assert rev.status_code == 204
    await asyncio.wait_for(sse_task, timeout=2.0)

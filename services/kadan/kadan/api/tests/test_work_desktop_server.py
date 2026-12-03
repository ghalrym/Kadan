"""Unit tests for the Kadan app's local Work sidecar server."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[4]
for extra in (ROOT / "services" / "tsuchi", ROOT / "services" / "kadan"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from kadan.api.config import Settings as KadanSettings  # noqa: E402
from kadan.work.desktop_server import (  # noqa: E402
    create_desktop_work_app,
    derive_upstream_urls,
)
from kadan.work.lifetime import SidecarLifetime  # noqa: E402
from tsuchi.config import Settings as TsuchiSettings  # noqa: E402
from tsuchi.main import create_app as create_tsuchi_app  # noqa: E402


def test_derive_upstream_urls():
    assert derive_upstream_urls("http://192.168.0.19:8000/") == (
        "http://192.168.0.19:8000/tsuchi",
        "http://192.168.0.19:8000/hikari",
    )
    assert derive_upstream_urls("192.168.0.19:8000") == (
        "http://192.168.0.19:8000/tsuchi",
        "http://192.168.0.19:8000/hikari",
    )


@pytest.mark.anyio
async def test_desktop_work_server_health_browse_and_upstream_retarget(tmp_path):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    sample_project = tmp_path / "my-local-repo"
    sample_project.mkdir()

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app), base_url="http://tsuchi"
        ) as tsuchi_client,
    ):
        desktop_app = create_desktop_work_app(
            KadanSettings(tsuchi_url="http://tsuchi", hikari_url="http://hikari"),
            start_runner=False,
            http_client=tsuchi_client,
        )
        async with (
            desktop_app.router.lifespan_context(desktop_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=desktop_app),
                base_url="http://desktop-work",
            ) as api,
        ):
            health = (await api.get("/api/work/health")).json()
            assert health["status"] == "ok"
            assert health["mode"] == "desktop"
            assert health["tsuchi_url"] == "http://tsuchi"

            browsed = (
                await api.get(
                    "/api/work/filesystem/browse", params={"path": str(tmp_path)}
                )
            ).json()
            assert any(e["name"] == "my-local-repo" for e in browsed["entries"])

            retargeted = (
                await api.put(
                    "/api/work/upstream",
                    json={"active_host": "http://10.0.0.5:8630/"},
                )
            ).json()
            assert retargeted["tsuchi_url"] == "http://10.0.0.5:8630/tsuchi"
            assert retargeted["hikari_url"] == "http://10.0.0.5:8630/hikari"


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _leased_app(tsuchi_client, lifetime, exits):
    return create_desktop_work_app(
        KadanSettings(
            tsuchi_url="http://tsuchi", hikari_url="http://hikari", app_version="1.2.3"
        ),
        start_runner=False,
        http_client=tsuchi_client,
        lifetime=lifetime,
        request_exit=lambda: exits.append(lifetime.state),
    )


@pytest.mark.anyio
async def test_sidecar_without_a_lease_has_no_lifetime_controls(tmp_path):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app), base_url="http://tsuchi"
        ) as tsuchi_client,
    ):
        desktop_app = create_desktop_work_app(
            KadanSettings(tsuchi_url="http://tsuchi", hikari_url="http://hikari"),
            start_runner=False,
            http_client=tsuchi_client,
        )
        async with (
            desktop_app.router.lifespan_context(desktop_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=desktop_app),
                base_url="http://desktop-work",
            ) as api,
        ):
            health = (await api.get("/api/work/health")).json()
            assert health["instance_id"] is None
            assert health["lifetime"] is None
            assert health["active_runs"] == 0
            for action in ("lease", "retire", "stop"):
                missing = await api.post(f"/api/work/lifetime/{action}")
                assert missing.status_code in {404, 405}


@pytest.mark.anyio
async def test_sidecar_lease_retire_and_stop_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(SidecarLifetime, "CHECK_SECONDS", 3600.0)
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    clock = _Clock()
    lifetime = SidecarLifetime("sidecar-a", clock=clock)
    exits: list[str] = []
    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app), base_url="http://tsuchi"
        ) as tsuchi_client,
    ):
        desktop_app = _leased_app(tsuchi_client, lifetime, exits)
        async with (
            desktop_app.router.lifespan_context(desktop_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=desktop_app),
                base_url="http://desktop-work",
            ) as api,
        ):
            runner = desktop_app.state.work_presence.runner
            # Let the watchdog take its first look, then it sleeps for the whole test.
            for _ in range(5):
                await asyncio.sleep(0)
            health = (await api.get("/api/work/health")).json()
            assert health["instance_id"] == "sidecar-a"
            assert health["app_version"] == "1.2.3"
            assert health["lifetime"] == "owned"

            # Reading health is not a renewal: only the app's lease keeps it owned.
            clock.now += SidecarLifetime.LEASE_SECONDS
            assert lifetime.should_exit(0) is False
            assert (await api.get("/api/work/health")).json()["lifetime"] == "unowned"

            renewed = (await api.post("/api/work/lifetime/lease")).json()
            assert renewed == {"lifetime": "owned", "active_runs": 0}
            assert runner.accepting_runs is True

            # A busy sidecar finishes its turn when asked to retire.
            busy_thread = uuid4()
            runner._active[busy_thread] = SimpleNamespace(
                cancelled=False, session=None, task=None
            )
            retired = (await api.post("/api/work/lifetime/retire")).json()
            assert retired == {"lifetime": "retiring", "active_runs": 1}
            assert runner.accepting_runs is False
            assert exits == []

            # Updating only app_version must not tear down the active runner.
            await api.put(
                "/api/work/upstream",
                json={"active_host": "http://10.0.0.5:8630/", "app_version": "1.2.3"},
            )
            retargeted_runner = desktop_app.state.work_presence.runner
            assert retargeted_runner is not runner
            assert retargeted_runner.accepting_runs is False
            await api.put(
                "/api/work/upstream",
                json={"active_host": "http://10.0.0.5:8630/", "app_version": "1.2.4"},
            )
            assert desktop_app.state.work_presence.runner is retargeted_runner
            assert (await api.get("/api/work/health")).json()["app_version"] == "1.2.4"

            # Retiring an idle sidecar requests exit immediately without waiting for the watchdog.
            idle_retired = (await api.post("/api/work/lifetime/retire")).json()
            assert idle_retired == {"lifetime": "retiring", "active_runs": 0}
            assert exits == ["retiring"]

            stopped = (await api.post("/api/work/lifetime/stop")).json()
            assert stopped["lifetime"] == "stopping"
            assert exits == ["retiring", "stopping"]


@pytest.mark.anyio
async def test_sidecar_asks_to_exit_when_the_app_stays_away(tmp_path, monkeypatch):
    monkeypatch.setattr(SidecarLifetime, "CHECK_SECONDS", 0.0)
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    clock = _Clock()
    lifetime = SidecarLifetime("sidecar-b", clock=clock)
    exits: list[str] = []
    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app), base_url="http://tsuchi"
        ) as tsuchi_client,
    ):
        desktop_app = _leased_app(tsuchi_client, lifetime, exits)
        async with desktop_app.router.lifespan_context(desktop_app):
            runner = desktop_app.state.work_presence.runner
            for _ in range(5):
                await asyncio.sleep(0)
            assert exits == []
            assert runner.accepting_runs is True

            clock.now += SidecarLifetime.LEASE_SECONDS
            for _ in range(5):
                await asyncio.sleep(0)
            assert exits == []
            assert runner.accepting_runs is False

            clock.now += SidecarLifetime.IDLE_GRACE_SECONDS
            for _ in range(5):
                await asyncio.sleep(0)
            assert exits == ["unowned"]


@pytest.mark.anyio
async def test_host_local_token_rotation_preserves_active_runner(tmp_path):
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    machine_id = str(uuid4())
    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tsuchi_app), base_url="http://tsuchi"
        ) as tsuchi_client,
    ):
        desktop_app = create_desktop_work_app(
            KadanSettings(
                tsuchi_url="http://127.0.0.1:8000/tsuchi",
                hikari_url="http://127.0.0.1:8000/hikari",
                kadan_server_url="http://127.0.0.1:8000/kadan",
                machine_id=machine_id,
                machine_role="host",
                local_auth_token="token-1",
                app_version="1.2.3",
            ),
            start_runner=False,
            http_client=tsuchi_client,
        )
        async with (
            desktop_app.router.lifespan_context(desktop_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=desktop_app),
                base_url="http://desktop-work",
            ) as api,
        ):
            runner = desktop_app.state.work_presence.runner

            # Rotating the per-launch local token on the same Host server keeps the runner alive.
            resp = await api.put(
                "/api/work/upstream",
                json={
                    "active_host": "http://127.0.0.1:8000",
                    "machine_id": machine_id,
                    "machine_role": "host",
                    "local_auth_token": "token-2",
                    "app_version": "1.2.3",
                },
            )
            assert resp.status_code == 200
            assert desktop_app.state.work_presence.runner is runner
            assert desktop_app.state.services.settings.local_auth_token == "token-2"

            # Clearing local_auth_token (e.g. switching modes or disconnecting) still reconnects.
            resp = await api.put(
                "/api/work/upstream",
                json={
                    "active_host": "http://127.0.0.1:8000",
                    "machine_id": machine_id,
                    "machine_role": "host",
                    "local_auth_token": None,
                    "app_version": "1.2.3",
                },
            )
            assert resp.status_code == 200
            assert desktop_app.state.work_presence.runner is not runner

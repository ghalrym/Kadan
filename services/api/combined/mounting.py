"""Mount separate FastAPI services under prefixes and run their lifespans."""

import asyncio
import os
from collections.abc import Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from kadan_tracing import configure, shutdown

from .owner_auth import (
    OwnerAuthMiddleware,
    _has_non_canonical_sites_path,
    _has_unsafe_path,
    _is_sites_path,
    _normalize_path,
    is_public_funnel_scope,
)

_API_PREFIXES = (
    "/.well-known",
    "/sites",
    "/kadan/.well-known",
    "/kadan/sites",
    "/kadan/api",
    "/kadan/mcp",
    "/kadan/docs",
    "/kadan/openapi.json",
    "/tsuchi/api",
    "/tsuchi/docs",
    "/tsuchi/openapi.json",
    "/hikari/v1",
    "/hikari/model-lifecycle",
    "/hikari/health",
    "/hikari/docs",
    "/hikari/openapi.json",
)

_KADAN_WELL_KNOWN_PREFIXES = (
    "/.well-known/oauth-protected-resource",
    "/.well-known/oauth-authorization-server",
    "/.well-known/openid-configuration",
)


def _is_api_path(path: str) -> bool:
    normalized = _normalize_path(path)
    return any(
        normalized == prefix or normalized.startswith(f"{prefix}/")
        for prefix in _API_PREFIXES
    )


def _is_kadan_well_known_path(path: str) -> bool:
    if _has_unsafe_path(path):
        return False
    normalized = _normalize_path(path)
    return any(
        normalized == prefix or normalized.startswith(f"{prefix}/")
        for prefix in _KADAN_WELL_KNOWN_PREFIXES
    )


def _is_kadan_sites_path(path: str) -> bool:
    if _has_unsafe_path(path) or _has_non_canonical_sites_path(path):
        return False
    return _is_sites_path(_normalize_path(path))


class _KadanRootForwardMiddleware:
    """Forward root RFC 9728 / RFC 8414 discovery and /sites paths to the mounted Kadan app."""

    def __init__(self, app, kadan_app: FastAPI):
        self.app = app
        self.kadan_app = kadan_app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope.get("path", "")
            if _is_kadan_well_known_path(path) or _is_kadan_sites_path(path):
                base_root = str(scope.get("root_path") or "").rstrip("/")
                forwarded_scope = {**scope, "root_path": f"{base_root}/kadan"}
                await self.kadan_app(forwarded_scope, receive, send)
                return
        await self.app(scope, receive, send)


async def _run_fallback_subscription_worker() -> None:
    """Connect the zero-VRAM subscription worker when not externally supervised."""
    await asyncio.sleep(2.0)
    try:
        from api.services.inference import inference as hikari_inference
    except ImportError:
        return
    if any(
        w.kind == "subscription_llm" for w in hikari_inference.worker.workers.values()
    ):
        return
    try:
        from kadan.work.subscription_worker import _main_async
    except ImportError:
        return
    await _main_async()


def _should_start_fallback_subscription_worker(apps: Mapping[str, FastAPI]) -> bool:
    if "hikari" not in apps or "kadan" not in apps:
        return False
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    if os.environ.get("KADAN_SUBSCRIPTION_WORKER_SUPERVISED") == "1":
        return False
    if os.environ.get("KADAN_DISABLE_SUBSCRIPTION_WORKER") == "1":
        return False
    return bool(os.environ.get("KADAN_HIKARI_URL", "").strip())


def lifespan_for(apps: Mapping[str, FastAPI]):
    """Run mounted apps' lifespans, which Starlette does not do for mounts.

    Apps start in mapping order and stop in reverse. One tracer provider serves
    the process, so the services' own tracing setup becomes a no-op.
    """

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        provider = configure("kadan-services")
        sub_worker_task: asyncio.Task[None] | None = None
        try:
            async with AsyncExitStack() as stack:
                for app in apps.values():
                    await stack.enter_async_context(app.router.lifespan_context(app))
                if _should_start_fallback_subscription_worker(apps):
                    sub_worker_task = asyncio.create_task(
                        _run_fallback_subscription_worker()
                    )
                try:
                    yield
                finally:
                    if sub_worker_task is not None:
                        sub_worker_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await sub_worker_task
        finally:
            await shutdown(provider)

    return lifespan


def _wrap_frontend_spa(app: FastAPI, frontend_root: Path):
    """Serve built unified frontend for browser routes without intercepting API prefixes."""

    async def asgi(scope, receive, send):
        if (
            scope["type"] == "http"
            and scope.get("method") in {"GET", "HEAD"}
            and not is_public_funnel_scope(scope)
        ):
            path = scope.get("path", "/")
            if not _has_unsafe_path(path) and not _is_api_path(path):
                rel = path.lstrip("/")
                if rel:
                    candidate = (frontend_root / rel).resolve()
                    if candidate.is_file() and frontend_root in candidate.parents:
                        response = FileResponse(candidate)
                        await response(scope, receive, send)
                        return
                index = frontend_root / "index.html"
                if index.is_file():
                    response = FileResponse(index)
                    await response(scope, receive, send)
                    return
                raise HTTPException(status_code=404, detail="Frontend not built")
        await app(scope, receive, send)

    return asgi


def create_app(apps: Mapping[str, FastAPI]) -> FastAPI:
    app = FastAPI(
        title="Kadan services",
        lifespan=lifespan_for(apps),
        # Each service publishes its own reference under its prefix, e.g. /hikari/docs.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    for name, service in apps.items():
        app.mount(f"/{name}", service, name=name)
    if "kadan" in apps:
        app.add_middleware(_KadanRootForwardMiddleware, kadan_app=apps["kadan"])
    app.add_middleware(
        OwnerAuthMiddleware,
        tsuchi_app=apps.get("tsuchi"),
        service_names=tuple(apps.keys()),
    )
    frontend_dir = os.environ.get("KADAN_FRONTEND_DIR", "").strip()
    if frontend_dir:
        root = Path(frontend_dir).resolve()
        if root.is_dir():
            return _wrap_frontend_spa(app, root)
    return app

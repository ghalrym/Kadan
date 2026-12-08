import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from kadan_tracing import RequestTracing, configure, shutdown

from .config import ServiceError, Settings
from .group_chat_mcp import GroupChatRateLimiter
from .owner_auth import (
    LOCAL_AUTH_TOKEN_HEADER,
    OwnerLoginRateLimiter,
    PublicEndpointRateLimiter,
)
from .routes import (
    agents,
    auth,
    group_chat,
    group_chat_mcp,
    group_chat_oauth,
    health,
    mcp,
    network_agents,
    profile,
    remote_access,
    runners,
    sites,
    status,
    transcriptions,
    updates,
    work,
)
from .routes.agents import (
    assets,
    chatgpt_imports,
    chats,
    conversations,
    memories,
    pets,
    resources,
    routines,
    workspace,
)
from .routes.agents.assets import content
from .routes.agents.conversations import notes, results, runs
from .routes.agents.space import folders, items, pages, slides, trash
from .services import LocalServices
from .sites import SiteStateBroadcaster, SiteTokenStore
from .tailscale import TailscaleManager


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        provider = configure("kadan-api")
        default_headers = (
            {LOCAL_AUTH_TOKEN_HEADER: config.local_auth_token}
            if config.local_auth_token
            else None
        )
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120, connect=3),
            follow_redirects=False,
            trust_env=False,
            headers=default_headers,
        ) as client:
            app.state.services = LocalServices(client, config)
            app.state.site_token_store = SiteTokenStore()
            app.state.site_state_broadcaster = SiteStateBroadcaster()
            app.state.tailscale_manager = TailscaleManager()
            app.state.group_chat_rate_limiter = GroupChatRateLimiter()
            app.state.owner_login_rate_limiter = OwnerLoginRateLimiter()
            app.state.group_chat_oauth_register_limiter = PublicEndpointRateLimiter(
                per_client_limit=10, global_limit=30, window_seconds=60.0
            )
            app.state.group_chat_oauth_token_limiter = PublicEndpointRateLimiter(
                per_client_limit=30, global_limit=120, window_seconds=60.0
            )
            app.state.group_chat_oauth_authorize_limiter = PublicEndpointRateLimiter(
                per_client_limit=30, global_limit=120, window_seconds=60.0
            )
            app.state.group_chat_mcp_auth_failure_limiter = PublicEndpointRateLimiter(
                per_client_limit=30, global_limit=120, window_seconds=60.0
            )
            try:
                yield
            finally:
                await app.state.services.regular_chat_turns.close()
                await app.state.tailscale_manager.close()
                await shutdown(provider)

    app = FastAPI(title="Kadan", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestTracing)

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, error: ServiceError):
        return JSONResponse(
            {"detail": str(error), "code": error.code}, status_code=error.status
        )

    for router in (
        health.router,
        auth.router,
        remote_access.router,
        runners.router,
        sites.router,
        status.router,
        updates.router,
        mcp.router,
        group_chat.router,
        profile.router,
        group_chat_mcp.router,
        group_chat_oauth.router,
        work.router,
        network_agents.router,
        network_agents.pool_router,
        transcriptions.router,
        agents.router,
        resources.router,
        routines.router,
        workspace.router,
        memories.router,
        chats.router,
        chatgpt_imports.router,
        conversations.router,
        pets.router,
        assets.router,
        content.router,
        notes.router,
        results.router,
        runs.router,
        items.router,
        trash.router,
        folders.router,
        pages.router,
        slides.router,
    ):
        app.include_router(router)
    return app


logging.basicConfig(level=logging.INFO)

app = create_app()

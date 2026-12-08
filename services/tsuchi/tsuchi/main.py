from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from kadan_tracing import RequestTracing, configure, shutdown
from starlette.responses import JSONResponse

from .config import Settings, StorageError
from .repository import Repository
from .routes import create_router
from .services import FileStorage


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    repository = Repository(settings.data_dir)
    files = FileStorage(
        repository,
        settings.max_upload_bytes,
        site_max_file_bytes=settings.site_max_file_bytes,
        site_max_total_bytes=settings.site_max_total_bytes,
        site_max_file_count=settings.site_max_file_count,
        site_max_retained_versions=settings.site_max_retained_versions,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repository.initialize()
        files.initialize()
        provider = configure("tsuchi-api")
        try:
            yield
        finally:
            await shutdown(provider)

    app = FastAPI(
        title="Tsuchi",
        description="Local storage and retrieval for agent content.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.repository = repository
    app.add_middleware(RequestTracing)

    @app.exception_handler(StorageError)
    async def storage_error(request: Request, error: StorageError):
        payload: dict[str, str] = {"detail": error.detail}
        if error.code:
            payload["code"] = error.code
        return JSONResponse(payload, status_code=error.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        detail = "; ".join(
            f"{'.'.join(str(part) for part in entry['loc'])}: {entry['msg']}"
            for entry in error.errors()[:5]
        )
        return JSONResponse({"detail": detail}, status_code=422)

    app.include_router(create_router(repository, files))
    return app


app = create_app()

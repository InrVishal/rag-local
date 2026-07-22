"""FastAPI application factory and ASGI entrypoint.

Run with::

    uvicorn main:app --reload --port 8000

The ``create_app`` factory wires configuration, logging, middleware, error handlers,
CORS, and routing. Heavyweight resources (models, DB engine, vector store) are created
once during the lifespan and stored on ``app.state`` in later modules.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.errors import register_exception_handlers
from api.router import build_api_router
from api.routes.health import register_readiness_check
from config import Settings, get_settings
from core.container import build_container
from core.logging import configure_logging, get_logger
from core.middleware import RequestContextMiddleware

log = get_logger("app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application startup/shutdown: build the DI container, initialize the database,
    apply persisted settings, register readiness probes, and clean up on shutdown."""
    settings: Settings = app.state.settings
    log.info(
        "app.startup",
        environment=settings.environment.value,
        embedding_model=settings.embedding__model_name,
        vector_store=settings.vectorstore__provider.value,
        llm_model=settings.ollama__model,
    )

    container = app.state.container_factory(settings)
    app.state.container = container

    await container.database.create_all()
    await container.settings_service.load()

    # Readiness probes surfaced at GET /api/health/ready.
    register_readiness_check(app, "embeddings", _sync_probe(container.embedder.health))
    register_readiness_check(app, "vector_store", _sync_probe(container.vector_store.health))
    register_readiness_check(app, "llm", container.llm.health)

    try:
        yield
    finally:
        await container.llm.aclose()
        await container.database.dispose()
        log.info("app.shutdown")


def _sync_probe(fn):
    async def _probe() -> tuple[bool, str]:
        return fn()

    return _probe


def create_app(
    settings: Settings | None = None,
    *,
    container_factory: Callable[[Settings], object] = build_container,
) -> FastAPI:
    """Build and configure the FastAPI application.

    ``container_factory`` lets tests inject a container wired with fakes (e.g. a stub
    LLM) while production uses the default :func:`build_container`.
    """
    settings = settings or get_settings()
    settings.ensure_directories()
    configure_logging(settings)

    app = FastAPI(
        title="rag-local",
        version="0.1.0",
        description="Fully-local Retrieval-Augmented Generation API.",
        docs_url="/docs",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.container_factory = container_factory

    # Middleware order: correlation/access logging is outermost.
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["x-request-id"],
    )

    register_exception_handlers(app)
    app.include_router(build_api_router(), prefix=settings.api_prefix)
    return app


app = create_app()

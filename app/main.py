from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent.graph import get_graph
from app.api.middleware import RequestIDMiddleware
from app.api.routes import chat, health
from app.config import get_settings
from app.logging_config import configure_logging, get_logger

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifespan: initialise shared resources on startup,
    clean up on shutdown.
    """
    configure_logging()
    settings = get_settings()

    log.info("app.startup", model=settings.model_id, log_format=settings.log_format)

    # Shared HTTP client — one connection pool for all requests
    app.state.http_client = httpx.AsyncClient(
        base_url=settings.countries_api_base_url,
        timeout=httpx.Timeout(
            connect=settings.countries_api_timeout_connect,
            read=settings.countries_api_timeout_read,
            write=5.0,
            pool=5.0,
        ),
        limits=httpx.Limits(
            max_connections=20,
            max_keepalive_connections=10,
        ),
        headers={"Accept": "application/json", "User-Agent": "country-info-ai-agent/0.1.0"},
    )

    # Compile the LangGraph once — reused for every request
    app.state.graph = get_graph()

    log.info("app.ready")
    yield

    # Shutdown
    await app.state.http_client.aclose()
    log.info("app.shutdown")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Country Information AI Agent",
        description=(
            "LangGraph-powered agent that answers natural language questions about countries "
            "using the REST Countries API."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Middleware (order matters: RequestID first, then CORS)
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    # API routes
    app.include_router(health.router)
    app.include_router(chat.router)

    # Serve the single-page chat UI at /
    app.mount("/static", StaticFiles(directory="app/static"), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse("app/static/index.html")

    return app


app = create_app()

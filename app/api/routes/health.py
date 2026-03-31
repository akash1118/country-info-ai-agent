from __future__ import annotations

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.schemas.response import HealthResponse
from app.tools.countries_api import check_api_health

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def liveness() -> HealthResponse:
    """
    Liveness probe: returns 200 immediately if the process is alive.
    Does not check external dependencies.
    """
    return HealthResponse(status="ok")


@router.get("/health/ready", summary="Readiness probe")
async def readiness(request: Request) -> JSONResponse:
    """
    Readiness probe: checks that the upstream REST Countries API is reachable.
    Returns 200 if ready, 503 if not.
    """
    client: httpx.AsyncClient | None = getattr(request.app.state, "http_client", None)
    if client is None:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "detail": "HTTP client not initialized"},
        )

    is_healthy = await check_api_health(client)
    if is_healthy:
        return JSONResponse(
            status_code=200,
            content={"status": "ready", "detail": "Upstream API reachable"},
        )

    return JSONResponse(
        status_code=503,
        content={"status": "not_ready", "detail": "Upstream API unreachable"},
    )

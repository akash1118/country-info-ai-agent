from __future__ import annotations

import time
from typing import Any

import httpx
import structlog
from langchain_core.runnables import RunnableConfig

from app.agent.state import AgentState, ErrorCode
from app.logging_config import get_logger
from app.tools.countries_api import APIError, fetch_country_by_name

log = get_logger(__name__)


async def tool_invoke_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """
    Node 2: Fetch country data from the REST Countries API.

    Reads:  state["intent"]
    Writes: country_data, raw_api_response, and optionally error.
    """
    structlog.contextvars.bind_contextvars(
        node="tool_invoke", request_id=state["request_id"]
    )

    intent = state["intent"]
    if intent is None:
        # Should not happen due to routing, but guard defensively
        return {
            "country_data": None,
            "raw_api_response": None,
            "error": {
                "code": ErrorCode.NO_COUNTRY_FOUND,
                "message": "tool_invoke called without intent",
                "recoverable": False,
            },
        }

    country_name = intent["country_name"]

    # Retrieve the shared HTTP client injected via RunnableConfig
    http_client: httpx.AsyncClient | None = (
        config.get("configurable", {}).get("http_client")
    )
    if http_client is None:
        # Fallback: create a one-off client (e.g. during tests without injection)
        log.warning("tool_invoke.no_http_client_injected")
        from app.config import get_settings
        settings = get_settings()
        http_client = httpx.AsyncClient(
            base_url=settings.countries_api_base_url,
            timeout=httpx.Timeout(
                connect=settings.countries_api_timeout_connect,
                read=settings.countries_api_timeout_read,
            ),
        )

    start = time.perf_counter()
    log.info("tool_invoke.start", country=country_name)

    country_data, api_error = await fetch_country_by_name(country_name, http_client)

    elapsed_ms = round((time.perf_counter() - start) * 1000)

    if api_error is not None:
        log.warning(
            "tool_invoke.api_error",
            country=country_name,
            error_code=api_error.code,
            error_message=api_error.message,
            duration_ms=elapsed_ms,
        )
        return {
            "country_data": None,
            "raw_api_response": None,
            "error": {
                "code": api_error.code,
                "message": api_error.message,
                "recoverable": api_error.recoverable,
            },
        }

    if country_data is None:
        return {
            "country_data": None,
            "raw_api_response": None,
            "error": {
                "code": ErrorCode.COUNTRY_NOT_FOUND,
                "message": f"No data for '{country_name}'",
                "recoverable": False,
            },
        }

    # Detect partial data: check if any requested fields are missing
    requested = set(intent.get("requested_fields", []))
    available = set(country_data.keys())
    missing = requested - available

    if missing:
        log.info(
            "tool_invoke.partial_data",
            country=country_name,
            missing_fields=sorted(missing),
            duration_ms=elapsed_ms,
        )
        return {
            "country_data": country_data,
            "raw_api_response": None,  # Don't store raw to save memory
            "error": {
                "code": ErrorCode.PARTIAL_DATA,
                "message": f"Some requested fields not available: {sorted(missing)}",
                "recoverable": True,
            },
        }

    log.info(
        "tool_invoke.success",
        country=country_name,
        fields_count=len(country_data),
        duration_ms=elapsed_ms,
    )

    return {
        "country_data": country_data,
        "raw_api_response": None,
        "error": None,  # Clear any prior error (e.g., ambiguity from node 1)
    }

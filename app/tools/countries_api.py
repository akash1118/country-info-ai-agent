from __future__ import annotations

import time
from typing import Any

import httpx
import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.agent.state import ALL_API_FIELDS, CountryData
from app.config import get_settings
from app.logging_config import get_logger

log = get_logger(__name__)


class APIError(Exception):
    def __init__(self, code: str, message: str, recoverable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.recoverable = recoverable


def _map_response_to_country_data(raw: dict[str, Any]) -> CountryData:
    """Map a single REST Countries v3.1 entry to our internal CountryData type."""
    data: CountryData = {}

    name = raw.get("name", {})
    if isinstance(name, dict):
        if common := name.get("common"):
            data["name_common"] = common
        if official := name.get("official"):
            data["name_official"] = official

    if capital := raw.get("capital"):
        data["capital"] = capital if isinstance(capital, list) else [capital]

    if pop := raw.get("population"):
        data["population"] = int(pop)

    if area := raw.get("area"):
        data["area"] = float(area)

    if region := raw.get("region"):
        data["region"] = region

    if subregion := raw.get("subregion"):
        data["subregion"] = subregion

    if langs := raw.get("languages"):
        data["languages"] = dict(langs)

    if currencies := raw.get("currencies"):
        data["currencies"] = {
            code: {"name": info.get("name", ""), "symbol": info.get("symbol", "")}
            for code, info in currencies.items()
            if isinstance(info, dict)
        }

    if borders := raw.get("borders"):
        data["borders"] = list(borders)

    if timezones := raw.get("timezones"):
        data["timezones"] = list(timezones)

    if latlng := raw.get("latlng"):
        data["latlng"] = list(latlng)

    if flags := raw.get("flags"):
        if isinstance(flags, dict):
            if emoji := flags.get("emoji"):
                data["flag_emoji"] = emoji
            if png := flags.get("png"):
                data["flag_png_url"] = png

    if tld := raw.get("tld"):
        data["tld"] = list(tld)

    if "landlocked" in raw:
        data["landlocked"] = bool(raw["landlocked"])

    if "unMember" in raw:
        data["un_member"] = bool(raw["unMember"])

    if "independent" in raw:
        data["independent"] = bool(raw["independent"])

    return data


async def fetch_country_by_name(
    country_name: str,
    client: httpx.AsyncClient,
) -> tuple[CountryData | None, APIError | None]:
    """
    Fetch country data from the REST Countries API.

    Returns (data, None) on success, (None, error) on failure.
    Never raises — all errors are returned as APIError values.
    """
    settings = get_settings()
    url = f"/name/{country_name}"
    params = {"fields": ",".join(ALL_API_FIELDS)}

    start = time.perf_counter()
    try:
        raw_list = await _fetch_with_retry(client, url, params, settings.countries_api_max_retries)
    except APIError as exc:
        return None, exc

    elapsed_ms = round((time.perf_counter() - start) * 1000)

    if not raw_list:
        log.warning(
            "countries_api.empty_response",
            country=country_name,
            duration_ms=elapsed_ms,
        )
        return None, APIError(
            code="COUNTRY_NOT_FOUND",
            message=f"No data returned for '{country_name}'",
            recoverable=False,
        )

    # Use the first (best-match) result
    best = raw_list[0]
    log.info(
        "countries_api.fetched",
        country=country_name,
        matched=best.get("name", {}).get("common", "unknown"),
        results_count=len(raw_list),
        duration_ms=elapsed_ms,
    )

    country_data = _map_response_to_country_data(best)
    return country_data, None


async def _fetch_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, str],
    max_retries: int,
) -> list[dict[str, Any]]:
    """Inner fetch with tenacity retry on transient network errors."""

    @retry(
        stop=stop_after_attempt(max_retries + 1),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        retry=retry_if_exception_type(httpx.TransportError),
        reraise=True,
    )
    async def _do_request() -> list[dict[str, Any]]:
        try:
            response = await client.get(url, params=params)
        except httpx.TimeoutException as exc:
            raise APIError(
                code="API_UNAVAILABLE",
                message=f"Request timed out: {exc}",
                recoverable=False,
            ) from exc
        except httpx.TransportError as exc:
            # tenacity will retry this
            raise

        if response.status_code == 404:
            raise APIError(
                code="COUNTRY_NOT_FOUND",
                message=f"Country not found (HTTP 404)",
                recoverable=False,
            )

        if response.status_code == 429:
            raise APIError(
                code="API_UNAVAILABLE",
                message="Rate limited by upstream API (HTTP 429)",
                recoverable=False,
            )

        if response.status_code >= 500:
            raise APIError(
                code="API_UNAVAILABLE",
                message=f"Upstream API server error (HTTP {response.status_code})",
                recoverable=False,
            )

        if response.status_code != 200:
            raise APIError(
                code="API_UNAVAILABLE",
                message=f"Unexpected HTTP status {response.status_code}",
                recoverable=False,
            )

        try:
            data = response.json()
        except Exception as exc:
            raise APIError(
                code="SCHEMA_MISMATCH",
                message=f"Failed to parse JSON response: {exc}",
                recoverable=False,
            ) from exc

        if not isinstance(data, list):
            raise APIError(
                code="SCHEMA_MISMATCH",
                message=f"Expected list response, got {type(data).__name__}",
                recoverable=False,
            )

        return data

    return await _do_request()


async def check_api_health(client: httpx.AsyncClient) -> bool:
    """Lightweight health check — fetches only country codes."""
    try:
        response = await client.get("/all", params={"fields": "cca2"}, timeout=3.0)
        return response.status_code == 200
    except Exception:
        return False

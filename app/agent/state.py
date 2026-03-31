from __future__ import annotations

from typing import Any, Literal, TypedDict


class IntentResult(TypedDict):
    country_name: str
    requested_fields: list[str]
    is_ambiguous: bool
    ambiguity_note: str | None


class CountryData(TypedDict, total=False):
    name_common: str
    name_official: str
    capital: list[str]
    population: int
    area: float
    region: str
    subregion: str
    languages: dict[str, str]
    currencies: dict[str, dict[str, str]]
    borders: list[str]
    timezones: list[str]
    latlng: list[float]
    flag_emoji: str
    flag_png_url: str
    tld: list[str]
    landlocked: bool
    un_member: bool
    independent: bool


class ErrorInfo(TypedDict):
    code: str
    message: str
    recoverable: bool


class AgentState(TypedDict):
    # Input
    user_query: str
    request_id: str

    # Node 1 output
    intent: IntentResult | None

    # Node 2 output
    country_data: CountryData | None
    raw_api_response: list[dict[str, Any]] | None

    # Error (any node may write)
    error: ErrorInfo | None

    # Node 3 output
    final_answer: str | None


# Error codes used across nodes
class ErrorCode:
    NO_COUNTRY_FOUND = "NO_COUNTRY_FOUND"
    OFF_TOPIC_QUERY = "OFF_TOPIC_QUERY"
    AMBIGUOUS_QUERY = "AMBIGUOUS_QUERY"
    COUNTRY_NOT_FOUND = "COUNTRY_NOT_FOUND"
    PARTIAL_DATA = "PARTIAL_DATA"
    API_UNAVAILABLE = "API_UNAVAILABLE"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"


# Mapping from user intent categories to REST Countries API fields
FIELD_MAPPING: dict[str, list[str]] = {
    "capital": ["capital"],
    "population": ["population"],
    "area": ["area"],
    "region": ["region", "subregion"],
    "languages": ["languages"],
    "currencies": ["currencies"],
    "borders": ["borders"],
    "timezones": ["timezones"],
    "coordinates": ["latlng"],
    "flag": ["flags"],
    "tld": ["tld"],
    "landlocked": ["landlocked"],
    "membership": ["unMember", "independent"],
    "name": ["name"],
}

# All fields we can request from the API
ALL_API_FIELDS = [
    "name", "capital", "population", "area", "region", "subregion",
    "languages", "currencies", "borders", "timezones", "latlng",
    "flags", "tld", "landlocked", "unMember", "independent",
]

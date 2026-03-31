from __future__ import annotations

import time
from typing import Any

import structlog
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from app.agent.state import AgentState, ErrorCode, IntentResult
from app.config import get_settings
from app.logging_config import get_logger

log = get_logger(__name__)

VALID_FIELDS = [
    "capital", "population", "area", "region", "languages",
    "currencies", "borders", "timezones", "coordinates", "flag",
    "tld", "landlocked", "membership", "name",
]

SYSTEM_PROMPT = """\
You are a query parser for a country information service. Your ONLY job is to extract \
structured intent from user questions — do NOT answer the question itself.

Given a user question, extract:
1. is_country_related: True ONLY if the question is about factual information for a \
   specific country or countries (geography, population, currency, language, capital, etc.). \
   False for greetings, math, opinions, general knowledge, or anything not about countries.
2. country_name: The country being asked about. Normalize spelling and handle common \
   variations (e.g. "Deutschland" → "Germany", "Brasil" → "Brazil"). Null if not country-related.
3. requested_fields: Which categories of information the user wants. Choose from: \
   capital, population, area, region, languages, currencies, borders, timezones, \
   coordinates, flag, tld, landlocked, membership, name. \
   If the user asks a general question like "Tell me about X", include all fields.
4. is_ambiguous: True if the country name could refer to multiple countries \
   (e.g. "Congo", "Korea", "Georgia" without further context).
5. ambiguity_note: If ambiguous, describe the ambiguity briefly. Otherwise null.

Examples:
- "What is the capital of France?" → {related: true, country_name: "France", fields: ["capital"], ambiguous: false}
- "What currency does Japan use?" → {related: true, country_name: "Japan", fields: ["currencies"], ambiguous: false}
- "Tell me about Brazil" → {related: true, country_name: "Brazil", fields: ["capital","population","area","region","languages","currencies"], ambiguous: false}
- "What languages are spoken in Congo?" → {related: true, country_name: "Congo", fields: ["languages"], ambiguous: true, note: "Congo can refer to the Republic of Congo or the Democratic Republic of Congo"}
- "How are you?" → {related: false, country_name: null, fields: [], ambiguous: false}
- "What is 2+2?" → {related: false, country_name: null, fields: [], ambiguous: false}
- "Who is the president of the USA?" → {related: false, country_name: null, fields: [], ambiguous: false}
- "Tell me a joke" → {related: false, country_name: null, fields: [], ambiguous: false}
"""


class IntentExtractionResult(BaseModel):
    is_country_related: bool = Field(
        description="True only if the question is about factual country information"
    )
    country_name: str | None = Field(
        description="Normalized country name, or null if not country-related"
    )
    requested_fields: list[str] = Field(
        description="List of data categories requested from: " + ", ".join(VALID_FIELDS)
    )
    is_ambiguous: bool = Field(
        description="True if the country name is ambiguous"
    )
    ambiguity_note: str | None = Field(
        description="Description of the ambiguity, or null"
    )


def _get_llm() -> Any:
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.model_id,
        temperature=settings.model_temperature,
        max_output_tokens=256,
        google_api_key=settings.GOOGLE_API_KEY,
    ).with_structured_output(IntentExtractionResult)


# Module-level LLM singleton (created once, reused per request)
_llm: Any = None


def get_llm() -> Any:
    global _llm
    if _llm is None:
        _llm = _get_llm()
    return _llm


async def intent_node(state: AgentState) -> dict[str, Any]:
    """
    Node 1: Identify the country and requested fields from the user's query.

    Writes: intent, and optionally error.
    """
    structlog.contextvars.bind_contextvars(
        node="intent", request_id=state["request_id"]
    )
    start = time.perf_counter()
    query = state["user_query"]

    log.info("intent.start", query=query)

    try:
        result: IntentExtractionResult = await get_llm().ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=query),
        ])
    except Exception as exc:
        log.error("intent.llm_error", error=str(exc))
        return {
            "intent": None,
            "error": {
                "code": ErrorCode.OFF_TOPIC_QUERY,
                "message": f"LLM call failed: {exc}",
                "recoverable": False,
            },
        }

    elapsed_ms = round((time.perf_counter() - start) * 1000)

    # Gate 1: reject off-topic queries immediately
    if not result.is_country_related:
        log.info("intent.off_topic", query=query, duration_ms=elapsed_ms)
        return {
            "intent": None,
            "error": {
                "code": ErrorCode.OFF_TOPIC_QUERY,
                "message": "Query is not related to country information",
                "recoverable": False,
            },
        }

    # Gate 2: country name must be present
    if not result.country_name:
        log.info(
            "intent.no_country_found",
            query=query,
            duration_ms=elapsed_ms,
        )
        return {
            "intent": None,
            "error": {
                "code": ErrorCode.NO_COUNTRY_FOUND,
                "message": "No country name found in query",
                "recoverable": False,
            },
        }

    # Normalize fields — keep only known ones
    valid_fields = [f for f in result.requested_fields if f in VALID_FIELDS]
    if not valid_fields:
        valid_fields = ["capital", "population", "region", "languages", "currencies"]

    intent: IntentResult = {
        "country_name": result.country_name.strip(),
        "requested_fields": valid_fields,
        "is_ambiguous": result.is_ambiguous,
        "ambiguity_note": result.ambiguity_note,
    }

    log.info(
        "intent.extracted",
        country=intent["country_name"],
        fields=intent["requested_fields"],
        ambiguous=intent["is_ambiguous"],
        duration_ms=elapsed_ms,
    )

    updates: dict[str, Any] = {"intent": intent}

    if result.is_ambiguous:
        updates["error"] = {
            "code": ErrorCode.AMBIGUOUS_QUERY,
            "message": result.ambiguity_note or "Ambiguous country name",
            "recoverable": True,
        }

    return updates

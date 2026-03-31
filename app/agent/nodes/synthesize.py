from __future__ import annotations

import json
import time
from typing import Any

import structlog
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.state import AgentState, ErrorCode
from app.config import get_settings
from app.logging_config import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """\
You are a helpful country information assistant. Your job is to answer the user's \
question using ONLY the data provided to you. Do not hallucinate or add facts not \
present in the provided data.

Guidelines:
- Be concise and direct. Answer the question first, then provide context if useful.
- Format numbers readably (e.g. "population of 83 million" not "population of 83,240,525").
- If the data shows multiple currencies or languages, list all of them.
- If a field is missing from the data, honestly say that information isn't available.
- If the country was ambiguous, mention which interpretation you used.
- If there was an error (country not found, API down), give a friendly, helpful message.
- Never mention internal error codes or technical details to the user.
- Keep answers to 1-4 sentences unless the user asked for a comprehensive overview.
"""


def _get_llm() -> Any:
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.model_id,
        temperature=settings.model_temperature,
        max_output_tokens=settings.model_max_tokens,
        google_api_key=settings.GOOGLE_API_KEY,
    )


_llm: Any = None


def get_llm() -> Any:
    global _llm
    if _llm is None:
        _llm = _get_llm()
    return _llm


def _build_context(state: AgentState) -> str:
    """Build a structured context block for the synthesis prompt."""
    parts: list[str] = []

    parts.append(f"USER QUESTION: {state['user_query']}")

    intent = state.get("intent")
    if intent:
        parts.append(f"\nINTENDED COUNTRY: {intent['country_name']}")
        if intent.get("is_ambiguous") and intent.get("ambiguity_note"):
            parts.append(f"AMBIGUITY NOTE: {intent['ambiguity_note']}")
            parts.append("(Answer for the most likely interpretation)")

    data = state.get("country_data")
    if data:
        print(f"data========>{data}")
        parts.append("\nCOUNTRY DATA:")
        if "name_common" in data:
            parts.append(f"  Common name: {data['name_common']}")
        if "name_official" in data:
            parts.append(f"  Official name: {data['name_official']}")
        if "capital" in data:
            parts.append(f"  Capital(s): {', '.join(data['capital'])}")
        if "population" in data:
            parts.append(f"  Population: {data['population']:,}")
        if "area" in data:
            parts.append(f"  Area: {data['area']:,.0f} km²")
        if "region" in data:
            region_str = data["region"]
            if "subregion" in data:
                region_str += f" ({data['subregion']})"
            parts.append(f"  Region: {region_str}")
        if "languages" in data:
            langs = ", ".join(data["languages"].values())
            parts.append(f"  Languages: {langs}")
        if "currencies" in data:
            curr_list = [
                f"{info['name']} ({code}{', ' + info['symbol'] if info.get('symbol') else ''})"
                for code, info in data["currencies"].items()
            ]
            parts.append(f"  Currencies: {'; '.join(curr_list)}")
        if "borders" in data:
            parts.append(f"  Borders: {', '.join(data['borders'])}")
        if "timezones" in data:
            parts.append(f"  Timezones: {', '.join(data['timezones'])}")
        if "landlocked" in data:
            parts.append(f"  Landlocked: {'Yes' if data['landlocked'] else 'No'}")
        if "un_member" in data:
            parts.append(f"  UN member: {'Yes' if data['un_member'] else 'No'}")
        if "tld" in data:
            parts.append(f"  TLD: {', '.join(data['tld'])}")
        if "flag_emoji" in data:
            parts.append(f"  Flag: {data['flag_emoji']}")

    error = state.get("error")
    if error:
        code = error["code"]
        if code == ErrorCode.COUNTRY_NOT_FOUND:
            parts.append(
                "\nERROR: The country was not found in the database. "
                "The user may have misspelled it or used an unofficial name."
            )
        elif code == ErrorCode.API_UNAVAILABLE:
            parts.append(
                "\nERROR: The data source is temporarily unavailable. "
                "Ask the user to try again shortly."
            )
        elif code == ErrorCode.PARTIAL_DATA:
            parts.append(f"\nNOTE: Some requested fields were not available: {error['message']}")
        elif code == ErrorCode.NO_COUNTRY_FOUND:
            parts.append(
                "\nERROR: The user's question does not mention a country. "
                "Politely explain that you can only answer questions about countries."
            )
        elif code == ErrorCode.OFF_TOPIC_QUERY:
            parts.append(
                "\nERROR: The question is unrelated to countries. "
                "Do NOT engage with or answer the user's question in any way. "
                "Do NOT say 'I'm doing well' or acknowledge the question's content. "
                "Respond with exactly one sentence stating you only answer questions "
                "about countries, then give one short example."
            )
        elif code == ErrorCode.AMBIGUOUS_QUERY:
            # Already handled above in intent section
            pass

    return "\n".join(parts)


async def synthesize_node(state: AgentState) -> dict[str, Any]:
    """
    Node 3: Generate a natural language answer from available data.

    This node handles all terminal paths — including error paths.
    It always produces a final_answer.
    """
    structlog.contextvars.bind_contextvars(
        node="synthesize", request_id=state["request_id"]
    )
    start = time.perf_counter()

    context = _build_context(state)
    log.info("synthesize.start", has_data=state.get("country_data") is not None)

    try:
        response = await get_llm().ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context),
        ])
        content = response.content
        if isinstance(content, list):
            answer = " ".join(
                block["text"] for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        else:
            answer = content
    except Exception as exc:
        log.error("synthesize.llm_error", error=str(exc))
        # Absolute fallback — never return None
        error = state.get("error")
        if error and error["code"] == ErrorCode.COUNTRY_NOT_FOUND:
            answer = (
                f"I couldn't find information about "
                f"'{state.get('intent', {}).get('country_name', 'that country') if state.get('intent') else 'that country'}'. "
                "Please check the spelling or try a different name."
            )
        elif error and error["code"] == ErrorCode.API_UNAVAILABLE:
            answer = "I'm having trouble reaching the data source right now. Please try again in a moment."
        elif error and error["code"] == ErrorCode.OFF_TOPIC_QUERY:
            answer = "I'm a country information assistant — I can help with capitals, populations, currencies, languages, geography, and more. Try asking something like 'What is the capital of France?' or 'What currency does Japan use?'"
        elif error and error["code"] == ErrorCode.NO_COUNTRY_FOUND:
            answer = "I can answer questions about any country, but I need a country name to look up. Try asking something like 'What languages are spoken in Switzerland?' or 'Tell me about Japan.'"
        else:
            answer = "I encountered an unexpected issue. Please try rephrasing your question."

    elapsed_ms = round((time.perf_counter() - start) * 1000)
    log.info("synthesize.complete", duration_ms=elapsed_ms, answer_length=len(str(answer)))

    return {"final_answer": str(answer)}

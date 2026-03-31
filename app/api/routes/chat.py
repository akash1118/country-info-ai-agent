from __future__ import annotations

from fastapi import APIRouter, Request
from langchain_core.runnables import RunnableConfig

from app.agent.state import AgentState
from app.logging_config import get_logger
from app.schemas.request import ChatRequest
from app.schemas.response import ChatResponse

router = APIRouter(tags=["chat"])
log = get_logger(__name__)


@router.post(
    "/api/chat",
    response_model=ChatResponse,
    summary="Ask a question about a country",
)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """
    Accept a natural language question about a country and return a grounded answer.

    The agent:
    1. Identifies the country and requested data fields from the query
    2. Fetches real-time data from the REST Countries API
    3. Synthesizes a natural language answer grounded in the fetched data
    """
    request_id: str = getattr(request.state, "request_id", "unknown")

    log.info("chat.request", query=body.query, request_id=request_id)

    initial_state: AgentState = {
        "user_query": body.query,
        "request_id": request_id,
        "intent": None,
        "country_data": None,
        "raw_api_response": None,
        "error": None,
        "final_answer": None,
    }

    config = RunnableConfig(
        configurable={"http_client": request.app.state.http_client},
        run_name=f"country-agent-{request_id}",
    )

    result: AgentState = await request.app.state.graph.ainvoke(initial_state, config=config)

    answer = result.get("final_answer") or "I was unable to generate an answer. Please try again."
    intent = result.get("intent")
    country = intent["country_name"] if intent else None
    had_error = result.get("error") is not None

    log.info(
        "chat.response",
        country=country,
        had_error=had_error,
        request_id=request_id,
    )

    return ChatResponse(
        answer=answer,
        country=country,
        had_error=had_error,
        request_id=request_id,
    )

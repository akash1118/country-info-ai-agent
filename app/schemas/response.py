from __future__ import annotations

from pydantic import BaseModel, Field


class ChatResponse(BaseModel):
    answer: str = Field(description="Natural language answer to the user's question")
    country: str | None = Field(
        default=None,
        description="The country that was identified from the query",
    )
    had_error: bool = Field(
        default=False,
        description="Whether any error occurred (answer may still be present)",
    )
    request_id: str = Field(description="Request tracing ID")


class HealthResponse(BaseModel):
    status: str
    detail: str | None = None

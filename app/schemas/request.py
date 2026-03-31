from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Natural language question about a country",
        examples=[
            "What is the capital of France?",
            "What currency does Japan use?",
            "What languages are spoken in Switzerland?",
        ],
    )

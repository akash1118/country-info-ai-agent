from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Google Gemini
    GOOGLE_API_KEY: str
    model_id: str = "gemini-2.0-flash"
    model_temperature: float = 0.1
    model_max_tokens: int = 1024

    # REST Countries API
    countries_api_base_url: str = "https://restcountries.com/v3.1"
    countries_api_timeout_connect: float = 5.0
    countries_api_timeout_read: float = 10.0
    countries_api_max_retries: int = 2

    # Logging
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "console"

    # API
    cors_origins: list[str] = ["*"]
    max_query_length: int = 500


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]

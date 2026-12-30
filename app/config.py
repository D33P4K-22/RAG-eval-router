"""Application settings, loaded from environment variables or .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Every setting the application needs, with its type."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    gemini_api_key: SecretStr = Field(min_length=1)
    redis_url: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    """Load the settings once, then reuse them."""
    return Settings()
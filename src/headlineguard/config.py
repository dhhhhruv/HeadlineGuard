
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    NoDecode,
    SettingsConfigDict,
)


class Settings(BaseSettings):
    """Central configuration for HeadlineGuard."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM configuration

    openrouter_api_key: str = ""
    llm_base_url: str = "https://openrouter.ai/api/v1"

    agent_model: str = ""
    reviewer_model: str = ""

    voter_models: Annotated[list[str], NoDecode] = Field(
        default_factory=list
    )

    temperature: float = Field(default=0.0, ge=0, le=2)

    llm_timeout_s: float = Field(default=40, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # Agent execution limits

    max_tool_calls: int = Field(default=6, ge=1)
    max_agent_turns: int = Field(default=10, ge=1)
    max_revisions: int = Field(default=2, ge=0)

    min_confidence: float = Field(
        default=0.75, ge=0, le=1
    )

    # Memory and caching

    memory_ttl_days: int = Field(default=30, ge=1)

    tool_mode: Literal["live", "cached", "offline"] = "live"

    cache_dir: str = "data/tool_cache"

    # Database and data sources

    db_path: str = "data/headlineguard.db"
    listings_path: str = "data/listings.csv"
    feeds_path: str = "config/feeds.yaml"

    search_region: str = "in-en"

    # Logging

    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    @field_validator("voter_models", mode="before")
    @classmethod
    def parse_voter_models(cls, value):
        """Convert comma-separated model names into a list."""

        if isinstance(value, str):
            return [
                model.strip()
                for model in value.split(",")
                if model.strip()
            ]

        return value

    @field_validator("voter_models")
    @classmethod
    def validate_voter_models(cls, value: list[str]):
        """Require three distinct models when configured."""

        if value and len(value) != 3:
            raise ValueError(
                "VOTER_MODELS must contain exactly three models"
            )

        if len(set(value)) != len(value):
            raise ValueError(
                "VOTER_MODELS must contain distinct models"
            )

        return value

    def validate_for_live(self, *, use_reviewer: bool = True) -> None:
        """Check that settings required for live LLM calls exist."""

        missing = []

        if not self.openrouter_api_key.strip():
            missing.append("OPENROUTER_API_KEY")

        if not self.agent_model.strip():
            missing.append("AGENT_MODEL")

        if use_reviewer and not self.reviewer_model.strip():
            missing.append("REVIEWER_MODEL")

        if not self.voter_models:
            missing.append("VOTER_MODELS")

        if missing:
            raise ValueError(
                "Missing required configuration: "
                + ", ".join(missing)
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once and reuse them throughout the app."""

    return Settings()

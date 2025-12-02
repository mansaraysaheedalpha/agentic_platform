# app/config.py
"""
Application configuration.

All settings are loaded from environment variables and validated on startup.
If any required setting is missing, the app fails immediately with a clear error.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    Pydantic validates all fields on instantiation.
    If validation fails, the app won't start.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------
    app_name: str = Field(
        default="Agentic Platform",
        description="Application name used in logs and API docs",
    )

    app_env: Literal["development", "staging", "production"] = Field(
        default="development", description="Current environment"
    )

    debug: bool = Field(
        default=False, description="Enable debug mode (never True in production)"
    )

    # -------------------------------------------------------------------------
    # API Server
    # -------------------------------------------------------------------------
    api_host: str = Field(default="0.0.0.0", description="Host to bind the API server")

    api_port: int = Field(
        default=8000, description="Port to bind the API server", ge=1, le=65535
    )

    database_url: PostgresDsn = Field(..., description="PostgreSQL connection URL")

    database_pool_size: int = Field(
        default=5, description="database connection pool size", ge=1, le=100
    )

    # -------------------------------------------------------------------------
    # LLM Providers
    # -------------------------------------------------------------------------
    anthropic_api_key: str = Field(..., description="Anthropic API key for Claude")
    openai_api_key: str = Field(..., description="OpenAI API key for GPT")
    gemini_api_key: str = Field(..., description="Google Gemini API key")

    tavily_api_key: str | None = Field(
        default=None,
        description="Tavily API key for web search (optional)",
    )

    default_model: str = Field(
        default="claude-sonnet-4-5-20250929",
        description="Default model to use for agents",
    )

    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )

    # -------------------------------------------------------------------------
    # Workspace
    # -------------------------------------------------------------------------
    workspace_dir: str = Field(
        default="workspace", description="Directory for agent-generated files"
    )

    # -------------------------------------------------------------------------
    # Validators
    # -------------------------------------------------------------------------

    @model_validator(mode="after")
    def prevent_debug_in_production(self) -> "Settings":
        """Ensure debug is never enabled in production."""
        if self.app_env == "production" and self.debug:
            raise ValueError("Debug mode cannot be enabled in production environment")
        return self

    # -------------------------------------------------------------------------
    # Computed Properties
    # -------------------------------------------------------------------------

    @property
    def is_development(self) -> bool:
        """Check if running in development mode."""
        return self.app_env == "development"

    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.app_env == "production"

    @property
    def database_url_str(self) -> str:
        """Return database URL as string (needed for SQLAlchemy)."""
        return str(self.database_url)


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.
    """
    return Settings()

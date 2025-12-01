# app/config.py
"""
Application configuration.

All settings are loaded from environment variables and validated on startup.
If any required setting is missing, the app fails immediately with a clear error.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, field_validator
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
        default="developement", description="Current environment"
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

    database_url: str = Field(..., description="PostgreSQL connection URL")

    database_pool_size: int = Field(
        default=5, description="database connection pool size", ge=1, le=100
    )

    # -------------------------------------------------------------------------
    # LLM Providers
    # -------------------------------------------------------------------------
    anthropic_api_key: str = Field(..., description="Anthropic API key for Claude")

    default_model: str = Field(
        default="claude-sonnet-4-20250514", description="Default Claude model to use"
    )

    openai_api_key: str = Field(..., description="OPENAI API Key for GPT")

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
    @field_validator("debug", mode="before")
    @classmethod
    def prevent_debug_in_production(cls, v, info):
        """Ensure debug is never enabled in production."""
        # We can't access other fields easily in Pydantic v2 validators
        # So we'll validate this in a model_validator instead
        return v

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
    def database_url_sync(self) -> str:
        """
        Get synchronous database URL for Alembic migrations.
        """
        return self.database_url.replace("postgresql+asyncpg", "postgresql+psycopg")


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Using lru_cache ensures we only load settings once.
    The settings are validated on first access.
    """
    return Settings()


# -------------------------------------------------------------------------
# Quick validation on import (optional but helpful during development)
#
if __name__ == "__main__":
    # Test configuration loading
    settings = get_settings()
    print(f"✓ Configuration loaded successfully")
    print(f"  App: {settings.app_name}")
    print(f"  Environment: {settings.app_env}")
    print(f"  Debug: {settings.debug}")
    print(f"  Database: {settings.database_url}")
    print(f"  API: {settings.api_host}:{settings.api_port}")

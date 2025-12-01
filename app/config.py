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

    # IMPROVEMENT: Use PostgresDsn for strict validation
    database_url: PostgresDsn = Field(..., description="PostgreSQL connection URL")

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

    # FIX: Use model_validator to correctly check cross-field logic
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

    @property
    def database_url_sync(self) -> str:
        """
        Get sync database URL for legacy tools (if needed).
        Converts asyncpg URL to psycopg format.
        """
        url = str(self.database_url)
        # Convert async driver to sync driver (assuming psycopg 3)
        return url.replace("+asyncpg", "+psycopg").replace(
            "ssl=require", "sslmode=require"
        )


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.
    """
    return Settings()


if __name__ == "__main__":
    # Test configuration loading
    try:
        settings = get_settings()
        print(f"✓ Configuration loaded successfully")
        print(f"  App: {settings.app_name}")
        print(f"  Environment: {settings.app_env}")
        print(f"  Debug: {settings.debug}")
        print(f"  Database: {settings.database_url.path} (Credentials Hidden)")
    except Exception as e:
        print(f"✗ Configuration failed: {e}")

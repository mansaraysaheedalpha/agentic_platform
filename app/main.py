#app/main.py
"""
FastAPI application entry point.

This is the main application that wires together all components:
- Routers (API endpoints)
- Database lifecycle
- Exception handlers
- Middleware
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.core.database import init_db, close_db
from app.core.exceptions import AgenticPlatformError
from app.core.logger import setup_logging, get_logger
from app.routers import health_router, jobs_router, agent_runs_router, artifacts_router

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Application Lifespan
# -----------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.

    Handles startup and shutdown events:
    - Startup: Initialize logging, database connection
    - Shutdown: Close database connections
    """
    # Startup
    setup_logging()
    logger.info("Starting Agentic Platform...")

    await init_db()
    logger.info("Application startup complete")

    yield

    # Shutdown
    logger.info("Shutting down Agentic Platform...")
    await close_db()
    logger.info("Application shutdown complete")


# -----------------------------------------------------------------------------
# Create Application
# -----------------------------------------------------------------------------


def create_app() -> FastAPI:
    """
    Application factory.

    Creates and configures the FastAPI application.
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description="Enterprise-grade agentic software development platform",
        version="0.1.0",
        docs_url="/docs" if settings.is_development else None,
        redoc_url="/redoc" if settings.is_development else None,
        openapi_url="/openapi.json" if settings.is_development else None,
        lifespan=lifespan,
    )

    # -------------------------------------------------------------------------
    # Middleware
    # -------------------------------------------------------------------------

    # CORS - configure for your frontend domains
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.is_development else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -------------------------------------------------------------------------
    # Exception Handlers
    # -------------------------------------------------------------------------

    @app.exception_handler(AgenticPlatformError)
    async def platform_exception_handler(
        request: Request,
        exc: AgenticPlatformError,
    ) -> JSONResponse:
        """Handle custom platform exceptions."""
        logger.error(
            "Platform error",
            error_code=exc.code,
            error_message=exc.message,
            path=request.url.path,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_dict(),
        )

    # -------------------------------------------------------------------------
    # Routers
    # -------------------------------------------------------------------------

    app.include_router(health_router)
    app.include_router(jobs_router)
    app.include_router(agent_runs_router)
    app.include_router(artifacts_router)

    # -------------------------------------------------------------------------
    # Root Endpoint
    # -------------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        """Root endpoint - redirects to docs in development."""
        return {
            "name": settings.app_name,
            "version": "0.1.0",
            "docs": "/docs" if settings.is_development else None,
        }

    return app


# Create the app instance
app = create_app()


# -----------------------------------------------------------------------------
# Development Server
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.is_development,
        log_level=settings.log_level.lower(),
    )

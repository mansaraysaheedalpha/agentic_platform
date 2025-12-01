# app/routers/health.py
"""
Health check endpoint.

Used by load balancers, Kubernetes probes, and monitoring systems
to verify the application is running and can connect to dependencies.
"""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.database import get_db
from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check if the API and database are healthy",
)
async def health_check(db: AsyncSession = Depends(get_db)) -> HealthResponse:
    """
    Perform health check.

    Verifies:
    - API is responding
    - Database connection is working
    """
    settings = get_settings()

    # Check database connectivity
    try:
        await db.execute(text("SELECT 1"))
        db_status = "healthy"
    except Exception:
        db_status = "unhealthy"

    return HealthResponse(
        status="healthy" if db_status == "healthy" else "degraded",
        version="0.1.0",
        environment=settings.app_env,
        database=db_status,
    )

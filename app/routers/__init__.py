"""
API routers for the Agentic Platform.
"""

from app.routers.health import router as health_router
from app.routers.jobs import router as jobs_router

__all__ = [
    "health_router",
    "jobs_router",
]

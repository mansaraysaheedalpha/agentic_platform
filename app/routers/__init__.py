"""
API routers for the Agentic Platform.
"""

from app.routers.health import router as health_router
from app.routers.jobs import router as jobs_router
from app.routers.agent_runs import router as agent_runs_router
from app.routers.artifacts import router as artifacts_router

__all__ = [
    "health_router",
    "jobs_router",
    "agent_runs_router",
    "artifacts_router",
]

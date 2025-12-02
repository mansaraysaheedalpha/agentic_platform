"""
Pydantic schemas for API request/response validation.
"""

from app.schemas.base import BaseSchema, PaginatedResponse
from app.schemas.health import HealthResponse
from app.schemas.job import (
    JobCreate,
    JobResponse,
    JobListResponse,
    JobUpdate,
)
from app.schemas.agent import AgentRunResponse, AgentRunCreate, AgentRunListResponse
from app.schemas.artifact import ArtifactResponse, ArtifactCreate, ArtifactListResponse

__all__ = [
    # Base
    "BaseSchema",
    "PaginatedResponse",
    # Health
    "HealthResponse",
    # Job
    "JobCreate",
    "JobResponse",
    "JobListResponse",
    "JobUpdate",
    # Agent
    "AgentRunResponse",
    "AgentRunCreate",
    "AgentRunListResponse",
    # Artifact
    "ArtifactResponse",
    "ArtifactCreate",
    "ArtifactListResponse",
]

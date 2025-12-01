#models/__init__.py
"""
SQLAlchemy models for the Agentic Platform.

All models are imported here for easy access and Alembic discovery.
"""

from app.models.base import BaseModel, TimestampMixin, generate_uuid
from app.models.job import Job, JobStatus
from app.models.agent_run import AgentRun, AgentRunStatus
from app.models.artifact import Artifact, ArtifactType

__all__ = [
    # Base
    "BaseModel",
    "TimestampMixin",
    "generate_uuid",
    # Job
    "Job",
    "JobStatus",
    # Agent Run
    "AgentRun",
    "AgentRunStatus",
    # Artifact
    "Artifact",
    "ArtifactType",
]

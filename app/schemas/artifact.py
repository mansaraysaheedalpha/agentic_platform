# app/schemas/artifact.py
"""
Artifact-related schemas.
"""

from typing import Any
from uuid import UUID

from pydantic import Field, ConfigDict

from app.models.artifact import ArtifactType
from app.schemas.base import BaseSchema, IdentifiableSchema, TimestampSchema, PaginatedResponse


class ArtifactResponse(IdentifiableSchema, TimestampSchema):
    """Schema for artifact responses."""

    job_id: UUID
    agent_run_id: UUID | None

    filename: str
    artifact_type: ArtifactType
    mime_type: str

    # We might not want to return full content in list views, so keep it optional
    content: str | None
    file_path: str | None
    file_size: int

    description: str | None

    metadata: dict[str, Any] | None = Field(
        default=None, validation_alias="artifact_metadata"
    )

    version: int
    parent_artifact_id: UUID | None

    model_config = ConfigDict(from_attributes=True)


class ArtifactCreate(BaseSchema):
    """Schema for creating an artifact."""

    job_id: UUID
    agent_run_id: UUID | None = None

    filename: str
    artifact_type: ArtifactType
    mime_type: str = "text/plain"

    content: str | None = None
    description: str | None = None
    metadata: dict[str, Any] | None = None


class ArtifactListResponse(PaginatedResponse[ArtifactResponse]):
    """Paginated list of artifacts."""

    pass

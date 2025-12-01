# app/schemas/job.py
"""
Job-related schemas for API requests and responses.
"""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import Field, ConfigDict

from app.models.job import JobStatus

# FIXED: Added PaginatedResponse to the import list
from app.schemas.base import (
    BaseSchema,
    TimestampSchema,
    IdentifiableSchema,
    PaginatedResponse,
)


# -----------------------------------------------------------------------------
# Request Schemas
# -----------------------------------------------------------------------------


class JobCreate(BaseSchema):
    """Schema for creating a new job."""

    title: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Short title for the job",
        examples=["Build a URL shortener"],
    )

    description: str | None = Field(
        default=None,
        max_length=5000,
        description="Detailed description of the project",
    )

    user_input: str = Field(
        ...,
        min_length=10,
        max_length=50000,
        description="The user's request/prompt describing what to build",
        examples=["I want to build a URL shortener service that..."],
    )

    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Additional metadata (tags, settings, etc.)",
    )


class JobUpdate(BaseSchema):
    """Schema for updating a job (partial update)."""

    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
    )

    description: str | None = None

    metadata: dict[str, Any] | None = None


# -----------------------------------------------------------------------------
# Response Schemas
# -----------------------------------------------------------------------------


class JobResponse(IdentifiableSchema, TimestampSchema):
    """Schema for job responses."""

    title: str
    description: str | None
    user_input: str

    status: JobStatus
    current_agent: str | None
    progress: int

    started_at: datetime | None
    completed_at: datetime | None

    result_summary: str | None
    error_message: str | None

    # Maps 'job_metadata' from DB model -> 'metadata' in API response
    metadata: dict[str, Any] | None = Field(
        default=None,
        validation_alias="job_metadata",
    )

    # Computed field handled by the ORM property
    duration_seconds: float | None = None

    model_config = ConfigDict(
        from_attributes=True,  # Allow creating from ORM models
    )


class JobListResponse(PaginatedResponse[JobResponse]):
    """
    Schema for listing jobs with pagination.
    Inherits structure: items, total, page, page_size, total_pages
    """

    pass

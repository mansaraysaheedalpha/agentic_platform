# models/job.py
"""
Job model - tracks agent pipeline executions.

A Job represents a complete user request that may involve
multiple agents working in sequence (Planner -> Analyst -> Designer -> etc.)
"""

import enum
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import String, Text, DateTime, Enum
from sqlalchemy.dialects.postgresql import JSONB  # Optimized for Postgres
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import BaseModel, TimestampMixin, utc_now

# Prevent circular imports while keeping type hints working
if TYPE_CHECKING:
    from app.models.agent_run import AgentRun
    from app.models.artifact import Artifact


class JobStatus(str, enum.Enum):
    """Status of a job through its lifecycle."""

    PENDING = "pending"  # Job created, waiting to start
    RUNNING = "running"  # Job is actively being processed
    PAUSED = "paused"  # Job is paused (e.g., waiting for user input)
    COMPLETED = "completed"  # Job finished successfully
    FAILED = "failed"  # Job failed with an error
    CANCELLED = "cancelled"  # Job was cancelled by user


class Job(BaseModel, TimestampMixin):
    """
    Represents a complete agent pipeline execution.

    A job tracks:
    - The user's original request
    - Current status and progress
    - Which agents have run and their outputs
    - Final results or error information
    """

    __tablename__ = "jobs"

    # -------------------------------------------------------------------------
    # Core Fields
    # -------------------------------------------------------------------------

    tenant_id: Mapped[str] = mapped_column(
        String(50),
        default="default",
        nullable=False,
        index=True,
        doc="ID of the organization/user who owns this job",
    )
    
    title: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        doc="Short title for the job",
    )

    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        doc="Detailed description of what the user wants to build",
    )

    user_input: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        doc="The original user request/prompt",
    )

    # -------------------------------------------------------------------------
    # Status & Progress
    # -------------------------------------------------------------------------

    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus, name="job_status_enum", native_enum=True),
        default=JobStatus.PENDING,
        nullable=False,
        index=True,
        doc="Current job status",
    )

    current_agent: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        doc="Name of the currently running agent",
    )

    progress: Mapped[int] = mapped_column(
        default=0,
        nullable=False,
        doc="Progress percentage (0-100)",
    )

    # -------------------------------------------------------------------------
    # Timing
    # -------------------------------------------------------------------------

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="When the job started processing",
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="When the job finished (success or failure)",
    )

    # -------------------------------------------------------------------------
    # Results & Errors
    # -------------------------------------------------------------------------

    result_summary: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        doc="Summary of the job results",
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        doc="Error message if job failed",
    )

    # IMPROVEMENT: Use JSONB for Postgres performance
    error_details: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
        doc="Detailed error information (stack trace, context)",
    )

    # -------------------------------------------------------------------------
    # Metadata
    # -------------------------------------------------------------------------

    # CRITICAL FIX: Renamed column to avoid conflict with SQLAlchemy's 'metadata' attribute
    job_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
        doc="Additional metadata (tags, settings, etc.)",
    )

    # -------------------------------------------------------------------------
    # Relationships
    # -------------------------------------------------------------------------

    # Using string forward references allows lazy resolution
    agent_runs: Mapped[list["AgentRun"]] = relationship(
        "AgentRun",
        back_populates="job",
        cascade="all, delete-orphan",
        lazy="selectin",  # Optimized for async loading
    )

    artifacts: Mapped[list["Artifact"]] = relationship(
        "Artifact",
        back_populates="job",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    # -------------------------------------------------------------------------
    # Methods
    # -------------------------------------------------------------------------

    def start(self) -> None:
        """Mark the job as started."""
        if self.status != JobStatus.PENDING:
            # Depending on your logic, you might want to allow restarting
            # or log a warning here.
            pass

        self.status = JobStatus.RUNNING
        self.started_at = utc_now()

    def complete(self, summary: str | None = None) -> None:
        """Mark the job as completed successfully."""
        self.status = JobStatus.COMPLETED
        self.completed_at = utc_now()
        self.progress = 100
        if summary:
            self.result_summary = summary

    def fail(
        self, error_message: str, error_details: dict[str, Any] | None = None
    ) -> None:
        """Mark the job as failed."""
        self.status = JobStatus.FAILED
        self.completed_at = utc_now()
        self.error_message = error_message
        self.error_details = error_details

    def cancel(self) -> None:
        """Mark the job as cancelled."""
        self.status = JobStatus.CANCELLED
        self.completed_at = utc_now()

    @property
    def duration_seconds(self) -> float | None:
        """Calculate job duration in seconds."""
        if self.started_at is None:
            return None

        end_time = self.completed_at or utc_now()
        return (end_time - self.started_at).total_seconds()

    @property
    def is_finished(self) -> bool:
        """Check if job is in a terminal state."""
        return self.status in (
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        )

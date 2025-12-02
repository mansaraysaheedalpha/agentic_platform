#models/agent_run.py
"""
AgentRun model - tracks individual agent executions within a job.

Each agent (Planner, Analyst, Designer, etc.) creates an AgentRun
when it starts processing, recording its inputs, outputs, and performance.
"""

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import String, Text, DateTime, Enum, Integer, ForeignKey, Float, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import BaseModel, TimestampMixin, utc_now

if TYPE_CHECKING:
    from app.models.job import Job


class AgentRunStatus(str, enum.Enum):
    """Status of an individual agent run."""

    PENDING = "pending"  # Waiting to start
    RUNNING = "running"  # Currently executing
    COMPLETED = "completed"  # Finished successfully
    FAILED = "failed"  # Failed with error
    SKIPPED = "skipped"  # Skipped (e.g., not needed for this job)


class AgentRun(BaseModel, TimestampMixin):
    """
    Represents a single agent's execution within a job.

    Tracks:
    - Which agent ran and for which job
    - Input provided to the agent
    - Output produced by the agent
    - Performance metrics (duration, tokens used, cost)
    - Any errors encountered
    """

    __tablename__ = "agent_runs"

    # -------------------------------------------------------------------------
    # Foreign Keys
    # -------------------------------------------------------------------------

    # CRITICAL FIX: Use Uuid type to match BaseModel's ID type
    job_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        doc="ID of the parent job",
    )

    # -------------------------------------------------------------------------
    # Agent Identification
    # -------------------------------------------------------------------------

    agent_name: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        index=True,
        doc="Name of the agent (e.g., 'planner', 'analyst')",
    )

    agent_version: Mapped[str] = mapped_column(
        String(20),
        default="1.0.0",
        nullable=False,
        doc="Version of the agent",
    )

    # -------------------------------------------------------------------------
    # Execution Order
    # -------------------------------------------------------------------------

    sequence_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        doc="Order in which this agent ran within the job (1, 2, 3...)",
    )

    # -------------------------------------------------------------------------
    # Status & Timing
    # -------------------------------------------------------------------------

    status: Mapped[AgentRunStatus] = mapped_column(
        Enum(AgentRunStatus, name="agent_run_status_enum", native_enum=True),
        default=AgentRunStatus.PENDING,
        nullable=False,
        index=True,
        doc="Current status of this agent run",
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="When the agent started",
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="When the agent finished",
    )

    # -------------------------------------------------------------------------
    # Input & Output
    # -------------------------------------------------------------------------

    # IMPROVEMENT: Use JSONB for Postgres performance
    input_data: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
        doc="Input provided to the agent",
    )

    output_data: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
        doc="Output produced by the agent",
    )

    # -------------------------------------------------------------------------
    # Performance Metrics
    # -------------------------------------------------------------------------

    iterations: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        doc="Number of think-act-observe loops",
    )

    input_tokens: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        doc="Total input tokens used",
    )

    output_tokens: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        doc="Total output tokens generated",
    )

    total_cost: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        doc="Estimated cost in USD",
    )

    model_used: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        doc="LLM model used (e.g., 'claude-sonnet-4-20250514')",
    )

    # -------------------------------------------------------------------------
    # Error Information
    # -------------------------------------------------------------------------

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        doc="Error message if agent failed",
    )

    error_details: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
        doc="Detailed error information",
    )

    # -------------------------------------------------------------------------
    # Relationships
    # -------------------------------------------------------------------------

    job: Mapped["Job"] = relationship(
        "Job",
        back_populates="agent_runs",
    )

    # -------------------------------------------------------------------------
    # Methods
    # -------------------------------------------------------------------------

    def start(self) -> None:
        """Mark the agent run as started."""
        self.status = AgentRunStatus.RUNNING
        self.started_at = utc_now()

    def complete(self, output_data: dict[str, Any] | None = None) -> None:
        """Mark the agent run as completed successfully."""
        self.status = AgentRunStatus.COMPLETED
        self.completed_at = utc_now()
        if output_data:
            self.output_data = output_data

    def fail(
        self, error_message: str, error_details: dict[str, Any] | None = None
    ) -> None:
        """Mark the agent run as failed."""
        self.status = AgentRunStatus.FAILED
        self.completed_at = utc_now()
        self.error_message = error_message
        self.error_details = error_details

    def record_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        model: str,
        cost: float | None = None,
    ) -> None:
        """Record token usage and cost."""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.model_used = model
        if cost:
            self.total_cost += cost

    @property
    def duration_seconds(self) -> float | None:
        """Calculate agent run duration in seconds."""
        if self.started_at is None:
            return None

        end_time = self.completed_at or utc_now()
        return (end_time - self.started_at).total_seconds()

    @property
    def total_tokens(self) -> int:
        """Total tokens used (input + output)."""
        return self.input_tokens + self.output_tokens

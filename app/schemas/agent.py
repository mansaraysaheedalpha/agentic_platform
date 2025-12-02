# app/schemas/agent.py
"""
Agent-related schemas for API responses.
"""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import ConfigDict

from app.models.agent_run import AgentRunStatus
from app.schemas.base import BaseSchema, TimestampSchema, IdentifiableSchema, PaginatedResponse


class AgentRunResponse(IdentifiableSchema, TimestampSchema):
    """Schema for agent run responses."""

    job_id: UUID

    agent_name: str
    agent_version: str
    sequence_number: int

    status: AgentRunStatus

    started_at: datetime | None
    completed_at: datetime | None

    input_data: dict[str, Any] | None
    output_data: dict[str, Any] | None

    iterations: int
    input_tokens: int
    output_tokens: int
    total_cost: float

    # This field triggered the warning because it starts with "model_"
    model_used: str | None

    error_message: str | None

    # Computed
    duration_seconds: float | None = None
    total_tokens: int | None = None

    model_config = ConfigDict(
        from_attributes=True,
        # FIX: Disable the warning for fields starting with "model_"
        protected_namespaces=(),
    )


class AgentRunCreate(BaseSchema):
    """Schema for creating an agent run (internal use)."""

    job_id: UUID
    agent_name: str
    sequence_number: int
    input_data: dict[str, Any] | None = None


class AgentRunListResponse(PaginatedResponse[AgentRunResponse]):
    """Paginated list of agent runs."""

    pass

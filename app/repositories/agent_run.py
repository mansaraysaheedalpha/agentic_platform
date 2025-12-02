"""
Agent Run Repository.

Handles database operations for Agent executions.
"""

from uuid import UUID
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.agent_run import AgentRun, AgentRunStatus
from app.repositories.base import BaseRepository


class AgentRunRepository(BaseRepository[AgentRun]):
    """Repository for AgentRun model."""

    def __init__(self, db: AsyncSession):
        super().__init__(AgentRun, db)

    async def get_by_job(self, job_id: UUID) -> Sequence[AgentRun]:
        """Get all agent runs for a specific job, ordered by sequence."""
        query = (
            select(AgentRun)
            .where(AgentRun.job_id == job_id)
            .order_by(AgentRun.sequence_number.asc())
        )
        result = await self.db.execute(query)
        return result.scalars().all()

    async def get_last_run(self, job_id: UUID) -> AgentRun | None:
        """Get the most recent agent run for a job."""
        query = (
            select(AgentRun)
            .where(AgentRun.job_id == job_id)
            .order_by(AgentRun.sequence_number.desc())
            .limit(1)
        )
        result = await self.db.execute(query)
        return result.scalar_one_or_none()

    async def update_usage(
        self, run_id: UUID, input_tokens: int, output_tokens: int, cost: float
    ) -> AgentRun | None:
        """Atomically increment token usage and cost."""
        run = await self.get(run_id)
        if not run:
            return None

        run.record_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=run.model_used or "unknown",  # Preserve existing model or default
            cost=cost,
        )
        await self.db.flush()
        return run

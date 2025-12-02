"""
Job Repository.

Handles database operations for Jobs.
"""

from datetime import datetime
from uuid import UUID
from typing import Sequence

from sqlalchemy import select, func, or_, and_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.job import Job, JobStatus
from app.repositories.base import BaseRepository


class JobRepository(BaseRepository[Job]):
    """Repository for Job model."""

    def __init__(self, db: AsyncSession):
        super().__init__(Job, db)

    async def get_with_details(self, job_id: UUID) -> Job | None:
        """Get job with all relationships loaded (runs, artifacts)."""
        query = (
            select(Job)
            .where(Job.id == job_id)
            .options(selectinload(Job.agent_runs), selectinload(Job.artifacts))
        )
        result = await self.db.execute(query)
        return result.scalar_one_or_none()

    async def list_with_cursor(
        self,
        page_size: int,
        cursor_created_at: datetime | None = None,
        cursor_job_id: UUID | None = None,
        status: JobStatus | None = None,
    ) -> Sequence[Job]:
        """
        List jobs using keyset pagination (cursor).
        Returns page_size + 1 items to detect if there is a next page.
        """
        query = select(Job).order_by(Job.created_at.desc(), Job.id.desc())

        if status:
            query = query.where(Job.status == status)

        if cursor_created_at and cursor_job_id:
            # Cursor Logic: (created_at < cursor_time) OR (created_at == cursor_time AND id < cursor_id)
            pagination_filter = or_(
                Job.created_at < cursor_created_at,
                and_(Job.created_at == cursor_created_at, Job.id < cursor_job_id),
            )
            query = query.where(pagination_filter)

        # Fetch one extra to determine has_next
        query = query.limit(page_size + 1)

        result = await self.db.execute(query)
        return result.scalars().all()

    async def count(self, status: JobStatus | None = None) -> int:
        """Count total jobs, optionally filtered by status."""
        query = select(func.count(Job.id))
        if status:
            query = query.where(Job.status == status)
        result = await self.db.execute(query)
        return result.scalar() or 0

    async def cancel(self, job_id: UUID) -> Job | None:
        """
        Cancel a job if it's not already finished.
        Returns the updated job or None if not found.
        Raises ValueError if job is already finished.
        """
        job = await self.get(job_id)
        if not job:
            return None

        if job.is_finished:
            raise ValueError(f"Job is already finished with status: {job.status}")

        job.cancel()
        await self.db.flush()
        await self.db.refresh(job)
        return job

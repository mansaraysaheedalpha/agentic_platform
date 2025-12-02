"""
Artifact Repository.

Handles database operations for generated files.
"""

from uuid import UUID
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.artifact import Artifact, ArtifactType
from app.repositories.base import BaseRepository


class ArtifactRepository(BaseRepository[Artifact]):
    """Repository for Artifact model."""

    def __init__(self, db: AsyncSession):
        super().__init__(Artifact, db)

    async def get_by_job(self, job_id: UUID) -> Sequence[Artifact]:
        """Get all artifacts for a job."""
        query = select(Artifact).where(Artifact.job_id == job_id)
        result = await self.db.execute(query)
        return result.scalars().all()

    async def get_by_filename(self, job_id: UUID, filename: str) -> Artifact | None:
        """Find a specific file within a job (useful for versioning check)."""
        query = select(Artifact).where(
            Artifact.job_id == job_id, Artifact.filename == filename
        )
        result = await self.db.execute(query)
        return result.scalar_one_or_none()

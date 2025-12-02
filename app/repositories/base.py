"""
Base Repository.

Provides generic CRUD operations for all database models.
Inherit from this class to get standard methods for free.
"""

from typing import Generic, TypeVar, Type, Any, Sequence
from uuid import UUID

from sqlalchemy import select, update, delete, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.base import BaseModel

# Generic Type Variable for Models
ModelType = TypeVar("ModelType", bound=BaseModel)


class BaseRepository(Generic[ModelType]):
    """
    Base repository class with default CRUD operations.
    """

    def __init__(self, model: Type[ModelType], db: AsyncSession):
        self.model = model
        self.db = db

    async def create(self, **kwargs: Any) -> ModelType:
        """Create a new record."""
        obj = self.model(**kwargs)
        self.db.add(obj)
        await self.db.flush()
        await self.db.refresh(obj)
        return obj

    async def get(self, id: UUID) -> ModelType | None:
        """Get a record by ID."""
        query = select(self.model).where(self.model.id == id)
        result = await self.db.execute(query)
        return result.scalar_one_or_none()

    async def get_all(self, skip: int = 0, limit: int = 100) -> Sequence[ModelType]:
        """Get all records with simple offset pagination."""
        query = select(self.model).offset(skip).limit(limit)
        result = await self.db.execute(query)
        return result.scalars().all()

    async def update(self, id: UUID, **kwargs: Any) -> ModelType | None:
        """Update a record by ID."""
        # 1. Check existence
        existing = await self.get(id)
        if not existing:
            return None

        # 2. Update fields
        for key, value in kwargs.items():
            if hasattr(existing, key):
                setattr(existing, key, value)

        # 3. Flush to DB
        await self.db.flush()
        await self.db.refresh(existing)
        return existing

    async def delete(self, id: UUID) -> bool:
        """Delete a record by ID."""
        existing = await self.get(id)
        if not existing:
            return False

        await self.db.delete(existing)
        return True

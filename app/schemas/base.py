# app/schemas/base.py
"""
Base schema utilities shared across all schemas.
"""

from datetime import datetime
from typing import Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class BaseSchema(BaseModel):
    """
    Base schema with common configuration.

    All schemas inherit from this for consistent behavior.
    """

    model_config = ConfigDict(
        # Use enum values instead of names in JSON
        use_enum_values=True,
        # Allow population by field name or alias
        populate_by_name=True,
        # Validate on assignment (not just init)
        validate_assignment=True,
        # Strip whitespace from strings
        str_strip_whitespace=True,
    )


class TimestampSchema(BaseSchema):
    """Schema mixin for timestamp fields."""

    created_at: datetime
    updated_at: datetime


class IdentifiableSchema(BaseSchema):
    """Schema mixin for entities with ID."""

    id: UUID


# Generic type for paginated responses
T = TypeVar("T")


class PaginatedResponse(BaseSchema, Generic[T]):
    """
    Generic paginated response wrapper.

    Usage:
        PaginatedResponse[JobResponse]
    """

    items: list[T]
    total: int
    page: int
    page_size: int
    total_pages: int
    next_cursor: str | None = None

    @property
    def has_next(self) -> bool:
        if self.next_cursor is not None:
            return True
        return self.page < self.total_pages

    @property
    def has_prev(self) -> bool:
        return self.page > 1

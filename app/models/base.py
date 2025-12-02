#models/base.py
"""
Base model utilities for all SQLAlchemy models.

Provides:
- Native UUID generation (Postgres optimized)
- Timestamp mixin (created_at, updated_at)
- Base model class with common functionality
- Automatic table naming with correct pluralization
"""

import uuid
import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Uuid
from sqlalchemy.orm import Mapped, mapped_column, declared_attr

# Ensure this import matches your file structure
from app.core.database import Base


def generate_uuid() -> uuid.UUID:
    """Generate a new native UUID object."""
    return uuid.uuid4()


def utc_now() -> datetime:
    """Get current UTC datetime with timezone info."""
    return datetime.now(timezone.utc)


class TimestampMixin:
    """
    Mixin that adds created_at and updated_at columns.
    
    Usage:
        class MyModel(BaseModel, TimestampMixin):
            ...
    """
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
    
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )


class BaseModel(Base):
    """
    Abstract base model with UUID primary key.
    
    All models should inherit from this class:
        class Job(BaseModel, TimestampMixin):
            ...
    """
    
    __abstract__ = True
    
    # Use native UUID type. 
    # This maps to the efficient UUID type in Postgres and CHAR(32) in SQLite/others.
    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=generate_uuid,
    )
    
    @declared_attr.directive
    def __tablename__(cls) -> str:
        """
        Auto-generate table name from class name with smart pluralization.
        JobRun   -> job_runs
        Category -> categories
        Process  -> processes
        """
        # 1. Convert CamelCase to snake_case
        name = cls.__name__
        snake_case = re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()
        
        # 2. Smart Pluralization Rules
        if snake_case.endswith('y') and not snake_case.endswith(('ay', 'ey', 'oy', 'uy')):
            # Category -> categories, but Day -> days
            return f"{snake_case[:-1]}ies"
        
        if snake_case.endswith(('s', 'x', 'z', 'ch', 'sh')):
            # Process -> processes, Box -> boxes
            return f"{snake_case}es"
            
        return f"{snake_case}s"
    
    def to_dict(self) -> dict[str, Any]:
        """
        Convert model to dictionary safely.
        
        Automatically converts UUIDs and Datetimes to strings to ensure
        the result is JSON serializable.
        """
        result = {}
        for column in self.__table__.columns:
            value = getattr(self, column.name)
            
            # Handle UUID serialization
            if isinstance(value, uuid.UUID):
                value = str(value)
                
            # Handle Datetime serialization (ISO format)
            elif isinstance(value, datetime):
                value = value.isoformat()
                
            result[column.name] = value
            
        return result
    
    def __repr__(self) -> str:
        """String representation for debugging."""
        return f"<{self.__class__.__name__}(id={self.id})>"
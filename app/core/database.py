#app/core/database.py
"""
Database configuration and session management.

Uses SQLAlchemy 2.0 async with asyncpg driver for PostgreSQL.
Provides:
- Async engine and session factory
- Dependency injection for FastAPI
- Base class for all models
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import MetaData, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
    AsyncEngine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings

# UPDATED: Changed to 'logging' to match previous file review
from app.core.logger import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Naming Convention for Constraints
# -----------------------------------------------------------------------------
# This ensures consistent, predictable names for all database constraints
# which is crucial for migrations with Alembic

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",  # Index
    "uq": "uq_%(table_name)s_%(column_0_name)s",  # Unique constraint
    "ck": "ck_%(table_name)s_%(constraint_name)s",  # Check constraint
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",  # Foreign key
    "pk": "pk_%(table_name)s",  # Primary key
}

metadata = MetaData(naming_convention=NAMING_CONVENTION)


# -----------------------------------------------------------------------------
# Base Model Class
# -----------------------------------------------------------------------------


class Base(DeclarativeBase):
    """
    Base class for all SQLAlchemy models.

    All models inherit from this class:
        class User(Base):
            __tablename__ = "users"
            ...
    """

    metadata = metadata


# -----------------------------------------------------------------------------
# Engine and Session Factory
# -----------------------------------------------------------------------------

# These are initialized lazily on first use
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """
    Get or create the async database engine.

    The engine is created once and reused for all connections.
    """
    global _engine

    if _engine is None:
        settings = get_settings()

        # asyncpg uses 'ssl' instead of 'sslmode'
        # Convert the URL parameter for compatibility
        # FIX: Ensure it is a string before replacing (if using Pydantic types)
        database_url = str(settings.database_url)
        if "sslmode=require" in database_url:
            database_url = database_url.replace("sslmode=require", "ssl=require")

        _engine = create_async_engine(
            database_url,
            pool_size=settings.database_pool_size,
            max_overflow=10,
            pool_pre_ping=True,  # Handles closed connections gracefully
            echo=settings.debug,
        )

        logger.info(
            "Database engine created",
            pool_size=settings.database_pool_size,
            echo=settings.debug,
        )

    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """
    Get or create the async session factory.

    The session factory creates new sessions for each request/operation.
    """
    global _session_factory

    if _session_factory is None:
        engine = get_engine()

        _session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,  # Don't expire objects after commit (Crucial for Async)
            autocommit=False,
            autoflush=False,
        )

        logger.debug("Session factory created")

    return _session_factory


# -----------------------------------------------------------------------------
# Session Context Manager
# -----------------------------------------------------------------------------


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Context manager for database sessions.

    Automatically handles commit/rollback and closing.

    Usage:
        async with get_session() as session:
            result = await session.execute(select(User))
            users = result.scalars().all()
    """
    session_factory = get_session_factory()
    session = session_factory()

    try:
        yield session
        # Unit of Work pattern: Auto-commit on success
        await session.commit()
    except Exception:
        # Auto-rollback on any error
        await session.rollback()
        raise
    finally:
        await session.close()


# -----------------------------------------------------------------------------
# FastAPI Dependency
# -----------------------------------------------------------------------------


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency for database sessions.

    Usage in routes:
        @router.get("/users")
        async def get_users(db: AsyncSession = Depends(get_db)):
            result = await db.execute(select(User))
            return result.scalars().all()
    """
    async with get_session() as session:
        yield session


# -----------------------------------------------------------------------------
# Database Lifecycle
# -----------------------------------------------------------------------------


async def init_db() -> None:
    """
    Initialize database connection.

    Call this on application startup.
    Creates the engine and verifies the connection.
    """
    engine = get_engine()

    try:
        # Test the connection
        async with engine.begin() as conn:
            # FIX: Use text() for SQL strings in SQLAlchemy 2.0
            await conn.execute(text("SELECT 1"))

        logger.info("Database connection established")
    except Exception as e:
        logger.error("Failed to connect to database", error=str(e))
        raise


async def close_db() -> None:
    """
    Close database connections.

    Call this on application shutdown.
    """
    global _engine, _session_factory

    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("Database connections closed")


# -----------------------------------------------------------------------------
# Test Connection
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    from app.core.logger import setup_logging

    async def test_connection():
        setup_logging()

        logger.info("Testing database connection...")

        try:
            await init_db()

            # Test a simple query
            async with get_session() as session:
                # FIX: Use text() for SQL strings
                result = await session.execute(text("SELECT 1"))
                value = result.scalar()
                logger.info("Query result", value=value)

            logger.info("✓ Database connection test passed")

        except Exception as e:
            logger.error("✗ Database connection test failed", error=str(e))
            # Raise so CI/CD pipelines fail if this script fails
            raise
        finally:
            await close_db()

    asyncio.run(test_connection())

# app/routers/jobs.py
"""
Job management endpoints.

Handles creating, listing, retrieving, and managing jobs
that orchestrate the agent pipeline.
"""

from uuid import UUID
from typing import cast
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.logger import get_logger
from app.models.job import Job, JobStatus
from app.schemas.job import (
    JobCreate,
    JobResponse,
    JobListResponse,
    JobUpdate,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])


# -----------------------------------------------------------------------------
# Create Job
# -----------------------------------------------------------------------------


@router.post(
    "",
    response_model=JobResponse,
    status_code=201,
    summary="Create a new job",
    description="Create a new job to process a user request through the agent pipeline",
)
async def create_job(
    job_data: JobCreate,
    db: AsyncSession = Depends(get_db),
) -> Job:
    """
    Create a new job.
    The job will be created in PENDING status.
    """
    logger.info("Creating new job", title=job_data.title)

    job = Job(
        title=job_data.title,
        description=job_data.description,
        user_input=job_data.user_input,
        # Map Pydantic 'metadata' field to SQLAlchemy 'job_metadata' column
        job_metadata=job_data.metadata,
    )

    db.add(job)
    await db.flush()  # Get the ID without committing
    await db.refresh(job)  # Load all fields (created_at, etc.)

    logger.info("Job created", job_id=str(job.id), title=job.title)

    return job


# -----------------------------------------------------------------------------
# List Jobs
# -----------------------------------------------------------------------------


@router.get(
    "",
    response_model=JobListResponse,
    summary="List all jobs",
    description="Retrieve a paginated list of jobs with optional filtering",
)
async def list_jobs(
    db: AsyncSession = Depends(get_db),
    page: int = Query(default=1, ge=1, description="Page number"),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
    status: JobStatus | None = Query(default=None, description="Filter by status"),
) -> JobListResponse:
    """
    List jobs with pagination and optional status filter.
    """
    # Build query
    query = select(Job).order_by(Job.created_at.desc())
    count_query = select(func.count(Job.id))

    # Apply status filter
    if status:
        query = query.where(Job.status == status)
        count_query = count_query.where(Job.status == status)

    # Get total count
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # Apply pagination
    # TODO: Switch to cursor-based pagination for better performance at scale (>10k rows)
    offset = (page - 1) * page_size
    query = query.offset(offset).limit(page_size)

    # Execute query
    result = await db.execute(query)
    jobs = result.scalars().all()

    # Calculate total pages
    total_pages = (total + page_size - 1) // page_size if total > 0 else 1

    return JobListResponse(
        items=cast(list[JobResponse], jobs),
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


# -----------------------------------------------------------------------------
# Get Single Job
# -----------------------------------------------------------------------------


@router.get(
    "/{job_id}",
    response_model=JobResponse,
    summary="Get a job by ID",
    description="Retrieve detailed information about a specific job",
)
async def get_job(
    job_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> Job:
    """
    Get a job by its ID.
    Raises 404 if job not found.
    """
    # Use select() instead of get() for async consistency
    result = await db.execute(select(Job).where(Job.id == job_id))
    job = result.scalar_one_or_none()

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    return job


# -----------------------------------------------------------------------------
# Update Job
# -----------------------------------------------------------------------------


@router.patch(
    "/{job_id}",
    response_model=JobResponse,
    summary="Update a job",
    description="Partially update a job's metadata",
)
async def update_job(
    job_id: UUID,
    job_data: JobUpdate,
    db: AsyncSession = Depends(get_db),
) -> Job:
    """
    Update a job's title, description, or metadata.
    Only non-null fields in the request will be updated.
    """
    result = await db.execute(select(Job).where(Job.id == job_id))
    job = result.scalar_one_or_none()

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    # Update only provided fields
    update_data = job_data.model_dump(exclude_unset=True)

    for field, value in update_data.items():
        if field == "metadata":
            # Map API 'metadata' -> DB 'job_metadata'
            # Note: This is a full replacement of the metadata dictionary
            setattr(job, "job_metadata", value)
        else:
            setattr(job, field, value)

    await db.flush()
    await db.refresh(job)

    logger.info("Job updated", job_id=str(job_id))

    return job


# -----------------------------------------------------------------------------
# Delete Job
# -----------------------------------------------------------------------------


@router.delete(
    "/{job_id}",
    status_code=204,
    summary="Delete a job",
    description="Delete a job and all its associated data",
)
async def delete_job(
    job_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> None:
    """
    Delete a job.
    This also deletes all associated agent runs and artifacts (CASCADE).
    """
    result = await db.execute(select(Job).where(Job.id == job_id))
    job = result.scalar_one_or_none()

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    await db.delete(job)
    # Commit happens automatically via dependency or can be forced here
    # In this pattern, the dependency handles commit on exit if no error

    logger.info("Job deleted", job_id=str(job_id))


# -----------------------------------------------------------------------------
# Job Actions
# -----------------------------------------------------------------------------


@router.post(
    "/{job_id}/cancel",
    response_model=JobResponse,
    summary="Cancel a job",
    description="Cancel a running or pending job",
)
async def cancel_job(
    job_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> Job:
    """
    Cancel a job.
    Only jobs in PENDING or RUNNING status can be cancelled.
    """
    result = await db.execute(select(Job).where(Job.id == job_id))
    job = result.scalar_one_or_none()

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    if job.is_finished:
        raise HTTPException(
            status_code=400,
            detail=f"Job {job_id} is already finished with status: {job.status}",
        )

    job.cancel()
    await db.flush()
    await db.refresh(job)

    logger.info("Job cancelled", job_id=str(job_id))

    return job

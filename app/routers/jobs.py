# app/routers/jobs.py
"""
Job management endpoints.

Handles creating, listing, retrieving, and managing jobs
that orchestrate the agent pipeline.
"""

import base64
import binascii
import json
from datetime import datetime
from typing import cast
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.logger import get_logger
from app.models.job import Job, JobStatus
from app.schemas.job import (
    JobCreate,
    JobListResponse,
    JobResponse,
    JobUpdate,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])


def _encode_cursor(job: Job) -> str:
    """
    Encode a job's position into an opaque cursor string.
    Cursor format: base64(json({created_at, id}))
    """
    payload = {
        "created_at": job.created_at.isoformat(),
        "id": str(job.id),
    }
    raw = json.dumps(payload).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("utf-8")


def _decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    """
    Decode a cursor string back into its components.
    """
    try:
        decoded = base64.urlsafe_b64decode(cursor.encode("utf-8")).decode("utf-8")
        data = json.loads(decoded)
        created_at = datetime.fromisoformat(data["created_at"])
        job_id = UUID(data["id"])
    except (ValueError, KeyError, json.JSONDecodeError, binascii.Error):
        raise HTTPException(status_code=400, detail="Invalid cursor value")

    return created_at, job_id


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
    cursor: str | None = Query(
        default=None,
        description="Opaque cursor returned from a previous response",
    ),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
    status: JobStatus | None = Query(default=None, description="Filter by status"),
) -> JobListResponse:
    """
    List jobs with cursor-based pagination.
    """
    # 1. Base Query
    # Ordering must be deterministic: created_at desc, then ID desc (as tie-breaker)
    query = select(Job).order_by(Job.created_at.desc(), Job.id.desc())
    count_query = select(func.count(Job.id))

    # 2. Filters
    filters = []
    if status:
        filters.append(Job.status == status)

    if filters:
        query = query.where(*filters)
        count_query = count_query.where(*filters)

    # 3. Apply Cursor (Keyset Pagination)
    cursor_created_at: datetime | None = None
    cursor_job_id: UUID | None = None

    if cursor:
        cursor_created_at, cursor_job_id = _decode_cursor(cursor)

        # Logic: Get rows where (created_at, id) < (cursor_created_at, cursor_id)
        # SQL Equivalent:
        # WHERE created_at < cursor_time
        # OR (created_at = cursor_time AND id < cursor_id)
        pagination_filter = or_(
            Job.created_at < cursor_created_at,
            and_(Job.created_at == cursor_created_at, Job.id < cursor_job_id),
        )
        query = query.where(pagination_filter)

    # 4. Fetch Data (Over-fetch by 1 to detect next page)
    result = await db.execute(query.limit(page_size + 1))
    job_rows = result.scalars().all()

    has_more = len(job_rows) > page_size
    jobs = job_rows[:page_size]

    # 5. Generate Next Cursor
    next_cursor = None
    if has_more and jobs:
        next_cursor = _encode_cursor(jobs[-1])

    # 6. Calculate Totals
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    total_pages = (total + page_size - 1) // page_size if total > 0 else 1

    # OPTIMIZATION: If using cursor, skip expensive "current page" calculation.
    # Standard practice for infinite scroll is to return 0 or -1 for page when using cursors.
    # If the client provided no cursor (page 1), we know we are on page 1.
    page = 1
    if cursor:
        page = 0  # 0 indicates "unknown page due to cursor navigation"

    return JobListResponse(
        items=cast(list[JobResponse], jobs),
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        next_cursor=next_cursor,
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

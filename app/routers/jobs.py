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
from typing import Annotated, cast
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.llm import LLMService
from app.core.logger import get_logger
from app.models.job import Job, JobStatus
from app.repositories.agent_run import AgentRunRepository
from app.repositories.artifact import ArtifactRepository
from app.repositories.job import JobRepository
from app.schemas.job import (
    JobCreate,
    JobListResponse,
    JobResponse,
    JobUpdate,
)
from app.services.orchestrator import Orchestrator

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])


# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------


def get_job_repository(db: AsyncSession = Depends(get_db)) -> JobRepository:
    """Dependency to get JobRepository instance."""
    return JobRepository(db)


def get_orchestrator(db: AsyncSession = Depends(get_db)) -> Orchestrator:
    """Dependency to get Orchestrator instance with all required services."""
    return Orchestrator(
        job_repo=JobRepository(db),
        run_repo=AgentRunRepository(db),
        artifact_repo=ArtifactRepository(db),
        llm=LLMService(),
    )


# Type aliases for cleaner function signatures
JobRepo = Annotated[JobRepository, Depends(get_job_repository)]
OrchestratorDep = Annotated[Orchestrator, Depends(get_orchestrator)]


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
    repo: JobRepo,
) -> Job:
    """
    Create a new job.
    The job will be created in PENDING status.
    """
    logger.info("Creating new job", title=job_data.title)

    job = await repo.create(
        title=job_data.title,
        description=job_data.description,
        user_input=job_data.user_input,
        job_metadata=job_data.metadata,
    )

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
    repo: JobRepo,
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
    # 1. Parse cursor if provided
    cursor_created_at: datetime | None = None
    cursor_job_id: UUID | None = None

    if cursor:
        cursor_created_at, cursor_job_id = _decode_cursor(cursor)

    # 2. Fetch jobs using repository (returns page_size + 1 for has_more detection)
    job_rows = await repo.list_with_cursor(
        page_size=page_size,
        cursor_created_at=cursor_created_at,
        cursor_job_id=cursor_job_id,
        status=status,
    )

    has_more = len(job_rows) > page_size
    jobs = list(job_rows[:page_size])

    # 3. Generate next cursor
    next_cursor = None
    if has_more and jobs:
        next_cursor = _encode_cursor(jobs[-1])

    # 4. Get total count
    total = await repo.count(status=status)
    total_pages = (total + page_size - 1) // page_size if total > 0 else 1

    # Page number: 1 if no cursor, 0 if using cursor (unknown position)
    page = 1 if not cursor else 0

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
    repo: JobRepo,
) -> Job:
    """
    Get a job by its ID.
    Raises 404 if job not found.
    """
    job = await repo.get(job_id)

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
    repo: JobRepo,
) -> Job:
    """
    Update a job's title, description, or metadata.
    Only non-null fields in the request will be updated.
    """
    # Build update kwargs, mapping 'metadata' -> 'job_metadata'
    update_data = job_data.model_dump(exclude_unset=True)
    if "metadata" in update_data:
        update_data["job_metadata"] = update_data.pop("metadata")

    job = await repo.update(job_id, **update_data)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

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
    repo: JobRepo,
) -> None:
    """
    Delete a job.
    This also deletes all associated agent runs and artifacts (CASCADE).
    """
    deleted = await repo.delete(job_id)

    if not deleted:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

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
    repo: JobRepo,
) -> Job:
    """
    Cancel a job.
    Only jobs in PENDING or RUNNING status can be cancelled.
    """
    try:
        job = await repo.cancel(job_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    logger.info("Job cancelled", job_id=str(job_id))

    return job


@router.post(
    "/{job_id}/run",
    response_model=JobResponse,
    summary="Run a job",
    description="Start executing a job through the agent pipeline",
)
async def run_job(
    job_id: UUID,
    background_tasks: BackgroundTasks,
    repo: JobRepo,
    orchestrator: OrchestratorDep,
) -> Job:
    """
    Start executing a job through the agent pipeline.

    The job execution runs in the background. The response returns
    immediately with the job in RUNNING status.

    Only jobs in PENDING status can be started.
    """
    # 1. Verify job exists
    job = await repo.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    # 2. Check job is in valid state to start
    if job.status == JobStatus.RUNNING:
        raise HTTPException(
            status_code=400,
            detail=f"Job {job_id} is already running",
        )

    if job.is_finished:
        raise HTTPException(
            status_code=400,
            detail=f"Job {job_id} is already finished with status: {job.status}",
        )

    # 3. Queue background execution
    logger.info("Queueing job for execution", job_id=str(job_id))
    background_tasks.add_task(orchestrator.run_job, job_id)

    # 4. Return the job (background task will update it asynchronously)
    return job

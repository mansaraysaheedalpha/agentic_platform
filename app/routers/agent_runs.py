# app/routers/agent_runs.py
"""
Agent run management endpoints.

Handles listing and retrieving agent runs within jobs.
Agent runs track individual agent executions in the pipeline.
"""

from typing import Annotated, cast
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.logger import get_logger
from app.models.agent_run import AgentRun
from app.repositories.agent_run import AgentRunRepository
from app.repositories.job import JobRepository
from app.schemas.agent import AgentRunResponse, AgentRunListResponse

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Agent Runs"])


# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------


def get_agent_run_repository(db: AsyncSession = Depends(get_db)) -> AgentRunRepository:
    """Dependency to get AgentRunRepository instance."""
    return AgentRunRepository(db)


def get_job_repository(db: AsyncSession = Depends(get_db)) -> JobRepository:
    """Dependency to get JobRepository instance."""
    return JobRepository(db)


AgentRunRepo = Annotated[AgentRunRepository, Depends(get_agent_run_repository)]
JobRepo = Annotated[JobRepository, Depends(get_job_repository)]


# -----------------------------------------------------------------------------
# List Agent Runs for a Job
# -----------------------------------------------------------------------------


@router.get(
    "/jobs/{job_id}/runs",
    response_model=AgentRunListResponse,
    summary="List agent runs for a job",
    description="Retrieve all agent runs for a specific job, ordered by sequence",
)
async def list_job_agent_runs(
    job_id: UUID,
    repo: AgentRunRepo,
    job_repo: JobRepo,
) -> AgentRunListResponse:
    """
    List all agent runs for a job.
    Returns runs ordered by sequence number (execution order).
    """
    # Verify job exists
    job = await job_repo.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    runs = await repo.get_by_job(job_id)
    runs_list = list(runs)

    return AgentRunListResponse(
        items=cast(list[AgentRunResponse], runs_list),
        total=len(runs_list),
        page=1,
        page_size=len(runs_list),
        total_pages=1,
    )


# -----------------------------------------------------------------------------
# Get Single Agent Run
# -----------------------------------------------------------------------------


@router.get(
    "/runs/{run_id}",
    response_model=AgentRunResponse,
    summary="Get an agent run by ID",
    description="Retrieve detailed information about a specific agent run",
)
async def get_agent_run(
    run_id: UUID,
    repo: AgentRunRepo,
) -> AgentRun:
    """
    Get an agent run by its ID.
    Raises 404 if not found.
    """
    run = await repo.get(run_id)

    if run is None:
        raise HTTPException(status_code=404, detail=f"Agent run {run_id} not found")

    return run


# -----------------------------------------------------------------------------
# Get Latest Agent Run for a Job
# -----------------------------------------------------------------------------


@router.get(
    "/jobs/{job_id}/runs/latest",
    response_model=AgentRunResponse,
    summary="Get the latest agent run for a job",
    description="Retrieve the most recent agent run for a specific job",
)
async def get_latest_agent_run(
    job_id: UUID,
    repo: AgentRunRepo,
    job_repo: JobRepo,
) -> AgentRun:
    """
    Get the most recent agent run for a job.
    Raises 404 if job not found or has no runs.
    """
    # Verify job exists
    job = await job_repo.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    run = await repo.get_last_run(job_id)

    if run is None:
        raise HTTPException(
            status_code=404, detail=f"No agent runs found for job {job_id}"
        )

    return run

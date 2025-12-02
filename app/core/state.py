"""
State Manager.

Handles the persistence and retrieval of agent context.

Instead of storing a monolithic 'state' blob, this class dynamically
reconstructs the state from the immutable `AgentRun` history in the database.
This ensures the 'Source of Truth' is always the execution log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List
from uuid import UUID

from app.core.exceptions import JobNotFoundError
from app.core.logger import get_logger
from app.models.agent_run import AgentRunStatus
from app.repositories.agent_run import AgentRunRepository
from app.repositories.job import JobRepository

logger = get_logger(__name__)


def utc_now() -> datetime:
    """Return the current UTC time as an aware datetime."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class AgentOutput:
    """
    Represents the output of a single agent execution step.

    This wraps the `output_data` stored on AgentRun, which (per BaseAgent)
    is expected to look like:

        {
            "output":   <final textual output>,
            "artifacts": [<artifact_id>, ...],
            "metadata": { ... arbitrary metadata ... }
        }

    We keep `raw_output_data` for full fidelity in case the structure evolves.
    """

    agent_name: str
    status: AgentRunStatus
    output: Any | None
    metadata: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)  # List of Artifact IDs
    timestamp: datetime = field(default_factory=utc_now)
    raw_output_data: Dict[str, Any] = field(default_factory=dict)

    @property
    def data(self) -> Dict[str, Any]:
        """
        Backwards-compatible view of the underlying data.

        Historically, callers may have expected a single `data` dict; we now
        standardize around `output` + `metadata` + `artifacts`, but keep this
        property as a safe alias to the raw payload.
        """
        return self.raw_output_data


@dataclass
class AgentState:
    """
    The aggregate state of a Job, reconstructed from history.

    Attributes:
        job_id:        ID of the job whose state this represents.
        current_agent: Name of the agent that should run next (if any).
        history:       Chronological list of AgentOutput entries (oldest → newest).
    """

    job_id: UUID
    current_agent: str | None
    history: List[AgentOutput] = field(default_factory=list)

    # -----------------------------------------------------------------------
    # Core accessors
    # -----------------------------------------------------------------------

    def get_output(self, agent_name: str) -> AgentOutput | None:
        """
        Get the *latest completed* output from a specific agent type.

        Example:
            - A "Developer" agent may need the latest "Analyst" specs.
        """
        for output in reversed(self.history):
            if (
                output.agent_name == agent_name
                and output.status == AgentRunStatus.COMPLETED
            ):
                return output
        return None

    def add_output(self, output: AgentOutput) -> None:
        """Add a new output to the in-memory history."""
        self.history.append(output)

    # -----------------------------------------------------------------------
    # Multi-agent coordination helpers
    # -----------------------------------------------------------------------

    def get_metadata(self, agent_name: str) -> Dict[str, Any] | None:
        """
        Get the metadata dict for the latest completed run of a given agent.

        Handy for:
            - total_cost, iterations, finished_via, etc.

        Example:
            analyst_meta = state.get_metadata("Analyst")
            if analyst_meta:
                cost = analyst_meta.get("total_cost")
        """
        output = self.get_output(agent_name)
        return output.metadata if output else None

    def get_artifacts(self, agent_name: str) -> List[str]:
        """
        Get artifact IDs from the latest completed run of a given agent.

        Example:
            designer_artifacts = state.get_artifacts("Designer")
        """
        output = self.get_output(agent_name)
        return output.artifacts if output else []

    def get_last_outputs(
        self,
        limit: int = 5,
        include_incomplete: bool = False,
    ) -> List[AgentOutput]:
        """
        Get the last N outputs across all agents, newest first.

        Useful for quickly building a "recent activity" context or
        debugging multi-agent interactions.

        Args:
            limit: Max number of outputs to return.
            include_incomplete:
                - False (default): only COMPLETED runs
                - True: include all statuses
        """
        outputs: List[AgentOutput] = []
        for output in reversed(self.history):
            if not include_incomplete and output.status != AgentRunStatus.COMPLETED:
                continue
            outputs.append(output)
            if len(outputs) >= limit:
                break
        return outputs


# ---------------------------------------------------------------------------
# State Manager
# ---------------------------------------------------------------------------


class StateManager:
    """
    Service to manage job-level state persistence and hydration.

    Responsibilities:
        - Initialize an empty AgentState for new jobs
        - Rebuild AgentState from AgentRun history
        - Persist high-level job pointers (e.g., current_agent)
    """

    def __init__(self, job_repo: JobRepository, run_repo: AgentRunRepository) -> None:
        self.job_repo = job_repo
        self.run_repo = run_repo

    # -----------------------------------------------------------------------
    # State lifecycle
    # -----------------------------------------------------------------------

    async def create(self, job_id: UUID) -> AgentState:
        """
        Initialize a fresh state for a new job.

        Raises:
            JobNotFoundError if the job does not exist.
        """
        job = await self.job_repo.get(job_id)
        if not job:
            logger.error("Job not found when creating state", job_id=str(job_id))
            raise JobNotFoundError(job_id=str(job_id))

        logger.info("Created new AgentState", job_id=str(job_id))
        return AgentState(
            job_id=job_id,
            current_agent=None,
            history=[],
        )

    async def load(self, job_id: UUID) -> AgentState:
        """
        Rehydrate state from the database.

        Fetches all previous AgentRuns for the job and builds the history list.

        Raises:
            JobNotFoundError if the job does not exist.
        """
        job = await self.job_repo.get(job_id)
        if not job:
            logger.error("Job not found when loading state", job_id=str(job_id))
            raise JobNotFoundError(job_id=str(job_id))

        runs = await self.run_repo.get_by_job(job_id)
        logger.info(
            "Rehydrating AgentState from history",
            job_id=str(job_id),
            run_count=len(runs),
        )

        history: List[AgentOutput] = []

        for run in runs:
            # We primarily care about completed work for downstream context,
            # but we also record other states if needed for analysis.
            output_data: Dict[str, Any] = run.output_data or {}

            # Extract structure with safe fallbacks
            output = output_data.get("output")
            artifacts = output_data.get("artifacts") or []
            metadata = output_data.get("metadata") or {}

            # Choose a reasonable timestamp
            timestamp = (
                run.completed_at or run.updated_at or run.created_at or utc_now()
            )

            history.append(
                AgentOutput(
                    agent_name=run.agent_name,
                    status=run.status,
                    output=output,
                    metadata=metadata,
                    artifacts=artifacts,
                    timestamp=timestamp,
                    raw_output_data=output_data,
                )
            )

        # Sort by timestamp just to be safe, in case the repository doesn't guarantee order
        history.sort(key=lambda o: o.timestamp)

        state = AgentState(
            job_id=job_id,
            current_agent=job.current_agent,
            history=history,
        )

        logger.debug(
            "Loaded AgentState",
            job_id=str(job_id),
            current_agent=state.current_agent,
            history_len=len(state.history),
        )

        return state

    async def save(self, state: AgentState) -> None:
        """
        Persist the current high-level state to the Job.

        Note:
            - Individual AgentRuns are saved by the Agents themselves via repositories.
            - This method is primarily used to update Job-level pointers such as
              `current_agent`.
        """
        logger.info(
            "Persisting AgentState",
            job_id=str(state.job_id),
            current_agent=state.current_agent,
        )
        await self.job_repo.update(
            state.job_id,
            current_agent=state.current_agent,
        )

    # -----------------------------------------------------------------------
    # Convenience helpers
    # -----------------------------------------------------------------------

    async def get_previous_output(
        self,
        state: AgentState,
        agent_name: str,
    ) -> Dict[str, Any] | None:
        """
        Helper to quickly get the raw data dictionary from a specific agent.

        Historically, this returned whatever was stored as `output_data` on the
        AgentRun. For compatibility, we return `AgentOutput.data`, which is an
        alias to `raw_output_data`.

        If you want the *semantic* output (e.g., the text summary), prefer:

            state.get_output(agent_name).output
        """
        output = state.get_output(agent_name)
        return output.data if output else None

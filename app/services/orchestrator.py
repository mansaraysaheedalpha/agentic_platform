#app/services/orchestrator.py
"""
Orchestrator Service.

The "Manager" of the platform. It is responsible for:
1. Defining the pipeline of agents (Planner -> Analyst -> Designer -> Developer -> ...).
2. Executing them in order.
3. Passing context (State) from one agent to the next.
4. Handling failures and retries.
"""

from __future__ import annotations

from typing import Type, List
from uuid import UUID

from app.agents.base import BaseAgent
from app.core.exceptions import AgentError, JobNotFoundError
from app.core.llm import LLMService
from app.core.logger import get_logger
from app.core.state import StateManager, AgentOutput
from app.models.agent_run import AgentRunStatus
from app.models.base import utc_now
from app.models.job import JobStatus
from app.repositories.agent_run import AgentRunRepository
from app.repositories.artifact import ArtifactRepository
from app.repositories.job import JobRepository

# In the next phase, we will import concrete agents here, for example:
# from app.agents.planner import PlannerAgent
# from app.agents.analyst import AnalystAgent
# from app.agents.designer import DesignerAgent
# from app.agents.developer import DeveloperAgent

logger = get_logger(__name__)


class Orchestrator:
    """
    Workflow engine that drives the multi-agent pipeline.

    Typical pipeline:
        Planner -> Analyst -> Designer -> Developer
    """

    # Define the sequence of agents to run.
    # Example:
    # PIPELINE: List[Type[BaseAgent]] = [PlannerAgent, AnalystAgent, DesignerAgent, DeveloperAgent]
    PIPELINE: List[Type[BaseAgent]] = []

    def __init__(
        self,
        job_repo: JobRepository,
        run_repo: AgentRunRepository,
        artifact_repo: ArtifactRepository,
        llm: LLMService,
    ) -> None:
        self.job_repo = job_repo
        self.run_repo = run_repo
        self.artifact_repo = artifact_repo
        self.llm = llm

        # Initialize StateManager helper
        self.state_manager = StateManager(job_repo, run_repo)

    async def run_job(self, job_id: UUID) -> None:
        """
        Execute the full agent pipeline for a job.

        This method is designed to be idempotent and resumable:
        - Checks which agents have already finished.
        - Resumes from the first agent that hasn't completed.
        """
        logger.info("Orchestrator starting job", job_id=str(job_id))

        try:
            # 1. Load Job first (so we fail cleanly if missing)
            job = await self.job_repo.get(job_id)
            if not job:
                logger.error("Job not found", job_id=str(job_id))
                raise JobNotFoundError(job_id=str(job_id))

            # If already completed, do nothing
            if job.status == JobStatus.COMPLETED:
                logger.info("Job already completed", job_id=str(job_id))
                return

            # 2. Load State (rehydrate history)
            state = await self.state_manager.load(job_id)

            # If job is pending, mark it as running
            if job.status == JobStatus.PENDING:
                job.start()
                await self.job_repo.update(
                    job.id,
                    status=JobStatus.RUNNING,
                    started_at=job.started_at,
                )

            # If no pipeline is defined, just mark job as completed
            if not self.PIPELINE:
                logger.warning(
                    "No agents in pipeline; marking job as completed",
                    job_id=str(job_id),
                )
                await self.job_repo.update(
                    job_id,
                    status=JobStatus.COMPLETED,
                    progress=100,
                    completed_at=utc_now(),
                )
                return

            total_agents = len(self.PIPELINE)

            # 3. Iterate through Pipeline
            for index, AgentClass in enumerate(self.PIPELINE):
                agent_name = AgentClass.name

                # Check if this agent already finished successfully.
                # state.get_output only returns COMPLETED runs, so we don't
                # need to re-check the status.
                previous_output = state.get_output(agent_name)
                if previous_output:
                    logger.info(
                        "Skipping already completed agent",
                        agent=agent_name,
                        job_id=str(job_id),
                    )
                    continue

                # 4. Instantiate Agent
                # We inject repositories and LLM service into every agent.
                agent = AgentClass(
                    job_id=job_id,
                    llm=self.llm,
                    job_repo=self.job_repo,
                    run_repo=self.run_repo,
                    artifact_repo=self.artifact_repo,
                )

                # 5. Update Job Status (current agent + progress)
                # Progress is based on agent index in the pipeline.
                progress = int((index / total_agents) * 100)

                await self.job_repo.update(
                    job_id,
                    current_agent=agent_name,
                    progress=progress,
                )

                # 6. Build input for the agent
                logger.info("Running agent", agent=agent_name, job_id=str(job_id))

                agent_input: dict = {
                    "user_input": job.user_input,
                }

                # Inject previous context if available: full history of outputs.
                if state.history:
                    agent_input["context"] = [
                        {
                            "agent": h.agent_name,
                            "output": h.output,
                            "metadata": h.metadata,
                            "artifacts": h.artifacts,
                        }
                        for h in state.history
                    ]

                try:
                    # 7. Execute the Think-Act-Observe Loop
                    response = await agent.run(agent_input)

                    # 8. Record Success in State (in-memory)
                    # Note: The Agent itself has already persisted its AgentRun.
                    raw_output_data = {
                        "output": response.output,
                        "artifacts": response.artifacts,
                        "metadata": response.metadata,
                    }

                    new_output = AgentOutput(
                        agent_name=agent_name,
                        status=AgentRunStatus.COMPLETED,
                        output=response.output,
                        metadata=response.metadata,
                        artifacts=response.artifacts,
                        raw_output_data=raw_output_data,
                    )
                    state.add_output(new_output)

                    # Persist high-level state updates (like current_agent)
                    state.current_agent = agent_name
                    await self.state_manager.save(state)

                except AgentError as e:
                    # Agent raised a structured error
                    logger.error(
                        "Agent failed",
                        agent=agent_name,
                        job_id=str(job_id),
                        error=str(e),
                    )
                    await self.handle_failure(job_id, e)
                    return  # Stop pipeline execution

                except Exception as e:
                    # Any unexpected failure
                    logger.exception(
                        "Agent execution crashed",
                        agent=agent_name,
                        job_id=str(job_id),
                    )
                    await self.handle_failure(job_id, e)
                    return  # Stop pipeline execution

            # 9. Pipeline Complete
            logger.info("Pipeline finished successfully", job_id=str(job_id))
            await self.job_repo.update(
                job_id,
                status=JobStatus.COMPLETED,
                progress=100,
                completed_at=utc_now(),
            )

        except JobNotFoundError:
            # Job truly doesn't exist; nothing to update
            logger.error("Orchestrator failed: job not found", job_id=str(job_id))
        except Exception as e:
            # Orchestrator-level failure
            logger.exception("Orchestrator-level failure", job_id=str(job_id))
            await self.handle_failure(job_id, e)

    async def handle_failure(self, job_id: UUID, error: Exception) -> None:
        """Handle execution failure by marking the job as FAILED."""
        logger.error(
            "Job execution failed",
            job_id=str(job_id),
            error=str(error),
        )

        await self.job_repo.update(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(error),
            completed_at=utc_now(),
        )

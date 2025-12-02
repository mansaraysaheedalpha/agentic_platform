"""
Base Agent Definition.

Implements the core ReAct (Reasoning-Acting) loop used by all agents.
Handles:
- Database logging (AgentRuns)
- Context management
- Tool execution
- LLM interaction
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List
from uuid import UUID

from app.config import get_settings
from app.core.exceptions import AgentError, ToolError
from app.core.llm import LLMService
from app.core.logger import get_logger
from app.models.agent_run import AgentRun, AgentRunStatus
from app.models.base import utc_now
from app.models.job import Job
from app.repositories.agent_run import AgentRunRepository
from app.repositories.artifact import ArtifactRepository
from app.repositories.job import JobRepository
from app.tools.base import BaseTool

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Response model
# ---------------------------------------------------------------------------


@dataclass
class AgentResponse:
    """
    Standard response from an agent execution.

    Attributes:
        output:    The final textual output of the agent.
        artifacts: Optional list of artifact IDs created during execution
                   (files, logs, snapshots, etc.).
        metadata:  Arbitrary metadata (e.g., total_cost, iterations, tool_usage).
    """

    output: str
    artifacts: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Base Agent
# ---------------------------------------------------------------------------


class BaseAgent(ABC):
    """
    Abstract base class for all agents.

    Subclasses must define:
        - name:                 The agent's identifier (e.g., "planner")
        - description:          What the agent does (for humans)
        - tools:                List of tools available to this agent
        - system_prompt_template:
                                The core persona/instruction string that
                                explains how the agent should behave.
    """

    # These should be overridden by subclasses
    name: str
    description: str
    tools: List[BaseTool[Any, Any]]
    system_prompt_template: str

    # Soft limit on ReAct iterations (can be overridden per subclass)
    max_iterations: int = 10

    def __init__(
        self,
        job_id: UUID,
        llm: LLMService,
        job_repo: JobRepository,
        run_repo: AgentRunRepository,
        artifact_repo: ArtifactRepository,
    ) -> None:
        self.job_id = job_id
        self.llm = llm
        self.job_repo = job_repo
        self.run_repo = run_repo
        self.artifact_repo = artifact_repo
        self.settings = get_settings()

        # Runtime state
        self.job: Job | None = None
        self.current_run: AgentRun | None = None
        self.chat_history: List[dict[str, str]] = []

        # Fast lookup for tools by name
        self._tool_index: Dict[str, BaseTool[Any, Any]] = {
            tool.name: tool for tool in (self.tools or [])
        }

    # -----------------------------------------------------------------------
    # Public entrypoint
    # -----------------------------------------------------------------------

    async def run(self, input_data: dict[str, Any]) -> AgentResponse:
        """
        Main entry point. Executes the agent workflow.

        Steps:
            1. Load job context
            2. Create AgentRun record
            3. Execute ReAct loop
            4. Update AgentRun with result / failure
        """
        try:
            # 1. Initialize Context
            self.job = await self.job_repo.get(self.job_id)
            if not self.job:
                raise AgentError(
                    message=f"Job {self.job_id} not found",
                    agent_name=self.name,
                    details={"job_id": str(self.job_id)},
                )

            # 2. Create Agent Run Record
            sequence_number = await self._get_next_sequence()
            self.current_run = await self.run_repo.create(
                job_id=self.job_id,
                agent_name=self.name,
                input_data=input_data,
                status=AgentRunStatus.RUNNING,
                sequence_number=sequence_number,
            )
            logger.info(
                "Agent started",
                agent=self.name,
                run_id=str(self.current_run.id),
                job_id=str(self.job_id),
            )

            # 3. Execute Think-Act-Observe Loop
            agent_response = await self._execute_loop(input_data)

            # 4. Mark Complete
            output_payload: Dict[str, Any] = {
                "output": agent_response.output,
                "artifacts": agent_response.artifacts,
                "metadata": agent_response.metadata,
            }

            await self.run_repo.update(
                self.current_run.id,
                status=AgentRunStatus.COMPLETED,
                output_data=output_payload,
                completed_at=utc_now(),
            )

            logger.info(
                "Agent completed",
                agent=self.name,
                run_id=str(self.current_run.id),
                job_id=str(self.job_id),
                metadata=agent_response.metadata,
            )

            return agent_response

        except Exception as e:
            # Handle Failure
            logger.exception("Agent failed", agent=self.name, job_id=str(self.job_id))
            if self.current_run:
                await self.run_repo.update(
                    self.current_run.id,
                    status=AgentRunStatus.FAILED,
                    error_message=str(e),
                )
            raise AgentError(
                message=f"Agent execution failed: {str(e)}",
                agent_name=self.name,
                details={"job_id": str(self.job_id)},
            ) from e

    # -----------------------------------------------------------------------
    # Core ReAct loop
    # -----------------------------------------------------------------------

    async def _execute_loop(self, input_data: dict[str, Any]) -> AgentResponse:
        """
        The core ReAct loop: THINK → PARSE → DECIDE → ACT → OBSERVE.

        All intermediate reasoning and tool results are kept in `chat_history`
        and fed back into the LLM as context.
        """
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(input_data)

        # Start fresh history
        self.chat_history = [{"role": "user", "content": user_prompt}]

        total_cost = 0.0
        iterations = 0

        for i in range(self.max_iterations):
            iterations = i + 1
            logger.debug(
                "Agent iteration",
                agent=self.name,
                iteration=iterations,
                job_id=str(self.job_id),
            )

            # 1. THINK: Call LLM (enforce JSON to keep ReAct structure)
            response = await self.llm.get_response(
                prompt=self._history_to_string(),
                system_prompt=system_prompt,
                json_mode=True,
                temperature=0.0,  # Deterministic actions
            )

            total_cost += response.cost

            # Record usage / cost on the AgentRun
            if self.current_run:
                await self.run_repo.update_usage(
                    self.current_run.id,
                    response.input_tokens,
                    response.output_tokens,
                    response.cost,
                )

            # 2. PARSE: Decode JSON
            try:
                thought_data = json.loads(response.content)
            except json.JSONDecodeError:
                logger.warning(
                    "LLM returned invalid JSON",
                    agent=self.name,
                    content=response.content,
                )
                # Teach the model what went wrong and ask for a retry
                self.chat_history.append(
                    {
                        "role": "assistant",
                        "content": response.content or "",
                    }
                )
                self.chat_history.append(
                    {
                        "role": "user",
                        "content": (
                            "Error: Your last message was not valid JSON. "
                            "Remember to respond ONLY with a JSON object matching "
                            "the specified RESPONSE FORMAT, no extra text."
                        ),
                    }
                )
                continue

            action = thought_data.get("action")
            action_input = thought_data.get("action_input", {}) or {}
            thought = thought_data.get("thought", "")
            final_answer = thought_data.get("final_answer")

            # Log and preserve the model's "thought"
            self.chat_history.append({"role": "assistant", "content": response.content})
            logger.info(
                "Agent thought",
                agent=self.name,
                job_id=str(self.job_id),
                thought=thought,
                action=action,
            )

            # 3. DECIDE: Are we done?
            if final_answer is not None or action == "finish":
                output_text = final_answer or action_input.get("output", "Done")
                metadata = {
                    "total_cost": total_cost,
                    "iterations": iterations,
                    "finished_via": (
                        "final_answer" if final_answer is not None else "finish_action"
                    ),
                }
                return AgentResponse(
                    output=str(output_text),
                    artifacts=[],
                    metadata=metadata,
                )

            if not action:
                # Model didn't specify an action nor a final answer
                logger.warning(
                    "No action or final_answer in LLM response",
                    agent=self.name,
                    response=thought_data,
                )
                self.chat_history.append(
                    {
                        "role": "user",
                        "content": (
                            "Error: Your response must include either an 'action' "
                            "or a 'final_answer'. Please try again following the "
                            "RESPONSE FORMAT exactly."
                        ),
                    }
                )
                continue

            # 4. ACT: Execute Tool
            tool_result = await self._execute_tool(action, action_input)

            # 5. OBSERVE: Feed result back to LLM
            observation = f"Observation: {tool_result}"
            self.chat_history.append({"role": "user", "content": observation})

        # If we reach here, we hit max_iterations without a final answer
        logger.warning(
            "Agent reached max_iterations without final answer",
            agent=self.name,
            job_id=str(self.job_id),
            max_iterations=self.max_iterations,
        )
        return AgentResponse(
            output="Agent stopped due to maximum iteration limit.",
            metadata={
                "total_cost": total_cost,
                "iterations": iterations,
                "finished_via": "max_iterations",
            },
        )

    # -----------------------------------------------------------------------
    # Tool execution
    # -----------------------------------------------------------------------

    async def _execute_tool(self, tool_name: str, tool_args: dict[str, Any]) -> str:
        """
        Find and execute a tool, returning a stringified result.

        The ReAct prompt expects a textual observation, so we always convert
        the result to a string, but the underlying tool may return richer data.
        """
        tool = self._tool_index.get(tool_name)
        if not tool:
            available = sorted(self._tool_index.keys())
            error_msg = (
                f"Error: Tool '{tool_name}' not found. " f"Available tools: {available}"
            )
            logger.warning(
                "Tool not found",
                agent=self.name,
                requested_tool=tool_name,
                available_tools=available,
            )
            return error_msg

        try:
            logger.info(
                "Executing tool",
                agent=self.name,
                tool=tool_name,
                args=tool_args,
            )
            # BaseTool.execute will validate args using its Pydantic `parameters` model
            result = await tool.execute(**(tool_args or {}))
            return str(result)

        except ToolError as e:
            # Structured tool failure
            logger.error(
                "Tool execution failed (ToolError)",
                agent=self.name,
                tool=tool_name,
                error=str(e),
                details=getattr(e, "details", None),
            )
            return f"Error executing tool '{tool_name}': {str(e)}"

        except Exception as e:
            # Unexpected failure
            logger.exception(
                "Tool execution failed (unexpected)",
                agent=self.name,
                tool=tool_name,
            )
            return f"Error executing tool '{tool_name}': {str(e)}"

    # -----------------------------------------------------------------------
    # Prompt construction helpers
    # -----------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        """
        Combine agent persona with tool definitions and ReAct instructions.

        This is the main "system" / "developer" prompt that teaches the model:
            - Who it is (persona)
            - What tools it has
            - Exactly how to format its responses
        """
        tool_defs = [t.to_function_schema for t in self.tools]

        base_prompt = f"""
{self.system_prompt_template}

You are an agent operating in a ReAct (Reasoning and Acting) loop.

You have access to the following tools (name, description, and JSON schemas):

{json.dumps(tool_defs, indent=2)}

RESPONSE FORMAT:
You MUST respond with a valid JSON object in one of two formats.
Do NOT include any text outside the JSON. No markdown, no commentary.

Option 1: Use a Tool
{{
  "thought": "Reasoning about what to do next...",
  "action": "tool_name",
  "action_input": {{ "arg": "value" }}
}}

Option 2: Final Answer
{{
  "thought": "I have completed the task...",
  "final_answer": "The final summary or output."
}}
"""
        return base_prompt.strip()

    def _build_user_prompt(self, input_data: dict[str, Any]) -> str:
        """
        Format the initial user input for the ReAct loop.

        Subclasses may override this to add more context or structure, e.g.:
            - job metadata
            - previous agent outputs
            - explicit constraints
        """
        return f"Task Input: {json.dumps(input_data, ensure_ascii=False)}"

    def _history_to_string(self) -> str:
        """
        Convert chat history to a single prompt string for the LLM.

        Note:
            - We keep this text-based to remain provider-agnostic since
              LLMService already normalizes messages per provider.
            - Roles are included for clarity, but the actual content is what
              matters most for the ReAct loop.
        """
        lines: list[str] = []
        for msg in self.chat_history:
            role = msg.get("role", "user").upper()
            content = msg.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Sequence helpers
    # -----------------------------------------------------------------------

    async def _get_next_sequence(self) -> int:
        """
        Calculate the next sequence number for this job's agent runs.

        This ensures that multiple runs of the same agent for a job are
        ordered and can be replayed or analyzed in sequence.
        """
        last_run = await self.run_repo.get_last_run(self.job_id)
        return (last_run.sequence_number + 1) if last_run else 1

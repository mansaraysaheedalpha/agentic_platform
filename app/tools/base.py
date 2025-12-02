"""
Base Tool definition.

All agent tools must inherit from BaseTool.

Key features:
- Strongly-typed, Pydantic-based parameter models for each tool
- Automatic validation of tool arguments before execution
- Provider-agnostic schema generation for OpenAI / Anthropic-style tool calling
- Single unified schema helper for orchestrators
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Generic, TypeVar, Type, Dict

from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Type variables
# ---------------------------------------------------------------------------

P = TypeVar("P", bound=BaseModel)  # Parameters model type
R = TypeVar("R")  # Return type


class BaseTool(ABC, Generic[P, R]):
    """
    Abstract base class for all tools.

    Usage pattern:

        class WriteFileParams(BaseModel):
            path: str
            content: str

        class WriteFileTool(BaseTool[WriteFileParams, str]):
            name = "write_file"
            description = "Write text content to a file on disk."
            parameters = WriteFileParams

            async def _run(self, params: WriteFileParams) -> str:
                Path(params.path).write_text(params.content)
                return "ok"

    The orchestrator / agent should:
        - Use `.to_function_schema` / `.to_openai_schema()` / `.to_anthropic_schema()`
          when registering tools with an LLM.
        - Use `.execute(**tool_args)` to run the tool with validated arguments.
    """

    # -----------------------------------------------------------------------
    # Required class attributes (must be overridden by subclasses)
    # -----------------------------------------------------------------------

    #: The name the LLM uses to call this tool (e.g., "write_file")
    name: ClassVar[str]

    #: A clear, user-facing description of what the tool does
    description: ClassVar[str]

    #: The Pydantic model defining the arguments this tool accepts
    #: Example:
    #:     parameters = WriteFileParams
    parameters: ClassVar[Type[P]]

    #: Whether to ask providers that support it (OpenAI) to enforce
    #: strict JSON schema for arguments. Safe default: True.
    strict: ClassVar[bool] = True

    # -----------------------------------------------------------------------
    # Class-level validation
    # -----------------------------------------------------------------------

    def __init_subclass__(cls, **kwargs: Any) -> None:  # type: ignore[override]
        """
        Enforce that subclasses define the required metadata.

        This fails fast at import time rather than at first use, which makes
        configuration errors much easier to catch.
        """
        super().__init_subclass__(**kwargs)

        if not getattr(cls, "name", None):
            raise TypeError(f"{cls.__name__} must define a 'name' class attribute.")
        if not getattr(cls, "description", None):
            raise TypeError(
                f"{cls.__name__} must define a 'description' class attribute."
            )
        if not getattr(cls, "parameters", None):
            raise TypeError(
                f"{cls.__name__} must define a 'parameters' class attribute "
                "pointing to a pydantic.BaseModel subclass."
            )

    # -----------------------------------------------------------------------
    # Execution API
    # -----------------------------------------------------------------------

    @abstractmethod
    async def _run(self, params: P) -> R:
        """
        Execute the tool's core logic with fully validated parameters.

        Subclasses should implement this method instead of overriding `execute`.

        Args:
            params: An instance of the `parameters` Pydantic model, already
                    validated against the schema.

        Returns:
            Tool-specific result (any JSON-serializable value).
        """
        raise NotImplementedError

    async def execute(self, **kwargs: Any) -> R:
        """
        Public entrypoint used by the agent runtime.

        This method:
            - Validates raw kwargs against the tool's Pydantic `parameters` model
            - Calls the subclass's `_run(params)` with a strongly-typed model

        Args:
            **kwargs: Raw arguments as provided by the LLM tool call.

        Returns:
            Whatever `_run` returns (R).

        Raises:
            pydantic.ValidationError if the kwargs do not conform to the schema.
        """
        # Validate & coerce inputs using the Pydantic model
        params = self.parameters(**kwargs)
        return await self._run(params)

    # -----------------------------------------------------------------------
    # Schema helpers for different providers
    # -----------------------------------------------------------------------

    @property
    def _base_json_schema(self) -> Dict[str, Any]:
        """
        Internal helper: return a cleaned JSON schema for parameters.

        - Uses Pydantic's model_json_schema()
        - Strips top-level "title" / "description" to avoid redundant noise
          in LLM tool UIs.
        """
        schema = self.parameters.model_json_schema()

        # Clean up for nicer LLM consumption
        schema.pop("title", None)
        schema.pop("description", None)

        return schema

    def to_openai_schema(self) -> Dict[str, Any]:
        """
        Convert tool definition to OpenAI tool / function-calling schema.

        Returns:
            Dict compatible with OpenAI chat.completions `tools=[...]`:

                {
                    "type": "function",
                    "function": {
                        "name": ...,
                        "description": ...,
                        "parameters": {...},
                        "strict": True/False
                    }
                }
        """
        schema = self._base_json_schema

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
                "strict": self.strict,
            },
        }

    def to_anthropic_schema(self) -> Dict[str, Any]:
        """
        Convert tool definition to Anthropic's tool schema format.

        Returns:
            Dict compatible with Anthropic `tools=[...]`:

                {
                    "name": ...,
                    "description": ...,
                    "input_schema": {...}
                }
        """
        schema = self._base_json_schema

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema,
        }

    @property
    def to_function_schema(self) -> Dict[str, Any]:
        """
        Unified schema representation for orchestrators.

        This is a convenience wrapper that combines both major formats in a
        single dict, so you can keep a provider-agnostic registry but still
        access provider-specific fields when needed.

        Layout:

            {
                "name": ...,
                "description": ...,
                "input_schema": {...},   # Anthropic style
                "parameters": {...},     # OpenAI style
                "strict": True/False     # OpenAI-style hint
            }

        Note:
            Existing code that relied on the original `to_function_schema`
            will continue to work, but new code is encouraged to use
            `to_openai_schema()` / `to_anthropic_schema()` for clarity.
        """
        schema = self._base_json_schema

        return {
            "name": self.name,
            "description": self.description,
            # Anthropic-style
            "input_schema": schema,
            # OpenAI-style
            "parameters": schema,
            "strict": self.strict,
        }

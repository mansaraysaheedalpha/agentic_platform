"""
Tool Registry.

Central registry for all agent tools.

Responsibilities:
- Register and manage tool instances keyed by name.
- Provide provider-specific tool schemas for OpenAI / Anthropic / Gemini.
- Execute tools by name with validated arguments.
- Offer both raising and safe (non-raising) execution APIs for orchestrators.

This registry is intentionally LLM-provider-agnostic and only depends on
the BaseTool abstraction and your core exception types.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, Mapping, Optional

import json

from app.core.exceptions import ToolError
from app.tools.base import BaseTool


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


@dataclass
class ToolExecutionResult:
    """
    Standardized result of a tool execution.

    This is useful for logging, telemetry, and any orchestrator that wants a
    uniform shape regardless of which tool was called.
    """

    tool_name: str
    success: bool
    result: Any | None = None
    error: str | None = None
    error_type: str | None = None
    details: Dict[str, Any] | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------


class ToolRegistry:
    """
    Global registry for tools.

    Typical usage:

        from app.tools.filesystem import (
            WriteFileTool, ReadFileTool, ListFilesTool
        )
        from app.tools.web_search import TavilyWebSearchTool

        registry = ToolRegistry(
            tools=[
                WriteFileTool(),
                ReadFileTool(),
                ListFilesTool(),
                TavilyWebSearchTool(),
            ]
        )

        # Get OpenAI-style tool schemas
        openai_tools = registry.get_schemas_for_provider("openai")

        # Get Anthropic/Gemini-style tool schemas
        anthropic_tools = registry.get_schemas_for_provider("anthropic")

        # Execute from an LLM tool call
        result = await registry.execute("write_file", {"file_path": "foo.txt", "content": "bar"})
    """

    def __init__(self, tools: Optional[Iterable[BaseTool[Any, Any]]] = None) -> None:
        self._tools: Dict[str, BaseTool[Any, Any]] = {}
        if tools:
            for tool in tools:
                self.register(tool)

    # -----------------------------------------------------------------------
    # Registration
    # -----------------------------------------------------------------------

    def register(self, tool: BaseTool[Any, Any]) -> None:
        """
        Register a tool instance with the registry.

        Enforces unique tool names to avoid ambiguous LLM calls.
        """
        name = getattr(tool, "name", None)
        if not name:
            raise ValueError(
                f"Cannot register tool {tool!r}: missing 'name' attribute."
            )

        if name in self._tools:
            raise ValueError(
                f"Duplicate tool name '{name}' detected. "
                "Tool names must be globally unique."
            )

        self._tools[name] = tool

    def unregister(self, name: str) -> None:
        """Remove a previously registered tool by name."""
        self._tools.pop(name, None)

    # -----------------------------------------------------------------------
    # Introspection
    # -----------------------------------------------------------------------

    def get(self, name: str) -> BaseTool[Any, Any]:
        """
        Retrieve a tool by name.

        Raises:
            ToolError if the tool is unknown.
        """
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(
                message=f"Unknown tool '{name}'.",
                tool_name=name,
                details={"available_tools": sorted(self._tools.keys())},
            )

    def has(self, name: str) -> bool:
        """Return True if a tool with the given name is registered."""
        return name in self._tools

    @property
    def names(self) -> list[str]:
        """Return a sorted list of all registered tool names."""
        return sorted(self._tools.keys())

    # -----------------------------------------------------------------------
    # Schema export for different providers
    # -----------------------------------------------------------------------

    def get_unified_schemas(self) -> Dict[str, Dict[str, Any]]:
        """
        Get the unified function schema for all tools.

        Returns a mapping:

            {
                "<tool_name>": {
                    "name": ...,
                    "description": ...,
                    "input_schema": {...},
                    "parameters": {...},
                    "strict": bool,
                },
                ...
            }

        This can be useful for debugging or building your own custom adapters.
        """
        return {name: tool.to_function_schema for name, tool in self._tools.items()}

    def get_schemas_for_provider(self, provider: str) -> list[Dict[str, Any]]:
        """
        Get an array of tool schemas for a specific LLM provider.

        Provider mapping:
            - "openai":    uses BaseTool.to_openai_schema()
            - "anthropic": uses BaseTool.to_anthropic_schema()
            - "gemini":    also uses BaseTool.to_anthropic_schema()
            - anything else: raises ValueError
        """
        provider_lower = provider.lower()

        if provider_lower == "openai":
            return [tool.to_openai_schema() for tool in self._tools.values()]
        elif provider_lower in ("anthropic", "gemini"):
            return [tool.to_anthropic_schema() for tool in self._tools.values()]
        else:
            raise ValueError(
                f"Unsupported provider '{provider}'. "
                "Expected 'openai', 'anthropic', or 'gemini'."
            )

    # -----------------------------------------------------------------------
    # Execution helpers
    # -----------------------------------------------------------------------

    async def execute(
        self,
        name: str,
        args: Mapping[str, Any] | None = None,
    ) -> Any:
        """
        Execute a tool by name with the given arguments.

        This method:
            - Looks up the tool by name
            - Validates and coerces args using the tool's Pydantic model
            - Calls tool.execute(**validated_args)

        On failure:
            - ToolError is propagated directly
            - Any other exception is wrapped in ToolError

        Returns:
            The raw result returned by the tool (may be any JSON-serializable type).
        """
        tool = self.get(name)  # may raise ToolError
        args = dict(args or {})

        try:
            return await tool.execute(**args)
        except ToolError:
            # Tool already wrapped its error with tool_name/details; let it bubble.
            raise
        except Exception as e:
            # Convert unexpected failures into a structured ToolError
            raise ToolError(
                message=f"Tool '{name}' execution failed: {str(e)}",
                tool_name=name,
                details={"args": args},
            )

    async def execute_safe(
        self,
        name: str,
        args: Mapping[str, Any] | None = None,
    ) -> ToolExecutionResult:
        """
        Safe variant of execute().

        Instead of raising, always returns a ToolExecutionResult:

            - success=True → result contains tool output
            - success=False → error/error_type set, result=None

        This is useful in orchestration layers where you *never* want tool
        failures to throw, but instead want to log them and continue.
        """
        args = dict(args or {})

        try:
            result = await self.execute(name, args)
            return ToolExecutionResult(
                tool_name=name,
                success=True,
                result=result,
                error=None,
                error_type=None,
                details=None,
            )
        except ToolError as e:
            # Our own structured error
            return ToolExecutionResult(
                tool_name=name,
                success=False,
                result=None,
                error=str(e),
                error_type=e.__class__.__name__,
                details=getattr(e, "details", None),
            )
        except Exception as e:
            # Should be rare, but keep it guarded.
            return ToolExecutionResult(
                tool_name=name,
                success=False,
                result=None,
                error=str(e),
                error_type=e.__class__.__name__,
                details={"args": args},
            )

    # -----------------------------------------------------------------------
    # LLM-friendly helpers
    # -----------------------------------------------------------------------

    async def execute_from_llm_call(
        self,
        tool_name: str,
        raw_arguments: str | Mapping[str, Any],
    ) -> Any:
        """
        Convenience helper to execute tools from generic LLM tool calls.

        This is designed to work with both:
            - OpenAI-style tool calls (arguments as JSON string)
            - Anthropic/Gemini-style tool calls (arguments already as dict)

        Args:
            tool_name: The name of the tool the LLM wants to call.
            raw_arguments:
                - dict-like → used as-is
                - str       → parsed as JSON

        Returns:
            The raw result from the tool (same as execute()).

        Raises:
            ToolError on unknown tool, JSON parse errors, validation errors, or execution failures.
        """
        # Normalize arguments
        if isinstance(raw_arguments, str):
            try:
                args = json.loads(raw_arguments)  # type: ignore[assignment]
                if not isinstance(args, dict):
                    raise ValueError("Parsed arguments is not a JSON object.")
            except Exception as e:
                raise ToolError(
                    message=f"Invalid JSON arguments for tool '{tool_name}': {str(e)}",
                    tool_name=tool_name,
                    details={"raw_arguments": raw_arguments},
                )
        else:
            args = dict(raw_arguments)

        return await self.execute(tool_name, args)

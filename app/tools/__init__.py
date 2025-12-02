# app/tools/__init__.py

from app.tools.registry import ToolRegistry
from app.tools.filesystem import (
    WriteFileTool,
    ReadFileTool,
    ListFilesTool,
)
from app.tools.web_search import TavilyWebSearchTool

tool_registry = ToolRegistry(
    tools=[
        WriteFileTool(),
        ReadFileTool(),
        ListFilesTool(),
        TavilyWebSearchTool(),
    ]
)

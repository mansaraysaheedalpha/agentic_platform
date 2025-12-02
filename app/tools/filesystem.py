"""
Filesystem Tools.

Allows agents to read, write, and list files within the secure workspace.
All operations are sandboxed to the configured workspace directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import aiofiles
from pydantic import BaseModel, Field

from app.config import get_settings
from app.core.exceptions import ToolError
from app.tools.base import BaseTool, P  # P is the BaseTool params TypeVar


def _get_secure_path(file_path: str) -> Path:
    """
    Resolve and validate a path to ensure it stays within the workspace.

    Prevents path traversal attacks (e.g., '../../etc/passwd') by:
    - Resolving workspace and target to absolute paths
    - Ensuring the target is a descendant of the workspace
    """
    settings = get_settings()
    workspace = Path(settings.workspace_dir).resolve()

    # Normalize target path inside workspace and resolve '..' etc.
    target = (workspace / file_path).resolve()

    # Security check: Target must be inside workspace
    try:
        # Python 3.9+: Path.is_relative_to
        if not target.is_relative_to(workspace):
            raise ToolError(
                message=f"Access denied: Path '{file_path}' is outside the workspace.",
                tool_name="filesystem_security",
                details={"requested_path": file_path, "resolved_path": str(target)},
            )
    except AttributeError:
        # Fallback for older Python (not needed for 3.12, but kept for safety)
        if not str(target).startswith(str(workspace)):
            raise ToolError(
                message=f"Access denied: Path '{file_path}' is outside the workspace.",
                tool_name="filesystem_security",
                details={"requested_path": file_path, "resolved_path": str(target)},
            )

    return target


# -----------------------------------------------------------------------------
# Write File Tool
# -----------------------------------------------------------------------------


class WriteFileParams(BaseModel):
    file_path: str = Field(
        ...,
        description="Relative path to the file (e.g., 'src/main.py'). "
        "Must be within the workspace.",
    )
    content: str = Field(
        ...,
        description="The full text content to write to the file (UTF-8).",
    )


class WriteFileTool(BaseTool[WriteFileParams, str]):
    """
    Tool: write_file

    Writes text content to a file inside the workspace.
    - Creates intermediate directories if they do not exist.
    - Overwrites existing files entirely.
    """

    name = "write_file"
    description = (
        "Write text content to a file in the workspace. "
        "Overwrites the file if it exists, and creates directories if needed."
    )
    parameters = WriteFileParams

    async def _run(self, params: WriteFileParams) -> str:
        file_path = params.file_path
        content = params.content

        try:
            target_path = _get_secure_path(file_path)

            # Ensure parent directories exist
            target_path.parent.mkdir(parents=True, exist_ok=True)

            # Write file asynchronously
            async with aiofiles.open(target_path, "w", encoding="utf-8") as f:
                await f.write(content)

            return f"Successfully wrote {len(content)} bytes to '{file_path}'."

        except ToolError:
            # Already a structured tool error, just bubble up
            raise
        except Exception as e:
            raise ToolError(
                message=f"Failed to write file '{file_path}': {str(e)}",
                tool_name=self.name,
                details={"file_path": file_path},
            )


# -----------------------------------------------------------------------------
# Read File Tool
# -----------------------------------------------------------------------------


class ReadFileParams(BaseModel):
    file_path: str = Field(
        ...,
        description="Relative path to the file to read (within the workspace).",
    )


class ReadFileTool(BaseTool[ReadFileParams, str]):
    """
    Tool: read_file

    Reads the full contents of a text file inside the workspace.
    """

    name = "read_file"
    description = "Read the full text contents of a file in the workspace."
    parameters = ReadFileParams

    async def _run(self, params: ReadFileParams) -> str:
        file_path = params.file_path

        try:
            target_path = _get_secure_path(file_path)

            if not target_path.exists():
                raise ToolError(
                    message=f"File '{file_path}' does not exist.",
                    tool_name=self.name,
                    details={"file_path": file_path},
                )

            if target_path.is_dir():
                raise ToolError(
                    message=f"Path '{file_path}' is a directory, not a file.",
                    tool_name=self.name,
                    details={"file_path": file_path},
                )

            async with aiofiles.open(target_path, "r", encoding="utf-8") as f:
                content = await f.read()

            return content

        except ToolError:
            raise
        except Exception as e:
            raise ToolError(
                message=f"Failed to read file '{file_path}': {str(e)}",
                tool_name=self.name,
                details={"file_path": file_path},
            )


# -----------------------------------------------------------------------------
# List Files Tool
# -----------------------------------------------------------------------------


class ListFilesParams(BaseModel):
    directory: str = Field(
        default=".",
        description=(
            "Directory (relative to workspace) to list. "
            "Use '.' for the workspace root."
        ),
    )
    recursive: bool = Field(
        default=False,
        description="If true, list files recursively in all subdirectories.",
    )


class ListFilesTool(BaseTool[ListFilesParams, str]):
    """
    Tool: list_files

    Lists files and directories inside a workspace directory.
    - By default, lists only the immediate contents (non-recursive).
    - If `recursive=True`, walks the directory tree.
    """

    name = "list_files"
    description = "List files and directories within a workspace directory."
    parameters = ListFilesParams

    async def _run(self, params: ListFilesParams) -> str:
        directory = params.directory
        recursive = params.recursive

        try:
            target_path = _get_secure_path(directory)

            if not target_path.exists():
                raise ToolError(
                    message=f"Directory '{directory}' does not exist.",
                    tool_name=self.name,
                    details={"directory": directory},
                )

            if not target_path.is_dir():
                raise ToolError(
                    message=f"Path '{directory}' is not a directory.",
                    tool_name=self.name,
                    details={"directory": directory},
                )

            files: list[str] = []

            if recursive:
                # Walk subdirectories
                for root, _, filenames in os.walk(target_path):
                    rel_root = os.path.relpath(root, target_path)
                    if rel_root == ".":
                        rel_root = ""
                    for filename in filenames:
                        rel_path = (
                            filename
                            if not rel_root
                            else os.path.join(rel_root, filename)
                        )
                        files.append(rel_path)
            else:
                # Non-recursive listing: include dirs (with trailing '/')
                for item in target_path.iterdir():
                    files.append(item.name + ("/" if item.is_dir() else ""))

            if not files:
                return "(Directory is empty)"

            return "\n".join(sorted(files))

        except ToolError:
            raise
        except Exception as e:
            raise ToolError(
                message=f"Failed to list files in '{directory}': {str(e)}",
                tool_name=self.name,
                details={"directory": directory},
            )

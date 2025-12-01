"""
Custom exceptions for the Agentic Platform.

All exceptions inherit from a base class that provides:
- Consistent error structure
- HTTP status code mapping
- Rich context for debugging
"""

from http import HTTPStatus
from typing import Any


class AgenticPlatformError(Exception):
    """
    Base exception for all application errors.
    """

    def __init__(
        self,
        message: str,
        code: str = "INTERNAL_ERROR",
        status_code: int | HTTPStatus = HTTPStatus.INTERNAL_SERVER_ERROR,
        details: dict[str, Any] | None = None,
    ):
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        """Convert exception to dictionary for API response."""
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "status_code": self.status_code,
                "details": self.details,
            }
        }

    def __str__(self) -> str:
        """String representation including the code for easier log reading."""
        return f"[{self.code}] {self.message}"


# -----------------------------------------------------------------------------
# Configuration Errors
# -----------------------------------------------------------------------------


class ConfigurationError(AgenticPlatformError):
    """Raised when application configuration is invalid."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(
            message=message,
            code="CONFIGURATION_ERROR",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            details=details,
        )


# -----------------------------------------------------------------------------
# Database Errors
# -----------------------------------------------------------------------------


class DatabaseError(AgenticPlatformError):
    """Raised when a database operation fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(
            message=message,
            code="DATABASE_ERROR",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            details=details,
        )


class NotFoundError(AgenticPlatformError):
    """Raised when a requested resource is not found."""

    def __init__(
        self,
        resource: str,
        resource_id: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        message = f"{resource} not found"
        if resource_id:
            message = f"{resource} with id '{resource_id}' not found"

        # Non-mutating update
        error_details = {
            **(details or {}),
            "resource": resource,
            "resource_id": resource_id,
        }

        super().__init__(
            message=message,
            code="NOT_FOUND",
            status_code=HTTPStatus.NOT_FOUND,
            details=error_details,
        )


class DuplicateError(AgenticPlatformError):
    """Raised when attempting to create a duplicate resource."""

    def __init__(
        self,
        resource: str,
        field: str,
        value: str,
        details: dict[str, Any] | None = None,
    ):
        # Non-mutating update
        error_details = {
            **(details or {}),
            "resource": resource,
            "field": field,
            "value": value,
        }

        super().__init__(
            message=f"{resource} with {field} '{value}' already exists",
            code="DUPLICATE_ERROR",
            status_code=HTTPStatus.CONFLICT,
            details=error_details,
        )


# -----------------------------------------------------------------------------
# Validation Errors
# -----------------------------------------------------------------------------


class ValidationError(AgenticPlatformError):
    """Raised when request validation fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(
            message=message,
            code="VALIDATION_ERROR",
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            details=details,
        )


# -----------------------------------------------------------------------------
# Agent Errors
# -----------------------------------------------------------------------------


class AgentError(AgenticPlatformError):
    """Raised when an agent encounters an error during execution."""

    def __init__(
        self,
        message: str,
        agent_name: str,
        job_id: str | None = None,
        code: str = "AGENT_ERROR",  # Allow children to override
        details: dict[str, Any] | None = None,
    ):
        # Non-mutating update
        error_details = {**(details or {}), "agent_name": agent_name}
        if job_id:
            error_details["job_id"] = job_id

        super().__init__(
            message=message,
            code=code,
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            details=error_details,
        )


class AgentTimeoutError(AgentError):
    """Raised when an agent exceeds its time limit."""

    def __init__(
        self,
        agent_name: str,
        timeout_seconds: int,
        job_id: str | None = None,
    ):
        super().__init__(
            message=f"Agent '{agent_name}' timed out after {timeout_seconds} seconds",
            agent_name=agent_name,
            job_id=job_id,
            code="AGENT_TIMEOUT",  # Passed up to parent cleanly
            details={"timeout_seconds": timeout_seconds},
        )


class ToolError(AgenticPlatformError):
    """Raised when a tool execution fails."""

    def __init__(
        self,
        message: str,
        tool_name: str,
        agent_name: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        # Non-mutating update
        error_details = {**(details or {}), "tool_name": tool_name}
        if agent_name:
            error_details["agent_name"] = agent_name

        super().__init__(
            message=message,
            code="TOOL_ERROR",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            details=error_details,
        )


# -----------------------------------------------------------------------------
# Job Errors
# -----------------------------------------------------------------------------


class JobError(AgenticPlatformError):
    """Raised when a job encounters an error."""

    def __init__(
        self,
        message: str,
        job_id: str,
        details: dict[str, Any] | None = None,
    ):
        # Non-mutating update
        error_details = {**(details or {}), "job_id": job_id}

        super().__init__(
            message=message,
            code="JOB_ERROR",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            details=error_details,
        )


class JobNotFoundError(NotFoundError):
    """Raised when a job is not found."""

    def __init__(self, job_id: str):
        super().__init__(resource="Job", resource_id=job_id)


# -----------------------------------------------------------------------------
# External Service Errors
# -----------------------------------------------------------------------------


class ExternalServiceError(AgenticPlatformError):
    """Raised when an external service (LLM, API) fails."""

    def __init__(
        self,
        service: str,
        message: str,
        code: str = "EXTERNAL_SERVICE_ERROR",  # Allow children to override
        status_code: int | HTTPStatus = HTTPStatus.BAD_GATEWAY,
        details: dict[str, Any] | None = None,
    ):
        # Non-mutating update
        error_details = {**(details or {}), "service": service}

        super().__init__(
            message=f"{service} error: {message}",
            code=code,
            status_code=status_code,
            details=error_details,
        )


class LLMError(ExternalServiceError):
    """Raised when LLM provider (Anthropic, OpenAI) fails."""

    def __init__(
        self,
        message: str,
        model: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        # Non-mutating update
        error_details = details.copy() if details else {}
        if model:
            error_details["model"] = model

        super().__init__(
            service="LLM",
            message=message,
            code="LLM_ERROR",
            status_code=HTTPStatus.BAD_GATEWAY,
            details=error_details,
        )


class RateLimitError(ExternalServiceError):
    """Raised when rate limited by external service."""

    def __init__(
        self,
        service: str,
        retry_after: int | None = None,
        details: dict[str, Any] | None = None,
    ):
        # Non-mutating update
        error_details = details.copy() if details else {}

        # Handle explicit 0 values correctly
        if retry_after is not None:
            error_details["retry_after_seconds"] = retry_after

        super().__init__(
            service=service,
            message="Rate limit exceeded",
            code="RATE_LIMIT_ERROR",
            status_code=HTTPStatus.TOO_MANY_REQUESTS,
            details=error_details,
        )
        self.retry_after = retry_after

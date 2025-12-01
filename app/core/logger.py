"""
Structured logging configuration for the Agentic Platform.

Uses structlog for structured, contextual logging that outputs:
- Pretty colored logs in development
- JSON logs in production (for log aggregators)
"""

import logging
import sys
from typing import Any
from types import TracebackType

import structlog
from structlog.types import Processor

# Ensure this import works in your project structure
from app.config import get_settings


def get_log_level() -> int:
    """Get log level from settings."""
    settings = get_settings()
    return getattr(logging, settings.log_level.upper(), logging.INFO)


def setup_logging() -> None:
    """
    Configure structured logging for the application.
    Call this once at application startup (in main.py).
    """
    settings = get_settings()

    # Shared processors for all environments
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.CallsiteParameterAdder(
            parameters=[
                structlog.processors.CallsiteParameter.FILENAME,
                structlog.processors.CallsiteParameter.LINENO,
                structlog.processors.CallsiteParameter.FUNC_NAME,
            ]
        ),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    if settings.is_development:
        renderer = structlog.dev.ConsoleRenderer(
            colors=True,
            exception_formatter=structlog.dev.plain_traceback,
        )
    else:
        renderer = structlog.processors.JSONRenderer()

    # Configure structlog to use standard library logging
    structlog.configure(
        processors=[
            *shared_processors,
            # This prepares the event for stdlib logging
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure standard library logging with structlog formatter
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    # Clear existing handlers and set up fresh
    root_logger = logging.getLogger()
    root_logger.handlers.clear()  # Remove any existing handlers
    root_logger.addHandler(handler)
    root_logger.setLevel(get_log_level())

    # Quiet down noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("asyncpg").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Get a logger instance."""
    return structlog.get_logger(name)


def bind_context(**kwargs: Any) -> None:
    """Bind context variables to all subsequent log calls in this context."""
    structlog.contextvars.bind_contextvars(**kwargs)


def unbind_context(*keys: str) -> None:
    """Remove context variables from the logging context."""
    structlog.contextvars.unbind_contextvars(*keys)


def clear_context() -> None:
    """Clear all bound context variables."""
    structlog.contextvars.clear_contextvars()


# ---------------------------------------------------------------------------
# Convenience class for adding context in a with statement
# ---------------------------------------------------------------------------


class LogContext:
    """
    Context manager for temporarily binding logging context.
    Safely handles nesting and restoration of previous context.
    """

    def __init__(self, **kwargs: Any):
        self.context = kwargs
        self._tokens = {}

    def __enter__(self) -> "LogContext":
        # bind_contextvars returns a mapping of keys to ResetTokens
        self._tokens = structlog.contextvars.bind_contextvars(**self.context)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        # CRITICAL FIX: Use reset_contextvars to safely restore state
        # instead of unbind, which handles nested contexts correctly.
        if self._tokens:
            structlog.contextvars.reset_contextvars(**self._tokens)


# ---------------------------------------------------------------------------
# Test the logging setup
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_logging()

    logger = get_logger(__name__)

    logger.debug("Debug message", extra_data="some debug info")
    logger.info("Info message", user_id=123, action="test")

    print("\n--- With context ---")
    # This should now correctly show 'job_id' because we added merge_contextvars
    with LogContext(job_id="job-123", agent="planner"):
        logger.info("Processing started")

        # Test nesting
        with LogContext(sub_task="validation"):
            logger.info("Validating inputs")

        logger.info("Step 2 complete", step=2)

    logger.info("Outside context - no job_id or agent")

    print("\n--- Exception logging ---")
    try:
        raise ValueError("Something went wrong")
    except Exception:
        logger.exception("Caught an exception", operation="test")

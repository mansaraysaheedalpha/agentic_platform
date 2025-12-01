# app/schemas/health.py
"""
Health check schemas.
"""

from app.schemas.base import BaseSchema


class HealthResponse(BaseSchema):
    """Response for health check endpoint."""

    status: str
    version: str
    environment: str
    database: str

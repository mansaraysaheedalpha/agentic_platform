"""
Agent module for the Agentic Platform.

Provides the base agent class and response models for building
concrete agents (Planner, Analyst, Designer, Developer, etc.).
"""

from app.agents.base import BaseAgent, AgentResponse

__all__ = ["BaseAgent", "AgentResponse"]

"""
Web Search Tool (Tavily).

Provides high-quality, up-to-date web search for agents using Tavily.

Features:
- Async Tavily client (AsyncTavilyClient) for non-blocking agents
- Configurable modes:
    - "sources": structured results (URLs, titles, snippets, etc.)
    - "answer": short, LLM-ready answer string
    - "context": long-form context for RAG-style usage
- Powerful filters: topic, depth, time range, domains, etc.
- Strict sandboxing via settings: requires TAVILY_API_KEY / settings.tavily_api_key
- Structured error handling via ToolError
"""

from __future__ import annotations

from typing import Any, Literal, Dict, Optional

from pydantic import BaseModel, Field, field_validator
from tavily import AsyncTavilyClient

from app.config import get_settings
from app.core.exceptions import ToolError, ConfigurationError
from app.tools.base import BaseTool


# ---------------------------------------------------------------------------
# Params model
# ---------------------------------------------------------------------------


class TavilySearchParams(BaseModel):
    """
    Parameters for the Tavily web search tool.

    This schema is optimized for LLM tool calling and gives the model
    enough control without overwhelming it with every possible knob
    Tavily supports.
    """

    query: str = Field(
        ...,
        description="Natural language search query. Ask a question or describe what to search for.",
        min_length=3,
        max_length=2000,
    )

    mode: Literal["sources", "answer", "context"] = Field(
        "sources",
        description=(
            '"sources" → return structured search results with titles, URLs, and snippets.\n'
            '"answer"  → return a short answer string to the query.\n'
            '"context" → return a long-form context string (good for RAG).'
        ),
    )

    # Search configuration
    search_depth: Literal["basic", "advanced"] = Field(
        "basic",
        description=(
            '"basic" is cheaper and faster.\n'
            '"advanced" is deeper and better for complex queries.'
        ),
    )

    topic: Literal["general", "news", "finance", "code"] = Field(
        "general",
        description=(
            "Helps Tavily specialize the search. "
            "Use 'news' for current events, 'finance' for markets, "
            "and 'code' for developer/technical topics."
        ),
    )

    max_results: int = Field(
        5,
        ge=1,
        le=50,
        description="Maximum number of search results to return (for modes that return sources).",
    )

    # Recency control
    days: Optional[int] = Field(
        None,
        ge=1,
        le=365,
        description=(
            "Limit results to the last N days. "
            "Use this OR time_range, not both (time_range takes precedence if set)."
        ),
    )

    time_range: Optional[
        Literal["day", "week", "month", "year", "d", "w", "m", "y"]
    ] = Field(
        None,
        description=(
            "High-level time window relative to now. "
            "Examples: 'day', 'week', 'month', 'year' or shorthand 'd', 'w', 'm', 'y'."
        ),
    )

    # Domain filters
    include_domains: Optional[list[str]] = Field(
        None,
        description="Optional whitelist of domains to include (e.g. ['arxiv.org', 'docs.python.org']).",
    )
    exclude_domains: Optional[list[str]] = Field(
        None,
        description="Optional blacklist of domains to exclude (e.g. ['reddit.com', 'twitter.com']).",
    )

    # Result richness (only applied where supported)
    include_answer: bool = Field(
        False,
        description=(
            "If true and mode='sources', include a concise answer along with sources "
            "using Tavily's 'include_answer' field."
        ),
    )
    include_raw_content: bool = Field(
        False,
        description=(
            "If true and mode='sources', include cleaned/raw page content for each result. "
            "Heavier and more expensive; only enable when you really need it."
        ),
    )
    include_images: bool = Field(
        False,
        description="If true, include query-related images in the response (where available).",
    )
    include_image_descriptions: bool = Field(
        False,
        description="If true, include descriptions for images when images are included.",
    )

    # Context mode tuning
    max_context_tokens: int = Field(
        4000,
        ge=500,
        le=16000,
        description=(
            "For mode='context', approximate maximum tokens for Tavily's get_search_context. "
            "Higher values give more content but cost more tokens downstream."
        ),
    )

    use_cache: Optional[bool] = Field(
        None,
        description=(
            "Whether to use Tavily's caching. If None, Tavily's default behavior is used. "
            "Set to False when you explicitly need fresh results every time."
        ),
    )

    @field_validator("include_domains", "exclude_domains")
    @classmethod
    def _normalize_domains(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        if v is None:
            return v
        # Strip whitespace and drop empties
        cleaned = [d.strip() for d in v if d and d.strip()]
        return cleaned or None


# ---------------------------------------------------------------------------
# Tavily Web Search Tool
# ---------------------------------------------------------------------------


class TavilyWebSearchTool(BaseTool[TavilySearchParams, Dict[str, Any]]):
    """
    Tool: tavily_web_search

    High-quality web search powered by Tavily.

    Designed as a *general-purpose web search tool* for LLM agents:
    - Use mode="sources" when you want rich, structured results and citations.
    - Use mode="answer" when you want a compact, LLM-ready answer string.
    - Use mode="context" when you want a big blob of relevant context to feed into another model.
    """

    name = "tavily_web_search"
    description = (
        "Search the live web using Tavily. Supports general, news, finance, and code queries, "
        "with options for recency, domain filtering, and answer/context modes."
    )
    parameters = TavilySearchParams

    # We want strict JSON argument validation when the provider supports it (OpenAI).
    strict: bool = True

    def __init__(self) -> None:
        # Lazy client initialization; do not hit Tavily at import time.
        self._client: Optional[AsyncTavilyClient] = None

    # -----------------------------------------------------------------------
    # Internal helper: client
    # -----------------------------------------------------------------------

    def _get_client(self) -> AsyncTavilyClient:
        """
        Lazily instantiate and cache the AsyncTavilyClient.

        Raises ConfigurationError (wrapped as ToolError) if the Tavily API key
        is missing or misconfigured.
        """
        if self._client is not None:
            return self._client

        settings = get_settings()
        api_key = getattr(settings, "tavily_api_key", None)

        if not api_key:
            # Fail fast with a clear config error
            raise ConfigurationError(
                message="Tavily API key is not configured. "
                "Set 'tavily_api_key' in settings or TAVILY_API_KEY env var.",
                details={"tool": self.name},
            )

        # Instantiate async client
        self._client = AsyncTavilyClient(api_key=api_key)
        return self._client

    # -----------------------------------------------------------------------
    # Core execution
    # -----------------------------------------------------------------------

    async def _run(self, params: TavilySearchParams) -> Dict[str, Any]:
        """
        Execute a Tavily web search according to the configured mode.

        Returns:
            mode = "sources" → Tavily `search` response (dict) with results / answer / metadata
            mode = "answer"  → {"answer": "<short answer string>"}
            mode = "context" → {"context": "<long-form context string>"}
        """
        client = self._get_client()

        # Common kwargs shared across methods where applicable
        common_kwargs: Dict[str, Any] = {
            "search_depth": params.search_depth,
            "topic": params.topic,
            "max_results": params.max_results,
        }

        if params.time_range is not None:
            common_kwargs["time_range"] = params.time_range
        elif params.days is not None:
            # Only pass days when time_range is not used
            common_kwargs["days"] = params.days

        if params.include_domains is not None:
            common_kwargs["include_domains"] = params.include_domains
        if params.exclude_domains is not None:
            common_kwargs["exclude_domains"] = params.exclude_domains

        # Only supported by `search`
        search_enrichment_kwargs: Dict[str, Any] = {}
        if params.include_answer:
            search_enrichment_kwargs["include_answer"] = True
        if params.include_raw_content:
            search_enrichment_kwargs["include_raw_content"] = True
        if params.include_images:
            search_enrichment_kwargs["include_images"] = True
        if params.include_image_descriptions:
            search_enrichment_kwargs["include_image_descriptions"] = True
        if params.use_cache is not None:
            search_enrichment_kwargs["use_cache"] = params.use_cache

        try:
            # -----------------------------------------------------------------
            # mode = "sources" → use Tavily.search → rich structured results
            # -----------------------------------------------------------------
            if params.mode == "sources":
                response = await client.search(
                    query=params.query,
                    **common_kwargs,
                    **search_enrichment_kwargs,
                )
                # response is already a dict
                return {
                    "mode": "sources",
                    "query": params.query,
                    "tavily_response": response,
                }

            # -----------------------------------------------------------------
            # mode = "answer" → use Tavily.qna_search → short answer string
            # -----------------------------------------------------------------
            if params.mode == "answer":
                # qna_search supports search_depth/topic/days/time_range/max_results/include/exclude_domains
                answer = await client.qna_search(
                    query=params.query,
                    **common_kwargs,
                )
                return {
                    "mode": "answer",
                    "query": params.query,
                    "answer": answer,
                }

            # -----------------------------------------------------------------
            # mode = "context" → use Tavily.get_search_context → long context string
            # -----------------------------------------------------------------
            if params.mode == "context":
                context = await client.get_search_context(
                    query=params.query,
                    max_tokens=params.max_context_tokens,
                    **common_kwargs,
                )
                return {
                    "mode": "context",
                    "query": params.query,
                    "context": context,
                }

            # Should never happen due to Pydantic validation, but just in case:
            raise ToolError(
                message=f"Unsupported mode '{params.mode}'.",
                tool_name=self.name,
                details={"mode": params.mode},
            )

        except ConfigurationError:
            # Bubble config errors as-is (your global handler should already know what to do)
            raise
        except ToolError:
            raise
        except Exception as e:
            # Wrap any Tavily/client/network errors in a structured ToolError
            raise ToolError(
                message=f"Tavily web search failed: {str(e)}",
                tool_name=self.name,
                details={
                    "query": params.query,
                    "mode": params.mode,
                },
            )

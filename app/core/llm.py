"""
Unified LLM Client.

Abstracts calls to OpenAI, Anthropic, and Google Gemini to provide a
consistent interface for all agents.

Features:
- Unified 'get_response' interface
- Unified 'stream_response' interface (async iterator)
- Automatic cost calculation
- Provider selection based on model name
- JSON mode enforcement (as best as each provider supports)
- Optional "thinking"/reasoning support per provider
- Production-grade retry logic with exponential backoff for non-streaming calls
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Literal, AsyncIterator
import json
import logging

import anthropic
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI, APIError as OpenAIAPIError
from openai import APIConnectionError as OpenAIAPIConnectionError
from openai import RateLimitError as OpenAIRateLimitError

from google import genai
from google.genai import types as genai_types
from google.genai import errors as genai_errors

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception_type,
    before_sleep_log,
)

from app.config import get_settings
from app.core.exceptions import LLMError
from app.core.logger import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Types
# -----------------------------------------------------------------------------

ModelProvider = Literal["openai", "anthropic", "google"]

# -----------------------------------------------------------------------------
# Response Model
# -----------------------------------------------------------------------------


@dataclass
class LLMResponse:
    """Standardized response from any LLM provider."""

    content: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: ModelProvider
    cost: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# -----------------------------------------------------------------------------
# Pricing (per 1M tokens) - December 2025
# -----------------------------------------------------------------------------

PRICING: dict[str, dict[str, float]] = {
    # ------------------------------
    # OpenAI
    # ------------------------------
    "gpt-5": {"input": 1.25, "output": 10.00},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "o3": {"input": 10.00, "output": 40.00},
    "o4-mini": {"input": 1.10, "output": 4.40},
    # Legacy / fallback
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    # ------------------------------
    # Anthropic (Claude)
    # ------------------------------
    "claude-opus-4-5": {"input": 5.00, "output": 25.00},
    "claude-opus-4-1": {"input": 15.00, "output": 75.00},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-3-5-haiku": {"input": 0.80, "output": 4.00},
    # ------------------------------
    # Google Gemini
    # ------------------------------
    "gemini-3-pro-preview": {"input": 2.00, "output": 12.00},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculate estimated cost for a request using per-1M token pricing.

    Model lookup is substring-based to handle dated model IDs, e.g.
    "claude-sonnet-4-5-20250929" → "claude-sonnet-4-5".
    """
    model_lower = model.lower()
    rates: dict[str, float] | None = None

    for key, value in PRICING.items():
        if key in model_lower:
            rates = value
            break

    if not rates:
        # Unknown model, no cost estimation
        return 0.0

    input_cost = (input_tokens / 1_000_000) * rates["input"]
    output_cost = (output_tokens / 1_000_000) * rates["output"]
    return input_cost + output_cost


# -----------------------------------------------------------------------------
# Retry configuration
# -----------------------------------------------------------------------------

RETRYABLE_EXCEPTIONS = (
    # OpenAI
    OpenAIRateLimitError,
    OpenAIAPIError,
    OpenAIAPIConnectionError,
    # Anthropic
    anthropic.RateLimitError,
    anthropic.APIError,
    anthropic.APIConnectionError,
    # Gemini
    genai_errors.APIError,
)

retry_config = dict(
    retry=retry_if_exception_type(RETRYABLE_EXCEPTIONS),
    wait=wait_exponential_jitter(initial=1, max=60, jitter=2),
    stop=stop_after_attempt(5),
    before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
)


# -----------------------------------------------------------------------------
# Service
# -----------------------------------------------------------------------------


class LLMService:
    """
    Service for interacting with LLM providers.

    Public API:
        - get_response(...)
        - stream_response(...)
    """

    def __init__(self) -> None:
        self.settings = get_settings()

        # Initialize providers
        self._openai = AsyncOpenAI(api_key=self.settings.openai_api_key)
        self._anthropic = AsyncAnthropic(api_key=self.settings.anthropic_api_key)

        # Initialize Google Gemini (new google-genai SDK)
        self._gemini = genai.Client(api_key=self.settings.gemini_api_key)

    # -------------------------------------------------------------------------
    # High-level public methods
    # -------------------------------------------------------------------------

    async def get_response(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
        thinking: bool = False,
        thinking_budget_tokens: int | None = None,
    ) -> LLMResponse:
        """
        Get a full response from the LLM.

        Args:
            prompt: The user prompt.
            system_prompt: The system instructions.
            model: Model name (defaults to config default).
            temperature: Creativity (0.0 = deterministic).
            max_tokens: Max output tokens.
            json_mode: Whether to enforce JSON output.
            thinking: Enable provider-specific "thinking" / reasoning features.
            thinking_budget_tokens: Optional budget for thinking tokens
                (Claude extended thinking / Gemini thinking).
        """
        model = model or self.settings.default_model
        model_lower = model.lower()

        try:
            if "claude" in model_lower:
                return await self._call_anthropic(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    thinking=thinking,
                    thinking_budget_tokens=thinking_budget_tokens,
                )
            elif any(prefix in model_lower for prefix in ("gpt", "o3", "o4-mini")):
                return await self._call_openai(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    thinking=thinking,
                )
            elif "gemini" in model_lower:
                return await self._call_gemini(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model_name=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    thinking=thinking,
                    thinking_budget_tokens=thinking_budget_tokens,
                )
            else:
                raise LLMError(
                    message=f"Unsupported model provider for model: {model}",
                    model=model,
                    details={"provider": "unknown"},
                )

        except LLMError:
            raise
        except Exception as e:
            logger.exception("Unexpected LLM failure", extra={"model": model})
            raise LLMError(
                message=f"Unexpected error calling {model}: {str(e)}",
                model=model,
                details={"provider": "unknown"},
            )

    async def stream_response(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
        thinking: bool = False,
        thinking_budget_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream a response token-by-token/chunk-by-chunk from the LLM.

        Note:
            - Streaming + JSON mode is *not* guaranteed to produce valid
              incremental JSON across providers; use full get_response()
              if you need strict JSON guarantees.
        """
        model = model or self.settings.default_model
        model_lower = model.lower()

        try:
            if "claude" in model_lower:
                async for chunk in self._stream_anthropic(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    thinking=thinking,
                    thinking_budget_tokens=thinking_budget_tokens,
                ):
                    yield chunk
            elif any(prefix in model_lower for prefix in ("gpt", "o3", "o4-mini")):
                async for chunk in self._stream_openai(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    thinking=thinking,
                ):
                    yield chunk
            elif "gemini" in model_lower:
                async for chunk in self._stream_gemini(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model_name=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    thinking=thinking,
                    thinking_budget_tokens=thinking_budget_tokens,
                ):
                    yield chunk
            else:
                raise LLMError(
                    message=f"Unsupported model provider for model: {model}",
                    model=model,
                    details={"provider": "unknown"},
                )
        except LLMError:
            raise
        except Exception as e:
            logger.exception("Unexpected LLM streaming failure", extra={"model": model})
            raise LLMError(
                message=f"Unexpected streaming error calling {model}: {str(e)}",
                model=model,
                details={"provider": "unknown"},
            )

    # -------------------------------------------------------------------------
    # OpenAI Implementation
    # -------------------------------------------------------------------------

    @retry(**retry_config)
    async def _call_openai(
        self,
        prompt: str,
        system_prompt: str | None,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        thinking: bool,
    ) -> LLMResponse:
        model_lower = model.lower()

        # For o3 / o4-mini reasoning models, prefer developer role when "thinking"
        messages: list[dict[str, str]] = []
        if system_prompt:
            if thinking and (model_lower.startswith("o3") or "o4-mini" in model_lower):
                messages.append({"role": "developer", "content": system_prompt})
            else:
                messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }

            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = await self._openai.chat.completions.create(**kwargs)

            content = response.choices[0].message.content or ""
            usage = response.usage

            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            cost = calculate_cost(model, input_tokens, output_tokens)

            return LLMResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=model,
                provider="openai",
                cost=cost,
            )

        except (OpenAIRateLimitError, OpenAIAPIConnectionError, OpenAIAPIError):
            # Let tenacity handle retries; if exhausted, error bubbles up
            raise
        except Exception as e:
            raise LLMError(
                message=f"OpenAI error: {str(e)}",
                model=model,
                details={"provider": "openai"},
            )

    async def _stream_openai(
        self,
        prompt: str,
        system_prompt: str | None,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        thinking: bool,
    ) -> AsyncIterator[str]:
        model_lower = model.lower()

        messages: list[dict[str, str]] = []
        if system_prompt:
            if thinking and (model_lower.startswith("o3") or "o4-mini" in model_lower):
                messages.append({"role": "developer", "content": system_prompt})
            else:
                messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            stream = await self._openai.chat.completions.create(**kwargs)

            async for chunk in stream:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield str(delta.content)

        except Exception as e:
            raise LLMError(
                message=f"OpenAI streaming error: {str(e)}",
                model=model,
                details={"provider": "openai"},
            )

    # -------------------------------------------------------------------------
    # Anthropic Implementation
    # -------------------------------------------------------------------------

    @retry(**retry_config)
    async def _call_anthropic(
        self,
        prompt: str,
        system_prompt: str | None,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        thinking: bool,
        thinking_budget_tokens: int | None,
    ) -> LLMResponse:
        try:
            if json_mode:
                extra = "\n\nIMPORTANT: Respond with STRICTLY valid JSON."
                system_prompt = (system_prompt or "") + extra

            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if system_prompt:
                kwargs["system"] = system_prompt

            # Claude extended thinking (only for Claude 4 family when requested)
            if thinking:
                budget = thinking_budget_tokens or 10_000
                kwargs["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget,
                }

            response = await self._anthropic.messages.create(**kwargs)

            content = ""
            if response.content:
                first_block = response.content[0]
                if getattr(first_block, "type", None) == "text":
                    content = first_block.text
                else:
                    content = json.dumps(
                        [b.model_dump() for b in response.content], ensure_ascii=False
                    )

            usage = response.usage
            input_tokens = getattr(usage, "input_tokens", 0)
            output_tokens = getattr(usage, "output_tokens", 0)
            cost = calculate_cost(model, input_tokens, output_tokens)

            return LLMResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=model,
                provider="anthropic",
                cost=cost,
            )

        except (
            anthropic.RateLimitError,
            anthropic.APIConnectionError,
            anthropic.APIError,
        ):
            raise
        except Exception as e:
            raise LLMError(
                message=f"Anthropic error: {str(e)}",
                model=model,
                details={"provider": "anthropic"},
            )

    async def _stream_anthropic(
        self,
        prompt: str,
        system_prompt: str | None,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        thinking: bool,
        thinking_budget_tokens: int | None,
    ) -> AsyncIterator[str]:
        try:
            if json_mode:
                extra = "\n\nIMPORTANT: Respond with STRICTLY valid JSON."
                system_prompt = (system_prompt or "") + extra

            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if system_prompt:
                kwargs["system"] = system_prompt

            if thinking:
                budget = thinking_budget_tokens or 10_000
                kwargs["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget,
                }

            async with self._anthropic.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    # text_stream yields only visible text (no thinking blocks)
                    yield text

        except Exception as e:
            raise LLMError(
                message=f"Anthropic streaming error: {str(e)}",
                model=model,
                details={"provider": "anthropic"},
            )

    # -------------------------------------------------------------------------
    # Google Gemini Implementation (google-genai)
    # -------------------------------------------------------------------------

    @retry(**retry_config)
    async def _call_gemini(
        self,
        prompt: str,
        system_prompt: str | None,
        model_name: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        thinking: bool,
        thinking_budget_tokens: int | None,
    ) -> LLMResponse:
        try:
            thinking_config = None
            if thinking:
                budget = thinking_budget_tokens or 10_000
                thinking_config = genai_types.ThinkingConfig(thinking_budget=budget)

            generation_config = genai_types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                response_mime_type=("application/json" if json_mode else "text/plain"),
                system_instruction=system_prompt or None,
                thinking_config=thinking_config,
            )

            response = await self._gemini.aio.models.generate_content(
                model=model_name,
                contents=prompt,
                config=generation_config,
            )

            content = getattr(response, "text", "") or ""

            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                input_tokens = getattr(usage, "prompt_token_count", 0)
                output_tokens = getattr(usage, "candidates_token_count", 0)
            else:
                input_tokens = 0
                output_tokens = 0

            cost = calculate_cost(model_name, input_tokens, output_tokens)

            return LLMResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=model_name,
                provider="google",
                cost=cost,
            )

        except genai_errors.APIError as e:
            if getattr(e, "code", None) == 429:
                # Let tenacity retry rate limits
                raise
            raise LLMError(
                message=f"Gemini API error: {str(e)}",
                model=model_name,
                details={"provider": "google"},
            )
        except Exception as e:
            raise LLMError(
                message=f"Gemini error: {str(e)}",
                model=model_name,
                details={"provider": "google"},
            )

    async def _stream_gemini(
        self,
        prompt: str,
        system_prompt: str | None,
        model_name: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        thinking: bool,
        thinking_budget_tokens: int | None,
    ) -> AsyncIterator[str]:
        try:
            thinking_config = None
            if thinking:
                budget = thinking_budget_tokens or 10_000
                thinking_config = genai_types.ThinkingConfig(thinking_budget=budget)

            generation_config = genai_types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                response_mime_type=("application/json" if json_mode else "text/plain"),
                system_instruction=system_prompt or None,
                thinking_config=thinking_config,
            )

            stream = await self._gemini.aio.models.generate_content_stream(
                model=model_name,
                contents=prompt,
                config=generation_config,
            )

            async for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    yield text

        except Exception as e:
            raise LLMError(
                message=f"Gemini streaming error: {str(e)}",
                model=model_name,
                details={"provider": "google"},
            )

"""Groq LLM provider implementation.

Uses the official Groq Python SDK (OpenAI-compatible endpoint).
Prompts the model to return valid JSON matching the required schema.

SDK-specific exceptions (``RateLimitError``, ``APITimeoutError``,
``APIError``) are translated to provider-independent types
(``LLMRateLimitError``, ``LLMTimeoutError``, ``LLMAPIError``)
before leaving the provider.
"""

import asyncio
import json
import random
from collections.abc import AsyncIterator

from groq import APIError, APITimeoutError, AsyncGroq, RateLimitError
from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.core.llm.base import BaseLLMProvider, LLMCapabilities, LLMUsage
from app.core.llm.exceptions import (
    LLMAPIError,
    LLMParsingError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.core.llm.parser import parse_llm_json
from app.observability.logger import get_logger

logger = get_logger(__name__)


class GroqProvider(BaseLLMProvider):
    """LLM provider powered by Groq's API (OpenAI-compatible)."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.LLM_MODEL
        self._client = AsyncGroq(api_key=api_key or settings.GROQ_API_KEY)

    @property
    def capabilities(self) -> LLMCapabilities:
        return LLMCapabilities(
            supports_native_json_schema=True,
            supports_json_mode=True,
            supports_tool_calling=True,
            supports_streaming=True,
            # Reasoning models such as openai/gpt-oss-120b spend internal
            # reasoning tokens before emitting JSON; verified live minimum.
            min_structured_max_tokens=512,
            default_max_tokens=4096,
            request_timeout_seconds=180.0,
        )

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        max_retries: int = 3,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> tuple[BaseModel, LLMUsage]:
        last_error: Exception | None = None

        for attempt in range(max_retries):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=180,
                )

                choice = response.choices[0]
                finish_reason = getattr(choice, "finish_reason", None)
                content = choice.message.content or ""

                usage_data = LLMUsage(
                    prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
                    completion_tokens=response.usage.completion_tokens if response.usage else 0,
                    total_tokens=response.usage.total_tokens if response.usage else 0,
                    model=self._model,
                )

                parsed = parse_llm_json(
                    raw=content,
                    finish_reason=finish_reason,
                )

                validated = response_model.model_validate(parsed)
                return validated, usage_data

            except (ValidationError, json.JSONDecodeError, LLMParsingError) as exc:
                last_error = exc
                logger.warning(
                    "llm_validation_failure",
                    attempt=attempt + 1,
                    model=self._model,
                    error=str(exc)[:500],
                )
                if attempt < max_retries - 1:
                    wait = min(2**attempt * 2, 60.0)
                    jitter = random.uniform(0, 0.1 * wait)
                    await asyncio.sleep(wait + jitter)
                    continue
                raise

            except (APIError, APITimeoutError, RateLimitError) as exc:
                last_error = exc
                logger.warning(
                    "llm_api_error",
                    attempt=attempt + 1,
                    model=self._model,
                    error=str(exc)[:200],
                )
                status_code = getattr(exc, "status_code", 500)
                if status_code and 400 <= status_code < 500 and status_code not in (408, 429):
                    raise LLMAPIError(f"Permanent Groq API error: {exc}") from exc

                if attempt < max_retries - 1:
                    wait = 2**attempt * 2

                    if isinstance(exc, RateLimitError) and getattr(exc, "response", None):
                        retry_after = exc.response.headers.get("retry-after")
                        if retry_after:
                            try:
                                wait = max(wait, float(retry_after))
                            except ValueError:
                                pass

                    wait = min(wait, 60.0)
                    jitter = random.uniform(0, 0.1 * wait)
                    await asyncio.sleep(wait + jitter)
                    continue
                if isinstance(exc, RateLimitError):
                    raise LLMRateLimitError(
                        f"Groq rate limit exceeded after {max_retries} retries",
                    ) from exc
                if isinstance(exc, APITimeoutError):
                    raise LLMTimeoutError(
                        f"Groq request timed out after {max_retries} retries",
                    ) from exc
                raise LLMAPIError(
                    f"Groq API error after {max_retries} retries: {exc}",
                ) from exc

        msg = f"LLM request failed after {max_retries} retries"
        if isinstance(last_error, (APIError, APITimeoutError, RateLimitError)):
            if isinstance(last_error, RateLimitError):
                raise LLMRateLimitError(msg) from last_error
            if isinstance(last_error, APITimeoutError):
                raise LLMTimeoutError(msg) from last_error
            raise LLMAPIError(msg) from last_error
        raise RuntimeError(msg) from last_error

    async def generate_stream(  # type: ignore[override]
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        try:
            stream = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=180,
                stream=True,
            )

            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    yield delta.content

        except RateLimitError as exc:
            raise LLMRateLimitError(f"Groq rate limit during streaming: {exc}") from exc
        except APITimeoutError as exc:
            raise LLMTimeoutError(f"Groq timeout during streaming: {exc}") from exc
        except APIError as exc:
            raise LLMAPIError(f"Groq API error during streaming: {exc}") from exc

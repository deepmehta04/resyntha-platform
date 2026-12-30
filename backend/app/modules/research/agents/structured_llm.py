"""Thin structured-output runner adapting BaseLLMProvider with LangChain prompts."""

from __future__ import annotations

import asyncio
import json
import time
from typing import TypeVar

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from app.core.llm.base import BaseLLMProvider, LLMUsage
from app.core.llm.exceptions import LLMTimeoutError
from app.observability.logger import get_logger

logger = get_logger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


class StructuredLLMRunner:
    """Executes bounded structured LLM calls over ``BaseLLMProvider``.

    Uses ``langchain_core.prompts.ChatPromptTemplate`` for schema-grounded
    prompt formatting while preserving the repository's unified model config,
    ``LLMUsage`` accounting, and SDK exception translation.
    """

    def __init__(
        self,
        provider: BaseLLMProvider,
        *,
        max_retries: int = 2,
        timeout_seconds: float = 120.0,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> None:
        self._provider = provider
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        caps = provider.capabilities
        self._max_tokens = max(max_tokens, caps.min_structured_max_tokens)

    async def generate(
        self,
        *,
        agent_name: str,
        system_instructions: str,
        user_template: str,
        variables: dict[str, object],
        response_model: type[TModel],
    ) -> tuple[TModel, LLMUsage, float]:
        """Format prompt, invoke provider with timeout, and validate response."""
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "{system_instructions}\n\n"
                    "Return ONLY valid JSON conforming strictly to this JSON Schema:\n"
                    "```json\n{schema_json}\n```",
                ),
                ("user", user_template),
            ]
        )
        formatted = prompt.format_messages(
            system_instructions=system_instructions,
            schema_json=schema_json,
            **variables,
        )
        system_prompt = str(formatted[0].content)
        user_prompt = str(formatted[1].content)

        start = time.monotonic()
        try:
            raw_result, usage = await asyncio.wait_for(
                self._provider.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    max_retries=self._max_retries,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                ),
                timeout=self._timeout_seconds,
            )
        except TimeoutError as exc:
            elapsed = round(time.monotonic() - start, 3)
            logger.warning(
                "agent_llm_timeout",
                agent=agent_name,
                timeout_seconds=self._timeout_seconds,
                duration_seconds=elapsed,
            )
            raise LLMTimeoutError(
                f"Agent '{agent_name}' exceeded {self._timeout_seconds}s model timeout"
            ) from exc

        elapsed = round(time.monotonic() - start, 3)
        if not isinstance(raw_result, response_model):
            validated = response_model.model_validate(raw_result)
        else:
            validated = raw_result

        logger.info(
            "agent_llm_completed",
            agent=agent_name,
            duration_seconds=elapsed,
            total_tokens=usage.total_tokens,
            model=usage.model or self._provider.provider_name,
        )
        return validated, usage, elapsed

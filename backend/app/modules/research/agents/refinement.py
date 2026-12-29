"""Bounded Query Refinement agent with duplicate-query suppression."""

from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from app.contracts import (
    GeneratedQuery,
    QueryGenerationInput,
    QueryGenerationOutput,
)
from app.modules.research.agents.structured_llm import StructuredLLMRunner


class _RawRefinementPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries: list[GeneratedQuery] = Field(..., min_length=1, max_length=10)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


@dataclass(frozen=True)
class QueryRefinementOutcome:
    """Result of query refinement after filtering duplicate search queries."""

    output: QueryGenerationOutput | None
    filtered_duplicates: list[str]
    exhausted_novel_queries: bool
    latency_seconds: float


_REFINEMENT_SYSTEM_PROMPT = (
    "You are the Query Refinement Agent for Resyntha. Generate targeted follow-up "
    "academic search queries that address identified evidence gaps without repeating any "
    "previously executed query or near-duplicate phrasing."
)

_REFINEMENT_USER_TEMPLATE = (
    "Research topic: {topic}\n"
    "Previously executed queries (DO NOT repeat these):\n{existing_queries}\n"
    "Identified missing evidence aspects:\n{missing_aspects}\n"
    "Maximum new queries to propose: {max_queries}"
)


def _normalize_query(query: str) -> str:
    return " ".join(query.strip().lower().split())


class QueryRefinementAgent:
    """Produces bounded non-duplicate follow-up search queries."""

    def __init__(self, runner: StructuredLLMRunner) -> None:
        self._runner = runner

    async def refine(self, request: QueryGenerationInput) -> QueryRefinementOutcome:
        """Generate refined queries and filter out duplicates of prior queries."""
        raw, usage, latency = await self._runner.generate(
            agent_name="query_refinement",
            system_instructions=_REFINEMENT_SYSTEM_PROMPT,
            user_template=_REFINEMENT_USER_TEMPLATE,
            variables={
                "topic": request.topic,
                "existing_queries": json.dumps(request.existing_queries, ensure_ascii=True),
                "missing_aspects": json.dumps(request.missing_aspects, ensure_ascii=True),
                "max_queries": request.max_queries,
            },
            response_model=_RawRefinementPayload,
        )

        seen = {_normalize_query(q) for q in request.existing_queries}
        novel: list[GeneratedQuery] = []
        filtered_duplicates: list[str] = []

        for candidate in raw.queries:
            norm = _normalize_query(candidate.query)
            if not norm or norm in seen:
                if candidate.query.strip():
                    filtered_duplicates.append(candidate.query.strip())
                continue
            seen.add(norm)
            novel.append(candidate)
            if len(novel) >= request.max_queries:
                break

        if not novel:
            return QueryRefinementOutcome(
                output=None,
                filtered_duplicates=filtered_duplicates,
                exhausted_novel_queries=True,
                latency_seconds=latency,
            )

        output = QueryGenerationOutput(
            queries=novel,
            confidence=raw.confidence,
            usage=usage,
        )
        return QueryRefinementOutcome(
            output=output,
            filtered_duplicates=filtered_duplicates,
            exhausted_novel_queries=False,
            latency_seconds=latency,
        )

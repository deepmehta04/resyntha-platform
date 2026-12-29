"""Bounded Research Planning agent."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.contracts import (
    PlannedSubQuery,
    ResearchPlanInput,
    ResearchPlanOutput,
)
from app.modules.research.agents.structured_llm import StructuredLLMRunner


class _RawPlanPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(..., min_length=3, max_length=2000)
    scope: str | None = Field(default=None, max_length=1000)
    key_questions: list[str] = Field(default_factory=list, max_length=10)
    search_concepts: list[str] = Field(default_factory=list, max_length=20)
    sub_queries: list[PlannedSubQuery] = Field(..., min_length=1, max_length=5)
    inclusion_criteria: list[str] = Field(default_factory=list, max_length=20)
    expected_evidence_types: list[str] = Field(default_factory=list, max_length=20)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


_PLANNING_SYSTEM_PROMPT = (
    "You are the Research Planning Agent for Resyntha, a scientific literature platform. "
    "Decompose the user's research question into an explicit objective, scope, focused "
    "key questions, core search concepts, and high-signal academic search queries tailored "
    "to arXiv, Semantic Scholar, and OpenAlex. Never output generic filler queries."
)

_PLANNING_USER_TEMPLATE = (
    "Research question: {research_question}\n"
    "Target paper limit per query: {paper_limit}\n"
    "Maximum initial sub-queries to propose: {max_queries}\n"
    "Allowed retrieval providers: {providers}"
)


class ResearchPlanningAgent:
    """Produces a validated ``ResearchPlanOutput`` for a research question."""

    def __init__(
        self,
        runner: StructuredLLMRunner,
        *,
        max_queries: int = 3,
        providers: tuple[str, ...] = ("semantic_scholar", "openalex", "arxiv"),
    ) -> None:
        self._runner = runner
        self._max_queries = max_queries
        self._providers = providers

    async def plan(self, request: ResearchPlanInput) -> tuple[ResearchPlanOutput, float]:
        """Generate and validate a structured research plan."""
        raw, usage, latency = await self._runner.generate(
            agent_name="research_planning",
            system_instructions=_PLANNING_SYSTEM_PROMPT,
            user_template=_PLANNING_USER_TEMPLATE,
            variables={
                "research_question": request.research_question,
                "paper_limit": request.paper_limit,
                "max_queries": min(self._max_queries, 5),
                "providers": ", ".join(self._providers),
            },
            response_model=_RawPlanPayload,
        )

        # Deduplicate and bound planned queries while preserving order.
        seen_queries: set[str] = set()
        bounded_queries: list[PlannedSubQuery] = []
        for sq in raw.sub_queries:
            normalized = " ".join(sq.query.split()).lower()
            if not normalized or normalized in seen_queries:
                continue
            seen_queries.add(normalized)
            bounded_queries.append(sq)
            if len(bounded_queries) >= min(self._max_queries, 5):
                break

        if not bounded_queries:
            raise ValueError("Research plan did not contain any valid non-empty sub-queries")

        output = ResearchPlanOutput(
            objective=raw.objective,
            scope=raw.scope,
            key_questions=raw.key_questions,
            search_concepts=raw.search_concepts,
            sub_queries=bounded_queries,
            inclusion_criteria=raw.inclusion_criteria,
            expected_evidence_types=raw.expected_evidence_types,
            confidence=raw.confidence,
            usage=usage,
        )
        return output, latency

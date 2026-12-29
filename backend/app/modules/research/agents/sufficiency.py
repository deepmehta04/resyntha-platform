"""Bounded Evidence Sufficiency evaluation agent with deterministic guards."""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from app.contracts import (
    EvidenceSufficiencyInput,
    EvidenceSufficiencyOutput,
    EvidenceSufficiencyStatus,
    WorkflowEvidenceRef,
)
from app.modules.research.agents.structured_llm import StructuredLLMRunner


class _RawSufficiencyPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sufficiency_status: EvidenceSufficiencyStatus
    covered_questions: list[str] = Field(default_factory=list, max_length=10)
    uncovered_questions: list[str] = Field(default_factory=list, max_length=10)
    missing_aspects: list[str] = Field(default_factory=list, max_length=20)
    coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=3, max_length=2000)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


_SUFFICIENCY_SYSTEM_PROMPT = (
    "You are the Evidence Sufficiency Agent for Resyntha. Evaluate whether the currently "
    "retrieved and validated academic papers are sufficient to synthesize grounded answers "
    "to the research question and key sub-questions. Choose one status:\n"
    "- 'sufficient': collected papers adequately cover the research question and key questions.\n"
    "- 'insufficient_but_refinable': material gaps remain and follow-up search queries can help.\n"
    "- 'insufficient_and_exhausted': evidence remains insufficient; "
    "further search will not help."
)

_SUFFICIENCY_USER_TEMPLATE = (
    "Research question: {research_question}\n"
    "Plan objective: {plan_objective}\n"
    "Key questions: {key_questions}\n"
    "Queries executed so far: {queries_executed}\n"
    "Refinement iteration: {refinement_iteration} / {max_refinements}\n"
    "Usable paper count: {usable_paper_count}\n"
    "Distinct retrieval providers represented: {provider_diversity_count}\n"
    "Evidence summary:\n{evidence_summary}"
)


def _format_evidence_summary(refs: list[WorkflowEvidenceRef]) -> str:
    if not refs:
        return "[]"
    compact = [
        {
            "paper_id": str(r.paper_id),
            "title": r.title,
            "year": r.year,
            "source": r.source,
            "score": round(r.score, 2),
            "validation_status": r.validation_status or "unknown",
            "abstract_snippet": r.abstract_snippet[:400],
        }
        for r in refs[:25]
    ]
    return json.dumps(compact, ensure_ascii=True)


class EvidenceSufficiencyAgent:
    """Evaluates whether retrieved evidence supports synthesis or needs refinement."""

    def __init__(self, runner: StructuredLLMRunner) -> None:
        self._runner = runner

    async def evaluate(
        self,
        request: EvidenceSufficiencyInput,
    ) -> tuple[EvidenceSufficiencyOutput, float]:
        """Combine LLM judgment with strict deterministic sufficiency guards."""
        usable_refs = [
            r for r in request.evidence_refs if (r.validation_status or "valid") != "invalid"
        ]
        usable_count = len(usable_refs)
        provider_diversity = len({r.source for r in usable_refs if r.source})
        exhausted_budget = request.refinement_iteration >= request.max_refinements

        # Short-circuit without wasting tokens when budget is exhausted and nothing is usable.
        if usable_count == 0 and exhausted_budget:
            output = EvidenceSufficiencyOutput(
                sufficiency_status=EvidenceSufficiencyStatus.INSUFFICIENT_AND_EXHAUSTED,
                sufficient_for_synthesis=False,
                covered_questions=[],
                uncovered_questions=list(request.key_questions or [request.research_question]),
                missing_aspects=["No usable academic papers retrieved across permitted iterations"],
                coverage_ratio=0.0,
                provider_diversity_count=0,
                usable_paper_count=0,
                should_refine=False,
                rationale=(
                    "Zero usable papers were retrieved and the maximum refinement limit "
                    "was reached."
                ),
                deterministic_override_reason="no_usable_papers_and_max_refinements_reached",
                confidence=1.0,
            )
            return output, 0.0

        raw, usage, latency = await self._runner.generate(
            agent_name="evidence_sufficiency",
            system_instructions=_SUFFICIENCY_SYSTEM_PROMPT,
            user_template=_SUFFICIENCY_USER_TEMPLATE,
            variables={
                "research_question": request.research_question,
                "plan_objective": request.plan_objective or request.research_question,
                "key_questions": json.dumps(request.key_questions, ensure_ascii=True),
                "queries_executed": json.dumps(request.queries_executed, ensure_ascii=True),
                "refinement_iteration": request.refinement_iteration,
                "max_refinements": request.max_refinements,
                "usable_paper_count": usable_count,
                "provider_diversity_count": provider_diversity,
                "evidence_summary": _format_evidence_summary(usable_refs),
            },
            response_model=_RawSufficiencyPayload,
        )

        final_status = raw.sufficiency_status
        override_reason: str | None = None

        # Hard deterministic invariant 1: empty usable evidence cannot be declared sufficient.
        if usable_count == 0 and final_status == EvidenceSufficiencyStatus.SUFFICIENT:
            final_status = (
                EvidenceSufficiencyStatus.INSUFFICIENT_AND_EXHAUSTED
                if exhausted_budget
                else EvidenceSufficiencyStatus.INSUFFICIENT_BUT_REFINABLE
            )
            override_reason = "empty_usable_evidence_cannot_be_sufficient"

        # Hard deterministic invariant 2: refinement cap cannot be bypassed by model output.
        if (
            exhausted_budget
            and final_status == EvidenceSufficiencyStatus.INSUFFICIENT_BUT_REFINABLE
        ):
            final_status = EvidenceSufficiencyStatus.INSUFFICIENT_AND_EXHAUSTED
            override_reason = (
                f"{override_reason}; max_refinements_reached"
                if override_reason
                else "max_refinements_reached"
            )

        sufficient = final_status == EvidenceSufficiencyStatus.SUFFICIENT
        should_refine = final_status == EvidenceSufficiencyStatus.INSUFFICIENT_BUT_REFINABLE

        output = EvidenceSufficiencyOutput(
            sufficiency_status=final_status,
            sufficient_for_synthesis=sufficient,
            covered_questions=raw.covered_questions if usable_count > 0 else [],
            uncovered_questions=raw.uncovered_questions,
            missing_aspects=raw.missing_aspects,
            coverage_ratio=raw.coverage_ratio if usable_count > 0 else 0.0,
            provider_diversity_count=provider_diversity,
            usable_paper_count=usable_count,
            should_refine=should_refine,
            rationale=raw.rationale,
            deterministic_override_reason=override_reason,
            confidence=raw.confidence,
            usage=usage,
        )
        return output, latency

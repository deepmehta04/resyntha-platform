"""Bounded Research Synthesis agent grounded in known investigation papers."""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from app.contracts import (
    ResearchSynthesisOutput,
    SynthesisInput,
    SynthesizedClaim,
)
from app.modules.research.agents.structured_llm import StructuredLLMRunner


class _RawSynthesisPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(..., min_length=1, max_length=10000)
    claims: list[SynthesizedClaim] = Field(default_factory=list, max_length=50)
    supported_findings: list[str] = Field(default_factory=list, max_length=30)
    contradictory_findings: list[str] = Field(default_factory=list, max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=30)
    unresolved_gaps: list[str] = Field(default_factory=list, max_length=30)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=20)
    insufficient_evidence_areas: list[str] = Field(default_factory=list, max_length=20)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


_SYNTHESIS_SYSTEM_PROMPT = (
    "You are the Research Synthesis Agent for Resyntha. Synthesize an evidence-grounded "
    "research summary strictly from the provided paper evidence records. "
    "Rules:\n"
    "1. Every claim in `claims` MUST include at least one `evidence` entry with an exact "
    "`paper_id` copied verbatim from the provided evidence list.\n"
    "2. NEVER invent paper IDs or cite sources outside the provided evidence.\n"
    "3. Explicitly separate supported findings, contradictory findings, limitations, "
    "and unresolved questions or insufficient-evidence areas."
)

_SYNTHESIS_USER_TEMPLATE = (
    "Research question: {research_question}\n"
    "Maximum claims to emit: {max_claims}\n"
    "Available verified evidence records:\n{evidence_json}"
)


def _build_evidence_payload(request: SynthesisInput) -> str:
    entries: list[dict[str, object]] = []
    if request.evidence_refs:
        for ref in request.evidence_refs:
            entries.append(
                {
                    "paper_id": str(ref.paper_id),
                    "title": ref.title,
                    "year": ref.year,
                    "source": ref.source,
                    "abstract": ref.abstract_snippet[:800],
                }
            )
    if request.evidence_items and not entries:
        for item in request.evidence_items:
            entries.append(
                {
                    "paper_id": str(item.paper_id),
                    "knowledge_id": str(item.knowledge_id),
                    "title": item.provenance.title or "",
                    "summary": item.extraction.summary,
                    "key_findings": item.extraction.key_findings[:5],
                    "limitations": item.extraction.limitations[:5],
                }
            )
    return json.dumps(entries[:30], ensure_ascii=True)


class ResearchSynthesisAgent:
    """Produces a validated, cited ``ResearchSynthesisOutput``."""

    def __init__(self, runner: StructuredLLMRunner) -> None:
        self._runner = runner

    async def synthesize(
        self,
        request: SynthesisInput,
    ) -> tuple[ResearchSynthesisOutput, float]:
        """Generate grounded synthesis constrained to the supplied evidence."""
        raw, usage, latency = await self._runner.generate(
            agent_name="research_synthesis",
            system_instructions=_SYNTHESIS_SYSTEM_PROMPT,
            user_template=_SYNTHESIS_USER_TEMPLATE,
            variables={
                "research_question": request.research_question,
                "max_claims": request.max_claims,
                "evidence_json": _build_evidence_payload(request),
            },
            response_model=_RawSynthesisPayload,
        )

        output = ResearchSynthesisOutput(
            executive_summary=raw.executive_summary,
            claims=raw.claims[: request.max_claims],
            supported_findings=raw.supported_findings,
            contradictory_findings=raw.contradictory_findings,
            limitations=raw.limitations,
            unresolved_gaps=raw.unresolved_gaps,
            unresolved_questions=raw.unresolved_questions,
            insufficient_evidence_areas=raw.insufficient_evidence_areas,
            confidence=raw.confidence,
            usage=usage,
        )
        return output, latency

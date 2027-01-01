"""Typed Pydantic v2 contracts across Resyntha's research responsibilities.

Composes existing domain models (``Paper``, ``ValidatedPaper``,
``ExtractionOutput``, ``ExtractionStats``, ``ExtractionFailure``,
``ResearchLandscape``, ``ResearchGapReport``, ``LLMUsage``) instead of
duplicating them.
"""

from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.contracts.base import (
    ConfidenceScore,
    ContractOutputBase,
    ExecutionContextContract,
    SourceProvenance,
)
from app.core.llm.base import LLMUsage
from app.core.retrieval.paper import Paper
from app.modules.analysis.domain.landscape import ResearchLandscape
from app.modules.extraction.domain.knowledge import ExtractionOutput
from app.modules.extraction.domain.results import ExtractionFailure, ExtractionStats
from app.modules.gap_detection.domain.gap import ResearchGapReport
from app.modules.validation.domain.validated_paper import ValidatedPaper

# ── 1. Research Planning (Agent) ─────────────────────────────────────────────


class ResearchPlanInput(BaseModel):
    """Input to the bounded research planner."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract
    research_question: str = Field(..., min_length=3, max_length=2000)
    paper_limit: int = Field(default=10, ge=1, le=100)
    max_refinements: int = Field(default=2, ge=0, le=5)


class PlannedSubQuery(BaseModel):
    """A decomposed search query with rationale and target providers."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=500)
    rationale: str = Field(..., min_length=3, max_length=1000)
    target_providers: list[str] = Field(
        default_factory=lambda: ["semantic_scholar", "openalex", "arxiv"],
        min_length=1,
        max_length=10,
    )


class ResearchPlanOutput(ContractOutputBase):
    """Structured plan emitted before retrieval begins."""

    objective: str = Field(..., min_length=3, max_length=2000)
    scope: str | None = Field(default=None, max_length=1000)
    key_questions: list[str] = Field(default_factory=list, max_length=10)
    search_concepts: list[str] = Field(default_factory=list, max_length=20)
    sub_queries: list[PlannedSubQuery] = Field(..., min_length=1, max_length=5)
    inclusion_criteria: list[str] = Field(default_factory=list, max_length=20)
    expected_evidence_types: list[str] = Field(default_factory=list, max_length=20)
    usage: LLMUsage | None = None


# ── 2. Research Query Generation (LLM / Deterministic) ──────────────────────


class QueryGenerationInput(BaseModel):
    """Input for initial or refined search query generation."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract
    topic: str = Field(..., min_length=2, max_length=1000)
    existing_queries: list[str] = Field(default_factory=list, max_length=20)
    missing_aspects: list[str] = Field(default_factory=list, max_length=20)
    max_queries: int = Field(default=3, ge=1, le=10)


class GeneratedQuery(BaseModel):
    """Single candidate search query paired with provider hints."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=500)
    focus_aspect: str | None = Field(default=None, max_length=255)
    target_providers: list[str] = Field(
        default_factory=lambda: ["semantic_scholar", "openalex", "arxiv"],
        min_length=1,
        max_length=10,
    )


class QueryGenerationOutput(ContractOutputBase):
    """Bounded set of generated search queries."""

    queries: list[GeneratedQuery] = Field(..., min_length=1, max_length=10)
    usage: LLMUsage | None = None


# ── 3. Source Discovery (External Clients + Coordinator) ─────────────────────


class SourceDiscoveryInput(BaseModel):
    """Input for multi-provider paper retrieval."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract | None = None
    query: str = Field(..., min_length=1, max_length=500)
    paper_limit: int = Field(default=10, ge=1, le=100)
    providers: list[str] | None = Field(default=None, max_length=10)


class ProviderFetchSummary(BaseModel):
    """Per-provider execution summary returned by retrieval coordinator."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(..., min_length=1, max_length=64)
    fetched_count: int = Field(default=0, ge=0)
    succeeded: bool = True
    error_message: str | None = Field(default=None, max_length=1000)


class SourceDiscoveryOutput(ContractOutputBase):
    """Merged, deduplicated, ranked discovery result with provenance."""

    query: str = Field(..., min_length=1, max_length=500)
    papers: list[Paper] = Field(default_factory=list, max_length=200)
    provenance: list[SourceProvenance] = Field(default_factory=list, max_length=200)
    provider_summaries: list[ProviderFetchSummary] = Field(default_factory=list, max_length=20)
    papers_fetched: int = Field(default=0, ge=0)
    papers_unique: int = Field(default=0, ge=0)
    duplicates_removed: int = Field(default=0, ge=0)
    average_score: float = Field(default=0.0, ge=0.0)


# ── 4. Source Ranking & Filtering (Deterministic Domain Service) ─────────────


class SourceRankingInput(BaseModel):
    """Input for deterministic source ranking and score filtering."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract | None = None
    query: str = Field(..., min_length=1, max_length=500)
    papers: list[Paper] = Field(default_factory=list, max_length=500)
    min_score: float = Field(default=0.0, ge=0.0)
    limit: int = Field(default=20, ge=1, le=100)


class RankedSourceItem(BaseModel):
    """Deterministic rank assignment with provenance."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(..., ge=1)
    paper: Paper
    provenance: SourceProvenance
    included: bool = True
    exclusion_reason: str | None = Field(default=None, max_length=255)


class SourceRankingOutput(ContractOutputBase):
    """Ranked and filtered paper selection."""

    ranked_items: list[RankedSourceItem] = Field(default_factory=list, max_length=500)
    total_considered: int = Field(default=0, ge=0)
    total_selected: int = Field(default=0, ge=0)


# ── 5. Evidence Extraction (LLM-Backed Service) ──────────────────────────────


class EvidenceExtractionInput(BaseModel):
    """Input for structured LLM extraction across investigation papers."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract
    paper_ids: list[uuid.UUID] | None = Field(default=None, max_length=200)
    concurrency_limit: int = Field(default=2, ge=1, le=16)


class ExtractedEvidenceItem(BaseModel):
    """Typed wrapper around a single paper's validated ExtractionOutput."""

    model_config = ConfigDict(extra="forbid")

    knowledge_id: uuid.UUID
    paper_id: uuid.UUID
    provenance: SourceProvenance
    extraction: ExtractionOutput
    usage: LLMUsage = Field(default_factory=LLMUsage)
    confidence: ConfidenceScore = 1.0


class EvidenceExtractionOutput(ContractOutputBase):
    """Batch outcome encapsulating extracted items, failures, and stats."""

    items: list[ExtractedEvidenceItem] = Field(default_factory=list, max_length=200)
    failures: list[ExtractionFailure] = Field(default_factory=list, max_length=200)
    stats: ExtractionStats


# ── 6. Evidence Validation (Deterministic Domain Service) ────────────────────


class EvidenceValidationInput(BaseModel):
    """Input to deterministic paper metadata and duplication validation."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract | None = None
    papers: list[Paper] = Field(default_factory=list, max_length=500)


class EvidenceValidationOutput(ContractOutputBase):
    """Validation summary and per-paper validation outcomes."""

    validated_papers: list[ValidatedPaper] = Field(default_factory=list, max_length=500)
    total_papers: int = Field(default=0, ge=0)
    valid_count: int = Field(default=0, ge=0)
    warning_count: int = Field(default=0, ge=0)
    invalid_count: int = Field(default=0, ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    average_score: float = Field(default=0.0, ge=0.0, le=100.0)


# ── 7. Research Synthesis (Agent) ────────────────────────────────────────────


class WorkflowEvidenceRef(BaseModel):
    """Compact reference to a persisted paper used in workflow state and synthesis."""

    model_config = ConfigDict(extra="forbid")

    paper_id: uuid.UUID
    title: str = Field(..., min_length=1, max_length=500)
    abstract_snippet: str = Field(default="", max_length=1200)
    year: int | None = None
    venue: str | None = Field(default=None, max_length=255)
    source: str = Field(default="unknown", min_length=1, max_length=64)
    score: float = Field(default=0.0, ge=0.0)
    validation_status: str | None = Field(default=None, max_length=32)
    doi: str | None = Field(default=None, max_length=255)
    url: str | None = Field(default=None, max_length=1000)


class EvidenceSufficiencyStatus(StrEnum):
    """Bounded routing outcome emitted by evidence sufficiency evaluation."""

    SUFFICIENT = "sufficient"
    INSUFFICIENT_BUT_REFINABLE = "insufficient_but_refinable"
    INSUFFICIENT_AND_EXHAUSTED = "insufficient_and_exhausted"


class EvidenceSufficiencyInput(BaseModel):
    """Input to the bounded evidence sufficiency evaluation agent."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract
    research_question: str = Field(..., min_length=3, max_length=2000)
    plan_objective: str | None = Field(default=None, max_length=2000)
    key_questions: list[str] = Field(default_factory=list, max_length=10)
    evidence_refs: list[WorkflowEvidenceRef] = Field(default_factory=list, max_length=200)
    queries_executed: list[str] = Field(default_factory=list, max_length=30)
    refinement_iteration: int = Field(default=0, ge=0, le=10)
    max_refinements: int = Field(default=2, ge=0, le=5)


class EvidenceSufficiencyOutput(ContractOutputBase):
    """Structured decision controlling synthesis vs query refinement."""

    sufficiency_status: EvidenceSufficiencyStatus
    sufficient_for_synthesis: bool
    covered_questions: list[str] = Field(default_factory=list, max_length=10)
    uncovered_questions: list[str] = Field(default_factory=list, max_length=10)
    missing_aspects: list[str] = Field(default_factory=list, max_length=20)
    coverage_ratio: ConfidenceScore = 0.0
    provider_diversity_count: int = Field(default=0, ge=0)
    usable_paper_count: int = Field(default=0, ge=0)
    should_refine: bool = False
    rationale: str = Field(..., min_length=3, max_length=2000)
    deterministic_override_reason: str | None = Field(default=None, max_length=500)
    usage: LLMUsage | None = None


class EvidenceReference(BaseModel):
    """Provenance anchor tying a synthesized claim to an extracted paper."""

    model_config = ConfigDict(extra="forbid")

    paper_id: uuid.UUID
    knowledge_id: uuid.UUID | None = None
    section: str | None = Field(default=None, max_length=128)
    excerpt: str | None = Field(default=None, max_length=1000)


class SynthesizedClaim(BaseModel):
    """Individual claim backed by one or more verified evidence references."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., min_length=1, max_length=64)
    statement: str = Field(..., min_length=5, max_length=2000)
    evidence: list[EvidenceReference] = Field(..., min_length=1, max_length=50)
    confidence: ConfidenceScore


class SynthesisInput(BaseModel):
    """Input to bounded cross-paper research synthesis."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract
    research_question: str = Field(..., min_length=3, max_length=2000)
    evidence_items: list[ExtractedEvidenceItem] = Field(default_factory=list, max_length=200)
    evidence_refs: list[WorkflowEvidenceRef] = Field(default_factory=list, max_length=200)
    landscape: ResearchLandscape | None = None
    max_claims: int = Field(default=15, ge=1, le=50)

    @model_validator(mode="after")
    def _require_any_evidence(self) -> SynthesisInput:
        if not self.evidence_items and not self.evidence_refs:
            raise ValueError("SynthesisInput requires at least one evidence item or evidence ref")
        return self


class ResearchSynthesisOutput(ContractOutputBase):
    """Cited synthesis output with explicit limitations and evidence coverage."""

    executive_summary: str = Field(..., min_length=1, max_length=10000)
    claims: list[SynthesizedClaim] = Field(default_factory=list, max_length=50)
    supported_findings: list[str] = Field(default_factory=list, max_length=30)
    contradictory_findings: list[str] = Field(default_factory=list, max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=30)
    unresolved_gaps: list[str] = Field(default_factory=list, max_length=30)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=20)
    insufficient_evidence_areas: list[str] = Field(default_factory=list, max_length=20)
    usage: LLMUsage | None = None

    @model_validator(mode="after")
    def _ensure_claims_cited_when_succeeded(self) -> ResearchSynthesisOutput:
        for claim in self.claims:
            if not claim.evidence:
                raise ValueError(f"Claim '{claim.claim_id}' must reference >= 1 evidence source")
        return self


# ── 8. Citation Verification (Deterministic / Semantic Verifier) ─────────────


class CitationVerificationStatus(StrEnum):
    """Outcome of verifying a claim against retrieved evidence."""

    VERIFIED = "verified"
    UNSUPPORTED = "unsupported"
    AMBIGUOUS = "ambiguous"


class CitationClaimInput(BaseModel):
    """Single synthesized claim and its claimed citations."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., min_length=1, max_length=64)
    statement: str = Field(..., min_length=1, max_length=2000)
    cited_paper_ids: list[uuid.UUID] = Field(default_factory=list, max_length=50)


class CitationVerificationInput(BaseModel):
    """Input for checking citation support against known investigation papers."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract
    claims: list[CitationClaimInput] = Field(default_factory=list, max_length=100)
    known_paper_ids: list[uuid.UUID] = Field(default_factory=list, max_length=500)


class VerifiedCitationEntry(BaseModel):
    """Verification outcome for one synthesized claim."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., min_length=1, max_length=64)
    status: CitationVerificationStatus
    matched_paper_ids: list[uuid.UUID] = Field(default_factory=list, max_length=50)
    missing_paper_ids: list[uuid.UUID] = Field(default_factory=list, max_length=50)
    confidence: ConfidenceScore = 1.0
    notes: str | None = Field(default=None, max_length=1000)


class CitationVerificationOutput(ContractOutputBase):
    """Aggregate citation audit results."""

    results: list[VerifiedCitationEntry] = Field(default_factory=list, max_length=100)
    total_claims: int = Field(default=0, ge=0)
    verified_count: int = Field(default=0, ge=0)
    unsupported_count: int = Field(default=0, ge=0)
    ambiguous_count: int = Field(default=0, ge=0)
    verified_rate: ConfidenceScore = 0.0

    @field_validator("verified_count", "unsupported_count", "ambiguous_count")
    @classmethod
    def _non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Counts must be non-negative")
        return value


# ── 9. Research Gap Analysis (Deterministic Domain Service) ──────────────────


class GapAnalysisInput(BaseModel):
    """Input for deterministic gap-detection rule evaluation."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract
    max_gaps: int | None = Field(default=None, ge=1, le=200)


class GapAnalysisOutput(ContractOutputBase):
    """Typed output wrapper around ``ResearchGapReport``."""

    report: ResearchGapReport


# ── 10. Report Generation (LLM / Presentation Component) ─────────────────────


class ReportFormat(StrEnum):
    """Supported rendered report formats."""

    MARKDOWN = "markdown"
    JSON = "json"
    HYBRID = "hybrid"


class ReportSection(BaseModel):
    """Single structured section of a generated research report."""

    model_config = ConfigDict(extra="forbid")

    heading: str = Field(..., min_length=1, max_length=255)
    body: str = Field(..., min_length=1, max_length=50000)
    cited_paper_ids: list[uuid.UUID] = Field(default_factory=list, max_length=100)


class ReportGenerationInput(BaseModel):
    """Input for assembling a formatted investigation report."""

    model_config = ConfigDict(extra="forbid")

    context: ExecutionContextContract
    title: str = Field(..., min_length=1, max_length=500)
    format: ReportFormat = ReportFormat.MARKDOWN
    landscape: ResearchLandscape | None = None
    gap_report: ResearchGapReport | None = None
    synthesis: ResearchSynthesisOutput | None = None


class ReportGenerationOutput(ContractOutputBase):
    """Generated research report ready for artifact persistence."""

    title: str = Field(..., min_length=1, max_length=500)
    format: ReportFormat
    markdown_content: str | None = None
    sections: list[ReportSection] = Field(default_factory=list, max_length=50)
    cited_paper_ids: list[uuid.UUID] = Field(default_factory=list, max_length=500)
    usage: LLMUsage | None = None


# ── 11. Human-in-the-Loop Approval Contracts ────────────────────────────────


class ApprovalDecisionKind(StrEnum):
    """Explicit human decision values accepted by the workflow interrupt boundary."""

    APPROVED = "approved"
    REJECTED = "rejected"


class ApprovalPaperSummary(BaseModel):
    """Compact, sanitized paper metadata shown to a reviewer before synthesis."""

    model_config = ConfigDict(extra="forbid")

    paper_id: uuid.UUID
    title: str = Field(..., min_length=1, max_length=500)
    abstract_snippet: str = Field(default="", max_length=1200)
    year: int | None = None
    venue: str | None = Field(default=None, max_length=255)
    source: str = Field(default="unknown", min_length=1, max_length=64)
    score: float = Field(default=0.0, ge=0.0)
    validation_status: str | None = Field(default=None, max_length=32)
    doi: str | None = Field(default=None, max_length=255)
    url: str | None = Field(default=None, max_length=1000)


class ApprovalReviewPayload(BaseModel):
    """Sanitized human-review context persisted at the LangGraph interrupt boundary."""

    model_config = ConfigDict(extra="forbid")

    execution_id: uuid.UUID | None = None
    investigation_id: uuid.UUID
    requested_stage: str = Field(default="synthesize_research", min_length=1, max_length=64)
    research_question: str = Field(..., min_length=3, max_length=2000)
    plan_objective: str | None = Field(default=None, max_length=2000)
    key_questions: list[str] = Field(default_factory=list, max_length=10)
    sub_queries: list[str] = Field(default_factory=list, max_length=10)
    executed_queries: list[str] = Field(default_factory=list, max_length=30)
    paper_count: int = Field(default=0, ge=0)
    usable_paper_count: int = Field(default=0, ge=0)
    papers: list[ApprovalPaperSummary] = Field(default_factory=list, max_length=100)
    validation_summary: dict[str, Any] | None = None
    sufficiency: EvidenceSufficiencyOutput | None = None
    refinement_history: list[dict[str, Any]] = Field(default_factory=list, max_length=10)
    warnings: list[str] = Field(default_factory=list, max_length=20)
    requested_at: str = Field(..., min_length=1, max_length=64)


class ApprovalResumeDecision(BaseModel):
    """Strictly validated resume decision injected via ``Command(resume=...)``."""

    model_config = ConfigDict(extra="forbid")

    approval_id: uuid.UUID
    decision: ApprovalDecisionKind
    decided_by: str = Field(..., min_length=1, max_length=255)
    decided_at: str = Field(..., min_length=1, max_length=64)
    reason: str | None = Field(default=None, max_length=1000)
    note: str | None = Field(default=None, max_length=2000)

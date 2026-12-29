"""Explicit component boundary and retry-ownership classification."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from app.contracts.base import ContractComponentKind, RetryOwnership
from app.contracts.research import (
    CitationVerificationInput,
    CitationVerificationOutput,
    EvidenceExtractionInput,
    EvidenceExtractionOutput,
    EvidenceSufficiencyInput,
    EvidenceSufficiencyOutput,
    EvidenceValidationInput,
    EvidenceValidationOutput,
    GapAnalysisInput,
    GapAnalysisOutput,
    QueryGenerationInput,
    QueryGenerationOutput,
    ReportGenerationInput,
    ReportGenerationOutput,
    ResearchPlanInput,
    ResearchPlanOutput,
    ResearchSynthesisOutput,
    SourceDiscoveryInput,
    SourceDiscoveryOutput,
    SourceRankingInput,
    SourceRankingOutput,
    SynthesisInput,
)


@dataclass(frozen=True)
class ComponentBoundarySpec:
    """Documents architectural classification, I/O contracts, and retry ownership."""

    name: str
    kind: ContractComponentKind
    module_path: str
    input_contract: type[BaseModel]
    output_contract: type[BaseModel]
    retry_owner: RetryOwnership
    implemented_in_pipeline: bool


COMPONENT_BOUNDARIES: dict[str, ComponentBoundarySpec] = {
    "research_planner": ComponentBoundarySpec(
        name="research_planner",
        kind=ContractComponentKind.AGENT,
        module_path="app.modules.research.agents.planning",
        input_contract=ResearchPlanInput,
        output_contract=ResearchPlanOutput,
        retry_owner=RetryOwnership.PROVIDER,
        implemented_in_pipeline=True,
    ),
    "query_generator": ComponentBoundarySpec(
        name="query_generator",
        kind=ContractComponentKind.AGENT,
        module_path="app.modules.research.agents.refinement",
        input_contract=QueryGenerationInput,
        output_contract=QueryGenerationOutput,
        retry_owner=RetryOwnership.PROVIDER,
        implemented_in_pipeline=True,
    ),
    "evidence_sufficiency": ComponentBoundarySpec(
        name="evidence_sufficiency",
        kind=ContractComponentKind.AGENT,
        module_path="app.modules.research.agents.sufficiency",
        input_contract=EvidenceSufficiencyInput,
        output_contract=EvidenceSufficiencyOutput,
        retry_owner=RetryOwnership.PROVIDER,
        implemented_in_pipeline=True,
    ),
    "retrieval_providers": ComponentBoundarySpec(
        name="retrieval_providers",
        kind=ContractComponentKind.EXTERNAL_CLIENT,
        module_path="app.core.retrieval",
        input_contract=SourceDiscoveryInput,
        output_contract=SourceDiscoveryOutput,
        retry_owner=RetryOwnership.PIPELINE,
        implemented_in_pipeline=True,
    ),
    "retrieval_ranking": ComponentBoundarySpec(
        name="retrieval_ranking",
        kind=ContractComponentKind.DETERMINISTIC_SERVICE,
        module_path="app.modules.retrieval.coordinator.ranking",
        input_contract=SourceRankingInput,
        output_contract=SourceRankingOutput,
        retry_owner=RetryOwnership.NONE,
        implemented_in_pipeline=True,
    ),
    "validation_service": ComponentBoundarySpec(
        name="validation_service",
        kind=ContractComponentKind.DETERMINISTIC_SERVICE,
        module_path="app.modules.validation.service.service",
        input_contract=EvidenceValidationInput,
        output_contract=EvidenceValidationOutput,
        retry_owner=RetryOwnership.NONE,
        implemented_in_pipeline=True,
    ),
    "extraction_service": ComponentBoundarySpec(
        name="extraction_service",
        kind=ContractComponentKind.LLM_SERVICE,
        module_path="app.modules.extraction.service.service",
        input_contract=EvidenceExtractionInput,
        output_contract=EvidenceExtractionOutput,
        retry_owner=RetryOwnership.PROVIDER,
        implemented_in_pipeline=True,
    ),
    "research_synthesizer": ComponentBoundarySpec(
        name="research_synthesizer",
        kind=ContractComponentKind.AGENT,
        module_path="app.modules.research.agents.synthesis",
        input_contract=SynthesisInput,
        output_contract=ResearchSynthesisOutput,
        retry_owner=RetryOwnership.PROVIDER,
        implemented_in_pipeline=True,
    ),
    "citation_verifier": ComponentBoundarySpec(
        name="citation_verifier",
        kind=ContractComponentKind.DETERMINISTIC_SERVICE,
        module_path="app.modules.research.validation.citation_verifier",
        input_contract=CitationVerificationInput,
        output_contract=CitationVerificationOutput,
        retry_owner=RetryOwnership.NONE,
        implemented_in_pipeline=True,
    ),
    "gap_detection_service": ComponentBoundarySpec(
        name="gap_detection_service",
        kind=ContractComponentKind.DETERMINISTIC_SERVICE,
        module_path="app.modules.gap_detection.service.service",
        input_contract=GapAnalysisInput,
        output_contract=GapAnalysisOutput,
        retry_owner=RetryOwnership.NONE,
        implemented_in_pipeline=True,
    ),
    "report_generator": ComponentBoundarySpec(
        name="report_generator",
        kind=ContractComponentKind.DETERMINISTIC_SERVICE,
        module_path="app.modules.intelligence.presentation",
        input_contract=ReportGenerationInput,
        output_contract=ReportGenerationOutput,
        retry_owner=RetryOwnership.NONE,
        implemented_in_pipeline=True,
    ),
}

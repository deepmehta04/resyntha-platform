"""Tests for typed Pydantic v2 agent/service contracts and LLM capabilities."""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from groq import APIError
from pydantic import ValidationError

from app.contracts import (
    COMPONENT_BOUNDARIES,
    CONTRACT_SCHEMA_VERSION,
    CitationClaimInput,
    CitationVerificationInput,
    CitationVerificationOutput,
    CitationVerificationStatus,
    ContractComponentKind,
    ContractError,
    EvidenceExtractionInput,
    EvidenceExtractionOutput,
    EvidenceReference,
    EvidenceSufficiencyInput,
    EvidenceSufficiencyOutput,
    EvidenceSufficiencyStatus,
    EvidenceValidationInput,
    EvidenceValidationOutput,
    ExecutionContextContract,
    ExtractedEvidenceItem,
    GapAnalysisInput,
    GapAnalysisOutput,
    GeneratedQuery,
    PlannedSubQuery,
    ProviderFetchSummary,
    QueryGenerationOutput,
    RankedSourceItem,
    ReportFormat,
    ReportGenerationInput,
    ReportGenerationOutput,
    ReportSection,
    ResearchPlanInput,
    ResearchPlanOutput,
    ResearchSynthesisOutput,
    RetryOwnership,
    SourceDiscoveryInput,
    SourceDiscoveryOutput,
    SourceProvenance,
    SourceRankingInput,
    SourceRankingOutput,
    StageOutcomeStatus,
    SynthesisInput,
    SynthesizedClaim,
    VerifiedCitationEntry,
    WorkflowEvidenceRef,
)
from app.core.llm.base import LLMCapabilities, LLMUsage
from app.core.llm.exceptions import LLMAPIError
from app.core.llm.groq import GroqProvider
from app.core.retrieval.base import RetrievalResult
from app.core.retrieval.paper import Paper
from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.extraction.domain.knowledge import ExtractionOutput
from app.modules.extraction.domain.models import ExtractedKnowledge
from app.modules.extraction.domain.results import (
    ExtractionBatchResult,
    ExtractionFailure,
    ExtractionStats,
    FailureReason,
)
from app.modules.extraction.service.service import ExtractionService
from app.modules.gap_detection.service.service import GapDetectionService
from app.modules.investigation.domain.models import Investigation, InvestigationStatus
from app.modules.retrieval.service.service import RetrievalService
from app.modules.validation.service.service import ValidationService
from tests.test_execution_ownership_and_recovery import _sqlite_session_factory


def _ctx() -> ExecutionContextContract:
    return ExecutionContextContract(
        investigation_id=uuid.uuid4(),
        execution_id=uuid.uuid4(),
        ownership_version=2,
        owner_token="worker-1",
        attempt_number=1,
    )


class TestTypedContractValidation:
    def test_valid_plan_query_synthesis_citation_report_round_trip(self) -> None:
        ctx = _ctx()
        paper_id = uuid.uuid4()
        knowledge_id = uuid.uuid4()

        plan_in = ResearchPlanInput(context=ctx, research_question="How does GraphRAG scale?")
        assert plan_in.paper_limit == 10

        plan_out = ResearchPlanOutput(
            objective="Evaluate GraphRAG scaling",
            sub_queries=[
                PlannedSubQuery(
                    query="graph retrieval augmented generation scalability",
                    rationale="Direct benchmark coverage",
                )
            ],
            confidence=0.88,
        )
        assert ResearchPlanOutput.model_validate_json(plan_out.model_dump_json()) == plan_out

        q_out = QueryGenerationOutput(
            queries=[GeneratedQuery(query="graph rag latency benchmarks")],
            confidence=0.9,
        )
        assert QueryGenerationOutput.model_validate_json(q_out.model_dump_json()) == q_out

        synth_in = SynthesisInput(
            context=ctx,
            research_question="How does GraphRAG scale?",
            evidence_items=[
                ExtractedEvidenceItem(
                    knowledge_id=knowledge_id,
                    paper_id=paper_id,
                    provenance=SourceProvenance(
                        paper_id=paper_id,
                        provider="semantic_scholar",
                        doi="10.1234/graphrag",
                    ),
                    extraction=ExtractionOutput(summary="Hierarchical indexing cuts tokens."),
                    confidence=0.92,
                )
            ],
        )
        assert len(synth_in.evidence_items) == 1

        synth_out = ResearchSynthesisOutput(
            executive_summary="Hierarchical graph indexes reduce query-time token usage.",
            claims=[
                SynthesizedClaim(
                    claim_id="c1",
                    statement="Tree summarization reduces context tokens.",
                    evidence=[EvidenceReference(paper_id=paper_id, knowledge_id=knowledge_id)],
                    confidence=0.85,
                )
            ],
            confidence=0.85,
        )
        assert ResearchSynthesisOutput.model_validate_json(synth_out.model_dump_json()) == synth_out

        ver_in = CitationVerificationInput(
            context=ctx,
            claims=[
                CitationClaimInput(
                    claim_id="c1",
                    statement="Tree summarization reduces context tokens.",
                    cited_paper_ids=[paper_id],
                )
            ],
            known_paper_ids=[paper_id],
        )
        ver_out = CitationVerificationOutput(
            results=[
                VerifiedCitationEntry(
                    claim_id=ver_in.claims[0].claim_id,
                    status=CitationVerificationStatus.VERIFIED,
                    matched_paper_ids=[paper_id],
                )
            ],
            total_claims=1,
            verified_count=1,
            verified_rate=1.0,
        )
        assert CitationVerificationOutput.model_validate_json(ver_out.model_dump_json()) == ver_out

        rep_in = ReportGenerationInput(
            context=ctx,
            title="GraphRAG Report",
            format=ReportFormat.MARKDOWN,
            synthesis=synth_out,
        )
        rep_out = ReportGenerationOutput(
            title=rep_in.title,
            format=ReportFormat.MARKDOWN,
            markdown_content="# GraphRAG Report",
            sections=[
                ReportSection(heading="Summary", body="Cited finding.", cited_paper_ids=[paper_id])
            ],
            cited_paper_ids=[paper_id],
        )
        assert rep_out.schema_version == CONTRACT_SCHEMA_VERSION
        assert ReportGenerationOutput.model_validate_json(rep_out.model_dump_json()) == rep_out

    def test_rejects_invalid_inputs_missing_fields_bad_enums_and_uncited_claims(self) -> None:
        ctx = _ctx()
        with pytest.raises(ValidationError):
            ResearchPlanInput(context=ctx, research_question="ab")  # too short

        with pytest.raises(ValidationError):
            ResearchPlanInput.model_validate(
                {
                    "context": ctx.model_dump(),
                    "research_question": "Valid question",
                    "unexpected": True,  # extra="forbid"
                }
            )

        with pytest.raises(ValidationError):
            SourceProvenance(provider="arxiv")  # missing all identifiers/title

        with pytest.raises(ValidationError):
            SynthesizedClaim(
                claim_id="c1",
                statement="Claim with zero evidence",
                evidence=[],  # min_length=1 violated
                confidence=0.8,
            )

        with pytest.raises(ValidationError):
            SynthesizedClaim(
                claim_id="c2",
                statement="Out-of-bounds confidence claim",
                evidence=[EvidenceReference(paper_id=uuid.uuid4())],
                confidence=1.5,
            )

        with pytest.raises(ValidationError):
            VerifiedCitationEntry.model_validate(
                {
                    "claim_id": "c1",
                    "status": "made_up_status",
                }
            )

    def test_partial_success_and_retryable_errors_serialize_cleanly(self) -> None:
        err_retryable = ContractError(
            code="rate_limit",
            message="Groq HTTP 429",
            retryable=True,
            stage="extract",
        )
        err_fatal = ContractError(
            code="validation_error",
            message="Schema mismatch",
            retryable=False,
            stage="extract",
        )
        out = EvidenceExtractionOutput(
            status=StageOutcomeStatus.PARTIAL_SUCCESS,
            partial_success=True,
            errors=[err_retryable, err_fatal],
            stats=ExtractionStats(total=3, successful=1, failed=2, provider="groq"),
            failures=[
                ExtractionFailure(
                    paper_id=uuid.uuid4(),
                    title="Paper X",
                    reason=FailureReason.RATE_LIMIT,
                )
            ],
        )
        reloaded = EvidenceExtractionOutput.model_validate_json(out.model_dump_json())
        assert reloaded.partial_success is True
        assert reloaded.errors[0].retryable is True
        assert reloaded.errors[1].retryable is False

    def test_boundary_registry_separates_agents_llm_and_deterministic_services(self) -> None:
        assert COMPONENT_BOUNDARIES["research_planner"].kind == ContractComponentKind.AGENT
        assert (
            COMPONENT_BOUNDARIES["validation_service"].kind
            == ContractComponentKind.DETERMINISTIC_SERVICE
        )
        assert COMPONENT_BOUNDARIES["validation_service"].retry_owner == RetryOwnership.NONE
        assert COMPONENT_BOUNDARIES["extraction_service"].kind == ContractComponentKind.LLM_SERVICE
        assert COMPONENT_BOUNDARIES["extraction_service"].retry_owner == RetryOwnership.PROVIDER


class TestContractServiceAdaptersAndLLMCapabilities:
    def test_retrieval_and_validation_contract_adapters(self) -> None:
        good_provider = MagicMock()
        good_provider.search = AsyncMock(
            return_value=RetrievalResult(
                provider_name="arxiv",
                papers=[
                    Paper(
                        title="Attention Is All You Need",
                        abstract="Transformer architecture.",
                        authors=["Vaswani"],
                        year=2017,
                        doi="10.48550/arXiv.1706.03762",
                        url="https://arxiv.org/abs/1706.03762",
                        source="arxiv",
                    )
                ],
                success=True,
                papers_returned=1,
            )
        )
        bad_provider = MagicMock()
        bad_provider.search = AsyncMock(side_effect=RuntimeError("upstream 503"))

        retrieval_svc = RetrievalService(providers=[good_provider, bad_provider])
        disc_out = asyncio.run(
            retrieval_svc.retrieve_contract(
                SourceDiscoveryInput(query="transformers", paper_limit=5)
            )
        )
        assert isinstance(disc_out, SourceDiscoveryOutput)
        assert disc_out.status == StageOutcomeStatus.PARTIAL_SUCCESS
        assert disc_out.partial_success is True
        assert len(disc_out.papers) == 1
        assert len(disc_out.provenance) == 1
        assert disc_out.errors[0].retryable is True
        assert any(isinstance(s, ProviderFetchSummary) for s in disc_out.provider_summaries)

        val_out = ValidationService().validate_contract(
            EvidenceValidationInput(papers=disc_out.papers)
        )
        assert isinstance(val_out, EvidenceValidationOutput)
        assert val_out.total_papers == 1
        assert val_out.valid_count >= 0

        ranking_out = SourceRankingOutput(
            ranked_items=[
                RankedSourceItem(
                    rank=1,
                    paper=disc_out.papers[0],
                    provenance=disc_out.provenance[0],
                )
            ],
            total_considered=1,
            total_selected=1,
        )
        assert SourceRankingInput(query="transformers", papers=disc_out.papers).limit == 20
        assert ranking_out.total_selected == 1

    def test_extraction_and_gap_contract_adapters(self) -> None:
        ctx = _ctx()
        session = MagicMock()
        mock_llm = MagicMock()
        mock_llm.provider_name = "groq"

        svc = ExtractionService(session=session, llm_provider=mock_llm)
        rec = ExtractedKnowledge(
            id=uuid.uuid4(),
            investigation_id=ctx.investigation_id,
            paper_id=uuid.uuid4(),
            execution_id=ctx.execution_id,
            paper_title="Test Paper",
            summary="Summary",
            tokens_used=120,
            model_used="openai/gpt-oss-120b",
        )
        batch = ExtractionBatchResult(
            knowledge=[rec],
            failures=[
                ExtractionFailure(
                    paper_id=uuid.uuid4(),
                    title="Failed Paper",
                    reason=FailureReason.TIMEOUT,
                    detail="timed out",
                )
            ],
            stats=ExtractionStats(total=2, successful=1, failed=1, provider="groq"),
        )
        svc.extract_for_investigation = AsyncMock(return_value=batch)  # type: ignore[method-assign]

        out = asyncio.run(svc.extract_contract(EvidenceExtractionInput(context=ctx)))
        assert isinstance(out, EvidenceExtractionOutput)
        assert out.status == StageOutcomeStatus.PARTIAL_SUCCESS
        assert out.partial_success is True
        assert len(out.items) == 1
        assert out.errors[0].retryable is True

        factory = _sqlite_session_factory()
        with factory() as db:
            inv = Investigation(
                id=uuid.uuid4(),
                title="Gap Contract Test",
                topic="RAG",
                status=InvestigationStatus.CREATED,
                paper_limit=5,
            )
            db.add(inv)
            db.flush()
            exe = Execution(
                id=uuid.uuid4(),
                investigation_id=inv.id,
                status=ExecutionStatus.RUNNING,
                trigger="manual",
            )
            db.add(exe)
            db.commit()

            gap_svc = GapDetectionService(db)
            gap_out = gap_svc.detect_gaps_contract(
                GapAnalysisInput(
                    context=ExecutionContextContract(
                        investigation_id=inv.id,
                        execution_id=exe.id,
                    )
                )
            )
            assert isinstance(gap_out, GapAnalysisOutput)
            assert gap_out.status == StageOutcomeStatus.SUCCESS

    def test_llm_provider_capabilities_and_permanent_4xx_fail_fast(self) -> None:
        groq = GroqProvider(api_key="test-key", model="openai/gpt-oss-120b")
        assert isinstance(groq.capabilities, LLMCapabilities)
        assert groq.capabilities.supports_native_json_schema is True
        assert groq.capabilities.min_structured_max_tokens >= 512

        # Verify permanent 400 APIError fails immediately (1 call, not 3 retries)
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        err = APIError("Bad request", request=req, body={"error": {"message": "bad"}})
        err.status_code = 400  # type: ignore[attr-defined]
        groq._client = MagicMock()
        groq._client.chat.completions.create = AsyncMock(side_effect=err)

        with pytest.raises(LLMAPIError):
            asyncio.run(groq.generate_structured("sys", "user", LLMUsage, max_retries=3))
        assert groq._client.chat.completions.create.await_count == 1

    def test_sufficiency_contract_and_workflow_evidence_ref_validation(self) -> None:
        ctx = _ctx()
        ref = WorkflowEvidenceRef(
            paper_id=uuid.uuid4(),
            title="GraphRAG Benchmark Paper",
            abstract_snippet="Compares indexing latency and recall.",
            source="arxiv",
            score=0.85,
            validation_status="valid",
        )
        suff_in = EvidenceSufficiencyInput(
            context=ctx,
            research_question="How does GraphRAG scale?",
            evidence_refs=[ref],
            queries_executed=["graph rag scalability"],
            refinement_iteration=1,
            max_refinements=2,
        )
        suff_out = EvidenceSufficiencyOutput(
            sufficiency_status=EvidenceSufficiencyStatus.INSUFFICIENT_BUT_REFINABLE,
            sufficient_for_synthesis=False,
            covered_questions=["Indexing overhead"],
            uncovered_questions=["Query tail latency"],
            missing_aspects=["p99 query latency"],
            coverage_ratio=0.5,
            provider_diversity_count=1,
            usable_paper_count=1,
            should_refine=True,
            rationale="Missing tail latency measurements.",
        )
        assert EvidenceSufficiencyOutput.model_validate_json(suff_out.model_dump_json()) == suff_out
        assert suff_in.evidence_refs[0].paper_id == ref.paper_id

        # SynthesisInput rejects both evidence_items and evidence_refs empty
        with pytest.raises(ValidationError):
            SynthesisInput(context=ctx, research_question="Valid research question?")

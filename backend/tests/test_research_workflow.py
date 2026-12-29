"""Comprehensive Phase 2B tests for bounded LangGraph workflow, agents, routing, and PG ownership."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from arq import Retry
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.v1 import v1_router
from app.config import get_settings
from app.core.llm.base import BaseLLMProvider, LLMCapabilities, LLMUsage
from app.core.llm.exceptions import LLMParsingError, LLMRateLimitError, LLMTimeoutError
from app.core.retrieval.base import BaseRetrievalProvider, ProviderMetadata, RetrievalResult
from app.core.retrieval.paper import Paper
from app.database.dependencies import get_db
from app.modules.artifact.domain.models import ArtifactStatus, ArtifactType
from app.modules.artifact.service.service import ArtifactService
from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.execution.exceptions import StaleOwnershipError
from app.modules.execution.schemas.response import ExecutionOutcome
from app.modules.execution.service.service import ExecutionService
from app.modules.paper.domain.models import InvestigationPaper
from app.modules.paper.domain.models import Paper as DBPaper
from app.modules.research.agents import (
    EvidenceSufficiencyAgent,
    QueryRefinementAgent,
    ResearchPlanningAgent,
    ResearchSynthesisAgent,
    StructuredLLMRunner,
)
from app.modules.research.validation.citation_verifier import CitationVerifier
from app.modules.research.workflow import (
    AgenticWorkflowExecutor,
    SourceDiscoveryProviderError,
    WorkflowStateSnapshot,
    WorkflowTerminalOutcome,
    build_default_workflow_dependencies,
    build_initial_state,
    route_after_refinement,
    route_after_sufficiency,
)
from app.modules.retrieval.service.service import RetrievalService
from app.modules.validation.domain.validated_paper import ValidatedPaper, ValidationStatus
from app.modules.validation.schemas.response import ValidationResultResponse, ValidationSummary
from app.modules.validation.service.service import ValidationService
from app.workers.retrieval_job import retrieval_job
from tests.test_execution_ownership_and_recovery import _seed, _sqlite_session_factory


class _ScriptedLLMProvider(BaseLLMProvider):
    """Deterministic fake BaseLLMProvider returning scripted responses/exceptions per call."""

    def __init__(self, responses: list[BaseModel | dict[str, Any] | Exception]) -> None:
        self._queue: deque[BaseModel | dict[str, Any] | Exception] = deque(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def capabilities(self) -> LLMCapabilities:
        return LLMCapabilities(
            supports_native_json_schema=True,
            supports_json_mode=True,
            min_structured_max_tokens=512,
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
        self.calls.append(
            {
                "response_model": response_model.__name__,
                "max_retries": max_retries,
                "max_tokens": max_tokens,
                "user_prompt": user_prompt,
            }
        )
        if not self._queue:
            raise AssertionError(f"Unexpected extra LLM call for {response_model.__name__}")
        item = self._queue.popleft()
        if isinstance(item, Exception):
            raise item
        validated = (
            item if isinstance(item, response_model) else response_model.model_validate(item)
        )
        usage = LLMUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60, model="fake-llm")
        return validated, usage

    async def generate_stream(  # type: ignore[override]
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        if False:
            yield ""


class _FakeRetrievalProvider(BaseRetrievalProvider):
    """Deterministic fake retrieval provider keyed by query sequence."""

    def __init__(self, results_by_query: dict[str, list[Paper]], name: str = "arxiv") -> None:
        self._name = name
        self._results = results_by_query
        self.queries_seen: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(name=self._name, display_name=self._name.title(), confidence=0.8)

    async def health_check(self) -> bool:
        return True

    async def search(self, query: str, limit: int) -> RetrievalResult:
        self.queries_seen.append(query)
        papers = list(self._results.get(query, []))[:limit]
        return RetrievalResult(
            provider_name=self._name,
            papers=papers,
            papers_returned=len(papers),
            response_time_ms=5.0,
            success=True,
        )

    async def aclose(self) -> None:
        return None


def _paper(title: str, doi_suffix: str, *, source: str = "arxiv", score: float = 0.9) -> Paper:
    return Paper(
        title=title,
        abstract=f"Abstract covering {title} with empirical benchmarks and ablation studies.",
        authors=["Alice Researcher", "Bob Scientist"],
        venue="NeurIPS",
        year=2025,
        citation_count=42,
        doi=f"10.1000/{doi_suffix}",
        url=f"https://example.org/{doi_suffix}",
        source=source,
        score=score,
    )


def _session_scope_for(factory):
    @contextmanager
    def _scope():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    return _scope


def _plan_payload(*queries: str) -> dict[str, Any]:
    return {
        "objective": "Synthesize empirical scaling trade-offs in GraphRAG systems.",
        "scope": "Peer-reviewed and arXiv papers 2023-2026.",
        "key_questions": ["How does graph construction scale?", "What is query latency?"],
        "search_concepts": ["graph rag", "hierarchical summarization"],
        "sub_queries": [
            {
                "query": q,
                "rationale": f"Retrieve evidence on {q}",
                "target_providers": ["arxiv", "semantic_scholar"],
            }
            for q in queries
        ],
        "inclusion_criteria": ["Includes quantitative evaluation"],
        "expected_evidence_types": ["benchmark", "ablation"],
        "confidence": 0.9,
    }


def _suff_payload(
    status: str,
    *,
    missing: list[str] | None = None,
    coverage: float = 0.85,
) -> dict[str, Any]:
    return {
        "sufficiency_status": status,
        "covered_questions": ["How does graph construction scale?"]
        if status == "sufficient"
        else [],
        "uncovered_questions": [] if status == "sufficient" else ["What is query latency?"],
        "missing_aspects": missing or ([] if status == "sufficient" else ["query tail latency"]),
        "coverage_ratio": coverage,
        "rationale": f"Assessment outcome: {status}",
        "confidence": 0.85,
    }


def _synthesis_payload_for_first_paper(state_paper_ids: list[str] | None = None) -> dict[str, Any]:
    pid = (state_paper_ids or [str(uuid.uuid4())])[0]
    return {
        "executive_summary": "Empirical evaluations show hierarchical graph indexes reduce query tokens.",
        "claims": [
            {
                "claim_id": "c1",
                "statement": "Hierarchical community summaries lower query token cost.",
                "evidence": [{"paper_id": pid, "section": "results"}],
                "confidence": 0.9,
            }
        ],
        "supported_findings": ["Token reduction across multi-hop queries"],
        "contradictory_findings": ["Indexing cost increases on dense corpora"],
        "limitations": ["Few datasets exceed 1M nodes"],
        "unresolved_gaps": ["Streaming graph updates"],
        "unresolved_questions": ["Streaming graph updates"],
        "insufficient_evidence_areas": ["Production SLA latency distributions"],
        "confidence": 0.88,
    }


class TestStateAndRouting:
    def test_state_snapshot_rejects_bad_inputs_and_serializes_compactly(self) -> None:
        inv_id = uuid.uuid4()
        exe_id = uuid.uuid4()
        state = build_initial_state(
            investigation_id=inv_id,
            execution_id=exe_id,
            research_question="How does GraphRAG scale?",
            paper_limit=5,
            max_total_papers=15,
            max_refinements=2,
        )
        encoded = json.dumps(state)
        reloaded = json.loads(encoded)
        assert reloaded["investigation_id"] == str(inv_id)
        assert reloaded["max_refinements"] == 2

        with pytest.raises(ValidationError):
            WorkflowStateSnapshot(investigation_id=inv_id, research_question="no")

        with pytest.raises(ValidationError):
            build_initial_state(
                investigation_id=inv_id,
                research_question="Valid research topic",
                max_refinements=99,
            )

    def test_routing_rules_and_invalid_state_safety(self) -> None:
        inv_id = uuid.uuid4()
        state = build_initial_state(investigation_id=inv_id, research_question="GraphRAG scaling")

        # Missing sufficiency raises explicitly
        with pytest.raises(ValueError, match="Missing sufficiency"):
            route_after_sufficiency(state)

        # Empty persisted paper_ids blocks synthesis even if status=='sufficient'
        state["sufficiency"] = {
            "sufficiency_status": "sufficient",
            "sufficient_for_synthesis": True,
            "usable_paper_count": 0,
            "rationale": "Claimed sufficient with empty evidence",
        }
        assert route_after_sufficiency(state) == "persist_artifacts"

        # Valid sufficient + papers routes to synthesis
        state["paper_ids"] = [str(uuid.uuid4())]
        state["sufficiency"]["usable_paper_count"] = 1
        assert route_after_sufficiency(state) == "synthesize_research"

        # Insufficient but refinable below cap routes to refine_queries
        state["sufficiency"]["sufficiency_status"] = "insufficient_but_refinable"
        state["refinement_iteration"] = 1
        state["max_refinements"] = 2
        assert route_after_sufficiency(state) == "refine_queries"

        # At max_refinements routes to persist_artifacts (cannot loop!)
        state["refinement_iteration"] = 2
        assert route_after_sufficiency(state) == "persist_artifacts"

        # Refinement without novel pending queries terminates cleanly
        state["pending_queries"] = []
        assert route_after_refinement(state) == "persist_artifacts"
        state["pending_queries"] = ["novel query"]
        assert route_after_refinement(state) == "discover_literature"


class TestAgentResponsibilitiesAndGuards:
    def test_empty_usable_evidence_cannot_be_declared_sufficient(self) -> None:
        from app.contracts import EvidenceSufficiencyInput, ExecutionContextContract

        llm = _ScriptedLLMProvider(
            [
                _suff_payload("sufficient"),  # Model wrongly says sufficient on 0 papers!
            ]
        )
        agent = EvidenceSufficiencyAgent(StructuredLLMRunner(llm, max_retries=1))
        out, _ = asyncio.run(
            agent.evaluate(
                EvidenceSufficiencyInput(
                    context=ExecutionContextContract(investigation_id=uuid.uuid4()),
                    research_question="Zero paper test question",
                    evidence_refs=[],
                    queries_executed=["zero hit query"],
                    refinement_iteration=0,
                    max_refinements=2,
                )
            )
        )
        assert out.sufficiency_status.value == "insufficient_but_refinable"
        assert out.sufficient_for_synthesis is False
        assert out.should_refine is True
        assert out.deterministic_override_reason == "empty_usable_evidence_cannot_be_sufficient"

    def test_duplicate_queries_filtered_and_exhaustion_detected(self) -> None:
        from app.contracts import ExecutionContextContract, QueryGenerationInput

        llm = _ScriptedLLMProvider(
            [
                {
                    "queries": [
                        {"query": "  Graph RAG  Latency ", "focus_aspect": "latency"},
                        {"query": "graph rag latency"},
                    ],
                    "confidence": 0.7,
                }
            ]
        )
        agent = QueryRefinementAgent(StructuredLLMRunner(llm, max_retries=1))
        outcome = asyncio.run(
            agent.refine(
                QueryGenerationInput(
                    context=ExecutionContextContract(investigation_id=uuid.uuid4()),
                    topic="GraphRAG latency",
                    existing_queries=["graph rag latency"],
                    missing_aspects=["tail latency"],
                    max_queries=3,
                )
            )
        )
        assert outcome.exhausted_novel_queries is True
        assert outcome.output is None
        assert len(outcome.filtered_duplicates) == 2

    def test_structured_runner_timeout_and_retry_failures(self) -> None:
        from app.contracts import ExecutionContextContract, ResearchPlanInput

        class _SlowLLM(_ScriptedLLMProvider):
            async def generate_structured(self, *args, **kwargs):
                await asyncio.sleep(0.2)
                return await super().generate_structured(*args, **kwargs)

        slow_agent = ResearchPlanningAgent(
            StructuredLLMRunner(_SlowLLM([]), max_retries=1, timeout_seconds=0.05)
        )
        with pytest.raises(LLMTimeoutError):
            asyncio.run(
                slow_agent.plan(
                    ResearchPlanInput(
                        context=ExecutionContextContract(investigation_id=uuid.uuid4()),
                        research_question="Timeout verification topic",
                    )
                )
            )

        bad_agent = ResearchPlanningAgent(
            StructuredLLMRunner(
                _ScriptedLLMProvider([LLMParsingError("bad json")]),
                max_retries=2,
            )
        )
        with pytest.raises(LLMParsingError):
            asyncio.run(
                bad_agent.plan(
                    ResearchPlanInput(
                        context=ExecutionContextContract(investigation_id=uuid.uuid4()),
                        research_question="Malformed JSON topic",
                    )
                )
            )

    def test_citation_verifier_flags_unknown_paper_ids(self) -> None:
        from app.contracts import ExecutionContextContract, ResearchSynthesisOutput

        known_id = uuid.uuid4()
        fake_id = uuid.uuid4()
        synthesis = ResearchSynthesisOutput(
            executive_summary="Summary with mixed valid and hallucinated citations.",
            claims=[
                {
                    "claim_id": "c-valid",
                    "statement": "Valid evidence-backed claim statement.",
                    "evidence": [{"paper_id": known_id}],
                    "confidence": 0.9,
                },
                {
                    "claim_id": "c-fake",
                    "statement": "Claim referencing nonexistent paper UUID.",
                    "evidence": [{"paper_id": fake_id}],
                    "confidence": 0.8,
                },
            ],
        )
        ver = CitationVerifier().verify_synthesis(
            context=ExecutionContextContract(investigation_id=uuid.uuid4()),
            synthesis=synthesis,
            known_paper_ids=[known_id],
        )
        assert ver.total_claims == 2
        assert ver.verified_count == 1
        assert ver.unsupported_count == 1
        assert ver.verified_rate == 0.5
        assert ver.errors and ver.errors[0].code == "unsupported_citations"


class TestEndToEndPilotScenarios:
    def _seed_claimed_execution(self, factory):
        with factory() as db:
            inv, exe = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, exe.id
            ownership = ExecutionService(db).claim_execution(
                exec_id, owner_token="pilot-worker", lease_ttl_seconds=120.0
            )
            assert ownership is not None
            return inv_id, exec_id, ownership

    def test_scenario_1_direct_success_persists_all_artifacts(self) -> None:
        factory = _sqlite_session_factory()
        inv_id, exec_id, ownership = self._seed_claimed_execution(factory)
        paper1 = _paper("GraphRAG Scaling Paper", "s1")

        # Synthesis step dynamically inspects persisted paper_id via custom provider subclass
        scope_fn = _session_scope_for(factory)
        provider = _FakeRetrievalProvider({"graph rag scaling": [paper1]})
        retrieval_svc = RetrievalService(providers=[provider])

        class _DynamicSynthLLM(_ScriptedLLMProvider):
            async def generate_structured(self, system_prompt, user_prompt, response_model, **kw):
                if response_model.__name__ == "_RawSynthesisPayload":
                    with scope_fn() as db:
                        arts = ArtifactService(db).list_artifacts(inv_id)
                        # ResearchSynthesisAgent receives paper_ids directly in user_prompt!
                        assert str(user_prompt)
                        assert arts == []  # Artifacts persisted AFTER validation in persist node!
                    # Extract exact paper UUID from user_prompt
                    import re

                    match = re.search(
                        r'"paper_id":\s*"([0-9a-f-]{36})"',
                        user_prompt,
                    )
                    assert match is not None
                    self._queue.appendleft(_synthesis_payload_for_first_paper([match.group(1)]))
                return await super().generate_structured(
                    system_prompt, user_prompt, response_model, **kw
                )

        llm = _DynamicSynthLLM(
            [
                _plan_payload("graph rag scaling"),
                _suff_payload("sufficient"),
            ]
        )
        deps = build_default_workflow_dependencies(
            llm_provider=llm,
            retrieval_service=retrieval_svc,
            session_factory=scope_fn,
            ownership=ownership,
        )
        result = asyncio.run(
            AgenticWorkflowExecutor(deps).run(
                investigation_id=inv_id,
                research_question="How does GraphRAG scale on large corpora?",
                execution_id=exec_id,
                ownership_version=ownership.ownership_version,
                owner_token=ownership.owner_token,
                attempt_number=ownership.attempt_number,
                max_refinements=2,
            )
        )

        assert result.terminal_outcome == WorkflowTerminalOutcome.SUCCEEDED
        assert result.state["refinement_iteration"] == 0
        assert provider.queries_seen == ["graph rag scaling"]
        assert result.token_usage.model_calls == 3
        assert result.token_usage.total_tokens == 180
        assert {
            "research_plan",
            "paper_collection",
            "validated_collection",
            "sufficiency_assessment",
            "citation_verification",
            "final_report",
        }.issubset(result.persisted_artifact_ids.keys())

        with factory() as db:
            arts = ArtifactService(db).list_artifacts(inv_id)
            by_key = {(a.artifact_type, a.subtype): a for a in arts}
            report = by_key[(ArtifactType.FINAL_REPORT, "agentic_synthesis")]
            assert report.status == ArtifactStatus.READY
            assert report.payload["validated"] is True
            assert report.payload["insufficient_evidence"] is False

    def test_scenario_2_refinement_loop_routes_back_to_discovery_and_succeeds(self) -> None:
        factory = _sqlite_session_factory()
        inv_id, exec_id, ownership = self._seed_claimed_execution(factory)
        paper_a = _paper("Initial Indexing Paper", "p-init", source="arxiv")
        paper_b = _paper("Query Tail Latency Study", "p-lat", source="semantic_scholar")

        retrieval_svc = RetrievalService(
            providers=[
                _FakeRetrievalProvider(
                    {
                        "graph indexing baseline": [paper_a],
                        "graph rag tail latency benchmark": [paper_b],
                    }
                )
            ]
        )

        class _RefinementSynthLLM(_ScriptedLLMProvider):
            async def generate_structured(self, system_prompt, user_prompt, response_model, **kw):
                if response_model.__name__ == "_RawSynthesisPayload":
                    import re

                    ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                    assert len(ids) == 2
                    self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
                return await super().generate_structured(
                    system_prompt, user_prompt, response_model, **kw
                )

        llm = _RefinementSynthLLM(
            [
                _plan_payload("graph indexing baseline"),
                _suff_payload(
                    "insufficient_but_refinable", missing=["tail latency benchmark"], coverage=0.4
                ),
                {
                    "queries": [
                        {"query": "graph rag tail latency benchmark", "focus_aspect": "latency"}
                    ],
                    "confidence": 0.85,
                },
                _suff_payload("sufficient", coverage=0.95),
            ]
        )
        deps = build_default_workflow_dependencies(
            llm_provider=llm,
            retrieval_service=retrieval_svc,
            session_factory=_session_scope_for(factory),
            ownership=ownership,
        )
        result = asyncio.run(
            AgenticWorkflowExecutor(deps).run(
                investigation_id=inv_id,
                research_question="Indexing and latency trade-offs in GraphRAG",
                execution_id=exec_id,
                ownership_version=ownership.ownership_version,
                owner_token=ownership.owner_token,
                max_refinements=2,
            )
        )
        assert result.terminal_outcome == WorkflowTerminalOutcome.SUCCEEDED
        assert result.state["refinement_iteration"] == 1
        assert result.state["executed_queries"] == [
            "graph indexing baseline",
            "graph rag tail latency benchmark",
        ]
        assert len(result.state["paper_ids"]) == 2

    def test_scenario_3_exhausted_refinement_produces_explicit_insufficient_outcome(self) -> None:
        factory = _sqlite_session_factory()
        inv_id, exec_id, ownership = self._seed_claimed_execution(factory)
        paper_a = _paper("Sparse Preliminary Paper", "sparse-1")
        retrieval_svc = RetrievalService(
            providers=[
                _FakeRetrievalProvider(
                    {
                        "initial narrow query": [paper_a],
                        "refined follow up query": [],
                    }
                )
            ]
        )
        llm = _ScriptedLLMProvider(
            [
                _plan_payload("initial narrow query"),
                _suff_payload("insufficient_but_refinable", coverage=0.2),
                {"queries": [{"query": "refined follow up query"}]},
                # LLM tries to continue refining even at refinement_iteration == max_refinements (1)!
                _suff_payload("insufficient_but_refinable", coverage=0.2),
            ]
        )
        deps = build_default_workflow_dependencies(
            llm_provider=llm,
            retrieval_service=retrieval_svc,
            session_factory=_session_scope_for(factory),
            ownership=ownership,
        )
        result = asyncio.run(
            AgenticWorkflowExecutor(deps).run(
                investigation_id=inv_id,
                research_question="Hard limit termination check",
                execution_id=exec_id,
                ownership_version=ownership.ownership_version,
                owner_token=ownership.owner_token,
                max_refinements=1,
            )
        )
        assert result.terminal_outcome == WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE
        assert result.state["refinement_iteration"] == 1
        assert result.state["synthesis"] is None
        with factory() as db:
            arts = ArtifactService(db).list_artifacts(inv_id)
            report = next(a for a in arts if a.artifact_type == ArtifactType.FINAL_REPORT)
            assert report.status == ArtifactStatus.READY
            assert report.payload["insufficient_evidence"] is True
            assert report.payload["synthesis"] is None

    def test_scenario_4_and_worker_mode_selection_and_invalid_output(self, monkeypatch) -> None:
        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, exe = _seed(
                setup_db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "bad json test", "paper_limit": 5},
            )
            inv_id, exec_id = inv.id, exe.id

        scope_fn = _session_scope_for(factory)
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)

        settings_agentic = get_settings().model_copy(
            update={
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "AGENTIC_STRUCTURED_OUTPUT_RETRIES": 2,
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 30.0,
                "WORKER_LEASE_TTL_SECONDS": 120.0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_agentic)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_agentic)

        bad_llm = _ScriptedLLMProvider([LLMParsingError("truncated json")])
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: bad_llm,
        )

        asyncio.run(
            retrieval_job({"job_try": 1, "job_id": "sc4"}, exec_id, inv_id, "bad json test", 5)
        )
        with factory() as db:
            row = ExecutionService(db).get_execution(exec_id)
            assert row is not None
            assert row.status == ExecutionStatus.FAILED
            assert row.metadata.get("failure_reason") == "invalid_structured_output"
            assert ArtifactService(db).list_artifacts(inv_id) == []

        # Unsupported mode must fail clearly rather than falling back to legacy
        with factory() as setup_db2:
            inv2, exe2 = _seed(setup_db2, exec_status=ExecutionStatus.PENDING)
            inv2_id, exec2_id = inv2.id, exe2.id

        bad_mode_settings = settings_agentic.model_copy(update={"RESEARCH_WORKFLOW_MODE": "bogus"})
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: bad_mode_settings)
        asyncio.run(
            retrieval_job({"job_try": 1, "job_id": "badmode"}, exec2_id, inv2_id, "topic", 5)
        )
        with factory() as db:
            row2 = ExecutionService(db).get_execution(exec2_id)
            assert row2 is not None
            assert row2.status == ExecutionStatus.FAILED

    def test_scenario_5_ownership_lost_mid_workflow_rejects_writes(self) -> None:
        factory = _sqlite_session_factory()
        inv_id, exec_id, ownership = self._seed_claimed_execution(factory)
        paper1 = _paper("Contested Ownership Paper", "own-1")

        scope_fn = _session_scope_for(factory)
        retrieval_svc = RetrievalService(providers=[_FakeRetrievalProvider({"q1": [paper1]})])

        # Reclaim ownership with another worker right during LLM planning!
        class _BumpOwnerDuringPlanLLM(_ScriptedLLMProvider):
            async def generate_structured(self, system_prompt, user_prompt, response_model, **kw):
                with scope_fn() as steal_db:
                    reclaimed = ExecutionService(steal_db).claim_execution(
                        exec_id,
                        owner_token="new-owner",
                        lease_ttl_seconds=120.0,
                        now=datetime.now(UTC) + timedelta(seconds=300),
                    )
                    assert reclaimed is not None
                return await super().generate_structured(
                    system_prompt, user_prompt, response_model, **kw
                )

        deps = build_default_workflow_dependencies(
            llm_provider=_BumpOwnerDuringPlanLLM([_plan_payload("q1")]),
            retrieval_service=retrieval_svc,
            session_factory=scope_fn,
            ownership=ownership,
        )

        # discover_literature persists papers via PaperService(ownership=...) which raises StaleOwnershipError
        with pytest.raises(StaleOwnershipError):
            asyncio.run(
                AgenticWorkflowExecutor(deps).run(
                    investigation_id=inv_id,
                    research_question="Fencing under mid-workflow preemption",
                    execution_id=exec_id,
                    ownership_version=ownership.ownership_version,
                    owner_token=ownership.owner_token,
                )
            )
        with factory() as db:
            assert ArtifactService(db).list_artifacts(inv_id) == []

    def test_scenario_6_citation_hallucination_blocks_validated_report(self) -> None:
        factory = _sqlite_session_factory()
        inv_id, exec_id, ownership = self._seed_claimed_execution(factory)
        paper1 = _paper("Real Grounding Paper", "real-1")
        retrieval_svc = RetrievalService(
            providers=[_FakeRetrievalProvider({"real query": [paper1]})]
        )

        hallucinated_id = str(uuid.uuid4())
        llm = _ScriptedLLMProvider(
            [
                _plan_payload("real query"),
                _suff_payload("sufficient"),
                _synthesis_payload_for_first_paper([hallucinated_id]),
            ]
        )
        deps = build_default_workflow_dependencies(
            llm_provider=llm,
            retrieval_service=retrieval_svc,
            session_factory=_session_scope_for(factory),
            ownership=ownership,
        )
        result = asyncio.run(
            AgenticWorkflowExecutor(deps).run(
                investigation_id=inv_id,
                research_question="Hallucinated citation defense",
                execution_id=exec_id,
                ownership_version=ownership.ownership_version,
                owner_token=ownership.owner_token,
            )
        )
        assert result.terminal_outcome == WorkflowTerminalOutcome.VALIDATION_FAILED
        assert result.failure_reason == "citation_validation_failed"
        assert "final_report" not in result.persisted_artifact_ids

        with factory() as db:
            arts = ArtifactService(db).list_artifacts(inv_id)
            assert not any(a.artifact_type == ArtifactType.FINAL_REPORT for a in arts)
            cit_art = next(a for a in arts if a.subtype == "citation_verification")
            assert cit_art.status == ArtifactStatus.FAILED
            assert cit_art.payload["validated"] is False

    def test_agentic_transient_rate_limit_triggers_worker_deferred_retry(self, monkeypatch) -> None:
        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, exe = _seed(
                setup_db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "rate limit retry", "paper_limit": 5},
            )
            inv_id, exec_id = inv.id, exe.id

        scope_fn = _session_scope_for(factory)
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)

        settings_agentic = get_settings().model_copy(
            update={
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 30.0,
                "WORKER_LEASE_TTL_SECONDS": 120.0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_agentic)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_agentic)
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _ScriptedLLMProvider([LLMRateLimitError("429 from Groq")]),
        )

        with pytest.raises(Retry):
            asyncio.run(
                retrieval_job(
                    {"job_try": 1, "job_id": "rl-1"},
                    exec_id,
                    inv_id,
                    "rate limit retry",
                    5,
                )
            )
        with factory() as check_db:
            row = ExecutionService(check_db).get_execution(exec_id)
            assert row is not None
            assert row.status == ExecutionStatus.RUNNING
            assert row.owner_token is None
            assert row.retry_after is not None
            assert (
                ExecutionService(check_db).claim_execution(
                    exec_id, owner_token="early-dup", lease_ttl_seconds=60.0
                )
                is None
            )

    def test_zero_evidence_routing_distinguishes_all_five_conditions(self, monkeypatch) -> None:
        class _FailingProvider(BaseRetrievalProvider):
            @property
            def name(self) -> str:
                return "failing_provider"

            @property
            def metadata(self) -> ProviderMetadata:
                return ProviderMetadata(
                    name="failing_provider", display_name="Fail", confidence=0.5
                )

            async def health_check(self) -> bool:
                return False

            async def search(self, query: str, limit: int) -> RetrievalResult:
                return RetrievalResult(
                    provider_name="failing_provider",
                    papers=[],
                    papers_returned=0,
                    error="upstream 503",
                    success=False,
                )

            async def aclose(self) -> None:
                return None

        factory = _sqlite_session_factory()
        scope_fn = _session_scope_for(factory)

        # Case 1: Genuine zero search results -> INSUFFICIENT_EVIDENCE (not provider failure)
        inv1, exe1, own1 = self._seed_claimed_execution(factory)
        deps_empty = build_default_workflow_dependencies(
            llm_provider=_ScriptedLLMProvider([_plan_payload("empty q")]),
            retrieval_service=RetrievalService(providers=[_FakeRetrievalProvider({"empty q": []})]),
            session_factory=scope_fn,
            ownership=own1,
        )
        res_empty = asyncio.run(
            AgenticWorkflowExecutor(deps_empty).run(
                investigation_id=inv1,
                research_question="Genuine zero result query",
                execution_id=exe1,
                ownership_version=own1.ownership_version,
                owner_token=own1.owner_token,
                max_refinements=0,
            )
        )
        assert res_empty.terminal_outcome == WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE
        assert res_empty.state["synthesis"] is None

        # Case 2: Total search-provider outage -> raises SourceDiscoveryProviderError
        # and via retrieval_job triggers deferred Retry(defer=...) + retry_scheduled outcome
        with factory() as db2:
            inv2_row, exe2_row = _seed(db2, exec_status=ExecutionStatus.PENDING)
            inv2_id, exe2_id = inv2_row.id, exe2_row.id

        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)
        settings_agentic = get_settings().model_copy(
            update={
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 30.0,
                "WORKER_LEASE_TTL_SECONDS": 120.0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_agentic)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_agentic)
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _ScriptedLLMProvider([_plan_payload("outage q")]),
        )
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FailingProvider()]),
        )

        # Direct executor raises SourceDiscoveryProviderError
        inv2d, exe2d, own2d = self._seed_claimed_execution(factory)
        deps_outage = build_default_workflow_dependencies(
            llm_provider=_ScriptedLLMProvider([_plan_payload("outage q")]),
            retrieval_service=RetrievalService(providers=[_FailingProvider()]),
            session_factory=scope_fn,
            ownership=own2d,
        )
        with pytest.raises(SourceDiscoveryProviderError):
            asyncio.run(
                AgenticWorkflowExecutor(deps_outage).run(
                    investigation_id=inv2d,
                    research_question="Provider outage test",
                    execution_id=exe2d,
                    ownership_version=own2d.ownership_version,
                    owner_token=own2d.owner_token,
                    max_refinements=0,
                )
            )

        # Worker path schedules Retry(defer=...) instead of COMPLETED insufficient_evidence
        with pytest.raises(Retry):
            asyncio.run(
                retrieval_job({"job_try": 1, "job_id": "outage-1"}, exe2_id, inv2_id, "outage q", 5)
            )
        with factory() as check_db:
            r2 = ExecutionService(check_db).get_execution(exe2_id)
            assert r2 is not None
            assert r2.status == ExecutionStatus.RUNNING
            assert r2.outcome == ExecutionOutcome.RETRY_SCHEDULED
            assert r2.retry_after is not None

        # Case 3: Papers retrieved, ALL marked INVALID after validation (0 usable)
        inv3, exe3, own3 = self._seed_claimed_execution(factory)
        future_invalid_paper = Paper(
            title="",
            abstract="Short",
            authors=[],
            year=2099,
            doi="bad-doi",
            url="not-a-url",
            source="arxiv",
            score=0.5,
        )
        llm_only_plan_and_suff = _ScriptedLLMProvider(
            [
                _plan_payload("invalid papers q"),
                _suff_payload("sufficient"),  # Model tries to claim sufficient; must override!
            ]
        )
        deps_invalid = build_default_workflow_dependencies(
            llm_provider=llm_only_plan_and_suff,
            retrieval_service=RetrievalService(
                providers=[_FakeRetrievalProvider({"invalid papers q": [future_invalid_paper]})]
            ),
            session_factory=scope_fn,
            ownership=own3,
        )
        res_invalid = asyncio.run(
            AgenticWorkflowExecutor(deps_invalid).run(
                investigation_id=inv3,
                research_question="Invalid papers only test",
                execution_id=exe3,
                ownership_version=own3.ownership_version,
                owner_token=own3.owner_token,
                max_refinements=0,
            )
        )
        assert res_invalid.terminal_outcome == WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE
        assert res_invalid.state["synthesis"] is None
        assert res_invalid.state["sufficiency"]["usable_paper_count"] == 0
        assert (
            res_invalid.state["sufficiency"]["deterministic_override_reason"]
            == "no_usable_papers_and_max_refinements_reached"
        )

    def test_citation_boundary_blocks_cross_investigation_unsupplied_corpus_and_duplicates(
        self,
    ) -> None:
        factory = _sqlite_session_factory()
        scope_fn = _session_scope_for(factory)

        # Seed Investigation B with P_other, and Investigation A with pre-existing P_history
        inv_a, exe_a, own_a = self._seed_claimed_execution(factory)
        inv_b, _, _ = self._seed_claimed_execution(factory)
        p_other_id = uuid.uuid4()
        p_history_id = uuid.uuid4()
        with factory() as db:
            db.add_all(
                [
                    DBPaper(id=p_other_id, title="Other Investigation Paper", doi="10.9999/other"),
                    DBPaper(
                        id=p_history_id, title="Unsupplied Corpus History Paper", doi="10.9999/hist"
                    ),
                ]
            )
            db.flush()
            db.add_all(
                [
                    InvestigationPaper(investigation_id=inv_b, paper_id=p_other_id, rank=1),
                    InvestigationPaper(investigation_id=inv_a, paper_id=p_history_id, rank=99),
                ]
            )
            db.commit()

        # 1. Duplicate valid citations [p1, p1] -> deduplicated & VERIFIED
        p1 = _paper("Valid Grounded Paper", "dup-cite-1")

        class _DupCiteLLM(_ScriptedLLMProvider):
            async def generate_structured(self, system_prompt, user_prompt, response_model, **kw):
                if response_model.__name__ == "_RawSynthesisPayload":
                    import re

                    pid = re.search(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt).group(1)
                    self._queue.appendleft(
                        {
                            "executive_summary": "Grounded summary.",
                            "claims": [
                                {
                                    "claim_id": "c-dup",
                                    "statement": "Claim with duplicate valid references.",
                                    "evidence": [{"paper_id": pid}, {"paper_id": pid}],
                                    "confidence": 0.9,
                                }
                            ],
                        }
                    )
                return await super().generate_structured(
                    system_prompt, user_prompt, response_model, **kw
                )

        deps_dup = build_default_workflow_dependencies(
            llm_provider=_DupCiteLLM([_plan_payload("q-dup"), _suff_payload("sufficient")]),
            retrieval_service=RetrievalService(providers=[_FakeRetrievalProvider({"q-dup": [p1]})]),
            session_factory=scope_fn,
            ownership=own_a,
        )
        res_dup = asyncio.run(
            AgenticWorkflowExecutor(deps_dup).run(
                investigation_id=inv_a,
                research_question="Duplicate citation normalization test",
                execution_id=exe_a,
                ownership_version=own_a.ownership_version,
                owner_token=own_a.owner_token,
            )
        )
        assert res_dup.terminal_outcome == WorkflowTerminalOutcome.SUCCEEDED
        assert len(res_dup.state["citation_verification"]["results"][0]["matched_paper_ids"]) == 1

        # 2. Citing paper belonging to Investigation B -> rejected before READY report
        inv_x, exe_x, own_x = self._seed_claimed_execution(factory)
        deps_other = build_default_workflow_dependencies(
            llm_provider=_ScriptedLLMProvider(
                [
                    _plan_payload("q-other"),
                    _suff_payload("sufficient"),
                    _synthesis_payload_for_first_paper([str(p_other_id)]),
                ]
            ),
            retrieval_service=RetrievalService(
                providers=[_FakeRetrievalProvider({"q-other": [_paper("Real Paper", "real-x")]})]
            ),
            session_factory=scope_fn,
            ownership=own_x,
        )
        res_other = asyncio.run(
            AgenticWorkflowExecutor(deps_other).run(
                investigation_id=inv_x,
                research_question="Cross-investigation citation rejection",
                execution_id=exe_x,
                ownership_version=own_x.ownership_version,
                owner_token=own_x.owner_token,
            )
        )
        assert res_other.terminal_outcome == WorkflowTerminalOutcome.VALIDATION_FAILED
        assert "final_report" not in res_other.persisted_artifact_ids

        # 3. Citing paper present in Investigation A's corpus DB (p_history_id) but ABSENT
        # from SynthesisInput -> must be rejected!
        inv_h, exe_h, own_h = self._seed_claimed_execution(factory)
        with factory() as db_h:
            db_h.add(InvestigationPaper(investigation_id=inv_h, paper_id=p_history_id, rank=1))
            db_h.commit()
        deps_hist = build_default_workflow_dependencies(
            llm_provider=_ScriptedLLMProvider(
                [
                    _plan_payload("q-hist"),
                    _suff_payload("sufficient"),
                    _synthesis_payload_for_first_paper([str(p_history_id)]),
                ]
            ),
            retrieval_service=RetrievalService(
                providers=[
                    _FakeRetrievalProvider({"q-hist": [_paper("Current Run Paper", "curr-h")]})
                ]
            ),
            session_factory=scope_fn,
            ownership=own_h,
        )
        res_hist = asyncio.run(
            AgenticWorkflowExecutor(deps_hist).run(
                investigation_id=inv_h,
                research_question="Corpus history leakage check",
                execution_id=exe_h,
                ownership_version=own_h.ownership_version,
                owner_token=own_h.owner_token,
            )
        )
        assert res_hist.terminal_outcome == WorkflowTerminalOutcome.VALIDATION_FAILED
        assert "final_report" not in res_hist.persisted_artifact_ids
        with factory() as verify_db:
            arts = ArtifactService(verify_db).list_artifacts(inv_h)
            assert not any(a.artifact_type == ArtifactType.FINAL_REPORT for a in arts)
            cit = next(a for a in arts if a.subtype == "citation_verification")
            assert cit.status == ArtifactStatus.FAILED

    def test_worker_agentic_end_to_end_via_retrieval_job_with_session_isolation(
        self, monkeypatch
    ) -> None:
        factory = _sqlite_session_factory()
        with factory() as db:
            inv, exe = _seed(
                db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "worker agentic e2e", "paper_limit": 5},
            )
            inv_id, exec_id = inv.id, exe.id

        session_track = {"open_during_llm": 0}
        original_factory = factory

        @contextmanager
        def _tracked_scope():
            session_track["open_during_llm"] += 1
            db = original_factory()
            try:
                yield db
            finally:
                db.close()
                session_track["open_during_llm"] -= 1

        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", _tracked_scope)

        settings_agentic = get_settings().model_copy(
            update={
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 30.0,
                "WORKER_LEASE_TTL_SECONDS": 120.0,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 2,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_agentic)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_agentic)

        paper1 = _paper("Worker E2E Paper 1", "we2e-1", source="arxiv")
        paper2 = _paper("Worker E2E Paper 2", "we2e-2", source="semantic_scholar")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(
                providers=[
                    _FakeRetrievalProvider(
                        {
                            "worker initial q": [paper1],
                            "worker refined q": [paper2],
                        }
                    )
                ]
            ),
        )

        class _WorkerRefinementLLM(_ScriptedLLMProvider):
            async def generate_structured(self, system_prompt, user_prompt, response_model, **kw):
                # Prove zero DB sessions are held open across async LLM calls
                assert session_track["open_during_llm"] == 0
                if response_model.__name__ == "_RawSynthesisPayload":
                    import re

                    ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                    self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
                return await super().generate_structured(
                    system_prompt, user_prompt, response_model, **kw
                )

        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _WorkerRefinementLLM(
                [
                    _plan_payload("worker initial q"),
                    _suff_payload("insufficient_but_refinable", coverage=0.4),
                    {"queries": [{"query": "worker refined q"}]},
                    _suff_payload("sufficient", coverage=0.95),
                ]
            ),
        )

        asyncio.run(
            retrieval_job(
                {"job_try": 1, "job_id": "worker-e2e"}, exec_id, inv_id, "worker agentic e2e", 5
            )
        )
        with factory() as check_db:
            row = ExecutionService(check_db).get_execution(exec_id)
            assert row is not None
            assert row.status == ExecutionStatus.COMPLETED
            assert row.outcome == ExecutionOutcome.SUCCEEDED
            assert row.workflow_mode == "agentic"
            assert row.attempt_number == 1
            assert row.metadata["refinement_iteration"] == 1
            assert row.metadata["paper_count"] == 2
            arts = ArtifactService(check_db).list_artifacts(inv_id)
            assert any(
                a.artifact_type == ArtifactType.FINAL_REPORT and a.status == ArtifactStatus.READY
                for a in arts
            )


class TestExecutionOutcomeAPISemantics:
    def test_api_distinguishes_all_execution_and_research_outcomes(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime.now(UTC)

        with factory() as db:
            inv, _ = _seed(db, exec_status=ExecutionStatus.COMPLETED)
            inv_id = inv.id
            cases: list[
                tuple[
                    ExecutionStatus,
                    datetime | None,
                    dict[str, Any],
                    ExecutionOutcome,
                    str | None,
                    str,
                ]
            ] = [
                (
                    ExecutionStatus.PENDING,
                    None,
                    {"workflow_mode": "agentic"},
                    ExecutionOutcome.PENDING,
                    None,
                    "agentic",
                ),
                (
                    ExecutionStatus.RUNNING,
                    None,
                    {"workflow_mode": "agentic"},
                    ExecutionOutcome.RUNNING,
                    None,
                    "agentic",
                ),
                (
                    ExecutionStatus.RUNNING,
                    now + timedelta(seconds=15),
                    {"workflow_mode": "agentic"},
                    ExecutionOutcome.RETRY_SCHEDULED,
                    None,
                    "agentic",
                ),
                (
                    ExecutionStatus.COMPLETED,
                    None,
                    {"workflow_mode": "agentic", "terminal_outcome": "succeeded"},
                    ExecutionOutcome.SUCCEEDED,
                    None,
                    "agentic",
                ),
                (
                    ExecutionStatus.COMPLETED,
                    None,
                    {
                        "workflow_mode": "agentic",
                        "terminal_outcome": "insufficient_evidence",
                        "insufficient_evidence": True,
                    },
                    ExecutionOutcome.INSUFFICIENT_EVIDENCE,
                    None,
                    "agentic",
                ),
                (
                    ExecutionStatus.FAILED,
                    None,
                    {
                        "workflow_mode": "agentic",
                        "failure_reason": "citation_validation_failed",
                        "error": "Unknown citation paper_id",
                    },
                    ExecutionOutcome.CITATION_VALIDATION_FAILED,
                    "citation_validation_failed",
                    "agentic",
                ),
                (
                    ExecutionStatus.FAILED,
                    None,
                    {
                        "workflow_mode": "agentic",
                        "failure_reason": "invalid_structured_output",
                        "error": "LLMParsingError",
                    },
                    ExecutionOutcome.STRUCTURED_OUTPUT_FAILED,
                    "invalid_structured_output",
                    "agentic",
                ),
                (
                    ExecutionStatus.FAILED,
                    None,
                    {"workflow_mode": "agentic", "failure_reason": "worker_max_attempts_exhausted"},
                    ExecutionOutcome.RETRY_EXHAUSTED,
                    "worker_max_attempts_exhausted",
                    "agentic",
                ),
                (
                    ExecutionStatus.FAILED,
                    None,
                    {"workflow_mode": "agentic", "failure_reason": "enqueue_failed"},
                    ExecutionOutcome.FAILED,
                    "enqueue_failed",
                    "agentic",
                ),
                (
                    ExecutionStatus.CANCELLED,
                    None,
                    {"workflow_mode": "agentic"},
                    ExecutionOutcome.CANCELLED,
                    None,
                    "agentic",
                ),
                # Legacy executions without agentic metadata
                (
                    ExecutionStatus.PENDING,
                    None,
                    {},
                    ExecutionOutcome.PENDING,
                    None,
                    "legacy",
                ),
                (
                    ExecutionStatus.COMPLETED,
                    None,
                    {"retrieval_metrics": {"papers_unique": 4}},
                    ExecutionOutcome.SUCCEEDED,
                    None,
                    "legacy",
                ),
                (
                    ExecutionStatus.FAILED,
                    None,
                    {},
                    ExecutionOutcome.FAILED,
                    None,
                    "legacy",
                ),
                # Contradictory metadata cannot override authoritative lifecycle status
                (
                    ExecutionStatus.COMPLETED,
                    now + timedelta(seconds=30),
                    {"workflow_mode": "agentic", "failure_reason": "stale_error"},
                    ExecutionOutcome.SUCCEEDED,
                    None,
                    "agentic",
                ),
                (
                    ExecutionStatus.FAILED,
                    now + timedelta(seconds=30),
                    {"workflow_mode": "agentic", "insufficient_evidence": True},
                    ExecutionOutcome.FAILED,
                    None,
                    "agentic",
                ),
            ]
            created_ids: list[
                tuple[uuid.UUID, uuid.UUID, ExecutionStatus, ExecutionOutcome, str | None, str]
            ] = []
            for st, r_after, meta, exp_out, exp_reason, exp_mode in cases:
                if st in (ExecutionStatus.PENDING, ExecutionStatus.RUNNING):
                    active_inv, e = _seed(db, exec_status=st)
                    e.retry_after = r_after
                    e._metadata = meta
                    row_inv_id = active_inv.id
                else:
                    e = Execution(
                        id=uuid.uuid4(),
                        investigation_id=inv_id,
                        status=st,
                        trigger="manual",
                        retry_after=r_after,
                        _metadata=meta,
                    )
                    db.add(e)
                    row_inv_id = inv_id
                db.flush()
                created_ids.append((row_inv_id, e.id, st, exp_out, exp_reason, exp_mode))
            db.commit()

        app = FastAPI()
        app.include_router(v1_router, prefix="/api/v1")

        def _override_db():
            db = factory()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_db
        client = TestClient(app)

        list_cache: dict[str, dict[str, dict[str, Any]]] = {}
        for row_inv_id, eid, exp_status, exp_out, exp_reason, exp_mode in created_ids:
            inv_key = str(row_inv_id)
            if inv_key not in list_cache:
                list_resp = client.get(f"/api/v1/investigations/{row_inv_id}/executions")
                assert list_resp.status_code == 200
                list_cache[inv_key] = {item["id"]: item for item in list_resp.json()}

            detail_resp = client.get(f"/api/v1/executions/{eid}")
            assert detail_resp.status_code == 200
            data = detail_resp.json()
            assert data["status"] == exp_status.value
            assert data["outcome"] == exp_out.value
            assert data["failure_reason"] == exp_reason
            assert data["workflow_mode"] == exp_mode

            listed = list_cache[inv_key][str(eid)]
            assert listed["outcome"] == exp_out.value
            assert listed["failure_reason"] == exp_reason
            assert listed["workflow_mode"] == exp_mode


class TestValidationResultCorrespondence:
    def test_validation_service_preserves_cardinality_and_order_invariant(self) -> None:
        papers = [
            _paper("First Valid Paper", "corr-1"),
            Paper(
                title="",
                abstract="Invalid empty title paper.",
                doi="bad-doi",
                url="bad-url",
                year=2099,
                source="arxiv",
                score=0.2,
            ),
            _paper("Third Warning Paper", "corr-3"),
        ]
        result = ValidationService().validate_papers(papers)
        assert len(result.validated_papers) == len(papers)
        assert [vp["paper"]["title"] for vp in result.validated_papers] == [p.title for p in papers]
        assert result.validated_papers[0]["validation_status"] in ("valid", "warning")
        assert result.validated_papers[1]["validation_status"] == "invalid"

    def test_discover_literature_handles_reordered_and_filtered_validation_results(self) -> None:
        from app.modules.research.workflow.graph import build_research_workflow_graph
        from app.modules.research.workflow.nodes import AgenticWorkflowDependencies

        factory = _sqlite_session_factory()
        scope_fn = _session_scope_for(factory)

        paper_a = _paper("Ordered Valid Paper A", "reord-a", score=0.95)
        paper_b = _paper("Ordered Invalid Paper B", "reord-b", score=0.4)

        class _ReorderingValidationService(ValidationService):
            def validate_papers(self, papers: list[Paper]) -> ValidationResultResponse:
                assert len(papers) == 2
                # Deliberately reverse order: [Paper B (invalid), Paper A (valid)]
                reordered = [
                    ValidatedPaper(
                        paper=papers[1].model_dump(),
                        validation_status=ValidationStatus.INVALID,
                        validation_messages=["marked invalid out of order"],
                        validation_score=0,
                        validation_timestamp=datetime.now(UTC).isoformat(),
                    ).model_dump(),
                    ValidatedPaper(
                        paper=papers[0].model_dump(),
                        validation_status=ValidationStatus.VALID,
                        validation_messages=[],
                        validation_score=100,
                        validation_timestamp=datetime.now(UTC).isoformat(),
                    ).model_dump(),
                ]
                return ValidationResultResponse(
                    summary=ValidationSummary(
                        total_papers=2,
                        valid=1,
                        warning=0,
                        invalid=1,
                        duplicates=0,
                        average_score=50.0,
                        timestamp=datetime.now(UTC).isoformat(),
                    ),
                    validated_papers=reordered,
                )

        class _FilteringValidationService(ValidationService):
            def validate_papers(self, papers: list[Paper]) -> ValidationResultResponse:
                # Deliberately filter out Paper B completely (cardinality 1 < 2)
                kept = [
                    ValidatedPaper(
                        paper=papers[0].model_dump(),
                        validation_status=ValidationStatus.VALID,
                        validation_messages=[],
                        validation_score=100,
                        validation_timestamp=datetime.now(UTC).isoformat(),
                    ).model_dump()
                ]
                return ValidationResultResponse(
                    summary=ValidationSummary(
                        total_papers=2,
                        valid=1,
                        warning=0,
                        invalid=1,
                        duplicates=0,
                        average_score=50.0,
                        timestamp=datetime.now(UTC).isoformat(),
                    ),
                    validated_papers=kept,
                )

        for svc_cls, label in (
            (_ReorderingValidationService, "reordered"),
            (_FilteringValidationService, "filtered"),
        ):
            with factory() as setup_db:
                inv, exe = _seed(setup_db, exec_status=ExecutionStatus.PENDING)
                inv_id, exe_id = inv.id, exe.id
                own = ExecutionService(setup_db).claim_execution(
                    exe_id, owner_token=f"corr-{label}", lease_ttl_seconds=60.0
                )
                assert own is not None

            class _InspectSynthLLM(_ScriptedLLMProvider):
                async def generate_structured(
                    self, system_prompt, user_prompt, response_model, **kw
                ):
                    if response_model.__name__ == "_RawSynthesisPayload":
                        import re

                        ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                        assert len(ids) == 1
                        self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
                    return await super().generate_structured(
                        system_prompt, user_prompt, response_model, **kw
                    )

            runner = StructuredLLMRunner(
                _InspectSynthLLM(
                    [
                        _plan_payload("correspondence query"),
                        _suff_payload("sufficient"),
                    ]
                ),
                max_retries=1,
            )
            deps = AgenticWorkflowDependencies(
                planning_agent=ResearchPlanningAgent(runner),
                sufficiency_agent=EvidenceSufficiencyAgent(runner),
                refinement_agent=QueryRefinementAgent(runner),
                synthesis_agent=ResearchSynthesisAgent(runner),
                citation_verifier=CitationVerifier(),
                retrieval_service=RetrievalService(
                    providers=[_FakeRetrievalProvider({"correspondence query": [paper_a, paper_b]})]
                ),
                validation_service=svc_cls(),
                session_factory=scope_fn,
                ownership=own,
            )
            graph = build_research_workflow_graph(deps)
            init_state = build_initial_state(
                investigation_id=inv_id,
                execution_id=exe_id,
                research_question=f"Correspondence check ({label})",
                ownership_version=own.ownership_version,
                owner_token=own.owner_token,
            )
            final_state = asyncio.run(graph.ainvoke(init_state))
            refs = final_state["evidence_refs"]
            assert [r["title"] for r in refs] == [paper_a.title, paper_b.title]
            assert [r["validation_status"] for r in refs] == ["valid", "invalid"]
            assert final_state["sufficiency"]["usable_paper_count"] == 1
            assert final_state["terminal_outcome"] == WorkflowTerminalOutcome.SUCCEEDED.value


class TestPostgreSQLAgenticOwnershipAndCancellation:
    @pytest.fixture
    def pg_factory(self):
        pg_url = os.getenv("TEST_POSTGRES_URL")
        if not pg_url:
            pytest.skip("TEST_POSTGRES_URL not set; skipping real PostgreSQL workflow tests")
        engine = create_engine(pg_url, pool_size=8, max_overflow=4)
        factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
        try:
            yield factory
        finally:
            engine.dispose()

    def test_postgres_heartbeat_fencing_cancellation_and_duplicate_deliveries(
        self, pg_factory, monkeypatch
    ) -> None:
        with pg_factory() as setup_db:
            inv, exe = _seed(
                setup_db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "pg agentic safety", "paper_limit": 5},
            )
            inv_id, exec_id = inv.id, exe.id

        scope_fn = _session_scope_for(pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)

        settings_agentic = get_settings().model_copy(
            update={
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 0.08,
                "WORKER_LEASE_TTL_SECONDS": 5.0,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_agentic)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_agentic)

        paper = _paper("PG Verified Paper", f"pg-{uuid.uuid4().hex[:8]}")
        retrieval_svc = RetrievalService(providers=[_FakeRetrievalProvider({"pg query": [paper]})])
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: retrieval_svc,
        )

        entered_llm = threading.Event()
        release_llm = threading.Event()
        dup_claim_results: list[Any] = []

        class _SlowHeartbeatedLLM(_ScriptedLLMProvider):
            async def generate_structured(self, system_prompt, user_prompt, response_model, **kw):
                if response_model.__name__ == "_RawPlanPayload":
                    entered_llm.set()
                    while not release_llm.is_set():
                        await asyncio.sleep(0.02)
                if response_model.__name__ == "_RawSynthesisPayload":
                    import re

                    ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                    self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
                return await super().generate_structured(
                    system_prompt, user_prompt, response_model, **kw
                )

        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _SlowHeartbeatedLLM(
                [_plan_payload("pg query"), _suff_payload("sufficient")]
            ),
        )

        def _duplicate_delivery_thread() -> None:
            entered_llm.wait(timeout=5)
            # Let at least one heartbeat fire while Worker 1 holds ownership
            time.sleep(0.16)
            with pg_factory() as dup_db:
                dup_claim_results.append(
                    ExecutionService(dup_db).claim_execution(
                        exec_id, owner_token="duplicate-delivery", lease_ttl_seconds=60.0
                    )
                )
            release_llm.set()

        t_dup = threading.Thread(target=_duplicate_delivery_thread)
        t_dup.start()
        asyncio.run(
            retrieval_job({"job_try": 1, "job_id": "pg-agentic-1"}, exec_id, inv_id, "pg query", 5)
        )
        t_dup.join(timeout=10)

        assert dup_claim_results == [None]
        with pg_factory() as verify_db:
            final_row = ExecutionService(verify_db).get_execution(exec_id)
            assert final_row is not None
            assert final_row.status == ExecutionStatus.COMPLETED
            assert final_row.metadata.get("workflow_mode") == "agentic"
            assert final_row.heartbeat_at is not None

        # Now verify mid-workflow DB cancellation stops protected writes cleanly
        with pg_factory() as setup_db2:
            inv2, exe2 = _seed(setup_db2, exec_status=ExecutionStatus.PENDING)
            inv2_id, exec2_id = inv2.id, exe2.id

        class _CancelDuringPlanLLM(_ScriptedLLMProvider):
            async def generate_structured(self, system_prompt, user_prompt, response_model, **kw):
                with scope_fn() as cancel_db:
                    row = cancel_db.get(Execution, exec2_id)
                    assert row is not None
                    row.status = ExecutionStatus.CANCELLED
                    cancel_db.commit()
                return await super().generate_structured(
                    system_prompt, user_prompt, response_model, **kw
                )

        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _CancelDuringPlanLLM([_plan_payload("cancel q")]),
        )
        asyncio.run(
            retrieval_job({"job_try": 1, "job_id": "pg-cancel-1"}, exec2_id, inv2_id, "cancel q", 5)
        )
        with pg_factory() as check_db2:
            row2 = ExecutionService(check_db2).get_execution(exec2_id)
            assert row2 is not None
            assert row2.status == ExecutionStatus.CANCELLED
            assert ArtifactService(check_db2).list_artifacts(inv2_id) == []

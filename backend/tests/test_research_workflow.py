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
from pydantic import BaseModel, ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.core.llm.base import BaseLLMProvider, LLMCapabilities, LLMUsage
from app.core.llm.exceptions import LLMParsingError, LLMRateLimitError, LLMTimeoutError
from app.core.retrieval.base import BaseRetrievalProvider, ProviderMetadata, RetrievalResult
from app.core.retrieval.paper import Paper
from app.modules.artifact.domain.models import ArtifactStatus, ArtifactType
from app.modules.artifact.service.service import ArtifactService
from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.execution.exceptions import StaleOwnershipError
from app.modules.execution.service.service import ExecutionService
from app.modules.research.agents import (
    EvidenceSufficiencyAgent,
    QueryRefinementAgent,
    ResearchPlanningAgent,
    StructuredLLMRunner,
)
from app.modules.research.validation.citation_verifier import CitationVerifier
from app.modules.research.workflow import (
    AgenticWorkflowExecutor,
    WorkflowStateSnapshot,
    WorkflowTerminalOutcome,
    build_default_workflow_dependencies,
    build_initial_state,
    route_after_refinement,
    route_after_sufficiency,
)
from app.modules.retrieval.service.service import RetrievalService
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

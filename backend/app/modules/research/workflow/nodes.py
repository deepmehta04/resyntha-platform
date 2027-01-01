"""LangGraph workflow nodes composing bounded agents and deterministic services."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langgraph.types import interrupt
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.contracts import (
    ApprovalDecisionKind,
    ApprovalPaperSummary,
    ApprovalResumeDecision,
    ApprovalReviewPayload,
    CitationVerificationOutput,
    EvidenceSufficiencyInput,
    EvidenceSufficiencyOutput,
    EvidenceSufficiencyStatus,
    ExecutionContextContract,
    QueryGenerationInput,
    ResearchPlanInput,
    ResearchPlanOutput,
    ResearchSynthesisOutput,
    SynthesisInput,
    WorkflowEvidenceRef,
)
from app.core.llm.base import LLMUsage
from app.core.retrieval.paper import Paper
from app.metrics import get_metrics_service
from app.modules.artifact.domain.models import ArtifactStatus, ArtifactType
from app.modules.artifact.schemas.request import CreateArtifactRequest
from app.modules.artifact.service.service import ArtifactService
from app.modules.execution.exceptions import ExecutionCancelledError
from app.modules.execution.ownership import (
    ExecutionOwnershipContext,
    is_execution_cancelled,
)
from app.modules.paper.domain.models import InvestigationPaper
from app.modules.paper.service.service import PaperService
from app.modules.research.agents.planning import ResearchPlanningAgent
from app.modules.research.agents.refinement import QueryRefinementAgent
from app.modules.research.agents.sufficiency import EvidenceSufficiencyAgent
from app.modules.research.agents.synthesis import ResearchSynthesisAgent
from app.modules.research.validation.citation_verifier import CitationVerifier
from app.modules.research.workflow.exceptions import SourceDiscoveryProviderError
from app.modules.research.workflow.state import (
    AgenticResearchState,
    WorkflowTerminalOutcome,
    WorkflowTokenUsage,
)
from app.modules.retrieval.domain.paper import Paper as PaperDTO
from app.modules.retrieval.service.service import RetrievalService
from app.modules.validation.service.service import ValidationService
from app.observability.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AgenticWorkflowDependencies:
    """Runtime dependencies injected into workflow nodes without polluting state."""

    planning_agent: ResearchPlanningAgent
    sufficiency_agent: EvidenceSufficiencyAgent
    refinement_agent: QueryRefinementAgent
    synthesis_agent: ResearchSynthesisAgent
    citation_verifier: CitationVerifier
    retrieval_service: RetrievalService
    validation_service: ValidationService
    session_factory: Callable[[], AbstractContextManager[Session]]
    ownership: ExecutionOwnershipContext | None = None
    guard_fn: Callable[[], None] | None = None
    max_search_queries: int = 3
    include_stage_tracking: bool = True


def _context_from_state(
    state: AgenticResearchState,
    ownership: ExecutionOwnershipContext | None = None,
) -> ExecutionContextContract:
    exec_raw = state.get("execution_id")
    return ExecutionContextContract(
        investigation_id=uuid.UUID(state["investigation_id"]),
        execution_id=uuid.UUID(exec_raw) if exec_raw else None,
        ownership_version=(
            ownership.ownership_version
            if ownership is not None
            else int(state.get("ownership_version", 0))
        ),
        owner_token=ownership.owner_token if ownership is not None else state.get("owner_token"),
        attempt_number=(
            ownership.attempt_number
            if ownership is not None
            else max(1, int(state.get("attempt_number", 1)))
        ),
    )


def _accumulate_usage(
    state: AgenticResearchState,
    usage: LLMUsage | None,
    latency_seconds: float,
) -> dict[str, Any]:
    current = WorkflowTokenUsage.model_validate(state.get("token_usage") or {})
    if usage is not None:
        current.prompt_tokens += max(0, int(usage.prompt_tokens))
        current.completion_tokens += max(0, int(usage.completion_tokens))
        current.total_tokens += max(0, int(usage.total_tokens))
        current.model_calls += 1
    current.total_model_latency_seconds = round(
        current.total_model_latency_seconds + max(0.0, latency_seconds),
        3,
    )
    return current.model_dump()


def _record_node_latency(
    state: AgenticResearchState,
    node_name: str,
    start_monotonic: float,
) -> dict[str, int]:
    elapsed_sec = max(0.0, time.monotonic() - start_monotonic)
    latencies = dict(state.get("node_latencies_ms") or {})
    latencies[node_name] = int(elapsed_sec * 1000)
    get_metrics_service().workflow_node_duration_seconds.observe(elapsed_sec, node=node_name)
    return latencies


def _check_guard(deps: AgenticWorkflowDependencies, state: AgenticResearchState) -> None:
    if deps.guard_fn is not None:
        deps.guard_fn()
        return
    exec_raw = state.get("execution_id")
    if exec_raw:
        with deps.session_factory() as db:
            if is_execution_cancelled(db, uuid.UUID(exec_raw)):
                raise ExecutionCancelledError(uuid.UUID(exec_raw))


async def _acheck_guard(deps: AgenticWorkflowDependencies, state: AgenticResearchState) -> None:
    await asyncio.to_thread(_check_guard, deps, state)


def _dedup_paper_key(paper: Paper) -> str:
    if paper.doi and paper.doi.strip():
        return f"doi:{paper.doi.strip().lower()}"
    return f"title:{' '.join(paper.title.strip().lower().split())}"


def _match_validation_entry(
    paper: Paper,
    paper_id: uuid.UUID,
    validated_entries: list[dict[str, Any]],
    used_indices: set[int],
) -> dict[str, Any] | None:
    """Match a validation entry to ``(paper, paper_id)`` without assuming ordering.

    Checks stable ``paper_id`` / ``id`` first (if present on validated paper dicts),
    then DOI, then URL, then normalized title, consuming each entry at most once.
    Returns ``None`` if the validation service filtered out or omitted the paper.
    """
    pid_str = str(paper_id)
    target_doi = paper.doi.strip().lower() if paper.doi and paper.doi.strip() else None
    target_url = paper.url.strip() if paper.url and paper.url.strip() else None
    target_title = " ".join(paper.title.strip().lower().split()) if paper.title else ""

    for matcher in (
        lambda p_dict: (p_dict.get("paper_id") or p_dict.get("id")) == pid_str,
        lambda p_dict: bool(
            target_doi
            and isinstance(p_dict.get("doi"), str)
            and p_dict["doi"].strip().lower() == target_doi
        ),
        lambda p_dict: bool(
            target_url
            and isinstance(p_dict.get("url"), str)
            and p_dict["url"].strip() == target_url
        ),
        lambda p_dict: bool(
            isinstance(p_dict.get("title"), str)
            and " ".join(p_dict["title"].strip().lower().split()) == target_title
        ),
    ):
        for idx, entry in enumerate(validated_entries):
            if idx in used_indices:
                continue
            p_dict = entry.get("paper") or {}
            if isinstance(p_dict, dict) and matcher(p_dict):
                used_indices.add(idx)
                return entry
    return None


def build_nodes(deps: AgenticWorkflowDependencies) -> dict[str, Any]:
    """Create typed async node callables closing over ``deps``."""

    async def plan_research(state: AgenticResearchState) -> dict[str, Any]:
        await _acheck_guard(deps, state)
        start = time.monotonic()
        ctx = _context_from_state(state, deps.ownership)

        plan_input = ResearchPlanInput(
            context=ctx,
            research_question=state["research_question"],
            paper_limit=state["paper_limit"],
            max_refinements=state["max_refinements"],
        )
        plan_output, model_latency = await deps.planning_agent.plan(plan_input)
        queries = [sq.query for sq in plan_output.sub_queries[: deps.max_search_queries]]

        logger.info(
            "workflow_plan_completed",
            execution_id=state.get("execution_id"),
            investigation_id=state["investigation_id"],
            query_count=len(queries),
            tokens=plan_output.usage.total_tokens if plan_output.usage else 0,
        )
        return {
            "plan": plan_output.model_dump(mode="json"),
            "pending_queries": queries,
            "token_usage": _accumulate_usage(state, plan_output.usage, model_latency),
            "node_latencies_ms": _record_node_latency(state, "plan_research", start),
        }

    async def discover_literature(state: AgenticResearchState) -> dict[str, Any]:
        await _acheck_guard(deps, state)
        start = time.monotonic()
        ctx = _context_from_state(state, deps.ownership)

        pending = list(state.get("pending_queries") or [])[: deps.max_search_queries]
        executed = list(state.get("executed_queries") or [])
        executed_norm = {" ".join(q.strip().lower().split()) for q in executed}
        existing_refs = [WorkflowEvidenceRef.model_validate(r) for r in state["evidence_refs"]]
        existing_paper_ids = list(state.get("paper_ids") or [])
        known_titles_or_dois = {
            (
                f"doi:{r.doi.strip().lower()}"
                if r.doi
                else f"title:{' '.join(r.title.lower().split())}"
            )
            for r in existing_refs
        }

        remaining_slots = max(0, state["max_total_papers"] - len(existing_refs))
        collected_papers: list[Paper] = []
        provider_runs: list[dict[str, Any]] = []
        queries_attempted = 0
        total_outage_queries = 0
        any_provider_succeeded = False
        failed_provider_names: list[str] = []

        for query in pending:
            await _acheck_guard(deps, state)
            norm = " ".join(query.strip().lower().split())
            if not norm or norm in executed_norm:
                continue
            executed.append(query)
            executed_norm.add(norm)
            queries_attempted += 1

            if remaining_slots <= 0:
                break

            papers, metrics = await deps.retrieval_service.retrieve_with_metrics(
                query,
                min(state["paper_limit"], remaining_slots),
            )
            provider_runs.append({"query": query, "metrics": metrics})

            providers_info = metrics.get("providers") or {}
            if providers_info:
                query_succeeded = any(bool(info.get("success")) for info in providers_info.values())
                if query_succeeded:
                    any_provider_succeeded = True
                else:
                    total_outage_queries += 1
                    for pname, info in providers_info.items():
                        if not info.get("success") and pname not in failed_provider_names:
                            failed_provider_names.append(str(pname))

            for paper in papers:
                key = _dedup_paper_key(paper)
                if key in known_titles_or_dois:
                    continue
                known_titles_or_dois.add(key)
                collected_papers.append(paper)
                remaining_slots -= 1
                if remaining_slots <= 0:
                    break

        if (
            queries_attempted > 0
            and not any_provider_succeeded
            and total_outage_queries == queries_attempted
            and not collected_papers
        ):
            raise SourceDiscoveryProviderError(
                "All retrieval providers failed across executed search queries",
                failed_providers=failed_provider_names,
            )

        validation_summary = state.get("validation_summary")
        validated_papers = list(state.get("validated_papers") or [])

        if collected_papers:
            val_result = deps.validation_service.validate_papers(collected_papers)
            val_dumped = val_result.model_dump(mode="json")
            validated_papers.extend(val_dumped["validated_papers"])

            # Scoped DB transaction ONLY for deterministic Paper persistence under fence.
            await _acheck_guard(deps, state)

            def _persist_papers_sync() -> list[uuid.UUID]:
                with deps.session_factory() as db:
                    exec_id = ctx.execution_id
                    if exec_id and is_execution_cancelled(db, exec_id):
                        raise ExecutionCancelledError(exec_id)
                    paper_service = PaperService(db, ownership=deps.ownership)
                    dtos = [PaperDTO.model_validate(p.model_dump()) for p in collected_papers]
                    return paper_service.persist_retrieved_papers(ctx.investigation_id, dtos)

            persisted_ids = await asyncio.to_thread(_persist_papers_sync)

            used_val_indices: set[int] = set()
            val_entries = list(val_result.validated_papers)
            for paper, pid in zip(collected_papers, persisted_ids, strict=True):
                pid_str = str(pid)
                if pid_str not in existing_paper_ids:
                    existing_paper_ids.append(pid_str)
                val_entry = _match_validation_entry(paper, pid, val_entries, used_val_indices)
                # Filtered/omitted entries default to 'invalid' rather than assuming 'valid'
                validation_status = (
                    str(val_entry.get("validation_status", "invalid"))
                    if val_entry is not None
                    else "invalid"
                )
                existing_refs.append(
                    WorkflowEvidenceRef(
                        paper_id=pid,
                        title=(paper.title.strip() or "(untitled)")[:500],
                        abstract_snippet=(paper.abstract or "")[:1200],
                        year=paper.year,
                        venue=paper.venue[:255] if paper.venue else None,
                        source=(paper.source or "unknown")[:64],
                        score=max(0.0, float(paper.score)),
                        validation_status=validation_status,
                        doi=paper.doi[:255] if paper.doi else None,
                        url=paper.url[:1000] if paper.url else None,
                    )
                )

            validation_summary = val_result.summary.model_dump(mode="json")

        metrics_out = dict(state.get("retrieval_metrics") or {})
        runs = list(metrics_out.get("runs") or [])
        runs.extend(provider_runs)
        metrics_out["runs"] = runs
        metrics_out["total_unique_papers"] = len(existing_refs)

        logger.info(
            "workflow_discover_completed",
            execution_id=state.get("execution_id"),
            investigation_id=state["investigation_id"],
            refinement_iteration=state["refinement_iteration"],
            new_papers=len(collected_papers),
            total_papers=len(existing_refs),
            executed_queries=len(executed),
        )
        return {
            "pending_queries": [],
            "executed_queries": executed,
            "evidence_refs": [ref.model_dump(mode="json") for ref in existing_refs],
            "paper_ids": existing_paper_ids,
            "validation_summary": validation_summary,
            "validated_papers": validated_papers,
            "retrieval_metrics": metrics_out,
            "node_latencies_ms": _record_node_latency(state, "discover_literature", start),
        }

    async def evaluate_sufficiency(state: AgenticResearchState) -> dict[str, Any]:
        await _acheck_guard(deps, state)
        start = time.monotonic()
        ctx = _context_from_state(state, deps.ownership)

        plan_raw = state.get("plan")
        plan = ResearchPlanOutput.model_validate(plan_raw) if plan_raw else None
        refs = [WorkflowEvidenceRef.model_validate(r) for r in state["evidence_refs"]]

        suff_input = EvidenceSufficiencyInput(
            context=ctx,
            research_question=state["research_question"],
            plan_objective=plan.objective if plan else None,
            key_questions=plan.key_questions if plan else [],
            evidence_refs=refs,
            queries_executed=list(state["executed_queries"]),
            refinement_iteration=state["refinement_iteration"],
            max_refinements=state["max_refinements"],
        )
        assessment, model_latency = await deps.sufficiency_agent.evaluate(suff_input)

        terminal_outcome = state.get("terminal_outcome")
        if assessment.sufficiency_status == EvidenceSufficiencyStatus.INSUFFICIENT_AND_EXHAUSTED:
            terminal_outcome = WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE.value
        elif (
            assessment.sufficiency_status == EvidenceSufficiencyStatus.INSUFFICIENT_BUT_REFINABLE
            and state["refinement_iteration"] >= state["max_refinements"]
        ):
            terminal_outcome = WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE.value

        logger.info(
            "workflow_sufficiency_evaluated",
            execution_id=state.get("execution_id"),
            investigation_id=state["investigation_id"],
            refinement_iteration=state["refinement_iteration"],
            sufficiency_status=assessment.sufficiency_status.value,
            usable_papers=assessment.usable_paper_count,
            override_reason=assessment.deterministic_override_reason,
        )
        return {
            "sufficiency": assessment.model_dump(mode="json"),
            "terminal_outcome": terminal_outcome,
            "token_usage": _accumulate_usage(state, assessment.usage, model_latency),
            "node_latencies_ms": _record_node_latency(state, "evaluate_sufficiency", start),
        }

    async def refine_queries(state: AgenticResearchState) -> dict[str, Any]:
        await _acheck_guard(deps, state)
        start = time.monotonic()
        ctx = _context_from_state(state, deps.ownership)

        suff_raw = state.get("sufficiency") or {}
        missing_aspects = list(suff_raw.get("missing_aspects") or [])
        if not missing_aspects:
            missing_aspects = list(suff_raw.get("uncovered_questions") or [])

        outcome = await deps.refinement_agent.refine(
            QueryGenerationInput(
                context=ctx,
                topic=state["research_question"],
                existing_queries=list(state["executed_queries"]),
                missing_aspects=missing_aspects,
                max_queries=deps.max_search_queries,
            )
        )

        next_iteration = state["refinement_iteration"] + 1
        novel_queries = (
            [q.query for q in outcome.output.queries]
            if outcome.output is not None and not outcome.exhausted_novel_queries
            else []
        )
        history = list(state.get("refinement_history") or [])
        history.append(
            {
                "iteration": next_iteration,
                "proposed_queries": novel_queries,
                "filtered_duplicates": outcome.filtered_duplicates,
                "exhausted_novel_queries": outcome.exhausted_novel_queries,
            }
        )

        usage = outcome.output.usage if outcome.output is not None else None
        terminal_outcome = state.get("terminal_outcome")
        if outcome.exhausted_novel_queries or not novel_queries:
            terminal_outcome = WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE.value

        logger.info(
            "workflow_queries_refined",
            execution_id=state.get("execution_id"),
            investigation_id=state["investigation_id"],
            refinement_iteration=next_iteration,
            novel_query_count=len(novel_queries),
            duplicate_count=len(outcome.filtered_duplicates),
        )
        return {
            "refinement_iteration": next_iteration,
            "pending_queries": novel_queries,
            "refinement_history": history,
            "terminal_outcome": terminal_outcome,
            "token_usage": _accumulate_usage(state, usage, outcome.latency_seconds),
            "node_latencies_ms": _record_node_latency(state, "refine_queries", start),
        }

    async def request_approval(state: AgenticResearchState) -> dict[str, Any]:
        await _acheck_guard(deps, state)
        start = time.monotonic()
        ctx = _context_from_state(state, deps.ownership)

        plan_raw = state.get("plan")
        plan = ResearchPlanOutput.model_validate(plan_raw) if plan_raw else None
        suff_raw = state.get("sufficiency")
        suff = EvidenceSufficiencyOutput.model_validate(suff_raw) if suff_raw else None
        refs = [WorkflowEvidenceRef.model_validate(r) for r in state["evidence_refs"]]
        usable_count = sum(1 for r in refs if r.validation_status != "invalid")

        warnings: list[str] = []
        invalid_count = len(refs) - usable_count
        if invalid_count > 0:
            warnings.append(f"{invalid_count} retrieved paper(s) failed metadata validation.")
        if suff is not None:
            if suff.provider_diversity_count <= 1:
                warnings.append("Evidence comes from a single retrieval provider.")
            if suff.uncovered_questions:
                warnings.append(
                    f"Uncovered plan question(s): {', '.join(suff.uncovered_questions[:3])}"
                )
            if suff.missing_aspects:
                warnings.append(f"Missing aspects noted: {', '.join(suff.missing_aspects[:3])}")
            if suff.deterministic_override_reason:
                warnings.append(suff.deterministic_override_reason)

        papers_summary = [
            ApprovalPaperSummary(
                paper_id=r.paper_id,
                title=r.title,
                abstract_snippet=r.abstract_snippet,
                year=r.year,
                venue=r.venue,
                source=r.source,
                score=r.score,
                validation_status=r.validation_status,
                doi=r.doi,
                url=r.url,
            )
            for r in refs[:100]
        ]

        review_payload = ApprovalReviewPayload(
            execution_id=ctx.execution_id,
            investigation_id=ctx.investigation_id,
            requested_stage="synthesize_research",
            research_question=state["research_question"],
            plan_objective=plan.objective if plan else None,
            key_questions=plan.key_questions if plan else [],
            sub_queries=[sq.query for sq in plan.sub_queries] if plan else [],
            executed_queries=list(state.get("executed_queries") or []),
            paper_count=len(refs),
            usable_paper_count=usable_count,
            papers=papers_summary,
            validation_summary=state.get("validation_summary"),
            sufficiency=suff,
            refinement_history=list(state.get("refinement_history") or []),
            warnings=warnings,
            requested_at=datetime.now(UTC).isoformat(),
        )

        # Idempotent boundary: re-runs from top of node when resumed with Command(resume=...).
        raw_resume = interrupt(review_payload.model_dump(mode="json"))
        decision = ApprovalResumeDecision.model_validate(raw_resume)

        if decision.decision != ApprovalDecisionKind.APPROVED:
            logger.info(
                "workflow_approval_rejected_in_graph",
                execution_id=state.get("execution_id"),
                investigation_id=state["investigation_id"],
                approval_id=str(decision.approval_id),
            )
            return {
                "approval_decision": decision.model_dump(mode="json"),
                "terminal_outcome": WorkflowTerminalOutcome.REJECTED.value,
                "failure_reason": "human_approval_rejected",
                "error_message": decision.reason or "Rejected during human review",
                "node_latencies_ms": _record_node_latency(state, "request_approval", start),
            }

        logger.info(
            "workflow_approval_granted_in_graph",
            execution_id=state.get("execution_id"),
            investigation_id=state["investigation_id"],
            approval_id=str(decision.approval_id),
        )
        return {
            "approval_decision": decision.model_dump(mode="json"),
            "node_latencies_ms": _record_node_latency(state, "request_approval", start),
        }

    async def synthesize_research(state: AgenticResearchState) -> dict[str, Any]:
        await _acheck_guard(deps, state)
        start = time.monotonic()
        ctx = _context_from_state(state, deps.ownership)

        refs = [
            WorkflowEvidenceRef.model_validate(r)
            for r in state["evidence_refs"]
            if r.get("validation_status", "valid") != "invalid"
        ]
        if not refs:
            raise ValueError("Cannot synthesize with zero usable evidence references")

        supplied_ids = [str(ref.paper_id) for ref in refs]
        synth_out, model_latency = await deps.synthesis_agent.synthesize(
            SynthesisInput(
                context=ctx,
                research_question=state["research_question"],
                evidence_refs=refs,
            )
        )

        logger.info(
            "workflow_synthesis_completed",
            execution_id=state.get("execution_id"),
            investigation_id=state["investigation_id"],
            claim_count=len(synth_out.claims),
            tokens=synth_out.usage.total_tokens if synth_out.usage else 0,
        )
        return {
            "synthesis": synth_out.model_dump(mode="json"),
            "synthesis_evidence_ids": supplied_ids,
            "token_usage": _accumulate_usage(state, synth_out.usage, model_latency),
            "node_latencies_ms": _record_node_latency(state, "synthesize_research", start),
        }

    async def validate_citations(state: AgenticResearchState) -> dict[str, Any]:
        await _acheck_guard(deps, state)
        start = time.monotonic()
        ctx = _context_from_state(state, deps.ownership)

        synth_raw = state.get("synthesis")
        if synth_raw is None:
            raise ValueError("Missing synthesis output during citation validation")
        synthesis = ResearchSynthesisOutput.model_validate(synth_raw)

        # Restrict valid citations strictly to papers BOTH supplied to SynthesisInput
        # AND attached in DB to the current investigation (prevents cross-investigation
        # leaks and prevents citing un-supplied corpus history).
        supplied_ids = {uuid.UUID(pid) for pid in (state.get("synthesis_evidence_ids") or [])}

        def _load_investigation_paper_ids_sync() -> set[uuid.UUID]:
            with deps.session_factory() as db:
                return set(
                    db.scalars(
                        select(InvestigationPaper.paper_id).where(
                            InvestigationPaper.investigation_id == ctx.investigation_id
                        )
                    ).all()
                )

        db_investigation_ids = await asyncio.to_thread(_load_investigation_paper_ids_sync)
        known_ids = [pid for pid in supplied_ids if pid in db_investigation_ids]

        ver_out = deps.citation_verifier.verify_synthesis(
            context=ctx,
            synthesis=synthesis,
            known_paper_ids=known_ids,
        )

        if ver_out.unsupported_count > 0:
            terminal_outcome = WorkflowTerminalOutcome.VALIDATION_FAILED.value
            failure_reason = "citation_validation_failed"
            error_message = (
                f"Citation verification rejected {ver_out.unsupported_count} "
                "claim(s) referencing unknown paper identifiers"
            )
        else:
            terminal_outcome = WorkflowTerminalOutcome.SUCCEEDED.value
            failure_reason = None
            error_message = None

        logger.info(
            "workflow_citations_validated",
            execution_id=state.get("execution_id"),
            investigation_id=state["investigation_id"],
            total_claims=ver_out.total_claims,
            verified_count=ver_out.verified_count,
            unsupported_count=ver_out.unsupported_count,
            verified_rate=ver_out.verified_rate,
        )
        return {
            "citation_verification": ver_out.model_dump(mode="json"),
            "terminal_outcome": terminal_outcome,
            "failure_reason": failure_reason,
            "error_message": error_message,
            "node_latencies_ms": _record_node_latency(state, "validate_citations", start),
        }

    async def persist_artifacts(state: AgenticResearchState) -> dict[str, Any]:
        await _acheck_guard(deps, state)
        start = time.monotonic()
        ctx = _context_from_state(state, deps.ownership)
        now_iso = datetime.now(UTC).isoformat()
        persisted_ids = dict(state.get("persisted_artifact_ids") or {})

        outcome_str = state.get("terminal_outcome")
        if outcome_str is None:
            if state.get("citation_verification"):
                ver = CitationVerificationOutput.model_validate(state["citation_verification"])
                outcome_str = (
                    WorkflowTerminalOutcome.VALIDATION_FAILED.value
                    if ver.unsupported_count > 0
                    else WorkflowTerminalOutcome.SUCCEEDED.value
                )
            else:
                outcome_str = WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE.value

        def _persist_artifacts_sync() -> dict[str, str]:
            local_ids = dict(persisted_ids)
            with deps.session_factory() as db:
                if ctx.execution_id and is_execution_cancelled(db, ctx.execution_id):
                    raise ExecutionCancelledError(ctx.execution_id)

                artifact_svc = ArtifactService(db, ownership=deps.ownership)

                if state.get("plan") is not None:
                    plan_art = artifact_svc.create_artifact(
                        investigation_id=ctx.investigation_id,
                        request=CreateArtifactRequest(
                            artifact_type=ArtifactType.EXECUTION_PLAN,
                            subtype="research_plan",
                            execution_id=ctx.execution_id,
                            payload={
                                "workflow_mode": "agentic",
                                "plan": state["plan"],
                                "executed_queries": state["executed_queries"],
                                "refinement_history": state["refinement_history"],
                                "generated_at": now_iso,
                            },
                        ),
                        status=ArtifactStatus.READY,
                    )
                    local_ids["research_plan"] = str(plan_art.id)

                if state.get("paper_ids"):
                    paper_art = artifact_svc.create_artifact(
                        investigation_id=ctx.investigation_id,
                        request=CreateArtifactRequest(
                            artifact_type=ArtifactType.PAPER_COLLECTION,
                            subtype="default",
                            execution_id=ctx.execution_id,
                            payload={
                                "paper_count": len(state["paper_ids"]),
                                "paper_ids": state["paper_ids"],
                                "queries_executed": state["executed_queries"],
                                "generated_at": now_iso,
                            },
                        ),
                        status=ArtifactStatus.READY,
                    )
                    local_ids["paper_collection"] = str(paper_art.id)

                if state.get("validation_summary") is not None:
                    val_art = artifact_svc.create_artifact(
                        investigation_id=ctx.investigation_id,
                        request=CreateArtifactRequest(
                            artifact_type=ArtifactType.VALIDATED_COLLECTION,
                            subtype="default",
                            execution_id=ctx.execution_id,
                            payload={
                                "summary": state["validation_summary"],
                                "validated_papers": state["validated_papers"],
                                "generated_at": now_iso,
                            },
                        ),
                        status=ArtifactStatus.READY,
                    )
                    local_ids["validated_collection"] = str(val_art.id)

                if state.get("sufficiency") is not None:
                    suff_art = artifact_svc.create_artifact(
                        investigation_id=ctx.investigation_id,
                        request=CreateArtifactRequest(
                            artifact_type=ArtifactType.VALIDATED_COLLECTION,
                            subtype="sufficiency_assessment",
                            execution_id=ctx.execution_id,
                            payload={
                                "sufficiency": state["sufficiency"],
                                "refinement_iteration": state["refinement_iteration"],
                                "generated_at": now_iso,
                            },
                        ),
                        status=ArtifactStatus.READY,
                    )
                    local_ids["sufficiency_assessment"] = str(suff_art.id)

                if state.get("citation_verification") is not None:
                    cit = CitationVerificationOutput.model_validate(state["citation_verification"])
                    cit_art = artifact_svc.create_artifact(
                        investigation_id=ctx.investigation_id,
                        request=CreateArtifactRequest(
                            artifact_type=ArtifactType.VALIDATED_COLLECTION,
                            subtype="citation_verification",
                            execution_id=ctx.execution_id,
                            payload={
                                "validated": cit.unsupported_count == 0,
                                "verification": state["citation_verification"],
                                "generated_at": now_iso,
                            },
                        ),
                        status=(
                            ArtifactStatus.FAILED
                            if cit.unsupported_count > 0
                            else ArtifactStatus.READY
                        ),
                    )
                    local_ids["citation_verification"] = str(cit_art.id)

                # Persist FINAL_REPORT only when citation verification succeeded or
                # when explicitly recording an exhausted insufficient-evidence outcome.
                # Hallucinated synthesis (VALIDATION_FAILED) must NEVER be marked READY.
                if outcome_str == WorkflowTerminalOutcome.SUCCEEDED.value:
                    report_art = artifact_svc.create_artifact(
                        investigation_id=ctx.investigation_id,
                        request=CreateArtifactRequest(
                            artifact_type=ArtifactType.FINAL_REPORT,
                            subtype="agentic_synthesis",
                            execution_id=ctx.execution_id,
                            payload={
                                "workflow_mode": "agentic",
                                "terminal_outcome": outcome_str,
                                "validated": True,
                                "insufficient_evidence": False,
                                "synthesis": state["synthesis"],
                                "citation_verification": state["citation_verification"],
                                "generated_at": now_iso,
                            },
                        ),
                        status=ArtifactStatus.READY,
                    )
                    local_ids["final_report"] = str(report_art.id)
                elif outcome_str == WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE.value:
                    suff_payload = state.get("sufficiency") or {}
                    report_art = artifact_svc.create_artifact(
                        investigation_id=ctx.investigation_id,
                        request=CreateArtifactRequest(
                            artifact_type=ArtifactType.FINAL_REPORT,
                            subtype="agentic_synthesis",
                            execution_id=ctx.execution_id,
                            payload={
                                "workflow_mode": "agentic",
                                "terminal_outcome": outcome_str,
                                "validated": True,
                                "insufficient_evidence": True,
                                "rationale": suff_payload.get(
                                    "rationale",
                                    "Evidence remained insufficient after bounded refinement.",
                                ),
                                "uncovered_questions": suff_payload.get("uncovered_questions", []),
                                "missing_aspects": suff_payload.get("missing_aspects", []),
                                "synthesis": None,
                                "generated_at": now_iso,
                            },
                        ),
                        status=ArtifactStatus.READY,
                    )
                    local_ids["final_report"] = str(report_art.id)
            return local_ids

        persisted_ids = await asyncio.to_thread(_persist_artifacts_sync)

        logger.info(
            "workflow_artifacts_persisted",
            execution_id=state.get("execution_id"),
            investigation_id=state["investigation_id"],
            terminal_outcome=outcome_str,
            artifact_keys=sorted(persisted_ids.keys()),
        )
        return {
            "terminal_outcome": outcome_str,
            "persisted_artifact_ids": persisted_ids,
            "node_latencies_ms": _record_node_latency(state, "persist_artifacts", start),
        }

    return {
        "plan_research": plan_research,
        "discover_literature": discover_literature,
        "evaluate_sufficiency": evaluate_sufficiency,
        "refine_queries": refine_queries,
        "request_approval": request_approval,
        "synthesize_research": synthesize_research,
        "validate_citations": validate_citations,
        "persist_artifacts": persist_artifacts,
    }

"""Executor wrapping the compiled LangGraph workflow for API/worker callers."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from app.config import get_settings
from app.config.settings import parse_retrieval_providers
from app.contracts import ApprovalResumeDecision
from app.core.llm.base import BaseLLMProvider
from app.metrics import get_metrics_service
from app.modules.research.agents.planning import ResearchPlanningAgent
from app.modules.research.agents.refinement import QueryRefinementAgent
from app.modules.research.agents.structured_llm import StructuredLLMRunner
from app.modules.research.agents.sufficiency import EvidenceSufficiencyAgent
from app.modules.research.agents.synthesis import ResearchSynthesisAgent
from app.modules.research.checkpointing.identity import (
    DEFAULT_CHECKPOINT_NS,
    build_workflow_identity,
)
from app.modules.research.checkpointing.recovery import (
    CheckpointRecoveryDecision,
    inspect_checkpoint_for_recovery,
    verify_completed_checkpoint_artifacts,
)
from app.modules.research.validation.citation_verifier import CitationVerifier
from app.modules.research.workflow.graph import build_research_workflow_graph
from app.modules.research.workflow.nodes import AgenticWorkflowDependencies
from app.modules.research.workflow.state import (
    AgenticResearchState,
    WorkflowTerminalOutcome,
    WorkflowTokenUsage,
    build_initial_state,
)
from app.modules.retrieval.service.service import RetrievalService
from app.modules.validation.service.service import ValidationService
from app.observability.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class AgenticWorkflowResult:
    """Inspectable result emitted once a bounded LangGraph workflow completes."""

    terminal_outcome: WorkflowTerminalOutcome
    state: AgenticResearchState
    token_usage: WorkflowTokenUsage
    persisted_artifact_ids: dict[str, str]
    failure_reason: str | None
    error_message: str | None
    duration_seconds: float
    thread_id: str | None = None
    checkpoint_ns: str = DEFAULT_CHECKPOINT_NS
    recovery_decision: str = CheckpointRecoveryDecision.START_FRESH.value
    resumed_from_checkpoint_id: str | None = None
    resumed_next_nodes: tuple[str, ...] = ()
    interrupt_id: str | None = None
    interrupt_checkpoint_id: str | None = None
    approval_payload: dict[str, Any] | None = None


def build_default_workflow_dependencies(
    *,
    llm_provider: BaseLLMProvider,
    retrieval_service: RetrievalService,
    session_factory: Any,
    ownership: Any = None,
    guard_fn: Any = None,
) -> AgenticWorkflowDependencies:
    """Wire existing Resyntha services and configured bounds into workflow dependencies."""
    settings = get_settings()
    runner = StructuredLLMRunner(
        provider=llm_provider,
        max_retries=settings.AGENTIC_STRUCTURED_OUTPUT_RETRIES,
        timeout_seconds=settings.AGENTIC_MODEL_TIMEOUT_SECONDS,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
    )
    providers = tuple(parse_retrieval_providers(settings.RETRIEVAL_PROVIDERS)) or (
        "semantic_scholar",
        "openalex",
        "arxiv",
    )
    return AgenticWorkflowDependencies(
        planning_agent=ResearchPlanningAgent(
            runner,
            max_queries=settings.AGENTIC_MAX_SEARCH_QUERIES,
            providers=providers,
        ),
        sufficiency_agent=EvidenceSufficiencyAgent(runner),
        refinement_agent=QueryRefinementAgent(runner),
        synthesis_agent=ResearchSynthesisAgent(runner),
        citation_verifier=CitationVerifier(),
        retrieval_service=retrieval_service,
        validation_service=ValidationService(),
        session_factory=session_factory,
        ownership=ownership,
        guard_fn=guard_fn,
        max_search_queries=settings.AGENTIC_MAX_SEARCH_QUERIES,
    )


class AgenticWorkflowExecutor:
    """Executes one bounded LangGraph research run with hard iteration/recursion caps."""

    def __init__(
        self,
        deps: AgenticWorkflowDependencies,
        *,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self._deps = deps
        self._checkpointer = checkpointer
        self._compiled = build_research_workflow_graph(deps, checkpointer=checkpointer)

    async def run(
        self,
        *,
        investigation_id: uuid.UUID,
        research_question: str,
        execution_id: uuid.UUID | None = None,
        ownership_version: int = 0,
        owner_token: str | None = None,
        attempt_number: int = 1,
        paper_limit: int = 10,
        max_total_papers: int = 30,
        max_refinements: int = 2,
        human_approval_enabled: bool = False,
        resume_decision: ApprovalResumeDecision | None = None,
    ) -> AgenticWorkflowResult:
        """Compile-invoke the workflow and emit validated result + metrics."""
        effective_human_approval = bool(human_approval_enabled and self._checkpointer is not None)
        initial_state = build_initial_state(
            investigation_id=investigation_id,
            research_question=research_question,
            execution_id=execution_id,
            ownership_version=ownership_version,
            owner_token=owner_token,
            attempt_number=attempt_number,
            paper_limit=paper_limit,
            max_total_papers=max_total_papers,
            max_refinements=max_refinements,
            human_approval_enabled=effective_human_approval,
        )

        # Defense-in-depth LangGraph step limit consistent with actual node topology:
        # 1 plan + (max_refinements + 1) * discover/suff + max_refinements * refine + 3 finish
        max_steps = max(20, 8 + (max_refinements * 4))
        identity = build_workflow_identity(
            investigation_id=investigation_id,
            execution_id=execution_id,
            ownership=self._deps.ownership,
            ownership_version=ownership_version,
            owner_token=owner_token,
            attempt_number=attempt_number,
        )
        invoke_config: dict[str, Any] = (
            identity.to_runnable_config(recursion_limit=max_steps)
            if self._checkpointer is not None
            else {"recursion_limit": max_steps}
        )

        start = time.monotonic()
        checkpoint_enabled = self._checkpointer is not None
        recovery_decision = CheckpointRecoveryDecision.START_FRESH
        resumed_from_checkpoint_id: str | None = None
        resumed_next_nodes: tuple[str, ...] = ()

        if checkpoint_enabled:
            assert self._checkpointer is not None
            inspection = await inspect_checkpoint_for_recovery(
                compiled=self._compiled,
                checkpointer=self._checkpointer,
                identity=identity,
                config=invoke_config,  # type: ignore[arg-type]
            )
            recovery_decision = inspection.decision
            resumed_from_checkpoint_id = inspection.checkpoint_id
            resumed_next_nodes = inspection.next_nodes
            logger.info(
                "agentic_checkpoint_recovery_evaluated",
                execution_id=str(execution_id) if execution_id else None,
                investigation_id=str(investigation_id),
                thread_id=identity.thread_id,
                checkpoint_id=inspection.checkpoint_id,
                recovery_attempt=attempt_number,
                ownership_version=ownership_version,
                decision=recovery_decision.value,
                next_nodes=list(resumed_next_nodes),
                pending_writes_count=inspection.pending_writes_count,
            )

        logger.info(
            "agentic_workflow_started",
            execution_id=str(execution_id) if execution_id else None,
            investigation_id=str(investigation_id),
            checkpoint_enabled=checkpoint_enabled,
            thread_id=identity.thread_id if checkpoint_enabled else None,
            checkpoint_id=resumed_from_checkpoint_id,
            recovery_decision=recovery_decision.value,
            recovery_attempt=attempt_number,
            ownership_version=ownership_version,
            max_refinements=max_refinements,
            paper_limit=paper_limit,
            recursion_limit=max_steps,
        )

        if recovery_decision == CheckpointRecoveryDecision.PAUSE_FOR_APPROVAL:
            import asyncio

            if self._deps.guard_fn is not None:
                await asyncio.to_thread(self._deps.guard_fn)
            if resume_decision is not None:
                final_raw = await self._compiled.ainvoke(
                    Command(resume=resume_decision.model_dump(mode="json")),
                    config=invoke_config,  # type: ignore[arg-type]
                )
            else:
                duration = round(time.monotonic() - start, 3)
                assert inspection.completed_state is not None
                pause_state = dict(inspection.completed_state)
                usage = WorkflowTokenUsage.model_validate(pause_state.get("token_usage") or {})
                return AgenticWorkflowResult(
                    terminal_outcome=WorkflowTerminalOutcome.WAITING_FOR_APPROVAL,
                    state=pause_state,  # type: ignore[arg-type]
                    token_usage=usage,
                    persisted_artifact_ids=dict(pause_state.get("persisted_artifact_ids") or {}),
                    failure_reason=None,
                    error_message=None,
                    duration_seconds=duration,
                    thread_id=identity.thread_id,
                    checkpoint_ns=identity.checkpoint_ns,
                    recovery_decision=recovery_decision.value,
                    resumed_from_checkpoint_id=resumed_from_checkpoint_id,
                    resumed_next_nodes=resumed_next_nodes,
                    interrupt_id=inspection.interrupt_id,
                    interrupt_checkpoint_id=resumed_from_checkpoint_id,
                    approval_payload=inspection.interrupt_payload,
                )
        elif recovery_decision == CheckpointRecoveryDecision.RECONCILE_COMPLETED:
            import asyncio

            if self._deps.guard_fn is not None:
                await asyncio.to_thread(self._deps.guard_fn)
            assert inspection.completed_state is not None
            completed_snapshot = inspection.completed_state
            if execution_id is not None:

                def _verify_artifacts_sync() -> None:
                    with self._deps.session_factory() as db:
                        verify_completed_checkpoint_artifacts(
                            db,
                            identity=identity,
                            completed_state=completed_snapshot,
                            checkpoint_id=resumed_from_checkpoint_id,
                        )

                await asyncio.to_thread(_verify_artifacts_sync)
            final_raw = dict(completed_snapshot)
        elif recovery_decision == CheckpointRecoveryDecision.RESUME_INCOMPLETE:
            import asyncio

            if self._deps.guard_fn is not None:
                await asyncio.to_thread(self._deps.guard_fn)
            final_raw = await self._compiled.ainvoke(
                None,
                config=invoke_config,  # type: ignore[arg-type]
            )
        else:
            final_raw = await self._compiled.ainvoke(
                initial_state,
                config=invoke_config,  # type: ignore[arg-type]
            )
        duration = round(time.monotonic() - start, 3)

        raw_interrupts = final_raw.get("__interrupt__") or ()
        if raw_interrupts:
            first_interrupt = raw_interrupts[0]
            interrupt_id = str(getattr(first_interrupt, "id", "") or "")
            interrupt_val = getattr(first_interrupt, "value", None)
            interrupt_payload = dict(interrupt_val) if isinstance(interrupt_val, dict) else {}
            latest_ckpt_id = resumed_from_checkpoint_id
            if self._checkpointer is not None:
                latest_tup = await self._checkpointer.aget_tuple(invoke_config)  # type: ignore[arg-type]
                if latest_tup is not None and isinstance(latest_tup.checkpoint, dict):
                    raw_id = latest_tup.checkpoint.get("id")
                    if raw_id:
                        latest_ckpt_id = str(raw_id)
            usage = WorkflowTokenUsage.model_validate(final_raw.get("token_usage") or {})
            get_metrics_service().workflow_runs_total.inc(
                workflow_mode="agentic",
                outcome=WorkflowTerminalOutcome.WAITING_FOR_APPROVAL.value,
            )
            logger.info(
                "agentic_workflow_interrupted_for_approval",
                execution_id=str(execution_id) if execution_id else None,
                investigation_id=str(investigation_id),
                thread_id=identity.thread_id if checkpoint_enabled else None,
                interrupt_id=interrupt_id,
                checkpoint_id=latest_ckpt_id,
            )
            return AgenticWorkflowResult(
                terminal_outcome=WorkflowTerminalOutcome.WAITING_FOR_APPROVAL,
                state=final_raw,  # type: ignore[arg-type]
                token_usage=usage,
                persisted_artifact_ids=dict(final_raw.get("persisted_artifact_ids") or {}),
                failure_reason=None,
                error_message=None,
                duration_seconds=duration,
                thread_id=identity.thread_id if checkpoint_enabled else None,
                checkpoint_ns=identity.checkpoint_ns,
                recovery_decision=recovery_decision.value,
                resumed_from_checkpoint_id=resumed_from_checkpoint_id,
                resumed_next_nodes=resumed_next_nodes,
                interrupt_id=interrupt_id or None,
                interrupt_checkpoint_id=latest_ckpt_id,
                approval_payload=interrupt_payload,
            )

        outcome = WorkflowTerminalOutcome(
            final_raw.get("terminal_outcome") or WorkflowTerminalOutcome.FAILED.value
        )
        usage = WorkflowTokenUsage.model_validate(final_raw.get("token_usage") or {})

        get_metrics_service().workflow_runs_total.inc(
            workflow_mode="agentic",
            outcome=outcome.value,
        )
        if checkpoint_enabled:
            get_metrics_service().workflow_checkpoint_resumptions_total.inc(
                decision=recovery_decision.value,
                outcome=outcome.value,
            )

        logger.info(
            "agentic_workflow_finished",
            execution_id=str(execution_id) if execution_id else None,
            investigation_id=str(investigation_id),
            checkpoint_enabled=checkpoint_enabled,
            thread_id=identity.thread_id if checkpoint_enabled else None,
            checkpoint_id=resumed_from_checkpoint_id,
            recovery_decision=recovery_decision.value,
            recovery_attempt=attempt_number,
            ownership_version=ownership_version,
            terminal_outcome=outcome.value,
            duration_seconds=duration,
            total_tokens=usage.total_tokens,
            model_calls=usage.model_calls,
            refinement_iteration=final_raw.get("refinement_iteration", 0),
        )
        return AgenticWorkflowResult(
            terminal_outcome=outcome,
            state=final_raw,  # type: ignore[arg-type]
            token_usage=usage,
            persisted_artifact_ids=dict(final_raw.get("persisted_artifact_ids") or {}),
            failure_reason=final_raw.get("failure_reason"),
            error_message=final_raw.get("error_message"),
            duration_seconds=duration,
            thread_id=identity.thread_id if checkpoint_enabled else None,
            checkpoint_ns=identity.checkpoint_ns,
            recovery_decision=recovery_decision.value,
            resumed_from_checkpoint_id=resumed_from_checkpoint_id,
            resumed_next_nodes=resumed_next_nodes,
        )

"""Compact, strongly typed state definitions for the LangGraph research workflow."""

from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class WorkflowTerminalOutcome(StrEnum):
    """Explicit terminal outcomes produced by the bounded agentic workflow."""

    SUCCEEDED = "succeeded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    REJECTED = "rejected"
    VALIDATION_FAILED = "validation_failed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkflowTokenUsage(BaseModel):
    """Aggregated token and latency accounting across workflow LLM calls."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    total_model_latency_seconds: float = Field(default=0.0, ge=0.0)


class WorkflowStateSnapshot(BaseModel):
    """Validated initial or inspected snapshot of compact workflow state.

    Guarantees that only compact identifiers and contract payloads — never raw
    credentials, ORM objects, DB sessions, PDFs, or embeddings — enter graph state.
    """

    model_config = ConfigDict(extra="forbid")

    execution_id: uuid.UUID | None = None
    investigation_id: uuid.UUID
    ownership_version: int = Field(default=0, ge=0)
    owner_token: str | None = Field(default=None, max_length=128)
    attempt_number: int = Field(default=1, ge=1)
    research_question: str = Field(..., min_length=3, max_length=2000)
    paper_limit: int = Field(default=10, ge=1, le=100)
    max_total_papers: int = Field(default=30, ge=1, le=200)
    max_refinements: int = Field(default=2, ge=0, le=5)
    refinement_iteration: int = Field(default=0, ge=0, le=6)


class AgenticResearchState(TypedDict):
    """LangGraph state dictionary passed cleanly between bounded nodes."""

    execution_id: str | None
    investigation_id: str
    ownership_version: int
    owner_token: str | None
    attempt_number: int
    research_question: str
    paper_limit: int
    max_total_papers: int
    max_refinements: int
    refinement_iteration: int
    human_approval_enabled: bool
    plan: dict[str, Any] | None
    pending_queries: list[str]
    executed_queries: list[str]
    evidence_refs: list[dict[str, Any]]
    paper_ids: list[str]
    validation_summary: dict[str, Any] | None
    validated_papers: list[dict[str, Any]]
    sufficiency: dict[str, Any] | None
    refinement_history: list[dict[str, Any]]
    approval_decision: dict[str, Any] | None
    synthesis_evidence_ids: list[str]
    synthesis: dict[str, Any] | None
    citation_verification: dict[str, Any] | None
    persisted_artifact_ids: dict[str, str]
    token_usage: dict[str, Any]
    node_latencies_ms: dict[str, int]
    retrieval_metrics: dict[str, Any]
    terminal_outcome: str | None
    failure_reason: str | None
    error_message: str | None


def build_initial_state(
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
) -> AgenticResearchState:
    """Validate inputs via ``WorkflowStateSnapshot`` and build initial graph state."""
    snapshot = WorkflowStateSnapshot(
        execution_id=execution_id,
        investigation_id=investigation_id,
        ownership_version=ownership_version,
        owner_token=owner_token,
        attempt_number=attempt_number,
        research_question=research_question,
        paper_limit=paper_limit,
        max_total_papers=max_total_papers,
        max_refinements=max_refinements,
        refinement_iteration=0,
    )
    return AgenticResearchState(
        execution_id=str(snapshot.execution_id) if snapshot.execution_id else None,
        investigation_id=str(snapshot.investigation_id),
        ownership_version=snapshot.ownership_version,
        owner_token=snapshot.owner_token,
        attempt_number=snapshot.attempt_number,
        research_question=snapshot.research_question,
        paper_limit=snapshot.paper_limit,
        max_total_papers=snapshot.max_total_papers,
        max_refinements=snapshot.max_refinements,
        refinement_iteration=snapshot.refinement_iteration,
        human_approval_enabled=human_approval_enabled,
        plan=None,
        pending_queries=[],
        executed_queries=[],
        evidence_refs=[],
        paper_ids=[],
        validation_summary=None,
        validated_papers=[],
        sufficiency=None,
        refinement_history=[],
        approval_decision=None,
        synthesis_evidence_ids=[],
        synthesis=None,
        citation_verification=None,
        persisted_artifact_ids={},
        token_usage=WorkflowTokenUsage().model_dump(),
        node_latencies_ms={},
        retrieval_metrics={},
        terminal_outcome=None,
        failure_reason=None,
        error_message=None,
    )

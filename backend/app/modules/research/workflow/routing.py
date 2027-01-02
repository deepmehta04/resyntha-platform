"""Pure conditional routing functions for the bounded LangGraph workflow."""

from __future__ import annotations

from typing import Literal

from app.contracts import (
    ApprovalDecisionKind,
    ApprovalResumeDecision,
    EvidenceSufficiencyOutput,
    EvidenceSufficiencyStatus,
)
from app.modules.research.workflow.state import AgenticResearchState


def route_after_sufficiency(
    state: AgenticResearchState,
) -> Literal[
    "refine_queries",
    "request_approval",
    "synthesize_research",
    "persist_artifacts",
]:
    """Determine the next node strictly from validated sufficiency state and bounds.

    Raises ``ValueError`` if ``state["sufficiency"]`` is missing or invalid so
    corrupt routing state never falls through silently.
    """
    raw = state.get("sufficiency")
    if raw is None:
        raise ValueError("Missing sufficiency assessment in workflow state")

    assessment = EvidenceSufficiencyOutput.model_validate(raw)
    refinement_iteration = int(state.get("refinement_iteration", 0))
    max_refinements = int(state.get("max_refinements", 0))
    has_persisted_papers = len(state.get("paper_ids", [])) > 0

    if (
        assessment.sufficiency_status == EvidenceSufficiencyStatus.SUFFICIENT
        and assessment.usable_paper_count > 0
        and has_persisted_papers
    ):
        if state.get("human_approval_enabled"):
            return "request_approval"
        return "synthesize_research"

    if (
        assessment.sufficiency_status == EvidenceSufficiencyStatus.INSUFFICIENT_BUT_REFINABLE
        and refinement_iteration < max_refinements
    ):
        return "refine_queries"

    return "persist_artifacts"


def route_after_approval(
    state: AgenticResearchState,
) -> Literal["synthesize_research", "end"]:
    """Proceed to synthesis only when a validated APPROVED resume decision exists."""
    raw = state.get("approval_decision")
    if raw is None:
        return "end"
    decision = ApprovalResumeDecision.model_validate(raw)
    if decision.decision == ApprovalDecisionKind.APPROVED:
        return "synthesize_research"
    return "end"


def route_after_refinement(
    state: AgenticResearchState,
) -> Literal["discover_literature", "persist_artifacts"]:
    """Route back to discovery when novel queries exist within the loop cap."""
    pending = state.get("pending_queries") or []
    refinement_iteration = int(state.get("refinement_iteration", 0))
    max_refinements = int(state.get("max_refinements", 0))

    if pending and refinement_iteration <= max_refinements:
        return "discover_literature"
    return "persist_artifacts"

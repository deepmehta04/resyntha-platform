"""Explicit checkpoint inspection, compatibility validation, and recovery policy."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from app.contracts import (
    CitationVerificationOutput,
    EvidenceSufficiencyOutput,
    ResearchPlanOutput,
    ResearchSynthesisOutput,
    WorkflowEvidenceRef,
)
from app.modules.execution.exceptions import (
    ExecutionCancelledError,
    StaleOwnershipError,
)
from app.modules.research.checkpointing.identity import (
    SUPPORTED_GRAPH_VERSIONS,
    WorkflowIdentity,
)

VALID_WORKFLOW_NODE_NAMES: frozenset[str] = frozenset(
    {
        "plan_research",
        "discover_literature",
        "evaluate_sufficiency",
        "refine_queries",
        "synthesize_research",
        "validate_citations",
        "persist_artifacts",
    }
)


class CheckpointFailureReason(StrEnum):
    """Machine-readable permanent failure reasons when checkpoint recovery cannot proceed."""

    MALFORMED = "checkpoint_corrupted"
    IDENTITY_MISMATCH = "checkpoint_identity_mismatch"
    INCOMPATIBLE_VERSION = "checkpoint_incompatible"


class CheckpointRecoveryDecision(StrEnum):
    """Authoritative action selected before invoking the LangGraph workflow."""

    START_FRESH = "start_fresh"
    RESUME_INCOMPLETE = "resume_incomplete"
    RECONCILE_COMPLETED = "reconcile_completed"


class CheckpointRecoveryError(RuntimeError):
    """Raised when a stored checkpoint is corrupt, cross-tenant, or incompatible.

    Never triggers silent fallback to fresh execution or blind ARQ retries; callers
    must transition the execution to ``FAILED`` with ``reason``.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: CheckpointFailureReason,
        execution_id: uuid.UUID | None,
        investigation_id: uuid.UUID,
        thread_id: str,
        checkpoint_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.safe_message = message
        self.reason = reason
        self.execution_id = execution_id
        self.investigation_id = investigation_id
        self.thread_id = thread_id
        self.checkpoint_id = checkpoint_id


@dataclass(frozen=True)
class CheckpointInspectionResult:
    """Validated inspection outcome driving deterministic resume or fresh start."""

    decision: CheckpointRecoveryDecision
    checkpoint_id: str | None
    next_nodes: tuple[str, ...]
    pending_writes_count: int
    completed_state: dict[str, Any] | None


def _raise_recovery_error(
    reason: CheckpointFailureReason,
    message: str,
    *,
    identity: WorkflowIdentity,
    checkpoint_id: str | None = None,
) -> CheckpointRecoveryError:
    return CheckpointRecoveryError(
        message,
        reason=reason,
        execution_id=identity.execution_id,
        investigation_id=identity.investigation_id,
        thread_id=identity.thread_id,
        checkpoint_id=checkpoint_id,
    )


def _validate_checkpoint_structure(
    tup: CheckpointTuple,
    identity: WorkflowIdentity,
) -> tuple[str, Mapping[str, Any], Mapping[str, Any]]:
    checkpoint = tup.checkpoint
    metadata = tup.metadata
    if not isinstance(checkpoint, Mapping) or not isinstance(metadata, Mapping):
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            "Persisted checkpoint envelope has invalid structure",
            identity=identity,
        )

    checkpoint_id = str(
        checkpoint.get("id") or (tup.config.get("configurable") or {}).get("checkpoint_id") or ""
    ).strip()
    if not checkpoint_id:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            "Persisted checkpoint is missing checkpoint_id",
            identity=identity,
        )

    ver = checkpoint.get("v")
    channel_values = checkpoint.get("channel_values")
    channel_versions = checkpoint.get("channel_versions")
    if (
        isinstance(ver, bool)
        or not isinstance(ver, int)
        or ver < 1
        or not isinstance(channel_values, Mapping)
        or not isinstance(channel_versions, Mapping)
    ):
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            "Persisted checkpoint payload fields are malformed",
            identity=identity,
            checkpoint_id=checkpoint_id,
        )
    return checkpoint_id, metadata, channel_values


def _validate_checkpoint_identity_and_version(
    tup: CheckpointTuple,
    metadata: Mapping[str, Any],
    channel_values: Mapping[str, Any],
    identity: WorkflowIdentity,
    checkpoint_id: str,
) -> None:
    configurable = tup.config.get("configurable") or {}
    expected_inv = str(identity.investigation_id)
    expected_exec = str(identity.execution_id) if identity.execution_id else None

    if (
        configurable.get("thread_id") != identity.thread_id
        or metadata.get("thread_id") != identity.thread_id
        or configurable.get("checkpoint_ns", "") != identity.checkpoint_ns
        or metadata.get("workflow_namespace") != identity.workflow_namespace
        or metadata.get("investigation_id") != expected_inv
        or channel_values.get("investigation_id") != expected_inv
        or metadata.get("execution_id") != expected_exec
        or channel_values.get("execution_id") != expected_exec
    ):
        raise _raise_recovery_error(
            CheckpointFailureReason.IDENTITY_MISMATCH,
            "Checkpoint identity, namespace, or investigation ownership mismatch",
            identity=identity,
            checkpoint_id=checkpoint_id,
        )

    graph_version = metadata.get("graph_version")
    if not isinstance(graph_version, str) or graph_version not in SUPPORTED_GRAPH_VERSIONS:
        raise _raise_recovery_error(
            CheckpointFailureReason.INCOMPATIBLE_VERSION,
            f"Incompatible or missing checkpoint graph_version: {graph_version!r}",
            identity=identity,
            checkpoint_id=checkpoint_id,
        )


def _validate_checkpoint_state(
    channel_values: Mapping[str, Any],
    identity: WorkflowIdentity,
    checkpoint_id: str,
) -> None:
    from app.modules.research.workflow.state import (
        WorkflowStateSnapshot,
        WorkflowTokenUsage,
    )

    try:
        WorkflowStateSnapshot(
            execution_id=(
                uuid.UUID(str(channel_values["execution_id"]))
                if channel_values.get("execution_id")
                else None
            ),
            investigation_id=uuid.UUID(str(channel_values["investigation_id"])),
            ownership_version=int(channel_values.get("ownership_version", 0)),
            owner_token=channel_values.get("owner_token"),
            attempt_number=int(channel_values.get("attempt_number", 1)),
            research_question=channel_values.get("research_question"),
            paper_limit=channel_values.get("paper_limit", 10),
            max_total_papers=channel_values.get("max_total_papers", 30),
            max_refinements=channel_values.get("max_refinements", 2),
            refinement_iteration=channel_values.get("refinement_iteration", 0),
        )
        WorkflowTokenUsage.model_validate(channel_values.get("token_usage") or {})

        for key in ("executed_queries", "pending_queries", "paper_ids", "synthesis_evidence_ids"):
            raw_list = channel_values.get(key)
            if raw_list is not None and (
                not isinstance(raw_list, list) or not all(isinstance(v, str) for v in raw_list)
            ):
                raise ValueError(f"{key} must be a list of strings")

        refs = channel_values.get("evidence_refs")
        if refs is not None:
            if not isinstance(refs, list):
                raise ValueError("evidence_refs must be a list")
            for item in refs:
                WorkflowEvidenceRef.model_validate(item)

        if channel_values.get("plan") is not None:
            ResearchPlanOutput.model_validate(channel_values["plan"])
        if channel_values.get("sufficiency") is not None:
            EvidenceSufficiencyOutput.model_validate(channel_values["sufficiency"])
        if channel_values.get("synthesis") is not None:
            ResearchSynthesisOutput.model_validate(channel_values["synthesis"])
        if channel_values.get("citation_verification") is not None:
            CitationVerificationOutput.model_validate(channel_values["citation_verification"])
    except (ValidationError, ValueError, TypeError, KeyError) as exc:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            f"Checkpoint workflow state failed schema validation: {type(exc).__name__}",
            identity=identity,
            checkpoint_id=checkpoint_id,
        ) from exc


async def inspect_checkpoint_for_recovery(
    *,
    compiled: CompiledStateGraph[Any, Any, Any, Any],
    checkpointer: BaseCheckpointSaver[Any],
    identity: WorkflowIdentity,
    config: RunnableConfig,
) -> CheckpointInspectionResult:
    """Inspect latest checkpoint for *identity* and enforce strict compatibility before resume."""
    try:
        tup = await checkpointer.aget_tuple(config)
    except (PermissionError, StaleOwnershipError, ExecutionCancelledError):
        raise
    except Exception as exc:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            f"Failed to load persisted checkpoint: {type(exc).__name__}",
            identity=identity,
        ) from exc

    if tup is None:
        return CheckpointInspectionResult(
            decision=CheckpointRecoveryDecision.START_FRESH,
            checkpoint_id=None,
            next_nodes=(),
            pending_writes_count=0,
            completed_state=None,
        )

    checkpoint_id, metadata, channel_values = _validate_checkpoint_structure(tup, identity)
    _validate_checkpoint_identity_and_version(
        tup, metadata, channel_values, identity, checkpoint_id
    )
    _validate_checkpoint_state(channel_values, identity, checkpoint_id)

    try:
        snap = await compiled.aget_state(config)
    except (PermissionError, StaleOwnershipError, ExecutionCancelledError):
        raise
    except Exception as exc:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            f"Failed to inspect LangGraph checkpoint state: {type(exc).__name__}",
            identity=identity,
            checkpoint_id=checkpoint_id,
        ) from exc

    next_nodes = tuple(snap.next or ())
    unknown_nodes = [n for n in next_nodes if n not in VALID_WORKFLOW_NODE_NAMES]
    if unknown_nodes:
        raise _raise_recovery_error(
            CheckpointFailureReason.INCOMPATIBLE_VERSION,
            f"Checkpoint references unsupported workflow node(s): {unknown_nodes}",
            identity=identity,
            checkpoint_id=checkpoint_id,
        )

    pending_writes_count = len(tup.pending_writes or ())
    if next_nodes:
        return CheckpointInspectionResult(
            decision=CheckpointRecoveryDecision.RESUME_INCOMPLETE,
            checkpoint_id=checkpoint_id,
            next_nodes=next_nodes,
            pending_writes_count=pending_writes_count,
            completed_state=None,
        )

    from app.modules.research.workflow.state import WorkflowTerminalOutcome

    terminal_raw = channel_values.get("terminal_outcome")
    valid_outcomes = {o.value for o in WorkflowTerminalOutcome}
    if not isinstance(terminal_raw, str) or terminal_raw not in valid_outcomes:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            "Completed checkpoint is missing a valid terminal_outcome",
            identity=identity,
            checkpoint_id=checkpoint_id,
        )

    if terminal_raw == WorkflowTerminalOutcome.CANCELLED.value:
        raise ExecutionCancelledError(identity.execution_id or identity.investigation_id)

    return CheckpointInspectionResult(
        decision=CheckpointRecoveryDecision.RECONCILE_COMPLETED,
        checkpoint_id=checkpoint_id,
        next_nodes=(),
        pending_writes_count=pending_writes_count,
        completed_state=dict(channel_values),
    )

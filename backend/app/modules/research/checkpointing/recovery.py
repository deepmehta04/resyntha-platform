"""Explicit checkpoint inspection, compatibility validation, and recovery policy."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import ormsgpack
import psycopg
import psycopg_pool
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.contracts import (
    ApprovalResumeDecision,
    ApprovalReviewPayload,
    CitationVerificationOutput,
    EvidenceSufficiencyOutput,
    EvidenceSufficiencyStatus,
    ResearchPlanOutput,
    ResearchSynthesisOutput,
    WorkflowEvidenceRef,
)
from app.modules.artifact.domain.models import Artifact, ArtifactStatus, ArtifactType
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
        "request_approval",
        "synthesize_research",
        "validate_citations",
        "persist_artifacts",
    }
)

REQUIRED_WORKFLOW_STATE_KEYS: frozenset[str] = frozenset(
    {
        "execution_id",
        "investigation_id",
        "ownership_version",
        "owner_token",
        "attempt_number",
        "research_question",
        "paper_limit",
        "max_total_papers",
        "max_refinements",
        "refinement_iteration",
        "human_approval_enabled",
        "plan",
        "pending_queries",
        "executed_queries",
        "evidence_refs",
        "paper_ids",
        "validation_summary",
        "validated_papers",
        "sufficiency",
        "refinement_history",
        "approval_decision",
        "synthesis_evidence_ids",
        "synthesis",
        "citation_verification",
        "persisted_artifact_ids",
        "token_usage",
        "node_latencies_ms",
        "retrieval_metrics",
        "terminal_outcome",
        "failure_reason",
        "error_message",
    }
)

_TRANSIENT_STORE_ERRORS: tuple[type[BaseException], ...] = (
    PermissionError,
    StaleOwnershipError,
    ExecutionCancelledError,
    psycopg.Error,
    psycopg_pool.PoolTimeout,
    psycopg_pool.PoolClosed,
    TimeoutError,
    OSError,
    ConnectionError,
)

_DESERIALIZATION_ERRORS: tuple[type[BaseException], ...] = (
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    LookupError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    ormsgpack.MsgpackDecodeError,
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
    PAUSE_FOR_APPROVAL = "pause_for_approval"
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
    interrupt_id: str | None = None
    interrupt_payload: dict[str, Any] | None = None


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


def _require_strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    return value


def _validate_checkpoint_state(
    channel_values: Mapping[str, Any],
    identity: WorkflowIdentity,
    checkpoint_id: str,
) -> None:
    from app.modules.research.workflow.state import (
        WorkflowStateSnapshot,
        WorkflowTokenUsage,
    )

    missing_keys = REQUIRED_WORKFLOW_STATE_KEYS - set(channel_values.keys())
    if missing_keys:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            f"Checkpoint workflow state is missing required fields: {sorted(missing_keys)}",
            identity=identity,
            checkpoint_id=checkpoint_id,
        )

    try:
        snapshot = WorkflowStateSnapshot(
            execution_id=(
                uuid.UUID(str(channel_values["execution_id"]))
                if channel_values["execution_id"] is not None
                else None
            ),
            investigation_id=uuid.UUID(str(channel_values["investigation_id"])),
            ownership_version=_require_strict_int(
                channel_values["ownership_version"], "ownership_version"
            ),
            owner_token=channel_values["owner_token"],
            attempt_number=_require_strict_int(channel_values["attempt_number"], "attempt_number"),
            research_question=channel_values["research_question"],
            paper_limit=_require_strict_int(channel_values["paper_limit"], "paper_limit"),
            max_total_papers=_require_strict_int(
                channel_values["max_total_papers"], "max_total_papers"
            ),
            max_refinements=_require_strict_int(
                channel_values["max_refinements"], "max_refinements"
            ),
            refinement_iteration=_require_strict_int(
                channel_values["refinement_iteration"], "refinement_iteration"
            ),
        )
        if snapshot.refinement_iteration > snapshot.max_refinements:
            raise ValueError("refinement_iteration exceeds max_refinements")

        if not isinstance(channel_values["token_usage"], Mapping):
            raise ValueError("token_usage must be a mapping")
        WorkflowTokenUsage.model_validate(channel_values["token_usage"])

        for key in ("executed_queries", "pending_queries", "paper_ids", "synthesis_evidence_ids"):
            raw_list = channel_values[key]
            if not isinstance(raw_list, list) or not all(isinstance(v, str) for v in raw_list):
                raise ValueError(f"{key} must be a list of strings")
        for pid in channel_values["paper_ids"]:
            uuid.UUID(pid)
        for sid in channel_values["synthesis_evidence_ids"]:
            uuid.UUID(sid)

        refs_raw = channel_values["evidence_refs"]
        if not isinstance(refs_raw, list):
            raise ValueError("evidence_refs must be a list")
        refs = [WorkflowEvidenceRef.model_validate(item) for item in refs_raw]

        for mapping_key in ("node_latencies_ms", "retrieval_metrics", "persisted_artifact_ids"):
            if not isinstance(channel_values[mapping_key], Mapping):
                raise ValueError(f"{mapping_key} must be a mapping")
        for node_name, latency in channel_values["node_latencies_ms"].items():
            if (
                not isinstance(node_name, str)
                or isinstance(latency, bool)
                or not isinstance(latency, int)
            ):
                raise ValueError("node_latencies_ms must map node names to integers")
        for art_key, art_id in channel_values["persisted_artifact_ids"].items():
            if not isinstance(art_key, str) or not isinstance(art_id, str):
                raise ValueError("persisted_artifact_ids must map strings to UUID strings")
            uuid.UUID(art_id)

        for list_dict_key in ("refinement_history", "validated_papers"):
            val_list = channel_values[list_dict_key]
            if not isinstance(val_list, list) or not all(
                isinstance(item, Mapping) for item in val_list
            ):
                raise ValueError(f"{list_dict_key} must be a list of mappings")

        if channel_values["validation_summary"] is not None and not isinstance(
            channel_values["validation_summary"], Mapping
        ):
            raise ValueError("validation_summary must be a mapping or None")

        for opt_str_key in ("failure_reason", "error_message"):
            if channel_values[opt_str_key] is not None and not isinstance(
                channel_values[opt_str_key], str
            ):
                raise ValueError(f"{opt_str_key} must be a string or None")

        if not isinstance(channel_values["human_approval_enabled"], bool):
            raise ValueError("human_approval_enabled must be a boolean")
        if channel_values["approval_decision"] is not None:
            ApprovalResumeDecision.model_validate(channel_values["approval_decision"])

        plan = (
            ResearchPlanOutput.model_validate(channel_values["plan"])
            if channel_values["plan"] is not None
            else None
        )
        suff = (
            EvidenceSufficiencyOutput.model_validate(channel_values["sufficiency"])
            if channel_values["sufficiency"] is not None
            else None
        )
        synth = (
            ResearchSynthesisOutput.model_validate(channel_values["synthesis"])
            if channel_values["synthesis"] is not None
            else None
        )
        cit = (
            CitationVerificationOutput.model_validate(channel_values["citation_verification"])
            if channel_values["citation_verification"] is not None
            else None
        )

        # Semantic state consistency checks regardless of execution step
        terminal_raw = channel_values["terminal_outcome"]
        if terminal_raw is not None:
            from app.modules.research.workflow.state import WorkflowTerminalOutcome

            valid_outcomes = {o.value for o in WorkflowTerminalOutcome}
            if not isinstance(terminal_raw, str) or terminal_raw not in valid_outcomes:
                raise ValueError("terminal_outcome must be a valid WorkflowTerminalOutcome")
            if terminal_raw == WorkflowTerminalOutcome.SUCCEEDED.value:
                if synth is None or cit is None:
                    raise ValueError(
                        "succeeded outcome requires synthesis and citation_verification"
                    )
                if cit.unsupported_count > 0:
                    raise ValueError("succeeded outcome contradicts unsupported citations")
                if not channel_values["synthesis_evidence_ids"] or not any(
                    r.validation_status != "invalid" for r in refs
                ):
                    raise ValueError("succeeded outcome requires usable synthesis evidence")
            elif terminal_raw == WorkflowTerminalOutcome.VALIDATION_FAILED.value:
                if synth is None or cit is None or cit.unsupported_count == 0:
                    raise ValueError(
                        "validation_failed outcome requires failed citation_verification"
                    )
        _validate_parsed_objects(plan=plan, suff=suff)
    except (ValidationError, ValueError, TypeError, KeyError) as exc:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            f"Checkpoint workflow state failed schema validation: {type(exc).__name__}: {exc}",
            identity=identity,
            checkpoint_id=checkpoint_id,
        ) from exc


def _validate_parsed_objects(
    *,
    plan: ResearchPlanOutput | None,
    suff: EvidenceSufficiencyOutput | None,
) -> None:
    if suff is not None and suff.sufficiency_status == EvidenceSufficiencyStatus.SUFFICIENT:
        if suff.usable_paper_count <= 0:
            raise ValueError("SUFFICIENT status requires usable_paper_count > 0")
    if plan is not None and not plan.sub_queries:
        raise ValueError("ResearchPlanOutput requires at least one sub-query")


def _validate_next_node_preconditions(
    next_nodes: tuple[str, ...],
    channel_values: Mapping[str, Any],
    identity: WorkflowIdentity,
    checkpoint_id: str,
) -> None:
    """Reject checkpoints whose scheduled ``next_nodes`` lack required upstream state."""
    try:
        refs = [WorkflowEvidenceRef.model_validate(r) for r in channel_values["evidence_refs"]]
        for node in next_nodes:
            if node == "discover_literature" and channel_values["plan"] is None:
                raise ValueError("discover_literature requires plan")
            if node == "evaluate_sufficiency" and (
                channel_values["plan"] is None or not channel_values["executed_queries"]
            ):
                raise ValueError("evaluate_sufficiency requires plan and executed_queries")
            if node == "refine_queries" and (
                channel_values["plan"] is None or channel_values["sufficiency"] is None
            ):
                raise ValueError("refine_queries requires plan and sufficiency")
            if node == "request_approval":
                suff_raw = channel_values["sufficiency"]
                if suff_raw is None or channel_values["plan"] is None:
                    raise ValueError("request_approval requires plan and sufficiency")
                suff = EvidenceSufficiencyOutput.model_validate(suff_raw)
                if (
                    suff.sufficiency_status != EvidenceSufficiencyStatus.SUFFICIENT
                    or not channel_values["paper_ids"]
                    or not any(r.validation_status != "invalid" for r in refs)
                ):
                    raise ValueError("request_approval requires sufficient usable evidence")
            if node == "synthesize_research":
                suff_raw = channel_values["sufficiency"]
                if suff_raw is None or channel_values["plan"] is None:
                    raise ValueError("synthesize_research requires plan and sufficiency")
                suff = EvidenceSufficiencyOutput.model_validate(suff_raw)
                if (
                    suff.sufficiency_status != EvidenceSufficiencyStatus.SUFFICIENT
                    or not channel_values["paper_ids"]
                    or not any(r.validation_status != "invalid" for r in refs)
                ):
                    raise ValueError("synthesize_research requires sufficient usable evidence")
            if node == "validate_citations" and (
                channel_values["synthesis"] is None or not channel_values["synthesis_evidence_ids"]
            ):
                raise ValueError("validate_citations requires synthesis and synthesis_evidence_ids")
            if node == "persist_artifacts" and channel_values["plan"] is None:
                raise ValueError("persist_artifacts requires plan")
    except (ValidationError, ValueError, TypeError, KeyError) as exc:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            f"Checkpoint scheduled node preconditions failed: {exc}",
            identity=identity,
            checkpoint_id=checkpoint_id,
        ) from exc


def verify_completed_checkpoint_artifacts(
    db: Session,
    *,
    identity: WorkflowIdentity,
    completed_state: Mapping[str, Any],
    checkpoint_id: str | None = None,
) -> None:
    """Cross-verify persisted DB artifacts before reconciling a completed checkpoint."""
    if identity.execution_id is None:
        return

    from app.modules.research.workflow.state import WorkflowTerminalOutcome

    outcome_raw = completed_state.get("terminal_outcome")
    persisted_ids_raw = completed_state.get("persisted_artifact_ids") or {}

    rows = list(
        db.scalars(
            select(Artifact).where(
                Artifact.investigation_id == identity.investigation_id,
                Artifact.execution_id == identity.execution_id,
            )
        ).all()
    )
    by_id = {str(a.id): a for a in rows}

    # Every artifact ID advertised in completed checkpoint state must exist for this execution.
    for key, art_id in persisted_ids_raw.items():
        if art_id not in by_id:
            raise _raise_recovery_error(
                CheckpointFailureReason.MALFORMED,
                f"Completed checkpoint references missing DB artifact {key}={art_id}",
                identity=identity,
                checkpoint_id=checkpoint_id,
            )

    by_kind = {(a.artifact_type, a.subtype): a for a in rows}
    final_report = by_kind.get((ArtifactType.FINAL_REPORT, "agentic_synthesis"))
    cit_art = by_kind.get((ArtifactType.VALIDATED_COLLECTION, "citation_verification"))

    if outcome_raw == WorkflowTerminalOutcome.SUCCEEDED.value:
        if (
            final_report is None
            or final_report.status != ArtifactStatus.READY
            or str(final_report.id) != persisted_ids_raw.get("final_report")
            or cit_art is None
            or cit_art.status != ArtifactStatus.READY
        ):
            raise _raise_recovery_error(
                CheckpointFailureReason.MALFORMED,
                "Completed SUCCEEDED checkpoint is missing READY final report or "
                "citation verification artifact",
                identity=identity,
                checkpoint_id=checkpoint_id,
            )
    elif outcome_raw == WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE.value:
        if (
            final_report is None
            or final_report.status != ArtifactStatus.READY
            or str(final_report.id) != persisted_ids_raw.get("final_report")
        ):
            raise _raise_recovery_error(
                CheckpointFailureReason.MALFORMED,
                "Completed INSUFFICIENT_EVIDENCE checkpoint is missing READY report artifact",
                identity=identity,
                checkpoint_id=checkpoint_id,
            )
    elif outcome_raw == WorkflowTerminalOutcome.VALIDATION_FAILED.value:
        if cit_art is None or cit_art.status != ArtifactStatus.FAILED:
            raise _raise_recovery_error(
                CheckpointFailureReason.MALFORMED,
                "Completed VALIDATION_FAILED checkpoint is missing FAILED "
                "citation verification artifact",
                identity=identity,
                checkpoint_id=checkpoint_id,
            )
        if final_report is not None and final_report.status == ArtifactStatus.READY:
            raise _raise_recovery_error(
                CheckpointFailureReason.MALFORMED,
                "Completed VALIDATION_FAILED checkpoint unexpectedly has a READY final report",
                identity=identity,
                checkpoint_id=checkpoint_id,
            )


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
    except _TRANSIENT_STORE_ERRORS:
        raise
    except _DESERIALIZATION_ERRORS as exc:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            f"Failed to decode persisted checkpoint: {type(exc).__name__}",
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
    except _TRANSIENT_STORE_ERRORS:
        raise
    except _DESERIALIZATION_ERRORS as exc:
        raise _raise_recovery_error(
            CheckpointFailureReason.MALFORMED,
            f"Failed to decode LangGraph checkpoint state: {type(exc).__name__}",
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
    interrupts = tuple(getattr(snap, "interrupts", ()) or ())
    if interrupts:
        first_interrupt = interrupts[0]
        raw_int_id = getattr(first_interrupt, "id", None)
        raw_int_val = getattr(first_interrupt, "value", None)
        if not isinstance(raw_int_id, str) or not raw_int_id.strip():
            raise _raise_recovery_error(
                CheckpointFailureReason.MALFORMED,
                "Interrupted checkpoint is missing a valid interrupt_id",
                identity=identity,
                checkpoint_id=checkpoint_id,
            )
        if not isinstance(raw_int_val, Mapping):
            raise _raise_recovery_error(
                CheckpointFailureReason.MALFORMED,
                "Interrupted checkpoint payload must be a mapping",
                identity=identity,
                checkpoint_id=checkpoint_id,
            )
        try:
            ApprovalReviewPayload.model_validate(raw_int_val)
        except ValidationError as exc:
            raise _raise_recovery_error(
                CheckpointFailureReason.MALFORMED,
                f"Interrupted checkpoint review payload failed schema validation: {exc}",
                identity=identity,
                checkpoint_id=checkpoint_id,
            ) from exc
        if next_nodes:
            _validate_next_node_preconditions(next_nodes, channel_values, identity, checkpoint_id)
        return CheckpointInspectionResult(
            decision=CheckpointRecoveryDecision.PAUSE_FOR_APPROVAL,
            checkpoint_id=checkpoint_id,
            next_nodes=next_nodes,
            pending_writes_count=pending_writes_count,
            completed_state=dict(channel_values),
            interrupt_id=raw_int_id.strip(),
            interrupt_payload=dict(raw_int_val),
        )

    if next_nodes:
        _validate_next_node_preconditions(next_nodes, channel_values, identity, checkpoint_id)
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

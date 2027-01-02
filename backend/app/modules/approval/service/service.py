"""Domain service governing human-in-the-loop approval lifecycle and state locks."""

from __future__ import annotations

import uuid
from datetime import UTC

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.contracts import ApprovalDecisionKind, ApprovalResumeDecision
from app.metrics import get_metrics_service
from app.modules.approval.domain.models import (
    ApprovalDispatchOutbox,
    ApprovalStatus,
    ExecutionApproval,
    OutboxStatus,
)
from app.modules.approval.repository.repository import ApprovalRepository
from app.modules.approval.schemas.request import (
    ApproveExecutionRequest,
    RejectExecutionRequest,
)
from app.modules.approval.schemas.response import (
    ApprovalDecisionResponse,
    ExecutionApprovalResponse,
)
from app.modules.execution.domain.models import (
    ExecutionStage,
    ExecutionStageStatus,
    ExecutionStatus,
)
from app.modules.execution.exceptions import ExecutionCancelledError, StaleOwnershipError
from app.modules.execution.ownership import (
    ExecutionOwnershipContext,
    _current_db_time,
    verify_owned_execution_for_write,
)
from app.modules.execution.repository.repository import ExecutionRepository
from app.modules.investigation.domain.models import Investigation, InvestigationStatus
from app.modules.investigation.timeline.models import (
    InvestigationTimeline,
    TimelineStage,
    TimelineStatus,
)
from app.observability.logger import get_logger
from app.security.auth import AuthenticatedActor, authorize_investigation_access

logger = get_logger(__name__)

_TERMINAL_EXECUTION_STATUSES = (
    ExecutionStatus.COMPLETED,
    ExecutionStatus.FAILED,
    ExecutionStatus.CANCELLED,
    ExecutionStatus.REJECTED,
)


def _to_approval_response(
    approval: ExecutionApproval,
    outbox: ApprovalDispatchOutbox | None = None,
) -> ExecutionApprovalResponse:
    base = ExecutionApprovalResponse.model_validate(approval)
    if outbox is not None:
        return base.model_copy(
            update={
                "dispatch_status": outbox.status,
                "dispatch_attempts": outbox.attempts,
            }
        )
    return base


class ApprovalService:
    """Transactional coordinator for human approvals and decision concurrency."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._repo = ApprovalRepository(session)
        self._exec_repo = ExecutionRepository(session)

    def _require_authorized_investigation(
        self,
        investigation_id: uuid.UUID,
        actor: AuthenticatedActor,
    ) -> Investigation:
        investigation = self._session.get(Investigation, investigation_id)
        if investigation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Investigation not found",
            )
        authorize_investigation_access(investigation, actor)
        return investigation

    def list_approvals(
        self,
        investigation_id: uuid.UUID,
        actor: AuthenticatedActor,
        *,
        status_filter: ApprovalStatus | None = None,
    ) -> list[ExecutionApprovalResponse]:
        """List approvals for an authorized investigation."""
        self._require_authorized_investigation(investigation_id, actor)
        rows = list(self._repo.list_by_investigation(investigation_id, status=status_filter))
        outbox_map = self._repo.list_outbox_by_approval_ids([r.id for r in rows])
        return [_to_approval_response(row, outbox_map.get(row.id)) for row in rows]

    def get_approval(
        self,
        investigation_id: uuid.UUID,
        approval_id: uuid.UUID,
        actor: AuthenticatedActor,
    ) -> ExecutionApprovalResponse:
        """Fetch one approval scoped strictly to the authorized investigation."""
        self._require_authorized_investigation(investigation_id, actor)
        approval = self._repo.get_by_id_for_investigation(approval_id, investigation_id)
        if approval is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Approval request not found",
            )
        outbox = self._repo.get_outbox_for_approval(approval.id)
        return _to_approval_response(approval, outbox)

    def record_pending_approval_and_pause(
        self,
        *,
        execution_id: uuid.UUID,
        investigation_id: uuid.UUID,
        interrupt_id: str,
        checkpoint_id: str | None,
        thread_id: str,
        requested_stage: str,
        review_payload: dict,
        extra_metadata: dict | None = None,
        ownership: ExecutionOwnershipContext | None = None,
    ) -> ExecutionApproval:
        """Persist a pending approval and transition ``RUNNING -> WAITING_FOR_APPROVAL`` atomically.

        Idempotent on ``(execution_id, interrupt_id)`` when recovering a crash
        that happened right after committing the LangGraph interrupt checkpoint
        and before committing the ``ExecutionApproval`` row.
        """
        verify_owned_execution_for_write(self._session, ownership)
        execution = self._exec_repo.get_by_id(execution_id, for_update=True)
        if execution is None:
            raise StaleOwnershipError(
                execution_id,
                owner_token=ownership.owner_token if ownership else None,
                expected_version=ownership.ownership_version if ownership else 0,
                reason="execution_not_found",
            )
        if execution.status == ExecutionStatus.CANCELLED:
            raise ExecutionCancelledError(execution_id)
        if execution.investigation_id != investigation_id:
            raise StaleOwnershipError(
                execution_id,
                owner_token=ownership.owner_token if ownership else None,
                expected_version=ownership.ownership_version if ownership else 0,
                reason="investigation_mismatch",
            )

        existing = self._repo.get_by_execution_and_interrupt(
            execution_id, interrupt_id, for_update=True
        )
        if existing is not None:
            if existing.status != ApprovalStatus.PENDING:
                raise ValueError(
                    f"Interrupt {interrupt_id} already resolved with status {existing.status.value}"
                )
            approval = existing
        else:
            now_utc = _current_db_time(self._session)
            approval = ExecutionApproval(
                execution_id=execution_id,
                investigation_id=investigation_id,
                status=ApprovalStatus.PENDING,
                interrupt_id=interrupt_id,
                checkpoint_id=checkpoint_id,
                thread_id=thread_id,
                requested_stage=requested_stage,
                review_payload=review_payload,
                requested_at=now_utc,
            )
            self._repo.create_approval(approval)

        now_utc = _current_db_time(self._session)
        execution.status = ExecutionStatus.WAITING_FOR_APPROVAL
        execution.owner_token = None
        execution.lease_expires_at = None
        execution.retry_after = None
        execution.updated_at = now_utc
        meta = dict(execution._metadata or {})
        if extra_metadata:
            meta.update(extra_metadata)
        meta.update(
            {
                "pending_approval_id": str(approval.id),
                "waiting_for_approval": True,
                "interrupt_id": interrupt_id,
                "checkpoint_id": checkpoint_id,
                "thread_id": thread_id,
            }
        )
        execution._metadata = meta

        investigation = self._session.get(Investigation, investigation_id)
        if investigation is not None and investigation.status not in (
            InvestigationStatus.CANCELLED,
            InvestigationStatus.COMPLETED,
            InvestigationStatus.FAILED,
            InvestigationStatus.REJECTED,
        ):
            investigation.status = InvestigationStatus.WAITING_FOR_APPROVAL

        self._session.add(
            InvestigationTimeline(
                investigation_id=investigation_id,
                execution_id=execution_id,
                stage=TimelineStage.WAITING_FOR_APPROVAL,
                status=TimelineStatus.PENDING,
                message=f"Paused before {requested_stage} awaiting human approval",
            )
        )
        self._session.commit()
        get_metrics_service().approval_requests_total.inc(stage=requested_stage)
        logger.info(
            "approval_requested",
            execution_id=str(execution_id),
            investigation_id=str(investigation_id),
            approval_id=str(approval.id),
            interrupt_id=interrupt_id,
            requested_stage=requested_stage,
        )
        return approval

    def approve(
        self,
        investigation_id: uuid.UUID,
        approval_id: uuid.UUID,
        actor: AuthenticatedActor,
        request: ApproveExecutionRequest,
    ) -> tuple[ApprovalDecisionResponse, uuid.UUID]:
        """Atomically record approval and enqueue an outbox dispatch row."""
        self._require_authorized_investigation(investigation_id, actor)
        approval = self._repo.get_by_id_for_investigation(
            approval_id, investigation_id, for_update=True
        )
        if approval is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Approval request not found",
            )

        execution = self._exec_repo.get_by_id(approval.execution_id, for_update=True)
        if execution is None or execution.investigation_id != investigation_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Execution not found",
            )

        if execution.status == ExecutionStatus.CANCELLED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Execution has already been cancelled",
            )
        if execution.status in _TERMINAL_EXECUTION_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Execution is already terminal ({execution.status.value})",
            )
        if approval.status != ApprovalStatus.PENDING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Approval request has already been decided ({approval.status.value})",
            )
        if execution.status != ExecutionStatus.WAITING_FOR_APPROVAL:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Execution is not awaiting approval (current status: {execution.status.value})"
                ),
            )

        now_utc = _current_db_time(self._session)
        decided_iso = now_utc.astimezone(UTC).isoformat()
        resume_decision = ApprovalResumeDecision(
            approval_id=approval.id,
            decision=ApprovalDecisionKind.APPROVED,
            decided_by=actor.user_id,
            decided_at=decided_iso,
            reason=None,
            note=request.note,
        )

        approval.status = ApprovalStatus.APPROVED
        approval.decided_at = now_utc
        approval.decided_by = actor.user_id
        approval.decision_note = request.note
        approval.decision_payload = resume_decision.model_dump(mode="json")

        meta = dict(execution._metadata or {})
        meta.update(
            {
                "waiting_for_approval": False,
                "approval_decision": ApprovalStatus.APPROVED.value,
                "approved_at": decided_iso,
            }
        )
        execution._metadata = meta
        execution.updated_at = now_utc

        max_attempts = get_settings().APPROVAL_DISPATCH_MAX_ATTEMPTS
        outbox = ApprovalDispatchOutbox(
            approval_id=approval.id,
            execution_id=execution.id,
            investigation_id=investigation_id,
            status=OutboxStatus.PENDING,
            attempts=0,
            max_attempts=max_attempts,
            next_attempt_at=now_utc,
        )
        self._repo.create_outbox(outbox)
        self._session.commit()

        get_metrics_service().approval_decisions_total.inc(decision=ApprovalStatus.APPROVED.value)
        logger.info(
            "approval_decided",
            execution_id=str(execution.id),
            investigation_id=str(investigation_id),
            approval_id=str(approval.id),
            decision=ApprovalStatus.APPROVED.value,
            outbox_id=str(outbox.id),
        )
        resp = ApprovalDecisionResponse(
            approval=_to_approval_response(approval, outbox),
            execution_status=execution.status,
            dispatch_status=outbox.status.value,
        )
        return resp, outbox.id

    def reject(
        self,
        investigation_id: uuid.UUID,
        approval_id: uuid.UUID,
        actor: AuthenticatedActor,
        request: RejectExecutionRequest,
    ) -> ApprovalDecisionResponse:
        """Atomically reject a paused execution and transition it to terminal ``REJECTED``."""
        investigation = self._require_authorized_investigation(investigation_id, actor)
        approval = self._repo.get_by_id_for_investigation(
            approval_id, investigation_id, for_update=True
        )
        if approval is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Approval request not found",
            )

        execution = self._exec_repo.get_by_id(approval.execution_id, for_update=True)
        if execution is None or execution.investigation_id != investigation_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Execution not found",
            )

        if execution.status == ExecutionStatus.CANCELLED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Execution has already been cancelled",
            )
        if execution.status in _TERMINAL_EXECUTION_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Execution is already terminal ({execution.status.value})",
            )
        if approval.status != ApprovalStatus.PENDING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Approval request has already been decided ({approval.status.value})",
            )
        if execution.status != ExecutionStatus.WAITING_FOR_APPROVAL:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Execution is not awaiting approval (current status: {execution.status.value})"
                ),
            )

        now_utc = _current_db_time(self._session)
        decided_iso = now_utc.astimezone(UTC).isoformat()
        resume_decision = ApprovalResumeDecision(
            approval_id=approval.id,
            decision=ApprovalDecisionKind.REJECTED,
            decided_by=actor.user_id,
            decided_at=decided_iso,
            reason=request.reason,
            note=request.note,
        )

        approval.status = ApprovalStatus.REJECTED
        approval.decided_at = now_utc
        approval.decided_by = actor.user_id
        approval.decision_reason = request.reason
        approval.decision_note = request.note
        approval.decision_payload = resume_decision.model_dump(mode="json")

        execution.status = ExecutionStatus.REJECTED
        execution.completed_at = now_utc
        execution.lease_expires_at = None
        execution.retry_after = None
        execution.updated_at = now_utc
        meta = dict(execution._metadata or {})
        meta.update(
            {
                "waiting_for_approval": False,
                "approval_decision": ApprovalStatus.REJECTED.value,
                "terminal_outcome": "rejected",
                "rejected_at": decided_iso,
                "rejection_reason": request.reason,
            }
        )
        execution._metadata = meta

        # Close open stages and open waiting timeline events cleanly
        stage_rows = list(
            self._session.scalars(
                select(ExecutionStage).where(ExecutionStage.execution_id == execution.id)
            )
        )
        for stage in stage_rows:
            if stage.status in (ExecutionStageStatus.PENDING, ExecutionStageStatus.RUNNING):
                stage.status = ExecutionStageStatus.SKIPPED
                stage.completed_at = now_utc
                if stage.started_at:
                    stage.duration_ms = int((now_utc - stage.started_at).total_seconds() * 1000)

        waiting_events = list(
            self._session.scalars(
                select(InvestigationTimeline).where(
                    InvestigationTimeline.execution_id == execution.id,
                    InvestigationTimeline.status.in_(
                        [TimelineStatus.PENDING, TimelineStatus.RUNNING]
                    ),
                )
            )
        )
        for ev in waiting_events:
            ev.status = TimelineStatus.FAILURE

        self._session.add(
            InvestigationTimeline(
                investigation_id=investigation_id,
                execution_id=execution.id,
                stage=TimelineStage.REJECTED,
                status=TimelineStatus.FAILURE,
                message=f"Execution rejected during human review: {request.reason[:200]}",
            )
        )
        investigation.status = InvestigationStatus.REJECTED
        self._session.commit()

        get_metrics_service().approval_decisions_total.inc(decision=ApprovalStatus.REJECTED.value)
        logger.info(
            "approval_decided",
            execution_id=str(execution.id),
            investigation_id=str(investigation_id),
            approval_id=str(approval.id),
            decision=ApprovalStatus.REJECTED.value,
        )
        return ApprovalDecisionResponse(
            approval=_to_approval_response(approval),
            execution_status=execution.status,
            dispatch_status="rejected",
        )

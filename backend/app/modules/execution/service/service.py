"""Execution service."""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from fastapi import HTTPException, status
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.modules.execution.domain.models import (
    Execution,
    ExecutionStage,
    ExecutionStageStatus,
    ExecutionStatus,
)
from app.modules.execution.ownership import (
    ExecutionOwnershipContext,
    is_execution_cancelled,
    verify_owned_execution_for_write,
)
from app.modules.execution.repository.repository import (
    ExecutionRepository,
    ExecutionStageRepository,
)
from app.modules.execution.schemas.request import (
    CreateExecutionRequest,
    UpdateExecutionRequest,
)
from app.modules.execution.schemas.response import (
    ExecutionResponse,
    ExecutionStageResponse,
)
from app.observability.logger import get_logger

logger = get_logger(__name__)

# Valid execution status transitions.  A terminal status can never move
# back to a non-terminal one, which prevents a finished (or failed)
# execution from being "resurrected" into a running state.
_ALLOWED_TRANSITIONS: dict[ExecutionStatus, set[ExecutionStatus]] = {
    ExecutionStatus.PENDING: {
        ExecutionStatus.PENDING,
        ExecutionStatus.RUNNING,
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
    },
    ExecutionStatus.RUNNING: {
        ExecutionStatus.RUNNING,
        ExecutionStatus.WAITING_FOR_APPROVAL,
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
    },
    ExecutionStatus.WAITING_FOR_APPROVAL: {
        ExecutionStatus.WAITING_FOR_APPROVAL,
        ExecutionStatus.RUNNING,
        ExecutionStatus.REJECTED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.COMPLETED: {ExecutionStatus.COMPLETED},
    ExecutionStatus.FAILED: {ExecutionStatus.FAILED},
    ExecutionStatus.CANCELLED: {ExecutionStatus.CANCELLED},
    ExecutionStatus.REJECTED: {ExecutionStatus.REJECTED},
}

_TERMINAL_STATUSES = (
    ExecutionStatus.COMPLETED,
    ExecutionStatus.FAILED,
    ExecutionStatus.CANCELLED,
    ExecutionStatus.REJECTED,
)


class ExecutionService:
    """Encapsulates execution business logic."""

    def __init__(self, session: Session) -> None:
        self._repository = ExecutionRepository(session)
        self._session = session

    def has_active_execution(self, investigation_id: uuid.UUID) -> bool:
        """Return ``True`` if the investigation has a non-terminal active execution."""
        stmt = (
            select(Execution)
            .where(
                Execution.investigation_id == investigation_id,
                Execution.status.in_(
                    [
                        ExecutionStatus.PENDING,
                        ExecutionStatus.RUNNING,
                        ExecutionStatus.WAITING_FOR_APPROVAL,
                    ]
                ),
            )
            .limit(1)
            .with_for_update()
        )
        return self._session.scalar(stmt) is not None

    def create_execution(
        self,
        investigation_id: uuid.UUID,
        request: CreateExecutionRequest,
        *,
        initial_metadata: dict | None = None,
    ) -> ExecutionResponse:
        """Create a new execution in PENDING status.

        Translates ``uq_executions_active_per_investigation`` integrity
        conflicts into HTTP ``409 Conflict``.
        """
        execution = Execution(
            investigation_id=investigation_id,
            status=ExecutionStatus.PENDING,
            trigger=request.trigger,
            created_by=request.created_by,
            _metadata=dict(initial_metadata) if initial_metadata else {},
        )
        try:
            saved = self._repository.create(execution)
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An execution is already in progress for this investigation",
            ) from exc
        return ExecutionResponse.model_validate(saved)

    def claim_execution(
        self,
        execution_id: uuid.UUID,
        *,
        owner_token: str,
        lease_ttl_seconds: float,
        now: datetime | None = None,
    ) -> ExecutionOwnershipContext | None:
        """Atomically acquire or reclaim the worker lease for *execution_id*."""
        return self._repository.claim_execution(
            execution_id,
            owner_token=owner_token,
            lease_ttl_seconds=lease_ttl_seconds,
            now=now,
        )

    def claim_execution_for_approval(
        self,
        execution_id: uuid.UUID,
        *,
        approval_id: uuid.UUID,
        owner_token: str,
        lease_ttl_seconds: float,
        now: datetime | None = None,
    ) -> ExecutionOwnershipContext | None:
        """Atomically claim a ``WAITING_FOR_APPROVAL`` execution backed by an approval."""
        return self._repository.claim_execution_for_approval(
            execution_id,
            approval_id=approval_id,
            owner_token=owner_token,
            lease_ttl_seconds=lease_ttl_seconds,
            now=now,
        )

    def renew_lease(
        self,
        ownership: ExecutionOwnershipContext,
        *,
        lease_ttl_seconds: float,
        now: datetime | None = None,
    ) -> datetime | None:
        """Extend the worker lease iff *ownership* still matches the DB row."""
        return self._repository.renew_lease(
            ownership,
            lease_ttl_seconds=lease_ttl_seconds,
            now=now,
        )

    def is_cancelled(self, execution_id: uuid.UUID) -> bool:
        """Return ``True`` if the execution status in DB is ``CANCELLED``."""
        return is_execution_cancelled(self._session, execution_id)

    def get_execution(
        self,
        execution_id: uuid.UUID,
    ) -> ExecutionResponse | None:
        """Return an execution by id, or ``None``."""
        execution = self._repository.get_by_id(execution_id)
        if execution is None:
            return None
        return ExecutionResponse.model_validate(execution)

    def list_executions(
        self,
        investigation_id: uuid.UUID,
    ) -> Sequence[ExecutionResponse]:
        """Return all executions for an investigation."""
        executions = self._repository.list_by_investigation(investigation_id)
        return [ExecutionResponse.model_validate(e) for e in executions]

    def update_execution(
        self,
        execution_id: uuid.UUID,
        request: UpdateExecutionRequest,
        *,
        ownership: ExecutionOwnershipContext | None = None,
    ) -> ExecutionResponse | None:
        """Update an execution's status.

        Automatically sets ``started_at`` when transitioning to RUNNING
        and ``completed_at`` (while clearing ``lease_expires_at``) when
        transitioning to a terminal state (COMPLETED, FAILED, CANCELLED).

        When *ownership* is provided, verifies the active worker lease
        before mutating the execution row.

        Returns ``None`` when the execution does not exist.
        """
        verify_owned_execution_for_write(self._session, ownership)
        if ownership is None and isinstance(self._session, Session):
            execution = self._repository.get_by_id(execution_id, for_update=True)
        else:
            execution = self._repository.get_by_id(execution_id)
        if execution is None:
            return None

        if request.status is not None and request.status != execution.status:
            allowed = _ALLOWED_TRANSITIONS.get(execution.status, set())
            if request.status not in allowed:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=(
                        f"Invalid execution status transition: "
                        f"{execution.status.value} -> {request.status.value}"
                    ),
                )
            execution.status = request.status
            if request.status == ExecutionStatus.RUNNING and execution.started_at is None:
                execution.started_at = datetime.now(UTC)
            if request.status in _TERMINAL_STATUSES:
                now_utc = datetime.now(UTC)
                execution.completed_at = now_utc
                execution.lease_expires_at = None
                execution.retry_after = None
                if request.status == ExecutionStatus.CANCELLED:
                    bind = self._session.get_bind()
                    if sa_inspect(bind).has_table("execution_approvals"):
                        from app.modules.approval.domain.models import (
                            ApprovalDispatchOutbox,
                            ApprovalStatus,
                            ExecutionApproval,
                            OutboxStatus,
                        )

                        open_approvals = list(
                            self._session.scalars(
                                select(ExecutionApproval)
                                .where(
                                    ExecutionApproval.execution_id == execution.id,
                                    ExecutionApproval.status == ApprovalStatus.PENDING,
                                )
                                .with_for_update()
                            ).all()
                        )
                        for app_row in open_approvals:
                            app_row.status = ApprovalStatus.CANCELLED
                            app_row.decided_at = now_utc
                            app_row.decided_by = app_row.decided_by or "system:cancelled"
                            app_row.decision_reason = "Execution cancelled"
                        if sa_inspect(bind).has_table("approval_dispatch_outbox"):
                            pending_outbox = list(
                                self._session.scalars(
                                    select(ApprovalDispatchOutbox)
                                    .where(
                                        ApprovalDispatchOutbox.execution_id == execution.id,
                                        ApprovalDispatchOutbox.status.in_(
                                            [OutboxStatus.PENDING, OutboxStatus.DISPATCHED]
                                        ),
                                    )
                                    .with_for_update()
                                ).all()
                            )
                            for ob in pending_outbox:
                                ob.status = OutboxStatus.FAILED
                                ob.last_error = "execution_cancelled"

        updated = self._repository.update(execution)
        self._session.commit()
        return ExecutionResponse.model_validate(updated)

    def update_metadata(
        self,
        execution_id: uuid.UUID,
        metadata: dict,
        *,
        ownership: ExecutionOwnershipContext | None = None,
    ) -> bool:
        """Merge metadata into an execution's JSONB column.

        Returns ``True`` if the execution was found and updated.
        """
        verify_owned_execution_for_write(self._session, ownership)
        execution = self._repository.get_by_id(execution_id)
        if execution is None:
            return False
        current = dict(execution._metadata or {})
        current.update(metadata)
        execution._metadata = current
        self._repository.update(execution)
        self._session.commit()
        return True


class ExecutionStageService:
    """Encapsulates execution-stage business logic.

    Implements ``StageRecorder`` protocol so the pipeline runner can
    record stage lifecycle events without depending on SQLAlchemy.
    """

    def __init__(
        self,
        session: Session,
        ownership: ExecutionOwnershipContext | None = None,
    ) -> None:
        self._repository = ExecutionStageRepository(session)
        self._session = session
        self._ownership = ownership

    def set_ownership(self, ownership: ExecutionOwnershipContext | None) -> None:
        """Bind or replace the active worker ownership fence."""
        self._ownership = ownership

    async def record_started(
        self,
        execution_id: uuid.UUID,
        stage_name: str,
        attempt: int,
    ) -> None:
        """Record that a stage attempt has begun.

        Each stage keeps exactly one row per execution: when a retry
        begins (within a pipeline run or across a worker crash +
        requeue) the existing row is reset to ``RUNNING`` for the new
        attempt instead of inserting a duplicate.  This guarantees the
        recorded stage state always stays consistent with the
        execution's terminal state.
        """
        now = datetime.now(UTC)
        verify_owned_execution_for_write(self._session, self._ownership)
        stage = self._repository.get_latest_stage(execution_id, stage_name)
        if stage is None:
            stage = ExecutionStage(
                execution_id=execution_id,
                stage_name=stage_name,
                status=ExecutionStageStatus.RUNNING,
                attempt=attempt,
                started_at=now,
            )
            self._repository.create(stage)
        else:
            stage.status = ExecutionStageStatus.RUNNING
            stage.attempt = attempt
            stage.started_at = now
            stage.completed_at = None
            stage.duration_ms = None
            stage.error_message = None
            stage._metadata = None
            self._repository.update(stage)
        self._session.commit()
        logger.info(
            "stage_started",
            execution_id=str(execution_id),
            stage=stage_name,
            attempt=attempt,
        )

    async def record_completed(
        self,
        execution_id: uuid.UUID,
        stage_name: str,
        metadata: dict | None = None,
    ) -> None:
        """Record that a stage attempt completed successfully.

        When *metadata* is provided the stage is recorded as
        ``PARTIAL_SUCCESS`` and the metadata is persisted in the
        stage's JSONB column.
        """
        verify_owned_execution_for_write(self._session, self._ownership)
        stage = self._repository.get_active_stage(execution_id, stage_name)
        if stage is None:
            logger.warning(
                "stage_not_found_for_completion",
                execution_id=str(execution_id),
                stage=stage_name,
            )
            return
        now = datetime.now(UTC)
        if metadata is not None:
            stage.status = ExecutionStageStatus.PARTIAL_SUCCESS
            stage._metadata = metadata
        else:
            stage.status = ExecutionStageStatus.COMPLETED
        stage.completed_at = now
        if stage.started_at:
            stage.duration_ms = int((now - stage.started_at).total_seconds() * 1000)
        self._repository.update(stage)
        self._session.commit()

    async def record_skipped(
        self,
        execution_id: uuid.UUID,
        stage_name: str,
    ) -> None:
        """Record that a stage was intentionally skipped."""
        verify_owned_execution_for_write(self._session, self._ownership)
        stage = self._repository.get_active_stage(execution_id, stage_name)
        if stage is None:
            logger.warning(
                "stage_not_found_for_skip",
                execution_id=str(execution_id),
                stage=stage_name,
            )
            return
        now = datetime.now(UTC)
        stage.status = ExecutionStageStatus.SKIPPED
        stage.completed_at = now
        if stage.started_at:
            stage.duration_ms = int((now - stage.started_at).total_seconds() * 1000)
        self._repository.update(stage)
        self._session.commit()

    async def record_failed(
        self,
        execution_id: uuid.UUID,
        stage_name: str,
        error_message: str,
    ) -> None:
        """Record that a stage attempt failed."""
        verify_owned_execution_for_write(self._session, self._ownership)
        stage = self._repository.get_active_stage(execution_id, stage_name)
        if stage is None:
            logger.warning(
                "stage_not_found_for_failure",
                execution_id=str(execution_id),
                stage=stage_name,
            )
            return
        now = datetime.now(UTC)
        stage.status = ExecutionStageStatus.FAILED
        stage.completed_at = now
        if stage.started_at:
            stage.duration_ms = int((now - stage.started_at).total_seconds() * 1000)
        stage.error_message = error_message
        self._repository.update(stage)
        self._session.commit()

    async def rollback(self) -> None:
        """Roll back the session, discarding a failed transaction.

        The pipeline runner invokes this after a stage raises so the next
        attempt starts from a clean transaction instead of inheriting a
        ``PendingRollbackError``.
        """
        self._session.rollback()

    def list_stages(
        self,
        execution_id: uuid.UUID,
    ) -> Sequence[ExecutionStageResponse]:
        """Return all stages for an execution, oldest first."""
        stages = self._repository.list_by_execution(execution_id)
        return [ExecutionStageResponse.model_validate(s) for s in stages]

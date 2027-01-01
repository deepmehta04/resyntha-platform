"""Execution repository."""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from app.modules.execution.domain.models import (
    Execution,
    ExecutionStage,
    ExecutionStageStatus,
    ExecutionStatus,
)
from app.modules.execution.ownership import (
    ExecutionOwnershipContext,
    _current_db_time,
)


def _resolve_now(session: Session, now: datetime | None) -> datetime:
    return now if now is not None else _current_db_time(session)


class ExecutionRepository:
    """Persistence gateway for ``Execution`` aggregates."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, execution: Execution) -> Execution:
        """Persist a new execution and return it with its generated id."""
        self._session.add(execution)
        self._session.flush()
        self._session.refresh(execution)
        return execution

    def get_by_id(
        self,
        execution_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> Execution | None:
        """Return an execution by primary key, optionally acquiring ``FOR UPDATE``."""
        if for_update:
            stmt = select(Execution).where(Execution.id == execution_id).with_for_update()
            return self._session.scalars(stmt.execution_options(populate_existing=True)).first()
        return self._session.get(Execution, execution_id)

    def list_by_investigation(
        self,
        investigation_id: uuid.UUID,
    ) -> Sequence[Execution]:
        """Return all executions for an investigation, newest first."""
        stmt = (
            select(Execution)
            .where(Execution.investigation_id == investigation_id)
            .order_by(Execution.created_at.desc())
        )
        return self._session.scalars(stmt).all()

    def update(self, execution: Execution) -> Execution:
        """Flush changes made to an already-attached execution."""
        self._session.flush()
        self._session.refresh(execution)
        return execution

    def claim_execution(
        self,
        execution_id: uuid.UUID,
        *,
        owner_token: str,
        lease_ttl_seconds: float,
        now: datetime | None = None,
    ) -> ExecutionOwnershipContext | None:
        """Atomically claim a PENDING or reclaimable RUNNING execution.

        Succeeds iff the row is ``PENDING``, or ``RUNNING`` with either no
        owner token (staged for recovery) or an expired lease.  Increments
        ``ownership_version`` and ``attempt_number`` monotonically in one SQL
        statement and returns an ``ExecutionOwnershipContext``, or ``None``
        when held by another active worker or already terminal.
        """
        current_time = _resolve_now(self._session, now)
        expires_at = current_time + timedelta(seconds=lease_ttl_seconds)

        stmt = (
            update(Execution)
            .where(
                Execution.id == execution_id,
                or_(
                    (Execution.status == ExecutionStatus.PENDING)
                    & or_(
                        Execution.retry_after.is_(None),
                        Execution.retry_after <= current_time,
                    ),
                    (Execution.status == ExecutionStatus.RUNNING)
                    & or_(
                        (Execution.owner_token.is_(None))
                        & or_(
                            Execution.retry_after.is_(None),
                            Execution.retry_after <= current_time,
                        ),
                        Execution.lease_expires_at.is_(None),
                        Execution.lease_expires_at < current_time,
                    ),
                ),
            )
            .values(
                status=ExecutionStatus.RUNNING,
                started_at=func.coalesce(Execution.started_at, current_time),
                owner_token=owner_token,
                lease_expires_at=expires_at,
                heartbeat_at=current_time,
                retry_after=None,
                ownership_version=Execution.ownership_version + 1,
                attempt_number=Execution.attempt_number + 1,
                updated_at=current_time,
            )
            .execution_options(synchronize_session=False)
            .returning(Execution.ownership_version, Execution.attempt_number)
        )
        row = self._session.execute(stmt).first()
        if row is None:
            return None

        self._session.commit()
        self._session.expire_all()
        ownership_version, attempt_number = int(row[0]), int(row[1])
        return ExecutionOwnershipContext(
            execution_id=execution_id,
            owner_token=owner_token,
            ownership_version=ownership_version,
            attempt_number=attempt_number,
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
        """Atomically claim a ``WAITING_FOR_APPROVAL`` or reclaimable ``RUNNING`` execution.

        Succeeds iff a matching ``ExecutionApproval(id=approval_id, status=APPROVED)``
        exists for *execution_id* and the execution is either awaiting resume
        (``WAITING_FOR_APPROVAL``) or reclaimable in ``RUNNING`` (e.g. crash
        after resume claim before graph finished).
        """
        from app.modules.approval.domain.models import ApprovalStatus, ExecutionApproval

        current_time = _resolve_now(self._session, now)
        expires_at = current_time + timedelta(seconds=lease_ttl_seconds)

        approved_exists = (
            select(ExecutionApproval.id)
            .where(
                ExecutionApproval.id == approval_id,
                ExecutionApproval.execution_id == execution_id,
                ExecutionApproval.status == ApprovalStatus.APPROVED,
            )
            .exists()
        )

        stmt = (
            update(Execution)
            .where(
                Execution.id == execution_id,
                approved_exists,
                or_(
                    Execution.status == ExecutionStatus.WAITING_FOR_APPROVAL,
                    (Execution.status == ExecutionStatus.RUNNING)
                    & or_(
                        (Execution.owner_token.is_(None))
                        & or_(
                            Execution.retry_after.is_(None),
                            Execution.retry_after <= current_time,
                        ),
                        Execution.lease_expires_at.is_(None),
                        Execution.lease_expires_at < current_time,
                    ),
                ),
            )
            .values(
                status=ExecutionStatus.RUNNING,
                started_at=func.coalesce(Execution.started_at, current_time),
                owner_token=owner_token,
                lease_expires_at=expires_at,
                heartbeat_at=current_time,
                retry_after=None,
                ownership_version=Execution.ownership_version + 1,
                attempt_number=Execution.attempt_number + 1,
                updated_at=current_time,
            )
            .execution_options(synchronize_session=False)
            .returning(Execution.ownership_version, Execution.attempt_number)
        )
        row = self._session.execute(stmt).first()
        if row is None:
            return None

        self._session.commit()
        self._session.expire_all()
        ownership_version, attempt_number = int(row[0]), int(row[1])
        return ExecutionOwnershipContext(
            execution_id=execution_id,
            owner_token=owner_token,
            ownership_version=ownership_version,
            attempt_number=attempt_number,
        )

    def renew_lease(
        self,
        ownership: ExecutionOwnershipContext,
        *,
        lease_ttl_seconds: float,
        now: datetime | None = None,
    ) -> datetime | None:
        """Renew ``heartbeat_at`` and ``lease_expires_at`` iff still owner.

        Returns the new ``lease_expires_at`` timestamp, or ``None`` if the
        execution was reclaimed, cancelled, or finalized.
        """
        current_time = _resolve_now(self._session, now)
        new_expiry = current_time + timedelta(seconds=lease_ttl_seconds)

        stmt = (
            update(Execution)
            .where(
                Execution.id == ownership.execution_id,
                Execution.status == ExecutionStatus.RUNNING,
                Execution.owner_token == ownership.owner_token,
                Execution.ownership_version == ownership.ownership_version,
            )
            .values(
                heartbeat_at=current_time,
                lease_expires_at=new_expiry,
                updated_at=current_time,
            )
            .execution_options(synchronize_session=False)
            .returning(Execution.lease_expires_at)
        )
        renewed_expiry = self._session.execute(stmt).scalar_one_or_none()
        if renewed_expiry is None:
            self._session.rollback()
            return None

        self._session.commit()
        self._session.expire_all()
        if renewed_expiry.tzinfo is None:
            return renewed_expiry.replace(tzinfo=UTC)
        return renewed_expiry

    def list_stale_running(
        self,
        *,
        now: datetime | None = None,
        limit: int = 50,
        exclude_ids: Sequence[uuid.UUID] | None = None,
    ) -> Sequence[Execution]:
        """Return RUNNING executions whose lease has expired or is unset."""
        current_time = _resolve_now(self._session, now)
        stmt = select(Execution).where(
            Execution.status == ExecutionStatus.RUNNING,
            or_(
                Execution.lease_expires_at.is_(None),
                Execution.lease_expires_at < current_time,
            ),
        )
        if exclude_ids:
            stmt = stmt.where(Execution.id.notin_(list(exclude_ids)))
        stmt = (
            stmt.order_by(Execution.lease_expires_at.asc().nulls_first())
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        return self._session.scalars(stmt).all()

    def stage_for_requeue(
        self,
        execution_id: uuid.UUID,
        *,
        expected_version: int,
        grace_seconds: float = 30.0,
        retry_delay_seconds: float = 0.0,
        now: datetime | None = None,
    ) -> int | None:
        """Invalidate the stalled owner fence and mark execution reclaimable.

        Clears ``owner_token`` (fencing out any stalled worker immediately),
        increments ``ownership_version``, sets optional ``retry_after`` when
        deferring an ARQ retry so early duplicate deliveries cannot bypass
        exponential backoff, and pushes ``lease_expires_at`` out by
        ``grace_seconds`` so recovery sweeps do not double-enqueue while the
        retry waits.  Returns the new ``ownership_version`` when staged, or
        ``None``.
        """
        current_time = _resolve_now(self._session, now)
        grace_expiry = current_time + timedelta(seconds=grace_seconds)
        retry_after = (
            current_time + timedelta(seconds=retry_delay_seconds)
            if retry_delay_seconds > 0
            else None
        )
        stmt = (
            update(Execution)
            .where(
                Execution.id == execution_id,
                Execution.status == ExecutionStatus.RUNNING,
                Execution.ownership_version == expected_version,
            )
            .values(
                owner_token=None,
                ownership_version=Execution.ownership_version + 1,
                lease_expires_at=grace_expiry,
                retry_after=retry_after,
                updated_at=current_time,
            )
            .execution_options(synchronize_session=False)
            .returning(Execution.ownership_version)
        )
        new_version = self._session.execute(stmt).scalar_one_or_none()
        return int(new_version) if new_version is not None else None

    def expire_requeue_grace(
        self,
        execution_id: uuid.UUID,
        *,
        expected_version: int,
        now: datetime | None = None,
    ) -> bool:
        """Immediately expire recovery grace window when Redis enqueue fails.

        Guarded by ``status = RUNNING AND owner_token IS NULL AND
        ownership_version = expected_version`` so an intervening worker claim
        cannot be disrupted.
        """
        current_time = _resolve_now(self._session, now)
        stmt = (
            update(Execution)
            .where(
                Execution.id == execution_id,
                Execution.status == ExecutionStatus.RUNNING,
                Execution.owner_token.is_(None),
                Execution.ownership_version == expected_version,
            )
            .values(
                lease_expires_at=current_time - timedelta(seconds=1),
                retry_after=None,
                updated_at=current_time,
            )
            .execution_options(synchronize_session=False)
            .returning(Execution.id)
        )
        return self._session.execute(stmt).scalar_one_or_none() is not None

    def list_stale_pending(
        self,
        *,
        pending_timeout_seconds: float = 120.0,
        now: datetime | None = None,
        limit: int = 50,
        exclude_ids: Sequence[uuid.UUID] | None = None,
    ) -> Sequence[Execution]:
        """Return abandoned PENDING executions eligible for reconciliation.

        Matches:
        - Never-staged PENDING rows older than ``pending_timeout_seconds``
          (``lease_expires_at IS NULL AND created_at < now - timeout``).
        - Previously staged PENDING rows whose recovery grace window has
          expired (``lease_expires_at IS NOT NULL AND lease_expires_at < now``).
        """
        current_time = _resolve_now(self._session, now)
        stale_cutoff = current_time - timedelta(seconds=pending_timeout_seconds)
        stmt = select(Execution).where(
            Execution.status == ExecutionStatus.PENDING,
            or_(
                (Execution.lease_expires_at.is_not(None))
                & (Execution.lease_expires_at < current_time),
                (Execution.lease_expires_at.is_(None)) & (Execution.created_at < stale_cutoff),
            ),
        )
        if exclude_ids:
            stmt = stmt.where(Execution.id.notin_(list(exclude_ids)))
        stmt = (
            stmt.order_by(Execution.created_at.asc()).limit(limit).with_for_update(skip_locked=True)
        )
        return self._session.scalars(stmt).all()

    def stage_pending_for_requeue(
        self,
        execution_id: uuid.UUID,
        *,
        expected_version: int,
        current_metadata: dict | None,
        grace_seconds: float = 60.0,
        now: datetime | None = None,
    ) -> tuple[int, int] | None:
        """Record a bounded pending recovery attempt and push back eligibility.

        Keeps status ``PENDING`` so any live worker receiving the job can claim
        it immediately via ``claim_execution()``, while setting
        ``lease_expires_at`` to ``now + grace_seconds`` so concurrent sweeps do
        not repeatedly re-enqueue the same row.  Returns
        ``(new_ownership_version, new_pending_attempts)`` or ``None``.
        """
        current_time = _resolve_now(self._session, now)
        grace_expiry = current_time + timedelta(seconds=grace_seconds)
        updated_meta = dict(current_metadata or {})
        raw_prev = updated_meta.get("pending_recovery_attempts", 0)
        prev_attempts = (
            raw_prev if isinstance(raw_prev, int) and not isinstance(raw_prev, bool) else 0
        )
        next_attempts = prev_attempts + 1
        updated_meta["pending_recovery_attempts"] = next_attempts
        updated_meta["last_pending_recovery_at"] = current_time.isoformat()

        stmt = (
            update(Execution)
            .where(
                Execution.id == execution_id,
                Execution.status == ExecutionStatus.PENDING,
                Execution.ownership_version == expected_version,
            )
            .values(
                ownership_version=Execution.ownership_version + 1,
                lease_expires_at=grace_expiry,
                _metadata=updated_meta,
                updated_at=current_time,
            )
            .execution_options(synchronize_session=False)
            .returning(Execution.ownership_version)
        )
        new_version = self._session.execute(stmt).scalar_one_or_none()
        if new_version is None:
            return None
        return int(new_version), next_attempts

    def expire_pending_requeue_grace(
        self,
        execution_id: uuid.UUID,
        *,
        expected_version: int,
        now: datetime | None = None,
    ) -> bool:
        """Expire a PENDING recovery grace window immediately after Redis failure."""
        current_time = _resolve_now(self._session, now)
        stmt = (
            update(Execution)
            .where(
                Execution.id == execution_id,
                Execution.status == ExecutionStatus.PENDING,
                Execution.ownership_version == expected_version,
            )
            .values(
                lease_expires_at=current_time - timedelta(seconds=1),
                updated_at=current_time,
            )
            .execution_options(synchronize_session=False)
            .returning(Execution.id)
        )
        return self._session.execute(stmt).scalar_one_or_none() is not None


class ExecutionStageRepository:
    """Persistence gateway for ``ExecutionStage`` aggregates."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, stage: ExecutionStage) -> ExecutionStage:
        """Persist a new stage record and return it."""
        self._session.add(stage)
        self._session.flush()
        self._session.refresh(stage)
        return stage

    def get_by_id(self, stage_id: uuid.UUID) -> ExecutionStage | None:
        """Return a stage by primary key, or ``None``."""
        return self._session.get(ExecutionStage, stage_id)

    def get_latest_stage(
        self,
        execution_id: uuid.UUID,
        stage_name: str,
    ) -> ExecutionStage | None:
        """Return the most recent stage row for the given execution and stage
        name (any status), or ``None``."""
        stmt = (
            select(ExecutionStage)
            .where(
                ExecutionStage.execution_id == execution_id,
                ExecutionStage.stage_name == stage_name,
            )
            .order_by(ExecutionStage.created_at.desc())
            .limit(1)
        )
        return self._session.scalar(stmt)

    def get_active_stage(
        self,
        execution_id: uuid.UUID,
        stage_name: str,
    ) -> ExecutionStage | None:
        """Return the most recent non-terminal stage for the given execution
        and stage name, or ``None``."""
        stmt = (
            select(ExecutionStage)
            .where(
                ExecutionStage.execution_id == execution_id,
                ExecutionStage.stage_name == stage_name,
                ExecutionStage.status.in_(
                    [ExecutionStageStatus.PENDING, ExecutionStageStatus.RUNNING]
                ),
            )
            .order_by(ExecutionStage.created_at.desc())
            .limit(1)
        )
        return self._session.scalar(stmt)

    def list_by_execution(
        self,
        execution_id: uuid.UUID,
    ) -> Sequence[ExecutionStage]:
        """Return all stages for an execution, ordered by creation time."""
        stmt = (
            select(ExecutionStage)
            .where(ExecutionStage.execution_id == execution_id)
            .order_by(ExecutionStage.created_at.asc())
        )
        return self._session.scalars(stmt).all()

    def update(self, stage: ExecutionStage) -> ExecutionStage:
        """Flush changes to an already-attached stage."""
        self._session.flush()
        self._session.refresh(stage)
        return stage

"""Persistence repository for ``ExecutionApproval`` and ``ApprovalDispatchOutbox``."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.modules.approval.domain.models import (
    ApprovalDispatchOutbox,
    ApprovalStatus,
    ExecutionApproval,
    OutboxStatus,
)
from app.modules.execution.ownership import _current_db_time


class ApprovalRepository:
    """Data-access gateway for approval checkpoints and outbox dispatch entries."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_approval(self, approval: ExecutionApproval) -> ExecutionApproval:
        self._session.add(approval)
        self._session.flush()
        self._session.refresh(approval)
        return approval

    def create_outbox(self, entry: ApprovalDispatchOutbox) -> ApprovalDispatchOutbox:
        self._session.add(entry)
        self._session.flush()
        self._session.refresh(entry)
        return entry

    def get_by_id(
        self,
        approval_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> ExecutionApproval | None:
        if for_update:
            stmt = (
                select(ExecutionApproval)
                .where(ExecutionApproval.id == approval_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            return self._session.scalars(stmt).first()
        return self._session.get(ExecutionApproval, approval_id)

    def get_by_id_for_investigation(
        self,
        approval_id: uuid.UUID,
        investigation_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> ExecutionApproval | None:
        stmt = select(ExecutionApproval).where(
            ExecutionApproval.id == approval_id,
            ExecutionApproval.investigation_id == investigation_id,
        )
        if for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return self._session.scalars(stmt).first()

    def get_by_execution_and_interrupt(
        self,
        execution_id: uuid.UUID,
        interrupt_id: str,
        *,
        for_update: bool = False,
    ) -> ExecutionApproval | None:
        stmt = select(ExecutionApproval).where(
            ExecutionApproval.execution_id == execution_id,
            ExecutionApproval.interrupt_id == interrupt_id,
        )
        if for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return self._session.scalars(stmt).first()

    def get_pending_for_execution(
        self,
        execution_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> ExecutionApproval | None:
        stmt = select(ExecutionApproval).where(
            ExecutionApproval.execution_id == execution_id,
            ExecutionApproval.status == ApprovalStatus.PENDING,
        )
        if for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return self._session.scalars(stmt).first()

    def get_latest_approved_for_execution(
        self,
        execution_id: uuid.UUID,
    ) -> ExecutionApproval | None:
        stmt = (
            select(ExecutionApproval)
            .where(
                ExecutionApproval.execution_id == execution_id,
                ExecutionApproval.status == ApprovalStatus.APPROVED,
            )
            .order_by(ExecutionApproval.decided_at.desc(), ExecutionApproval.created_at.desc())
            .limit(1)
        )
        return self._session.scalars(stmt).first()

    def list_by_investigation(
        self,
        investigation_id: uuid.UUID,
        *,
        status: ApprovalStatus | None = None,
    ) -> Sequence[ExecutionApproval]:
        stmt = select(ExecutionApproval).where(
            ExecutionApproval.investigation_id == investigation_id,
        )
        if status is not None:
            stmt = stmt.where(ExecutionApproval.status == status)
        stmt = stmt.order_by(ExecutionApproval.requested_at.desc())
        return self._session.scalars(stmt).all()

    def get_outbox_by_id(
        self,
        outbox_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> ApprovalDispatchOutbox | None:
        if for_update:
            stmt = (
                select(ApprovalDispatchOutbox)
                .where(ApprovalDispatchOutbox.id == outbox_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            return self._session.scalars(stmt).first()
        return self._session.get(ApprovalDispatchOutbox, outbox_id)

    def get_outbox_for_approval(
        self,
        approval_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> ApprovalDispatchOutbox | None:
        stmt = select(ApprovalDispatchOutbox).where(
            ApprovalDispatchOutbox.approval_id == approval_id,
        )
        if for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return self._session.scalars(stmt).first()

    def list_outbox_by_approval_ids(
        self,
        approval_ids: Sequence[uuid.UUID],
    ) -> dict[uuid.UUID, ApprovalDispatchOutbox]:
        if not approval_ids:
            return {}
        rows = self._session.scalars(
            select(ApprovalDispatchOutbox).where(
                ApprovalDispatchOutbox.approval_id.in_(list(approval_ids))
            )
        ).all()
        return {row.approval_id: row for row in rows}

    def list_due_outbox(
        self,
        *,
        stale_dispatched_seconds: float = 60.0,
        now: datetime | None = None,
        limit: int = 50,
        exclude_ids: Sequence[uuid.UUID] | None = None,
    ) -> Sequence[ApprovalDispatchOutbox]:
        """Return due PENDING or stale DISPATCHED outbox rows for worker dispatch."""
        current_time = now if now is not None else _current_db_time(self._session)
        stale_cutoff = current_time - timedelta(seconds=stale_dispatched_seconds)

        stmt = select(ApprovalDispatchOutbox).where(
            or_(
                and_(
                    ApprovalDispatchOutbox.status == OutboxStatus.PENDING,
                    ApprovalDispatchOutbox.next_attempt_at <= current_time,
                ),
                and_(
                    ApprovalDispatchOutbox.status == OutboxStatus.DISPATCHED,
                    ApprovalDispatchOutbox.dispatched_at.is_not(None),
                    ApprovalDispatchOutbox.dispatched_at < stale_cutoff,
                ),
            )
        )
        if exclude_ids:
            stmt = stmt.where(ApprovalDispatchOutbox.id.notin_(list(exclude_ids)))
        stmt = (
            stmt.order_by(ApprovalDispatchOutbox.next_attempt_at.asc())
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        return self._session.scalars(stmt).all()

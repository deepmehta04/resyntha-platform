"""Execution ownership context and PostgreSQL row-level fencing helpers."""

from __future__ import annotations

import os
import socket
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.execution.exceptions import (
    ExecutionCancelledError,
    StaleOwnershipError,
)


def _current_db_time(session: Session) -> datetime:
    """Return authoritative DB wall-clock UTC time (PostgreSQL ``clock_timestamp``)."""
    try:
        bind = session.get_bind()
    except Exception:
        bind = getattr(session, "bind", None)
    dialect_name = getattr(getattr(bind, "dialect", None), "name", None)
    if dialect_name == "postgresql":
        db_now = session.scalar(select(func.clock_timestamp()))
        if isinstance(db_now, datetime):
            return db_now if db_now.tzinfo is not None else db_now.replace(tzinfo=UTC)
    return datetime.now(UTC)


@dataclass(frozen=True)
class ExecutionOwnershipContext:
    """Immutable ownership lease handle held by the claiming worker."""

    execution_id: uuid.UUID
    owner_token: str
    ownership_version: int
    attempt_number: int = 1


def generate_owner_token() -> str:
    """Generate a unique worker-attempt owner token."""
    host = socket.gethostname()[:48]
    pid = os.getpid()
    nonce = uuid.uuid4().hex[:16]
    return f"{host}:{pid}:{nonce}"


def verify_owned_execution_for_write(
    session: Session,
    ownership: ExecutionOwnershipContext | None,
    *,
    now: datetime | None = None,
) -> None:
    """Verify inside the caller's transaction that *ownership* still holds.

    When ``ownership`` is ``None`` (manual REST CRUD calls or unit tests
    outside a worker claim), this check is a no-op.  When an ownership
    handle is supplied, acquires ``FOR UPDATE`` on the parent ``executions``
    row so a concurrent reclaim cannot slip in between verification and the
    child write (artifacts, extractions, stage transitions, or finalization),
    and checks:
    - Execution exists and is still ``RUNNING`` (not cancelled or terminal).
    - ``owner_token`` and ``ownership_version`` match the active lease.
    - ``lease_expires_at`` is present and has not expired relative to
      authoritative PostgreSQL ``clock_timestamp()`` wall-clock time.
    """
    if ownership is None:
        return

    current_time = now or _current_db_time(session)

    stmt = (
        select(
            Execution.status,
            Execution.owner_token,
            Execution.ownership_version,
            Execution.lease_expires_at,
        )
        .where(Execution.id == ownership.execution_id)
        .with_for_update()
    )
    row = session.execute(stmt).first()
    if row is None:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            reason="execution_not_found",
        )

    exec_status, current_token, current_version, lease_expires_at = row
    if exec_status == ExecutionStatus.CANCELLED:
        raise ExecutionCancelledError(ownership.execution_id)
    if exec_status != ExecutionStatus.RUNNING:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            actual_version=current_version,
            reason=f"execution_not_running:{exec_status.value}",
        )
    if current_token != ownership.owner_token or current_version != ownership.ownership_version:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            actual_version=current_version,
            reason="fencing_token_mismatch",
        )
    if lease_expires_at is None:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            actual_version=current_version,
            reason="lease_missing",
        )
    expires_utc = (
        lease_expires_at
        if lease_expires_at.tzinfo is not None
        else lease_expires_at.replace(tzinfo=UTC)
    )
    if expires_utc <= current_time:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            actual_version=current_version,
            reason="lease_expired",
        )


def is_execution_cancelled(session: Session, execution_id: uuid.UUID) -> bool:
    """Return ``True`` when the DB execution row has status ``CANCELLED``."""
    current = session.scalar(select(Execution.status).where(Execution.id == execution_id))
    return current == ExecutionStatus.CANCELLED

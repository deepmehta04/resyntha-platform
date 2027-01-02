"""Transactional outbox dispatcher and recovery sweeper for approved executions."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from app.metrics import get_metrics_service
from app.modules.approval.domain.models import (
    ApprovalStatus,
    OutboxStatus,
)
from app.modules.approval.repository.repository import ApprovalRepository
from app.modules.execution.domain.models import ExecutionStatus
from app.modules.execution.ownership import _current_db_time
from app.modules.execution.repository.repository import ExecutionRepository
from app.observability.logger import get_logger

logger = get_logger(__name__)

EnqueueApprovalResumeFn = Callable[[str, str], Awaitable[str]]


@dataclass
class ApprovalDispatchReport:
    """Summary of an approval outbox sweep."""

    scanned: int = 0
    dispatched: int = 0
    requeued: int = 0
    completed: int = 0
    failed_exhausted: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PreparedDispatch:
    """Pure data prepared in a DB transaction before calling Redis asynchronously."""

    action: str  # "dispatch" | "already_claimed" | "failed" | "not_found"
    execution_id: str = ""
    approval_id: str = ""
    investigation_id: str = ""
    attempt: int = 0


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def prepare_outbox_dispatch(
    session: Session,
    outbox_id: uuid.UUID,
    *,
    now: datetime | None = None,
    stale_dispatched_seconds: float = 60.0,
    enforce_due: bool = True,
) -> PreparedDispatch:
    """Atomically claim/advance attempt state in PostgreSQL before awaiting Redis."""
    repo = ApprovalRepository(session)
    exec_repo = ExecutionRepository(session)

    entry = repo.get_outbox_by_id(outbox_id, for_update=True)
    if entry is None:
        return PreparedDispatch(action="not_found")

    approval = repo.get_by_id(entry.approval_id, for_update=True)
    execution = exec_repo.get_by_id(entry.execution_id, for_update=True)
    current_time = _as_utc(now if now is not None else _current_db_time(session))

    if execution is None or approval is None:
        entry.status = OutboxStatus.FAILED
        entry.last_error = "missing_execution_or_approval"
        session.commit()
        return PreparedDispatch(action="failed")

    if execution.status == ExecutionStatus.CANCELLED or approval.status != ApprovalStatus.APPROVED:
        entry.status = OutboxStatus.FAILED
        entry.last_error = f"non_resumable:{execution.status.value}"
        session.commit()
        return PreparedDispatch(action="failed")

    if execution.status != ExecutionStatus.WAITING_FOR_APPROVAL:
        entry.status = OutboxStatus.COMPLETED
        session.commit()
        return PreparedDispatch(action="already_claimed")

    if entry.status == OutboxStatus.COMPLETED:
        session.rollback()
        return PreparedDispatch(action="already_claimed")
    if entry.status == OutboxStatus.FAILED:
        session.rollback()
        return PreparedDispatch(action="failed")

    if enforce_due:
        if entry.status == OutboxStatus.PENDING and entry.next_attempt_at is not None:
            if _as_utc(entry.next_attempt_at) > current_time:
                session.rollback()
                return PreparedDispatch(action="not_due")
        elif entry.status == OutboxStatus.DISPATCHED:
            stale_cutoff = current_time - timedelta(seconds=stale_dispatched_seconds)
            if entry.dispatched_at is None or _as_utc(entry.dispatched_at) >= stale_cutoff:
                session.rollback()
                return PreparedDispatch(action="not_due")

    if entry.attempts >= entry.max_attempts:
        from app.workers.retrieval_job import _finalize_execution

        entry.status = OutboxStatus.FAILED
        entry.last_error = "approval_dispatch_exhausted"
        _finalize_execution(
            session,
            execution.id,
            execution.investigation_id,
            ExecutionStatus.FAILED,
            message="Approved execution exhausted resume dispatch attempts",
            extra_metadata={
                "failure_reason": "approval_dispatch_exhausted",
                "error": "Failed to enqueue approval resume job after max attempts",
            },
        )
        get_metrics_service().approval_dispatch_total.inc(outcome="exhausted")
        logger.error(
            "approval_dispatch_exhausted",
            outbox_id=str(entry.id),
            execution_id=str(execution.id),
            approval_id=str(approval.id),
            attempts=entry.attempts,
        )
        return PreparedDispatch(action="failed")

    next_attempt = entry.attempts + 1
    backoff_seconds = min(300, 2 ** (next_attempt - 1) * 5)
    entry.attempts = next_attempt
    entry.next_attempt_at = current_time + timedelta(seconds=backoff_seconds)
    entry.status = OutboxStatus.PENDING
    exec_id_str = str(execution.id)
    app_id_str = str(approval.id)
    inv_id_str = str(execution.investigation_id)
    session.commit()
    return PreparedDispatch(
        action="dispatch",
        execution_id=exec_id_str,
        approval_id=app_id_str,
        investigation_id=inv_id_str,
        attempt=next_attempt,
    )


def finalize_outbox_dispatch_success(
    session: Session,
    outbox_id: uuid.UUID,
    prepared: PreparedDispatch,
    *,
    job_id: str,
    now: datetime | None = None,
) -> None:
    """Record successful Redis enqueue without touching terminal failure states."""
    repo = ApprovalRepository(session)
    reloaded = repo.get_outbox_by_id(outbox_id, for_update=True)
    if reloaded is not None and reloaded.status != OutboxStatus.FAILED:
        reloaded.status = OutboxStatus.DISPATCHED
        reloaded.arq_job_id = job_id or None
        reloaded.dispatched_at = now if now is not None else _current_db_time(session)
        reloaded.last_error = None
        session.commit()
    get_metrics_service().approval_dispatch_total.inc(outcome="dispatched")
    logger.info(
        "approval_dispatched",
        outbox_id=str(outbox_id),
        execution_id=prepared.execution_id,
        investigation_id=prepared.investigation_id,
        approval_id=prepared.approval_id,
        attempt=prepared.attempt,
        arq_job_id=job_id or None,
    )


def finalize_outbox_dispatch_error(
    session: Session,
    outbox_id: uuid.UUID,
    prepared: PreparedDispatch,
    *,
    err_type: str,
) -> None:
    """Keep outbox PENDING on Redis failure so scheduled reconciliation retries."""
    repo = ApprovalRepository(session)
    reloaded = repo.get_outbox_by_id(outbox_id, for_update=True)
    if reloaded is not None and reloaded.status == OutboxStatus.PENDING:
        reloaded.last_error = err_type
        session.commit()
    get_metrics_service().approval_dispatch_retries_total.inc()
    get_metrics_service().approval_dispatch_total.inc(outcome="retry_scheduled")
    logger.warning(
        "approval_dispatch_enqueue_failed",
        outbox_id=str(outbox_id),
        execution_id=prepared.execution_id,
        approval_id=prepared.approval_id,
        attempt=prepared.attempt,
        error_type=err_type,
    )


async def dispatch_outbox_entry(
    session: Session,
    outbox_id: uuid.UUID,
    *,
    enqueue_fn: EnqueueApprovalResumeFn,
    now: datetime | None = None,
    stale_dispatched_seconds: float = 60.0,
    enforce_due: bool = True,
) -> tuple[bool, str]:
    """Dispatch a single ``ApprovalDispatchOutbox`` row to ARQ safely."""
    prepared = prepare_outbox_dispatch(
        session,
        outbox_id,
        now=now,
        stale_dispatched_seconds=stale_dispatched_seconds,
        enforce_due=enforce_due,
    )
    if prepared.action != "dispatch":
        return False, prepared.action

    try:
        job_id = await enqueue_fn(prepared.execution_id, prepared.approval_id)
    except Exception as exc:
        finalize_outbox_dispatch_error(session, outbox_id, prepared, err_type=type(exc).__name__)
        return False, "pending_retry"

    finalize_outbox_dispatch_success(session, outbox_id, prepared, job_id=job_id, now=now)
    return True, "dispatched"


async def sweep_approval_dispatch_outbox(
    session: Session,
    *,
    enqueue_fn: EnqueueApprovalResumeFn,
    stale_dispatched_seconds: float = 60.0,
    now: datetime | None = None,
    limit: int = 50,
) -> ApprovalDispatchReport:
    """Drain due ``PENDING`` or stale ``DISPATCHED`` approval outbox entries."""
    repo = ApprovalRepository(session)
    report = ApprovalDispatchReport()
    seen_ids: list[uuid.UUID] = []

    while report.scanned < limit:
        due_batch = list(
            repo.list_due_outbox(
                stale_dispatched_seconds=stale_dispatched_seconds,
                now=now,
                limit=1,
                exclude_ids=seen_ids or None,
            )
        )
        if not due_batch:
            break
        entry = due_batch[0]
        seen_ids.append(entry.id)
        report.scanned += 1
        was_retry = entry.attempts > 0

        ok, outcome = await dispatch_outbox_entry(
            session,
            entry.id,
            enqueue_fn=enqueue_fn,
            now=now,
            stale_dispatched_seconds=stale_dispatched_seconds,
            enforce_due=True,
        )
        if ok:
            report.dispatched += 1
            if was_retry:
                report.requeued += 1
        elif outcome == "already_claimed":
            report.completed += 1
        elif outcome == "failed":
            report.failed_exhausted += 1
        elif outcome == "pending_retry":
            report.errors.append(f"{entry.id}: enqueue_failed")

    return report

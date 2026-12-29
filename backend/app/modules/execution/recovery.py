"""Stale execution detection and safe ARQ recovery service."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy.orm import Session

from app.modules.execution.domain.models import (
    ExecutionStageStatus,
    ExecutionStatus,
)
from app.modules.execution.ownership import _current_db_time
from app.modules.execution.repository.repository import (
    ExecutionRepository,
    ExecutionStageRepository,
)
from app.observability.logger import get_logger
from app.plugins import registry

logger = get_logger(__name__)

_TERMINAL_STAGE_STATUSES = (
    ExecutionStageStatus.COMPLETED,
    ExecutionStageStatus.PARTIAL_SUCCESS,
    ExecutionStageStatus.FAILED,
    ExecutionStageStatus.SKIPPED,
)

EnqueueFn = Callable[[str, str, str, int], Awaitable[str]]


@dataclass
class RecoveryReport:
    """Summary of a single stale-execution recovery sweep (RUNNING + PENDING)."""

    scanned: int = 0
    reconciled_completed: int = 0
    reconciled_failed: int = 0
    requeued: int = 0
    failed_max_attempts: int = 0
    failed_missing_metadata: int = 0
    pending_scanned: int = 0
    pending_requeued: int = 0
    pending_failed_max_attempts: int = 0
    pending_failed_missing_metadata: int = 0
    errors: list[str] = field(default_factory=list)


def _extract_recovery_params(meta: dict) -> tuple[str, int] | None:
    """Return validated ``(query, paper_limit)`` from execution metadata, or ``None``."""
    query = meta.get("query")
    if not isinstance(query, str) or not query.strip():
        return None
    raw_limit = meta.get("paper_limit", 10)
    if raw_limit is None:
        return query, 10
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
        return None
    if not (1 <= raw_limit <= 100):
        return None
    return query, raw_limit


def _get_pending_recovery_attempts(meta: dict) -> int:
    raw = meta.get("pending_recovery_attempts", 0)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return 0


class ExecutionRecoveryService:
    """Detects abandoned PENDING and stale RUNNING executions and recovers them."""

    def __init__(self, session: Session, pipeline_name: str = "retrieval") -> None:
        self._session = session
        self._exec_repo = ExecutionRepository(session)
        self._stage_repo = ExecutionStageRepository(session)
        self._pipeline_name = pipeline_name

    async def recover_stale_executions(
        self,
        *,
        max_attempts: int = 4,
        grace_seconds: float = 30.0,
        pending_timeout_seconds: float = 120.0,
        max_pending_attempts: int = 3,
        pending_grace_seconds: float = 60.0,
        now: datetime | None = None,
        limit: int = 50,
        enqueue_fn: EnqueueFn | None = None,
    ) -> RecoveryReport:
        """Sweep stale RUNNING and abandoned PENDING executions one locked row per tx.

        Locking and committing one execution per iteration ensures
        ``FOR UPDATE SKIP LOCKED`` partitions work cleanly across concurrent
        sweeps without dropping row locks mid-batch.
        """
        from app.workers.retrieval_job import _finalize_execution

        current_time = now if now is not None else _current_db_time(self._session)
        report = RecoveryReport()
        seen_ids: list[uuid.UUID] = []
        expected_stages: Sequence[str] = registry.stage_names(self._pipeline_name)

        # ── Phase A: Stale / unleased RUNNING executions ──────────────
        while report.scanned < limit:
            batch = list(
                self._exec_repo.list_stale_running(
                    now=current_time,
                    limit=1,
                    exclude_ids=seen_ids or None,
                )
            )
            if not batch:
                break

            execution = batch[0]
            exec_id = execution.id
            inv_id = execution.investigation_id
            attempt_number = execution.attempt_number
            ownership_version = execution.ownership_version
            meta = dict(execution._metadata or {})
            seen_ids.append(exec_id)
            report.scanned += 1

            stages = list(self._stage_repo.list_by_execution(exec_id))
            recorded_names = {s.stage_name for s in stages}
            all_terminal = (
                bool(stages)
                and set(expected_stages).issubset(recorded_names)
                and all(s.status in _TERMINAL_STAGE_STATUSES for s in stages)
            )

            # 1. Pipeline finished before lease expired: reconcile without re-running.
            if all_terminal:
                has_failed = any(s.status == ExecutionStageStatus.FAILED for s in stages)
                has_partial = any(s.status == ExecutionStageStatus.PARTIAL_SUCCESS for s in stages)
                target_status = ExecutionStatus.FAILED if has_failed else ExecutionStatus.COMPLETED
                finalized = _finalize_execution(
                    self._session,
                    exec_id,
                    inv_id,
                    target_status,
                    message="Retrieval failed" if has_failed else "Investigation completed",
                    extra_metadata={"partial": True} if has_partial and not has_failed else None,
                )
                if finalized:
                    if has_failed:
                        report.reconciled_failed += 1
                    else:
                        report.reconciled_completed += 1
                else:
                    self._session.rollback()
                continue

            # 2. Retry budget exhausted: finalize cleanly as FAILED.
            if attempt_number >= max_attempts:
                finalized = _finalize_execution(
                    self._session,
                    exec_id,
                    inv_id,
                    ExecutionStatus.FAILED,
                    message=(
                        f"Execution lease expired after {attempt_number} "
                        f"attempts (max={max_attempts})"
                    ),
                )
                if finalized:
                    report.failed_max_attempts += 1
                else:
                    self._session.rollback()
                continue

            # 3. Reclaimable mid-pipeline crash: inspect persisted enqueue parameters.
            params = _extract_recovery_params(meta)
            if params is None:
                finalized = _finalize_execution(
                    self._session,
                    exec_id,
                    inv_id,
                    ExecutionStatus.FAILED,
                    message="Execution lease expired without recoverable query metadata",
                )
                if finalized:
                    report.failed_missing_metadata += 1
                else:
                    self._session.rollback()
                continue
            query, paper_limit = params

            new_version = self._exec_repo.stage_for_requeue(
                exec_id,
                expected_version=ownership_version,
                grace_seconds=grace_seconds,
                now=current_time,
            )
            if new_version is None:
                self._session.rollback()
                continue
            self._session.commit()

            if enqueue_fn is not None:
                try:
                    await enqueue_fn(
                        str(exec_id),
                        str(inv_id),
                        query,
                        paper_limit,
                    )
                    report.requeued += 1
                    logger.info(
                        "stale_execution_requeued",
                        execution_id=str(exec_id),
                        investigation_id=str(inv_id),
                        attempt_number=attempt_number,
                    )
                except Exception as exc:
                    report.errors.append(f"{exec_id}: {type(exc).__name__}: {exc}")
                    logger.exception(
                        "stale_execution_requeue_failed",
                        execution_id=str(exec_id),
                    )
                    try:
                        self._exec_repo.expire_requeue_grace(
                            exec_id,
                            expected_version=new_version,
                            now=now,
                        )
                        self._session.commit()
                    except Exception:
                        self._session.rollback()
            else:
                report.requeued += 1

        # ── Phase B: Abandoned PENDING executions ─────────────────────
        while report.scanned < limit:
            pending_batch = list(
                self._exec_repo.list_stale_pending(
                    pending_timeout_seconds=pending_timeout_seconds,
                    now=current_time,
                    limit=1,
                    exclude_ids=seen_ids or None,
                )
            )
            if not pending_batch:
                break

            execution = pending_batch[0]
            exec_id = execution.id
            inv_id = execution.investigation_id
            attempt_number = execution.attempt_number
            ownership_version = execution.ownership_version
            meta = dict(execution._metadata or {})
            seen_ids.append(exec_id)
            report.scanned += 1
            report.pending_scanned += 1

            pending_attempts = _get_pending_recovery_attempts(meta)

            # 1. Missing or malformed query metadata (including legacy PENDING rows).
            params = _extract_recovery_params(meta)
            if params is None:
                finalized = _finalize_execution(
                    self._session,
                    exec_id,
                    inv_id,
                    ExecutionStatus.FAILED,
                    message="Abandoned PENDING execution missing recoverable query metadata",
                )
                if finalized:
                    report.failed_missing_metadata += 1
                    report.pending_failed_missing_metadata += 1
                else:
                    self._session.rollback()
                continue

            # 2. Exceeded bounded pending recovery budget or worker attempt budget.
            if pending_attempts >= max_pending_attempts or attempt_number >= max_attempts:
                finalized = _finalize_execution(
                    self._session,
                    exec_id,
                    inv_id,
                    ExecutionStatus.FAILED,
                    message=(
                        f"Abandoned PENDING execution exceeded max recovery attempts "
                        f"({pending_attempts}/{max_pending_attempts})"
                    ),
                )
                if finalized:
                    report.failed_max_attempts += 1
                    report.pending_failed_max_attempts += 1
                else:
                    self._session.rollback()
                continue

            query, paper_limit = params
            staged_result = self._exec_repo.stage_pending_for_requeue(
                exec_id,
                expected_version=ownership_version,
                current_metadata=meta,
                grace_seconds=pending_grace_seconds,
                now=current_time,
            )
            if staged_result is None:
                self._session.rollback()
                continue
            new_version, next_pending_attempts = staged_result
            self._session.commit()

            if enqueue_fn is not None:
                try:
                    await enqueue_fn(
                        str(exec_id),
                        str(inv_id),
                        query,
                        paper_limit,
                    )
                    report.requeued += 1
                    report.pending_requeued += 1
                    logger.info(
                        "abandoned_pending_execution_requeued",
                        execution_id=str(exec_id),
                        investigation_id=str(inv_id),
                        pending_recovery_attempts=next_pending_attempts,
                    )
                except Exception as exc:
                    report.errors.append(f"{exec_id}: {type(exc).__name__}: {exc}")
                    logger.exception(
                        "abandoned_pending_requeue_failed",
                        execution_id=str(exec_id),
                        pending_recovery_attempts=next_pending_attempts,
                    )
                    try:
                        self._exec_repo.expire_pending_requeue_grace(
                            exec_id,
                            expected_version=new_version,
                            now=now,
                        )
                        self._session.commit()
                    except Exception:
                        self._session.rollback()
            else:
                report.requeued += 1
                report.pending_requeued += 1

        return report


async def recover_stale_executions_with_session(
    enqueue_fn: EnqueueFn | None = None,
) -> RecoveryReport:
    """Run a recovery sweep inside its own scoped database session."""
    from app.config import get_settings
    from app.database.session import session_scope
    from app.workers.retrieval_job import MAX_RETRIES

    settings = get_settings()
    with session_scope() as db:
        service = ExecutionRecoveryService(db)
        return await service.recover_stale_executions(
            max_attempts=MAX_RETRIES,
            pending_timeout_seconds=settings.PENDING_EXECUTION_RECOVERY_TIMEOUT_SECONDS,
            max_pending_attempts=settings.PENDING_EXECUTION_MAX_RECOVERY_ATTEMPTS,
            enqueue_fn=enqueue_fn,
        )

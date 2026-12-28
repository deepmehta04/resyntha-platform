"""Stale execution detection and safe ARQ recovery service."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from app.modules.execution.domain.models import (
    ExecutionStageStatus,
    ExecutionStatus,
)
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
    """Summary of a single stale-execution recovery sweep."""

    scanned: int = 0
    reconciled_completed: int = 0
    reconciled_failed: int = 0
    requeued: int = 0
    failed_max_attempts: int = 0
    failed_missing_metadata: int = 0
    errors: list[str] = field(default_factory=list)


class ExecutionRecoveryService:
    """Detects expired RUNNING execution leases and recovers them safely."""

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
        now: datetime | None = None,
        limit: int = 50,
        enqueue_fn: EnqueueFn | None = None,
    ) -> RecoveryReport:
        """Sweep stale RUNNING executions and reconcile, fail, or requeue."""
        from app.workers.retrieval_job import _finalize_execution

        current_time = now or datetime.now(UTC)
        report = RecoveryReport()
        stale = list(self._exec_repo.list_stale_running(now=current_time, limit=limit))
        report.scanned = len(stale)

        candidates = [
            (
                execution.id,
                execution.investigation_id,
                execution.attempt_number,
                execution.ownership_version,
                dict(execution._metadata or {}),
            )
            for execution in stale
        ]

        expected_stages: Sequence[str] = registry.stage_names(self._pipeline_name)

        for exec_id, inv_id, attempt_number, ownership_version, meta in candidates:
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
                continue

            # 3. Reclaimable mid-pipeline crash: inspect persisted enqueue parameters.
            query = meta.get("query")
            paper_limit = int(meta.get("paper_limit", 10))
            if not isinstance(query, str) or not query.strip():
                finalized = _finalize_execution(
                    self._session,
                    exec_id,
                    inv_id,
                    ExecutionStatus.FAILED,
                    message="Execution lease expired without recoverable query metadata",
                )
                if finalized:
                    report.failed_missing_metadata += 1
                continue

            staged = self._exec_repo.stage_for_requeue(
                exec_id,
                expected_version=ownership_version,
                grace_seconds=grace_seconds,
                now=current_time,
            )
            if not staged:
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
            else:
                report.requeued += 1

        return report


async def recover_stale_executions_with_session(
    enqueue_fn: EnqueueFn | None = None,
) -> RecoveryReport:
    """Run a recovery sweep inside its own scoped database session."""
    from app.database.session import session_scope
    from app.workers.retrieval_job import MAX_RETRIES

    with session_scope() as db:
        service = ExecutionRecoveryService(db)
        return await service.recover_stale_executions(
            max_attempts=MAX_RETRIES,
            enqueue_fn=enqueue_fn,
        )

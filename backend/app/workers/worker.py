"""ARQ worker configuration.

Run with::

    arq app.workers.worker.WorkerSettings
"""

from arq import create_pool, cron
from arq.connections import RedisSettings

from app.config import get_settings
from app.database.session import session_scope
from app.modules.approval.dispatcher import sweep_approval_dispatch_outbox
from app.modules.execution.recovery import recover_stale_executions_with_session
from app.modules.research.checkpointing import close_checkpointer, initialize_checkpointer
from app.observability.logger import get_logger
from app.workers.retrieval_job import resume_approved_execution_job, retrieval_job

logger = get_logger(__name__)

settings = get_settings()


async def recover_stale_executions_job(ctx: dict) -> None:
    """Periodic ARQ cron sweeping stale executions and stranded approval outbox items."""
    current_settings = get_settings()
    if current_settings.STALE_EXECUTION_RECOVERY_ENABLED:
        report = await recover_stale_executions_with_session(enqueue_fn=enqueue_retrieval)
        if report.scanned:
            logger.info(
                "stale_execution_recovery_sweep",
                scanned=report.scanned,
                reconciled_completed=report.reconciled_completed,
                reconciled_failed=report.reconciled_failed,
                requeued=report.requeued,
                failed_max_attempts=report.failed_max_attempts,
                failed_missing_metadata=report.failed_missing_metadata,
                pending_scanned=report.pending_scanned,
                pending_requeued=report.pending_requeued,
                pending_failed_max_attempts=report.pending_failed_max_attempts,
                pending_failed_missing_metadata=report.pending_failed_missing_metadata,
                errors=report.errors,
            )
    await dispatch_pending_approvals_job(ctx)
    return None


async def dispatch_pending_approvals_job(_ctx: dict) -> None:
    """Periodic outbox sweeper dispatching approved executions whose Redis enqueue failed."""
    current_settings = get_settings()
    with session_scope() as db:
        report = await sweep_approval_dispatch_outbox(
            db,
            enqueue_fn=enqueue_approval_resume,
            stale_dispatched_seconds=current_settings.APPROVAL_DISPATCH_STALE_SECONDS,
        )
    if report.scanned:
        logger.info(
            "approval_outbox_sweep",
            scanned=report.scanned,
            dispatched=report.dispatched,
            requeued=report.requeued,
            completed=report.completed,
            failed_exhausted=report.failed_exhausted,
            errors=report.errors,
        )
    return None


def _redis_settings() -> RedisSettings | None:
    """Create RedisSettings from the configured URL, or None if disabled."""
    url = settings.REDIS_URL
    if not url or not url.strip():
        return None
    return RedisSettings.from_dsn(url)


async def startup_worker(_ctx: dict) -> None:
    """Initialize process-wide worker infrastructure (optional PG checkpointer)."""
    current_settings = get_settings()
    mgr = await initialize_checkpointer(current_settings)
    if mgr is not None:
        logger.info("worker_checkpointer_initialized")


async def shutdown_worker(_ctx: dict) -> None:
    """Cleanly release worker infrastructure pools on shutdown."""
    await close_checkpointer()


class WorkerSettings:
    """ARQ worker settings — referenced by ``arq`` CLI and programmatic runner."""

    on_startup = startup_worker
    on_shutdown = shutdown_worker
    functions = [retrieval_job, resume_approved_execution_job]
    cron_jobs = [
        cron(recover_stale_executions_job, second=0),
        cron(dispatch_pending_approvals_job, second={15, 30, 45}),
    ]
    redis_settings = _redis_settings()
    keep_result: int = 300
    keep_result_failed: int = 300

    # ARQ's retry parameter is ``max_tries`` (total attempts), not
    # ``max_retries``.  The previous ``max_retries`` attribute was silently
    # ignored and the default of 5 applied.  Keep this aligned with
    # ``retrieval_job.MAX_RETRIES`` so the app-level backoff policy is the
    # one that actually governs retries.
    max_tries: int = 4

    # A full run executes nine stages; the runner allows each stage up to
    # 360s.  The ARQ default of 300s would kill the job mid-stage before the
    # runner's own per-stage timeout could fire.  Allow the whole pipeline
    # ample headroom; stalled work is still bounded by the stage timeout.
    job_timeout: int = 1800


async def enqueue_retrieval(
    execution_id: str,
    investigation_id: str,
    query: str,
    paper_limit: int = 10,
) -> str:
    """Enqueue a retrieval job and return the job ID."""
    pool = await create_pool(RedisSettings.from_dsn(settings.REDIS_URL))
    try:
        job = await pool.enqueue_job(
            "retrieval_job",
            execution_id,
            investigation_id,
            query,
            paper_limit,
        )
        logger.info(
            "retrieval_enqueued",
            job_id=job.job_id if job else None,
            execution_id=execution_id,
        )
        return job.job_id if job else ""
    finally:
        await pool.aclose()


async def enqueue_approval_resume(
    execution_id: str,
    approval_id: str,
) -> str:
    """Enqueue a human-approved workflow resume job and return the ARQ job ID."""
    current_settings = get_settings()
    pool = await create_pool(RedisSettings.from_dsn(current_settings.REDIS_URL))
    try:
        job = await pool.enqueue_job(
            "resume_approved_execution_job",
            execution_id,
            approval_id,
        )
        logger.info(
            "approval_resume_enqueued",
            job_id=job.job_id if job else None,
            execution_id=execution_id,
            approval_id=approval_id,
        )
        return job.job_id if job else ""
    finally:
        await pool.aclose()

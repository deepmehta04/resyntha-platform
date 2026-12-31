"""ARQ worker configuration.

Run with::

    arq app.workers.worker.WorkerSettings
"""

from arq import create_pool, cron
from arq.connections import RedisSettings

from app.config import get_settings
from app.modules.execution.recovery import recover_stale_executions_with_session
from app.modules.research.checkpointing import close_checkpointer, initialize_checkpointer
from app.observability.logger import get_logger
from app.workers.retrieval_job import retrieval_job

logger = get_logger(__name__)

settings = get_settings()


async def recover_stale_executions_job(ctx: dict) -> None:
    """Periodic ARQ cron sweeping stale RUNNING executions with expired leases."""
    if not get_settings().STALE_EXECUTION_RECOVERY_ENABLED:
        return None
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
    functions = [retrieval_job]
    cron_jobs = [cron(recover_stale_executions_job, second=0)]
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

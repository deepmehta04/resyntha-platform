"""Retrieval pipeline job — runs entirely inside an ARQ worker.

Loads investigation and execution state from the database, executes
the pipeline stages, and persists results.  Never exposed to HTTP;
all inputs come from the job payload and the database.
"""

import asyncio
import os
import socket
import uuid
from datetime import UTC, datetime

from arq import Retry
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

import app.database.model_registry  # noqa: F401 — ensure all ORM models are loaded
from app.cache import CacheService
from app.cache.keys import all_investigation_pattern
from app.config import get_settings
from app.core.context import WorkerContext, clear_worker_context, set_worker_context
from app.core.llm import ProviderFactory
from app.database.session import SessionLocal
from app.modules.analysis.service.service import AnalysisService
from app.modules.artifact.service.service import ArtifactService
from app.modules.copilot.lifecycle.embedding import EmbeddingLifecycle
from app.modules.execution.domain.models import (
    Execution,
    ExecutionStage,
    ExecutionStageStatus,
    ExecutionStatus,
)
from app.modules.execution.schemas.request import UpdateExecutionRequest
from app.modules.execution.service.service import (
    ExecutionService,
    ExecutionStageService,
)
from app.modules.extraction.repository.repository import ExtractionRepository
from app.modules.extraction.service.service import ExtractionService
from app.modules.gap_detection.service.service import GapDetectionService
from app.modules.investigation.domain.models import (
    Investigation,
    InvestigationStatus,
)
from app.modules.investigation.repository.repository import InvestigationRepository
from app.modules.investigation.timeline.models import (
    InvestigationTimeline,
    TimelineStage,
    TimelineStatus,
)
from app.modules.investigation.timeline.service import TimelineService
from app.modules.paper.repository.repository import PaperRepository
from app.modules.paper.service.service import PaperService
from app.modules.retrieval.service.service import RetrievalService
from app.modules.validation.service.service import ValidationService
from app.observability.logger import get_logger
from app.pipeline import PipelineContext
from app.pipeline.exceptions import PipelineException
from app.plugins import registry

logger = get_logger(__name__)

MAX_RETRIES = 4  # Original attempt + 3 retries

PIPELINE_NAME = "retrieval"

_TERMINAL_EXECUTION_STATUSES = (
    ExecutionStatus.COMPLETED,
    ExecutionStatus.FAILED,
    ExecutionStatus.CANCELLED,
)

_TERMINAL_STAGE_STATUSES = (
    ExecutionStageStatus.COMPLETED,
    ExecutionStageStatus.PARTIAL_SUCCESS,
    ExecutionStageStatus.FAILED,
    ExecutionStageStatus.SKIPPED,
)

# Maps a timeline stage to the pipeline stage that produced it, so a
# running timeline event can be closed with the real outcome of its stage.
_TIMELINE_STAGE_TO_PIPELINE = {
    TimelineStage.RETRIEVING: "retrieve",
    TimelineStage.VALIDATING: "validate",
    TimelineStage.EXTRACTING: "extract",
    TimelineStage.ANALYZING: "analyze",
}


def _finalize_execution(
    session: Session,
    execution_id: uuid.UUID,
    investigation_id: uuid.UUID,
    status: ExecutionStatus,
    *,
    message: str,
    extra_metadata: dict | None = None,
) -> bool:
    """Atomically move an execution to a terminal state.

    Writes the execution status, closes out any still-running stage rows,
    resolves the execution's running timeline events and synchronises the
    investigation status in a single commit, so those four can never
    diverge.  Idempotent: returns ``False`` without side effects when the
    execution is missing or already terminal.
    """
    execution = session.get(Execution, execution_id)
    if execution is None or execution.status in _TERMINAL_EXECUTION_STATUSES:
        return False

    now = datetime.now(UTC)
    execution.status = status
    execution.completed_at = now
    if execution.started_at is None:
        execution.started_at = now
    if extra_metadata:
        current = dict(execution._metadata or {})
        current.update(extra_metadata)
        execution._metadata = current

    stage_rows = list(
        session.scalars(select(ExecutionStage).where(ExecutionStage.execution_id == execution_id))
    )
    stages_by_name = {s.stage_name: s for s in stage_rows}
    for stage in stage_rows:
        if stage.status in (
            ExecutionStageStatus.PENDING,
            ExecutionStageStatus.RUNNING,
        ):
            stage.status = (
                ExecutionStageStatus.SKIPPED
                if status == ExecutionStatus.CANCELLED
                else ExecutionStageStatus.FAILED
            )
            stage.completed_at = now
            if stage.started_at:
                stage.duration_ms = int((now - stage.started_at).total_seconds() * 1000)
            stage.error_message = message

    running_events = list(
        session.scalars(
            select(InvestigationTimeline).where(
                InvestigationTimeline.execution_id == execution_id,
                InvestigationTimeline.status == TimelineStatus.RUNNING,
            )
        )
    )
    for event in running_events:
        stage_name = _TIMELINE_STAGE_TO_PIPELINE.get(event.stage)
        stage = stages_by_name.get(stage_name) if stage_name else None
        succeeded = stage is not None and stage.status in (
            ExecutionStageStatus.COMPLETED,
            ExecutionStageStatus.PARTIAL_SUCCESS,
            ExecutionStageStatus.SKIPPED,
        )
        event.status = TimelineStatus.SUCCESS if succeeded else TimelineStatus.FAILURE

    terminal_stage = {
        ExecutionStatus.FAILED: TimelineStage.FAILED,
        ExecutionStatus.CANCELLED: TimelineStage.CANCELLED,
    }.get(status, TimelineStage.COMPLETED)
    session.add(
        InvestigationTimeline(
            investigation_id=investigation_id,
            execution_id=execution_id,
            stage=terminal_stage,
            status=(
                TimelineStatus.FAILURE
                if status == ExecutionStatus.FAILED
                else TimelineStatus.SUCCESS
            ),
            message=message,
        )
    )

    investigation = session.get(Investigation, investigation_id)
    if investigation is not None:
        investigation.status = {
            ExecutionStatus.FAILED: InvestigationStatus.FAILED,
            ExecutionStatus.CANCELLED: InvestigationStatus.CANCELLED,
        }.get(status, InvestigationStatus.COMPLETED)

    session.commit()
    return True


def _reconcile_completed_pipeline(
    session: Session,
    stage_service: ExecutionStageService,
    execution_id: uuid.UUID,
    investigation_id: uuid.UUID,
) -> str | None:
    """Finish an execution whose pipeline already ran to completion.

    A worker can crash after the pipeline has finished (every expected
    stage recorded and terminal) but before the execution was marked
    terminal.  Re-running the pipeline in that window would duplicate
    work, timeline events and artifacts, so finish idempotently instead.

    Returns ``"failed"`` / ``"completed"`` when the execution was
    reconciled, or ``None`` when it was not (partial stage list, a stage
    still running, or the execution already terminal).  A partially
    recorded stage list never counts as complete — that is a crash
    mid-pipeline, which must be resumed, not marked done.
    """
    expected = registry.stage_names(PIPELINE_NAME)
    stages = list(stage_service.list_stages(execution_id))
    recorded = {s.stage_name for s in stages}
    if not set(expected).issubset(recorded):
        return None
    if any(s.status not in _TERMINAL_STAGE_STATUSES for s in stages):
        return None

    failed = any(s.status == ExecutionStageStatus.FAILED for s in stages)
    partial = any(s.status == ExecutionStageStatus.PARTIAL_SUCCESS for s in stages)
    logger.warning(
        "reconciling_execution_after_crash",
        execution_id=str(execution_id),
        outcome="failed" if failed else "completed",
        stages=[s.stage_name for s in stages],
    )
    finalized = _finalize_execution(
        session,
        execution_id,
        investigation_id,
        ExecutionStatus.FAILED if failed else ExecutionStatus.COMPLETED,
        message="Retrieval failed" if failed else "Investigation completed",
        extra_metadata={"partial": True} if partial and not failed else None,
    )
    if not finalized:
        return None
    return "failed" if failed else "completed"


def _run_embedding_lifecycle(investigation_id: uuid.UUID) -> dict | None:
    """Synchronous embedding lifecycle runner (runs in thread pool)."""
    session = SessionLocal()
    try:
        lifecycle = EmbeddingLifecycle(session)
        stats = lifecycle.generate_for_investigation(investigation_id)
        return stats
    except Exception:
        logger.exception("embedding_lifecycle_error", investigation_id=str(investigation_id))
        return None
    finally:
        session.close()


async def _generate_embeddings_background(investigation_id: uuid.UUID) -> None:
    """Non-blocking embedding generation after investigation completion."""
    try:
        loop = asyncio.get_running_loop()
        stats = await loop.run_in_executor(None, _run_embedding_lifecycle, investigation_id)
        if stats:
            logger.info(
                "background_embedding_complete",
                investigation_id=str(investigation_id),
                chunks_created=stats.get("chunks_created", 0),
                duration_ms=stats.get("duration_ms", 0),
                errors=stats.get("errors", []),
            )
            if stats.get("errors"):
                logger.warning(
                    "background_embedding_partial_errors",
                    investigation_id=str(investigation_id),
                    error_count=len(stats["errors"]),
                    errors=stats["errors"][:3],
                )
    except Exception:
        logger.exception("background_embedding_failed", investigation_id=str(investigation_id))


async def retrieval_job(
    ctx: dict,
    execution_id: uuid.UUID,
    investigation_id: uuid.UUID,
    query: str,
    paper_limit: int = 10,
) -> None:
    """Execute the retrieval pipeline inside an ARQ worker.

    Parameters are loaded from the database — never trust a frontend
    payload to contain authoritative data beyond the initial query.

    Retry policy (exponential backoff, max 3 retries)::

        attempt 1 →  5s delay
        attempt 2 → 10s delay
        attempt 3 → 20s delay
        attempt 4 → permanent FAILED
    """
    from app.metrics import get_metrics_service as _get_metrics

    _metrics = _get_metrics()

    attempt = ctx.get("job_try", 1)
    exec_id = str(execution_id)
    inv_id = str(investigation_id)

    set_worker_context(
        WorkerContext(
            execution_id=exec_id,
            investigation_id=inv_id,
            stage="retrieval",
        )
    )

    _metrics.worker_jobs_started_total.inc()
    logger.info(
        "retrieval_job_started",
        attempt=attempt,
        query=query,
    )

    session: Session = SessionLocal()
    retrieval_service = RetrievalService()
    try:
        # ── Init services ────────────────────────────────────────
        execution_service = ExecutionService(session)
        stage_service = ExecutionStageService(session)
        timeline_service = TimelineService(session)
        artifact_service = ArtifactService(session)
        paper_service = PaperService(session)
        validation_service = ValidationService()
        llm_provider = ProviderFactory.create(get_settings().LLM_PROVIDER)
        extraction_service = ExtractionService(
            session=session,
            llm_provider=llm_provider,
        )
        extraction_repository = ExtractionRepository(session=session)
        paper_repository = PaperRepository(session=session)
        analysis_service = AnalysisService(session=session)
        gap_detection_service = GapDetectionService(session=session)

        # ── Load state ───────────────────────────────────────────
        execution = execution_service.get_execution(execution_id)
        if execution is None:
            logger.error("execution_not_found", execution_id=exec_id)
            return None

        if execution.status in (
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        ):
            logger.info(
                "execution_already_terminal",
                execution_id=exec_id,
                status=execution.status.value,
            )
            return None

        # Pre-load investigation — reused later to avoid a second query
        investigation = InvestigationRepository(session).get_by_id(investigation_id)

        # ── Reconcile a crash between pipeline finish and terminal-marking ──
        # Only fires when the *entire* expected stage set is recorded and
        # terminal; a partially-recorded pipeline is resumed below.
        reconciled = _reconcile_completed_pipeline(
            session, stage_service, execution_id, investigation_id
        )
        if reconciled is not None:
            if reconciled == "failed":
                _metrics.worker_jobs_failed_total.inc()
                _metrics.investigation_failed_total.inc()
            else:
                _metrics.worker_jobs_completed_total.inc()
                _metrics.investigation_completed_total.inc()
            return None

        # ── Mark RUNNING (only while still PENDING) ──────────────
        if execution.status == ExecutionStatus.PENDING:
            execution_service.update_execution(
                execution_id,
                UpdateExecutionRequest(status=ExecutionStatus.RUNNING),
            )
            if investigation is not None:
                investigation.status = InvestigationStatus.RETRIEVING
            # Batch timeline event creation — flush once instead of per-event
            for event_data in [
                (TimelineStage.RETRIEVING, TimelineStatus.RUNNING, "Paper retrieval started"),
                (TimelineStage.VALIDATING, TimelineStatus.RUNNING, "Validation started"),
                (TimelineStage.EXTRACTING, TimelineStatus.RUNNING, "Knowledge extraction started"),
                (TimelineStage.ANALYZING, TimelineStatus.RUNNING, "Cross-paper analysis started"),
            ]:
                timeline_service.record_event(
                    investigation_id=investigation_id,
                    execution_id=execution_id,
                    stage=event_data[0],
                    status=event_data[1],
                    message=event_data[2],
                )
            session.commit()

            # ── Write worker metadata ────────────────────────────
            job_id = ctx.get("job_id", "")
            queue_name = "arq:default"
            execution_service.update_metadata(
                execution_id,
                {
                    "worker_hostname": socket.gethostname(),
                    "worker_pid": os.getpid(),
                    "job_id": job_id,
                    "queue_name": queue_name,
                },
            )

        # ── Build pipeline ───────────────────────────────────────
        context = PipelineContext(
            investigation_id=investigation_id,
            execution_id=execution_id,
        )
        context.set_metadata("query", query)
        context.set_metadata("paper_limit", paper_limit)
        context.set_metadata("timeline_stage", "retrieving")

        definition = registry.get_pipeline(
            "retrieval",
            stage_recorder=stage_service,
            retrieval_service=retrieval_service,
            validation_service=validation_service,
            paper_service=paper_service,
            artifact_service=artifact_service,
            extraction_service=extraction_service,
            analysis_service=analysis_service,
            gap_detection_service=gap_detection_service,
            timeline_service=timeline_service,
            extraction_repository=extraction_repository,
            paper_repository=paper_repository,
        )

        # ── Execute ──────────────────────────────────────────────
        start = datetime.now(UTC)
        final_context = await definition.run(context)
        elapsed = (datetime.now(UTC) - start).total_seconds()

        # ── Handle result ────────────────────────────────────────
        if final_context.execution_state.get("failed_at"):
            _finalize_execution(
                session,
                execution_id,
                investigation_id,
                ExecutionStatus.FAILED,
                message="Retrieval failed",
            )
            _metrics.worker_jobs_failed_total.inc()
            _metrics.investigation_failed_total.inc()
            logger.error(
                "retrieval_pipeline_failed",
                execution_id=exec_id,
                duration_seconds=round(elapsed, 2),
                errors=final_context.errors,
            )
            return None

        # ── Persist retrieval metrics to execution metadata ───────
        logger.info("context_metrics_keys", keys=list(final_context.metrics.keys()))
        retrieval_metrics = final_context.metrics.get("retrieval")
        if retrieval_metrics:
            logger.info("persisting_retrieval_metrics", metrics=retrieval_metrics)
            execution_service.update_metadata(
                execution_id,
                {"retrieval_metrics": retrieval_metrics},
            )
        else:
            logger.warning(
                "no_retrieval_metrics_found",
                metrics_keys=list(final_context.metrics.keys()),
            )

        # ── Success: finalize execution, stages, timeline and investigation ──
        stages = stage_service.list_stages(execution_id)
        partial = any(s.status == ExecutionStageStatus.PARTIAL_SUCCESS for s in stages)
        _finalize_execution(
            session,
            execution_id,
            investigation_id,
            ExecutionStatus.COMPLETED,
            message="Investigation completed",
            extra_metadata={"partial": True} if partial else None,
        )

        # Launch background embedding generation (non-blocking, runs in thread pool)
        asyncio.create_task(_generate_embeddings_background(investigation_id))

        # ── Invalidate investigation caches ────────────────────────
        cache = CacheService()
        pattern = all_investigation_pattern(inv_id)
        deleted = await cache.delete_pattern(pattern)
        if deleted:
            _metrics.worker_cache_invalidations_total.inc(amount=deleted)
            logger.info(
                "cache_invalidated_for_investigation",
                investigation_id=inv_id,
                pattern=pattern,
                deleted_keys=deleted,
            )

        _metrics.worker_jobs_completed_total.inc()
        _metrics.investigation_completed_total.inc()
        _metrics.investigation_pipeline_duration_seconds.observe(elapsed)

        paper_count = final_context.metrics.get("paper_count", 0)
        logger.info(
            "retrieval_pipeline_completed",
            execution_id=exec_id,
            duration_seconds=round(elapsed, 2),
            paper_count=paper_count,
        )
        return None

    except PipelineException as exc:
        session.rollback()
        logger.error(
            "retrieval_job_pipeline_configuration_error",
            execution_id=exec_id,
            investigation_id=inv_id,
            error=str(exc),
        )
        try:
            _finalize_execution(
                session,
                execution_id,
                investigation_id,
                ExecutionStatus.FAILED,
                message=f"Pipeline configuration error: {exc}",
            )
        except Exception:
            logger.exception("failed_to_finalize_pipeline_error", execution_id=exec_id)
        _metrics.worker_jobs_failed_total.inc()
        _metrics.investigation_failed_total.inc()
        return None

    except IntegrityError as exc:
        session.rollback()
        logger.error(
            "retrieval_job_integrity_error_permanent",
            execution_id=exec_id,
            investigation_id=inv_id,
            error=str(exc),
        )
        try:
            _finalize_execution(
                session,
                execution_id,
                investigation_id,
                ExecutionStatus.FAILED,
                message="Data integrity error while persisting results",
            )
        except Exception:
            logger.exception("failed_to_finalize_integrity_error", execution_id=exec_id)
        _metrics.worker_jobs_failed_total.inc()
        _metrics.investigation_failed_total.inc()
        return None

    except Exception as exc:
        session.rollback()
        logger.exception(
            "retrieval_job_exception",
            execution_id=exec_id,
            attempt=attempt,
            max_retries=MAX_RETRIES,
            error=str(exc),
        )

        if attempt >= MAX_RETRIES:
            try:
                _finalize_execution(
                    session,
                    execution_id,
                    investigation_id,
                    ExecutionStatus.FAILED,
                    message=f"Pipeline failed after {attempt} attempts: {type(exc).__name__}",
                )
            except Exception:
                logger.exception("failed_to_finalize_permanent_failure", execution_id=exec_id)
            logger.error(
                "retrieval_job_failed_permanent",
                execution_id=exec_id,
                attempt=attempt,
            )
            return None

        delay = 2 ** (attempt - 1) * 5
        logger.warning(
            "retrieval_job_scheduling_retry",
            execution_id=exec_id,
            attempt=attempt,
            delay_seconds=delay,
        )
        raise Retry(defer=delay)

    finally:
        await retrieval_service.aclose()
        clear_worker_context()
        session.close()

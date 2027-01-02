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
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

import app.database.model_registry  # noqa: F401 — ensure all ORM models are loaded
from app.cache import CacheService
from app.cache.keys import all_investigation_pattern
from app.config import get_settings
from app.contracts import ApprovalResumeDecision
from app.core.context import WorkerContext, clear_worker_context, set_worker_context
from app.core.llm import ProviderFactory
from app.core.llm.exceptions import LLMParsingError
from app.database.session import SessionLocal, session_scope
from app.modules.analysis.service.service import AnalysisService
from app.modules.approval.domain.models import ApprovalStatus, OutboxStatus
from app.modules.approval.repository.repository import ApprovalRepository
from app.modules.approval.service.service import ApprovalService
from app.modules.artifact.service.service import ArtifactService
from app.modules.copilot.lifecycle.embedding import EmbeddingLifecycle
from app.modules.execution.domain.models import (
    Execution,
    ExecutionStage,
    ExecutionStageStatus,
    ExecutionStatus,
)
from app.modules.execution.exceptions import (
    ExecutionCancelledError,
    StaleOwnershipError,
)
from app.modules.execution.ownership import (
    ExecutionOwnershipContext,
    generate_owner_token,
    is_execution_cancelled,
    verify_owned_execution_for_write,
)
from app.modules.execution.repository.repository import ExecutionRepository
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
from app.modules.research.checkpointing import (
    CheckpointRecoveryError,
    build_workflow_identity,
    get_checkpoint_manager,
    initialize_checkpointer,
)
from app.modules.research.workflow import (
    AgenticWorkflowExecutor,
    WorkflowTerminalOutcome,
    build_default_workflow_dependencies,
)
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
    ExecutionStatus.REJECTED,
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
    ownership: ExecutionOwnershipContext | None = None,
) -> bool:
    """Atomically move an execution to a terminal state.

    Writes the execution status, clears ``lease_expires_at``, closes out any
    still-running stage rows, resolves running timeline events, and updates
    the investigation status in a single commit.  When *ownership* is supplied,
    acquires a row lock and validates ``(owner_token, ownership_version)`` before
    mutating any records so a fenced worker can never overwrite another worker's
    run.  Idempotent: returns ``False`` without side effects when missing or
    already terminal.
    """
    verify_owned_execution_for_write(session, ownership)

    if isinstance(session, Session):
        execution = session.scalars(
            select(Execution)
            .where(Execution.id == execution_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).first()
    else:
        execution = session.get(Execution, execution_id)
    if execution is None or execution.status in _TERMINAL_EXECUTION_STATUSES:
        return False

    now = datetime.now(UTC)
    execution.status = status
    execution.completed_at = now
    execution.lease_expires_at = None
    execution.retry_after = None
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
        ExecutionStatus.REJECTED: TimelineStage.REJECTED,
    }.get(status, TimelineStage.COMPLETED)
    session.add(
        InvestigationTimeline(
            investigation_id=investigation_id,
            execution_id=execution_id,
            stage=terminal_stage,
            status=(
                TimelineStatus.FAILURE
                if status in (ExecutionStatus.FAILED, ExecutionStatus.REJECTED)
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
            ExecutionStatus.REJECTED: InvestigationStatus.REJECTED,
        }.get(status, InvestigationStatus.COMPLETED)

    session.commit()
    return True


def _reconcile_cancelled_execution(
    session: Session,
    execution_id: uuid.UUID,
    investigation_id: uuid.UUID,
    *,
    message: str = "Execution cancelled",
) -> None:
    """Close open stage, timeline, and investigation rows after API cancellation."""
    execution = session.get(Execution, execution_id)
    if execution is None or execution.status != ExecutionStatus.CANCELLED:
        return

    now = datetime.now(UTC)
    if execution.completed_at is None:
        execution.completed_at = now
    execution.lease_expires_at = None
    execution.retry_after = None

    stage_rows = list(
        session.scalars(select(ExecutionStage).where(ExecutionStage.execution_id == execution_id))
    )
    for stage in stage_rows:
        if stage.status in (ExecutionStageStatus.PENDING, ExecutionStageStatus.RUNNING):
            stage.status = ExecutionStageStatus.SKIPPED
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
        event.status = TimelineStatus.FAILURE

    investigation = session.get(Investigation, investigation_id)
    if investigation is not None and investigation.status != InvestigationStatus.CANCELLED:
        investigation.status = InvestigationStatus.CANCELLED

    session.commit()


async def _lease_heartbeat_loop(
    ownership: ExecutionOwnershipContext,
    *,
    interval_seconds: float,
    lease_ttl_seconds: float,
    ownership_lost_event: asyncio.Event,
) -> None:
    """Periodically extend the lease using an isolated DB session per tick."""
    while not ownership_lost_event.is_set():
        await asyncio.sleep(interval_seconds)

        def _renew() -> bool:
            with session_scope() as db:
                repo = ExecutionRepository(db)
                return (
                    repo.renew_lease(
                        ownership,
                        lease_ttl_seconds=lease_ttl_seconds,
                    )
                    is not None
                )

        try:
            still_owned = await asyncio.to_thread(_renew)
        except Exception:
            logger.exception(
                "lease_heartbeat_error",
                execution_id=str(ownership.execution_id),
            )
            continue

        if not still_owned:
            logger.warning(
                "lease_heartbeat_ownership_lost",
                execution_id=str(ownership.execution_id),
                ownership_version=ownership.ownership_version,
            )
            ownership_lost_event.set()
            return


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
    """Execute the retrieval pipeline inside an ARQ worker."""
    return await _run_worker_execution(
        ctx,
        execution_id=uuid.UUID(str(execution_id)),
        investigation_id=uuid.UUID(str(investigation_id)),
        query=query,
        paper_limit=paper_limit,
        resume_approval_id=None,
    )


async def resume_approved_execution_job(
    ctx: dict,
    execution_id: str | uuid.UUID,
    approval_id: str | uuid.UUID,
) -> None:
    """Claim and resume a paused LangGraph execution after human approval."""
    from app.metrics import get_metrics_service as _get_metrics

    exec_uuid = uuid.UUID(str(execution_id))
    app_uuid = uuid.UUID(str(approval_id))
    _metrics = _get_metrics()

    with session_scope() as lookup_db:
        approval = ApprovalRepository(lookup_db).get_by_id(app_uuid)
        execution = ExecutionRepository(lookup_db).get_by_id(exec_uuid)
        if approval is None or execution is None:
            logger.warning(
                "approval_resume_missing_record",
                execution_id=str(exec_uuid),
                approval_id=str(app_uuid),
            )
            return None
        if approval.execution_id != exec_uuid or approval.status != ApprovalStatus.APPROVED:
            logger.warning(
                "approval_resume_not_approved",
                execution_id=str(exec_uuid),
                approval_id=str(app_uuid),
                approval_status=approval.status.value,
            )
            return None
        inv_uuid = execution.investigation_id
        meta = dict(execution._metadata or {})
        raw_query = meta.get("query")
        query = (
            raw_query if isinstance(raw_query, str) and raw_query.strip() else "approved research"
        )
        raw_limit = meta.get("paper_limit", 10)
        paper_limit = raw_limit if isinstance(raw_limit, int) and 1 <= raw_limit <= 100 else 10

    await _run_worker_execution(
        ctx,
        execution_id=exec_uuid,
        investigation_id=inv_uuid,
        query=query,
        paper_limit=paper_limit,
        resume_approval_id=app_uuid,
    )
    return None


async def _run_worker_execution(
    ctx: dict,
    *,
    execution_id: uuid.UUID,
    investigation_id: uuid.UUID,
    query: str,
    paper_limit: int = 10,
    resume_approval_id: uuid.UUID | None = None,
) -> None:
    """Shared fenced worker execution loop supporting fresh start, recovery, and HITL resume."""
    from app.metrics import get_metrics_service as _get_metrics

    _metrics = _get_metrics()

    settings = get_settings()
    attempt = ctx.get("job_try", 1)
    exec_id = str(execution_id)
    inv_id = str(investigation_id)
    owner_token = generate_owner_token()
    ownership: ExecutionOwnershipContext | None = None
    heartbeat_task: asyncio.Task[None] | None = None
    ownership_lost_event = asyncio.Event()

    set_worker_context(
        WorkerContext(
            execution_id=exec_id,
            investigation_id=inv_id,
            stage="approval_resume" if resume_approval_id else "retrieval",
        )
    )

    _metrics.worker_jobs_started_total.inc()
    logger.info(
        "retrieval_job_started",
        attempt=attempt,
        paper_limit=paper_limit,
        is_approval_resume=resume_approval_id is not None,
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
        llm_provider = ProviderFactory.create(settings.LLM_PROVIDER)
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

        if execution.status in _TERMINAL_EXECUTION_STATUSES:
            logger.info(
                "execution_already_terminal",
                execution_id=exec_id,
                status=execution.status.value,
            )
            return None

        if resume_approval_id is None and execution.status == ExecutionStatus.WAITING_FOR_APPROVAL:
            logger.info(
                "execution_waiting_for_approval_skip",
                execution_id=exec_id,
            )
            return None

        # ── Reconcile a crash between pipeline finish and terminal-marking ──
        if resume_approval_id is None:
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

        # ── Atomic ownership claim (prevents concurrent workers) ─
        was_pending = execution.status == ExecutionStatus.PENDING
        if resume_approval_id is not None:
            ownership = execution_service.claim_execution_for_approval(
                execution_id,
                approval_id=resume_approval_id,
                owner_token=owner_token,
                lease_ttl_seconds=settings.WORKER_LEASE_TTL_SECONDS,
            )
        else:
            ownership = execution_service.claim_execution(
                execution_id,
                owner_token=owner_token,
                lease_ttl_seconds=settings.WORKER_LEASE_TTL_SECONDS,
            )
        if ownership is None:
            logger.warning(
                "execution_claim_skipped",
                execution_id=exec_id,
                is_approval_resume=resume_approval_id is not None,
            )
            return None

        if resume_approval_id is not None:
            logger.info(
                "approval_resume_claimed",
                execution_id=exec_id,
                investigation_id=inv_id,
                approval_id=str(resume_approval_id),
                ownership_version=ownership.ownership_version,
                attempt_number=ownership.attempt_number,
            )

        # Resolve ApprovalResumeDecision when already approved (resume or post-approval recovery)
        resume_decision: ApprovalResumeDecision | None = None
        approved_row_id: uuid.UUID | None = None
        if resume_approval_id is not None or (
            settings.RESEARCH_WORKFLOW_MODE == "agentic"
            and settings.AGENTIC_CHECKPOINT_ENABLED
            and settings.AGENTIC_HUMAN_APPROVAL_ENABLED
            and not was_pending
        ):
            approval_repo = ApprovalRepository(session)
            approved_row = (
                approval_repo.get_by_id(resume_approval_id)
                if resume_approval_id is not None
                else approval_repo.get_latest_approved_for_execution(execution_id)
            )
            if approved_row is not None and approved_row.status == ApprovalStatus.APPROVED:
                approved_row_id = approved_row.id
                if approved_row.decision_payload:
                    resume_decision = ApprovalResumeDecision.model_validate(
                        approved_row.decision_payload
                    )
                else:
                    decided_iso = (
                        (approved_row.decided_at or datetime.now(UTC)).astimezone(UTC).isoformat()
                    )
                    resume_decision = ApprovalResumeDecision(
                        approval_id=approved_row.id,
                        decision="approved",  # type: ignore[arg-type]
                        decided_by=approved_row.decided_by or "reviewer",
                        decided_at=decided_iso,
                        note=approved_row.decision_note,
                    )

        # Bind ownership fence across all persistent services
        stage_service.set_ownership(ownership)
        artifact_service.set_ownership(ownership)
        paper_service.set_ownership(ownership)
        extraction_service.set_ownership(ownership)
        analysis_service.set_ownership(ownership)
        gap_detection_service.set_ownership(ownership)
        timeline_service.set_ownership(ownership)

        investigation = InvestigationRepository(session).get_by_id(investigation_id)

        if (
            resume_approval_id is not None
            and investigation is not None
            and investigation.status == InvestigationStatus.WAITING_FOR_APPROVAL
        ):
            investigation.status = InvestigationStatus.GENERATING
            session.commit()
        elif was_pending and ownership.attempt_number == 1:
            if investigation is not None:
                investigation.status = InvestigationStatus.RETRIEVING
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

        job_id = ctx.get("job_id", "")
        queue_name = "arq:default"
        execution_service.update_metadata(
            execution_id,
            {
                "worker_hostname": socket.gethostname(),
                "worker_pid": os.getpid(),
                "job_id": job_id,
                "queue_name": queue_name,
                "owner_token": ownership.owner_token,
                "ownership_version": ownership.ownership_version,
                "attempt_number": ownership.attempt_number,
            },
            ownership=ownership,
        )

        # ── Build pipeline / workflow & start heartbeat ──────────
        workflow_mode = settings.RESEARCH_WORKFLOW_MODE
        if workflow_mode not in ("legacy", "agentic"):
            raise PipelineException(
                f"Unsupported RESEARCH_WORKFLOW_MODE: {workflow_mode!r}; "
                "expected 'legacy' or 'agentic'"
            )

        def _guard_execution() -> None:
            if ownership_lost_event.is_set():
                raise StaleOwnershipError(
                    execution_id,
                    owner_token=ownership.owner_token,
                    expected_version=ownership.ownership_version,
                    reason="heartbeat_lost",
                )
            with session_scope() as guard_db:
                if is_execution_cancelled(guard_db, execution_id):
                    raise ExecutionCancelledError(execution_id)
                verify_owned_execution_for_write(guard_db, ownership)

        heartbeat_task = asyncio.create_task(
            _lease_heartbeat_loop(
                ownership,
                interval_seconds=settings.WORKER_HEARTBEAT_INTERVAL_SECONDS,
                lease_ttl_seconds=settings.WORKER_LEASE_TTL_SECONDS,
                ownership_lost_event=ownership_lost_event,
            )
        )

        start = datetime.now(UTC)
        lost_wait_task = asyncio.create_task(ownership_lost_event.wait())

        if workflow_mode == "agentic":
            # Do not hold any synchronous Session across async LLM/LangGraph nodes.
            session.close()
            agentic_deps = build_default_workflow_dependencies(
                llm_provider=llm_provider,
                retrieval_service=retrieval_service,
                session_factory=session_scope,
                ownership=ownership,
                guard_fn=_guard_execution,
            )

            checkpointer = None
            checkpoint_enabled = bool(settings.AGENTIC_CHECKPOINT_ENABLED)
            if checkpoint_enabled:
                mgr = get_checkpoint_manager()
                if mgr is None:
                    mgr = await initialize_checkpointer(settings)
                if mgr is None:
                    raise PipelineException(
                        "AGENTIC_CHECKPOINT_ENABLED=true but checkpointer failed to initialize"
                    )
                identity = build_workflow_identity(
                    investigation_id=investigation_id,
                    execution_id=execution_id,
                    ownership=ownership,
                )

                def _fast_abort_check() -> None:
                    if ownership_lost_event.is_set():
                        raise StaleOwnershipError(
                            execution_id,
                            owner_token=ownership.owner_token,
                            expected_version=ownership.ownership_version,
                            reason="heartbeat_lost",
                        )

                checkpointer = mgr.create_execution_saver(
                    identity=identity,
                    fast_abort_check=_fast_abort_check,
                )

            human_approval_enabled = bool(
                settings.AGENTIC_HUMAN_APPROVAL_ENABLED and checkpoint_enabled
            )
            executor = AgenticWorkflowExecutor(agentic_deps, checkpointer=checkpointer)
            workflow_task = asyncio.create_task(
                executor.run(
                    investigation_id=investigation_id,
                    research_question=query,
                    execution_id=execution_id,
                    ownership_version=ownership.ownership_version,
                    owner_token=ownership.owner_token,
                    attempt_number=ownership.attempt_number,
                    paper_limit=min(paper_limit, settings.AGENTIC_MAX_PAPERS_PER_ITERATION),
                    max_total_papers=settings.AGENTIC_MAX_TOTAL_PAPERS,
                    max_refinements=settings.AGENTIC_MAX_REFINEMENT_ITERATIONS,
                    human_approval_enabled=human_approval_enabled,
                    resume_decision=resume_decision,
                )
            )
            done, pending = await asyncio.wait(
                {workflow_task, lost_wait_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lost_wait_task in done and workflow_task in pending:
                workflow_task.cancel()
                try:
                    await workflow_task
                except asyncio.CancelledError:
                    pass
                raise StaleOwnershipError(
                    execution_id,
                    owner_token=ownership.owner_token,
                    expected_version=ownership.ownership_version,
                    reason="heartbeat_lost_during_workflow",
                )
            lost_wait_task.cancel()
            try:
                await lost_wait_task
            except asyncio.CancelledError:
                pass

            workflow_result = await workflow_task
            elapsed = (datetime.now(UTC) - start).total_seconds()
            agentic_meta = {
                "workflow_mode": "agentic",
                "checkpoint_enabled": checkpoint_enabled,
                "human_approval_enabled": human_approval_enabled,
                "thread_id": workflow_result.thread_id,
                "checkpoint_ns": workflow_result.checkpoint_ns,
                "recovery_decision": workflow_result.recovery_decision,
                "resumed_from_checkpoint_id": workflow_result.resumed_from_checkpoint_id,
                "terminal_outcome": workflow_result.terminal_outcome.value,
                "token_usage": workflow_result.token_usage.model_dump(),
                "persisted_artifact_ids": workflow_result.persisted_artifact_ids,
                "refinement_iteration": workflow_result.state.get("refinement_iteration", 0),
                "paper_count": len(workflow_result.state.get("paper_ids") or []),
            }

            session = SessionLocal()
            if workflow_result.terminal_outcome == WorkflowTerminalOutcome.WAITING_FOR_APPROVAL:
                if resume_decision is not None:
                    raise PipelineException(
                        "Resumed execution unexpectedly paused again without consuming approval"
                    )
                ApprovalService(session).record_pending_approval_and_pause(
                    execution_id=execution_id,
                    investigation_id=investigation_id,
                    interrupt_id=workflow_result.interrupt_id or f"interrupt:{exec_id}",
                    checkpoint_id=workflow_result.interrupt_checkpoint_id,
                    thread_id=workflow_result.thread_id or exec_id,
                    requested_stage="synthesize_research",
                    review_payload=workflow_result.approval_payload or {},
                    extra_metadata=agentic_meta,
                    ownership=ownership,
                )
                cache = CacheService()
                deleted = await cache.delete_pattern(all_investigation_pattern(inv_id))
                if deleted:
                    _metrics.worker_cache_invalidations_total.inc(amount=deleted)
                return None

            if approved_row_id is not None:
                ob = ApprovalRepository(session).get_outbox_for_approval(
                    approved_row_id, for_update=True
                )
                if ob is not None and ob.status in (OutboxStatus.PENDING, OutboxStatus.DISPATCHED):
                    ob.status = OutboxStatus.COMPLETED
                    session.commit()

            if workflow_result.terminal_outcome == WorkflowTerminalOutcome.REJECTED:
                _finalize_execution(
                    session,
                    execution_id,
                    investigation_id,
                    ExecutionStatus.REJECTED,
                    message=workflow_result.error_message or "Execution rejected by reviewer",
                    extra_metadata={
                        **agentic_meta,
                        "failure_reason": (
                            workflow_result.failure_reason or "human_approval_rejected"
                        ),
                        "error": workflow_result.error_message,
                    },
                    ownership=ownership,
                )
                return None

            if workflow_result.terminal_outcome in (
                WorkflowTerminalOutcome.VALIDATION_FAILED,
                WorkflowTerminalOutcome.FAILED,
            ):
                _finalize_execution(
                    session,
                    execution_id,
                    investigation_id,
                    ExecutionStatus.FAILED,
                    message=workflow_result.error_message or "Agentic research workflow failed",
                    extra_metadata={
                        **agentic_meta,
                        "failure_reason": (
                            workflow_result.failure_reason or "agentic_workflow_failed"
                        ),
                        "error": workflow_result.error_message or "Agentic workflow failed",
                    },
                    ownership=ownership,
                )
                _metrics.worker_jobs_failed_total.inc()
                _metrics.investigation_failed_total.inc()
                return None

            insufficient = (
                workflow_result.terminal_outcome == WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE
            )
            _finalize_execution(
                session,
                execution_id,
                investigation_id,
                ExecutionStatus.COMPLETED,
                message=(
                    "Investigation completed with insufficient evidence after bounded refinement"
                    if insufficient
                    else "Agentic research workflow completed"
                ),
                extra_metadata={
                    **agentic_meta,
                    "insufficient_evidence": insufficient,
                },
                ownership=ownership,
            )

            asyncio.create_task(_generate_embeddings_background(investigation_id))

            cache = CacheService()
            deleted = await cache.delete_pattern(all_investigation_pattern(inv_id))
            if deleted:
                _metrics.worker_cache_invalidations_total.inc(amount=deleted)

            _metrics.worker_jobs_completed_total.inc()
            _metrics.investigation_completed_total.inc()
            _metrics.investigation_pipeline_duration_seconds.observe(elapsed)
            if resume_approval_id is not None:
                _metrics.approval_resume_total.inc(outcome="finished")
            return None

        # ── Legacy 9-stage deterministic pipeline ────────────────
        context = PipelineContext(
            investigation_id=investigation_id,
            execution_id=execution_id,
        )
        context.set_metadata("query", query)
        context.set_metadata("paper_limit", paper_limit)
        context.set_metadata("timeline_stage", "retrieving")
        context.set_metadata("ownership_version", ownership.ownership_version)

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

        # ── Execute (cancel pipeline immediately if lease is lost) ─
        pipeline_task = asyncio.create_task(definition.run(context, guard_fn=_guard_execution))
        done, pending = await asyncio.wait(
            {pipeline_task, lost_wait_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if lost_wait_task in done and pipeline_task in pending:
            pipeline_task.cancel()
            try:
                await pipeline_task
            except asyncio.CancelledError:
                pass
            raise StaleOwnershipError(
                execution_id,
                owner_token=ownership.owner_token,
                expected_version=ownership.ownership_version,
                reason="heartbeat_lost_during_stage",
            )
        lost_wait_task.cancel()
        try:
            await lost_wait_task
        except asyncio.CancelledError:
            pass
        final_context = await pipeline_task
        elapsed = (datetime.now(UTC) - start).total_seconds()

        # ── Handle result ────────────────────────────────────────
        if final_context.execution_state.get("failed_at"):
            _finalize_execution(
                session,
                execution_id,
                investigation_id,
                ExecutionStatus.FAILED,
                message="Retrieval failed",
                ownership=ownership,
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
                ownership=ownership,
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
            ownership=ownership,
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

    except ExecutionCancelledError:
        session.rollback()
        logger.info("retrieval_job_cancelled", execution_id=exec_id, investigation_id=inv_id)
        try:
            _reconcile_cancelled_execution(session, execution_id, investigation_id)
        except Exception:
            logger.exception("failed_to_reconcile_cancelled_execution", execution_id=exec_id)
        return None

    except StaleOwnershipError as exc:
        session.rollback()
        logger.warning(
            "worker_fenced_out",
            execution_id=exec_id,
            reason=exc.reason,
            expected_version=exc.expected_version,
            actual_version=exc.actual_version,
        )
        return None

    except CheckpointRecoveryError as exc:
        session.rollback()
        logger.error(
            "checkpoint_recovery_failed",
            execution_id=exec_id,
            investigation_id=inv_id,
            thread_id=exc.thread_id,
            checkpoint_id=exc.checkpoint_id,
            recovery_attempt=ownership.attempt_number if ownership else attempt,
            ownership_version=ownership.ownership_version if ownership else None,
            failure_reason=exc.reason.value,
        )
        try:
            _finalize_execution(
                session,
                execution_id,
                investigation_id,
                ExecutionStatus.FAILED,
                message=exc.safe_message,
                extra_metadata={
                    "workflow_mode": "agentic",
                    "checkpoint_enabled": True,
                    "thread_id": exc.thread_id,
                    "checkpoint_id": exc.checkpoint_id,
                    "failure_reason": exc.reason.value,
                    "error": exc.safe_message,
                },
                ownership=ownership,
            )
        except (StaleOwnershipError, ExecutionCancelledError):
            session.rollback()
        except Exception:
            logger.exception("failed_to_finalize_checkpoint_recovery_error", execution_id=exec_id)
        _metrics.worker_jobs_failed_total.inc()
        _metrics.investigation_failed_total.inc()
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
                ownership=ownership,
            )
        except (StaleOwnershipError, ExecutionCancelledError):
            session.rollback()
        except Exception:
            logger.exception("failed_to_finalize_pipeline_error", execution_id=exec_id)
        _metrics.worker_jobs_failed_total.inc()
        _metrics.investigation_failed_total.inc()
        return None

    except (ValidationError, LLMParsingError) as exc:
        session.rollback()
        logger.error(
            "retrieval_job_structured_output_invalid",
            execution_id=exec_id,
            investigation_id=inv_id,
            error_type=type(exc).__name__,
        )
        try:
            err_msg = f"Invalid structured LLM output: {type(exc).__name__}"
            _finalize_execution(
                session,
                execution_id,
                investigation_id,
                ExecutionStatus.FAILED,
                message=err_msg,
                extra_metadata={
                    "failure_reason": "invalid_structured_output",
                    "error": err_msg,
                },
                ownership=ownership,
            )
        except (StaleOwnershipError, ExecutionCancelledError):
            session.rollback()
        except Exception:
            logger.exception("failed_to_finalize_structured_output_error", execution_id=exec_id)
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
                ownership=ownership,
            )
        except (StaleOwnershipError, ExecutionCancelledError):
            session.rollback()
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

        effective_attempt = max(
            attempt,
            ownership.attempt_number if ownership is not None else attempt,
        )
        if effective_attempt >= MAX_RETRIES:
            try:
                permanent_msg = (
                    f"Pipeline failed after {effective_attempt} attempts: {type(exc).__name__}"
                )
                _finalize_execution(
                    session,
                    execution_id,
                    investigation_id,
                    ExecutionStatus.FAILED,
                    message=permanent_msg,
                    extra_metadata={
                        "failure_reason": "worker_max_attempts_exhausted",
                        "error": permanent_msg,
                    },
                    ownership=ownership,
                )
            except (StaleOwnershipError, ExecutionCancelledError):
                session.rollback()
            except Exception:
                logger.exception("failed_to_finalize_permanent_failure", execution_id=exec_id)
            logger.error(
                "retrieval_job_failed_permanent",
                execution_id=exec_id,
                attempt=attempt,
            )
            return None

        delay = 2 ** (attempt - 1) * 5
        if ownership is not None:
            try:
                staged = ExecutionRepository(session).stage_for_requeue(
                    execution_id,
                    expected_version=ownership.ownership_version,
                    grace_seconds=delay + settings.WORKER_LEASE_TTL_SECONDS,
                    retry_delay_seconds=delay,
                )
                if staged:
                    session.commit()
                else:
                    session.rollback()
            except Exception:
                session.rollback()
                logger.exception("failed_to_release_lease_for_retry", execution_id=exec_id)
        logger.warning(
            "retrieval_job_scheduling_retry",
            execution_id=exec_id,
            attempt=attempt,
            delay_seconds=delay,
        )
        raise Retry(defer=delay)

    finally:
        ownership_lost_event.set()
        if heartbeat_task is not None:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
        await retrieval_service.aclose()
        clear_worker_context()
        session.close()

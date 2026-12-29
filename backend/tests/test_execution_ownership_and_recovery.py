"""Tests for atomic execution ownership, leases, fencing, cancellation, and recovery."""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, select, text, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.modules.artifact.domain.models import Artifact, ArtifactStatus, ArtifactType
from app.modules.artifact.repository.repository import ArtifactRepository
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
    verify_owned_execution_for_write,
)
from app.modules.execution.recovery import ExecutionRecoveryService
from app.modules.execution.schemas.request import CreateExecutionRequest, UpdateExecutionRequest
from app.modules.execution.service.service import ExecutionService, ExecutionStageService
from app.modules.extraction.domain.models import ExtractedKnowledge
from app.modules.extraction.repository.repository import ExtractionRepository
from app.modules.investigation.domain.models import Investigation, InvestigationStatus
from app.modules.investigation.timeline.models import InvestigationTimeline
from app.modules.paper.domain.models import InvestigationPaper, Paper, PaperSource
from app.modules.paper.service.service import PaperService
from app.modules.retrieval.domain.paper import Paper as PaperDTO
from app.pipeline.context import PipelineContext
from app.pipeline.result import PipelineResult
from app.pipeline.runner import PipelineRunner
from app.pipeline.stage import PipelineStage
from app.plugins import registry
from app.workers.retrieval_job import _finalize_execution, retrieval_job


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type, _compiler, **_kw):
    return "JSON"


def _sqlite_session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    for table in (
        Investigation.__table__,
        Paper.__table__,
        PaperSource.__table__,
        InvestigationPaper.__table__,
        Execution.__table__,
        ExecutionStage.__table__,
        InvestigationTimeline.__table__,
        Artifact.__table__,
        ExtractedKnowledge.__table__,
    ):
        table.create(bind=engine)
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)


def _seed(
    db: Session,
    *,
    exec_status: ExecutionStatus = ExecutionStatus.PENDING,
    lease_expires_at: datetime | None = None,
    owner_token: str | None = None,
    ownership_version: int = 0,
    attempt_number: int = 0,
    metadata: dict | None = None,
) -> tuple[Investigation, Execution]:
    inv = Investigation(
        id=uuid.uuid4(),
        title="Ownership Test",
        topic="Execution fencing",
        status=InvestigationStatus.CREATED,
        paper_limit=5,
    )
    db.add(inv)
    db.flush()
    execution = Execution(
        id=uuid.uuid4(),
        investigation_id=inv.id,
        status=exec_status,
        trigger="manual",
        owner_token=owner_token,
        lease_expires_at=lease_expires_at,
        ownership_version=ownership_version,
        attempt_number=attempt_number,
        _metadata=metadata or {"query": "agentic retrieval", "paper_limit": 5},
    )
    db.add(execution)
    db.commit()
    return inv, execution


class _NoopStage(PipelineStage):
    def __init__(self, stage_name: str) -> None:
        self._name = stage_name

    def name(self) -> str:
        return self._name

    async def execute(self, context: PipelineContext) -> PipelineResult:
        return PipelineResult.SUCCESS


class TestExecutionOwnershipSQLite:
    def test_atomic_claim_and_duplicate_delivery_rejection(self) -> None:
        factory = _sqlite_session_factory()
        with factory() as db:
            _, execution = _seed(db)
            svc = ExecutionService(db)

            claim1 = svc.claim_execution(
                execution.id,
                owner_token="worker-1",
                lease_ttl_seconds=120.0,
            )
            assert claim1 is not None
            assert claim1.ownership_version == 1
            assert claim1.attempt_number == 1

            # Duplicate delivery while lease is active must be rejected cleanly
            claim2 = svc.claim_execution(
                execution.id,
                owner_token="worker-2",
                lease_ttl_seconds=120.0,
            )
            assert claim2 is None

    def test_lease_renewal_and_expired_reclamation(self) -> None:
        factory = _sqlite_session_factory()
        t0 = datetime.now(UTC)
        with factory() as db:
            _, execution = _seed(db)
            svc = ExecutionService(db)

            claim1 = svc.claim_execution(
                execution.id,
                owner_token="worker-1",
                lease_ttl_seconds=60.0,
                now=t0,
            )
            assert claim1 is not None

            # Renewal succeeds for owner within lease window
            renewed = svc.renew_lease(
                claim1,
                lease_ttl_seconds=60.0,
                now=t0 + timedelta(seconds=30),
            )
            assert renewed == t0 + timedelta(seconds=90)

            # Before t0+90s, worker-2 cannot reclaim
            assert (
                svc.claim_execution(
                    execution.id,
                    owner_token="worker-2",
                    lease_ttl_seconds=60.0,
                    now=t0 + timedelta(seconds=80),
                )
                is None
            )

            # After expiration (t0+95s), worker-2 reclaims and bumps version
            claim2 = svc.claim_execution(
                execution.id,
                owner_token="worker-2",
                lease_ttl_seconds=60.0,
                now=t0 + timedelta(seconds=95),
            )
            assert claim2 is not None
            assert claim2.ownership_version == 2
            assert claim2.attempt_number == 2

            # Stale worker-1 renewal fails cleanly
            assert (
                svc.renew_lease(
                    claim1,
                    lease_ttl_seconds=60.0,
                    now=t0 + timedelta(seconds=100),
                )
                is None
            )

    def test_stale_worker_blocked_across_all_writes(self) -> None:
        factory = _sqlite_session_factory()
        t0 = datetime.now(UTC)
        with factory() as db:
            inv, execution = _seed(db)
            svc = ExecutionService(db)

            stale_claim = svc.claim_execution(
                execution.id,
                owner_token="worker-old",
                lease_ttl_seconds=30.0,
                now=t0,
            )
            assert stale_claim is not None

            new_claim = svc.claim_execution(
                execution.id,
                owner_token="worker-new",
                lease_ttl_seconds=60.0,
                now=t0 + timedelta(seconds=45),
            )
            assert new_claim is not None
            assert new_claim.ownership_version == 2

            # Newer worker writes an artifact cleanly
            art_repo_new = ArtifactRepository(db, ownership=new_claim)
            created = art_repo_new.upsert_for_execution(
                Artifact(
                    investigation_id=inv.id,
                    execution_id=execution.id,
                    artifact_type=ArtifactType.RESEARCH_GAP_REPORT,
                    subtype="default",
                    status=ArtifactStatus.READY,
                    payload={"owner": "new"},
                )
            )
            db.commit()

            # 1. Stale artifact write rejected without overwriting newer worker's payload
            art_repo_stale = ArtifactRepository(db, ownership=stale_claim)
            with pytest.raises(StaleOwnershipError):
                art_repo_stale.upsert_for_execution(
                    Artifact(
                        investigation_id=inv.id,
                        execution_id=execution.id,
                        artifact_type=ArtifactType.RESEARCH_GAP_REPORT,
                        subtype="default",
                        status=ArtifactStatus.READY,
                        payload={"owner": "stale"},
                    )
                )
            db.rollback()
            refreshed = art_repo_new.get_by_id(created.id)
            assert refreshed is not None
            assert refreshed.payload == {"owner": "new"}

            # 2. Stale stage write rejected
            stage_svc = ExecutionStageService(db, ownership=stale_claim)
            with pytest.raises(StaleOwnershipError):
                asyncio.run(stage_svc.record_started(execution.id, "retrieve", 1))
            db.rollback()

            # 3. Stale extraction upsert rejected
            ext_repo = ExtractionRepository(db, ownership=stale_claim)
            with pytest.raises(StaleOwnershipError):
                ext_repo.upsert(
                    ExtractedKnowledge(
                        investigation_id=inv.id,
                        paper_id=uuid.uuid4(),
                        execution_id=execution.id,
                        paper_title="Stale paper",
                        summary="Stale",
                        model_used="mock",
                    )
                )
            db.rollback()

            # 4. Stale paper persistence rejected
            paper_svc = PaperService(db, ownership=stale_claim)
            with pytest.raises(StaleOwnershipError):
                paper_svc.persist_retrieved_papers(
                    inv.id,
                    [PaperDTO(title="Stale DTO", source="arxiv")],
                )
            db.rollback()

            # 5. Stale metadata & execution status updates rejected
            with pytest.raises(StaleOwnershipError):
                svc.update_metadata(execution.id, {"bad": True}, ownership=stale_claim)
            db.rollback()
            with pytest.raises(StaleOwnershipError):
                svc.update_execution(
                    execution.id,
                    UpdateExecutionRequest(status=ExecutionStatus.COMPLETED),
                    ownership=stale_claim,
                )
            db.rollback()

            # 6. Stale finalization rejected without overwriting execution
            with pytest.raises(StaleOwnershipError):
                _finalize_execution(
                    db,
                    execution.id,
                    inv.id,
                    ExecutionStatus.COMPLETED,
                    message="stale finalize",
                    ownership=stale_claim,
                )
            db.rollback()
            assert svc.get_execution(execution.id).status == ExecutionStatus.RUNNING

    def test_active_execution_unique_constraint_prevents_concurrent_runs(self) -> None:
        factory = _sqlite_session_factory()
        with factory() as db:
            inv, _ = _seed(db, exec_status=ExecutionStatus.PENDING)
            svc = ExecutionService(db)
            with pytest.raises(HTTPException) as exc:
                svc.create_execution(inv.id, CreateExecutionRequest(trigger="manual"))
            assert exc.value.status_code == 409

    def test_terminal_states_cannot_be_claimed_or_reopened(self) -> None:
        factory = _sqlite_session_factory()
        for terminal in (
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        ):
            with factory() as db:
                _, execution = _seed(db, exec_status=terminal)
                svc = ExecutionService(db)
                assert (
                    svc.claim_execution(
                        execution.id,
                        owner_token="worker-x",
                        lease_ttl_seconds=60.0,
                    )
                    is None
                )
                with pytest.raises(HTTPException) as exc:
                    svc.update_execution(
                        execution.id,
                        UpdateExecutionRequest(status=ExecutionStatus.RUNNING),
                    )
                assert exc.value.status_code == 409

    def test_cancellation_aborts_pipeline_between_stages_and_blocks_writes(self) -> None:
        factory = _sqlite_session_factory()
        with factory() as db:
            inv, execution = _seed(db)
            svc = ExecutionService(db)
            claim = svc.claim_execution(
                execution.id,
                owner_token="worker-1",
                lease_ttl_seconds=120.0,
            )
            assert claim is not None

            stages_run: list[str] = []

            class _CancellingFirstStage(PipelineStage):
                def name(self) -> str:
                    return "first"

                async def execute(self, context: PipelineContext) -> PipelineResult:
                    stages_run.append("first")
                    # External cancellation occurs during stage 1
                    svc.update_execution(
                        execution.id,
                        UpdateExecutionRequest(status=ExecutionStatus.CANCELLED),
                    )
                    return PipelineResult.SUCCESS

            runner = PipelineRunner(
                stages=[_CancellingFirstStage(), _NoopStage("second")],
                guard_fn=lambda: verify_owned_execution_for_write(db, claim),
            )
            with pytest.raises(ExecutionCancelledError):
                asyncio.run(
                    runner.run(
                        PipelineContext(
                            investigation_id=inv.id,
                            execution_id=execution.id,
                        )
                    )
                )
            assert stages_run == ["first"]


class TestStaleExecutionRecovery:
    def test_reconciles_all_terminal_stages_without_requeue(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime(2026, 12, 29, 0, 5, tzinfo=UTC)
        with factory() as db:
            inv, execution = _seed(
                db,
                exec_status=ExecutionStatus.RUNNING,
                owner_token="crashed-worker",
                lease_expires_at=now - timedelta(seconds=30),
                ownership_version=1,
                attempt_number=1,
            )
            for stage_name in registry.stage_names("retrieval"):
                db.add(
                    ExecutionStage(
                        execution_id=execution.id,
                        stage_name=stage_name,
                        status=ExecutionStageStatus.COMPLETED,
                        attempt=1,
                        started_at=now - timedelta(minutes=2),
                        completed_at=now - timedelta(minutes=1),
                    )
                )
            db.commit()

            enqueue_mock = AsyncMock(return_value="job-1")
            recovery = ExecutionRecoveryService(db)
            report = asyncio.run(
                recovery.recover_stale_executions(now=now, enqueue_fn=enqueue_mock)
            )

            assert report.scanned == 1
            assert report.reconciled_completed == 1
            assert report.requeued == 0
            enqueue_mock.assert_not_called()
            assert (
                ExecutionService(db).get_execution(execution.id).status == ExecutionStatus.COMPLETED
            )

    def test_requeues_mid_pipeline_stale_execution_and_fences_old_owner(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime(2026, 12, 29, 0, 5, tzinfo=UTC)
        with factory() as db:
            inv, execution = _seed(
                db,
                exec_status=ExecutionStatus.RUNNING,
                owner_token="crashed-worker",
                lease_expires_at=now - timedelta(seconds=30),
                ownership_version=1,
                attempt_number=1,
                metadata={"query": "graph rag", "paper_limit": 7},
            )
            db.add(
                ExecutionStage(
                    execution_id=execution.id,
                    stage_name="retrieve",
                    status=ExecutionStageStatus.COMPLETED,
                    attempt=1,
                    started_at=now - timedelta(minutes=2),
                    completed_at=now - timedelta(minutes=1),
                )
            )
            db.commit()

            enqueue_mock = AsyncMock(return_value="job-2")
            recovery = ExecutionRecoveryService(db)
            report = asyncio.run(
                recovery.recover_stale_executions(max_attempts=4, now=now, enqueue_fn=enqueue_mock)
            )

            assert report.scanned == 1
            assert report.requeued == 1
            enqueue_mock.assert_awaited_once_with(str(execution.id), str(inv.id), "graph rag", 7)

            refreshed = ExecutionService(db).get_execution(execution.id)
            assert refreshed is not None
            assert refreshed.owner_token is None
            assert refreshed.ownership_version == 2
            assert refreshed.lease_expires_at is not None

            # Stale owner token is fenced out immediately
            stale = ExecutionOwnershipContext(
                execution_id=execution.id,
                owner_token="crashed-worker",
                ownership_version=1,
            )
            with pytest.raises(StaleOwnershipError):
                verify_owned_execution_for_write(db, stale)

            # New worker claims immediately even within recovery grace window
            reclaimed = ExecutionService(db).claim_execution(
                execution.id,
                owner_token="worker-2",
                lease_ttl_seconds=120.0,
                now=now + timedelta(seconds=2),
            )
            assert reclaimed is not None
            assert reclaimed.ownership_version == 3
            assert reclaimed.attempt_number == 2

    def test_marks_failed_when_max_attempts_exhausted(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime(2026, 12, 29, 0, 5, tzinfo=UTC)
        with factory() as db:
            _, execution = _seed(
                db,
                exec_status=ExecutionStatus.RUNNING,
                owner_token="crashed-worker",
                lease_expires_at=now - timedelta(seconds=30),
                ownership_version=4,
                attempt_number=4,
            )
            enqueue_mock = AsyncMock()
            report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    max_attempts=4, now=now, enqueue_fn=enqueue_mock
                )
            )
            assert report.failed_max_attempts == 1
            enqueue_mock.assert_not_called()
            assert ExecutionService(db).get_execution(execution.id).status == ExecutionStatus.FAILED

    def test_worker_exits_without_side_effects_when_already_claimed(self, monkeypatch) -> None:
        factory = _sqlite_session_factory()
        now = datetime.now(UTC)
        with factory() as setup_db:
            inv, execution = _seed(
                setup_db,
                exec_status=ExecutionStatus.RUNNING,
                owner_token="active-worker",
                lease_expires_at=now + timedelta(seconds=120),
                ownership_version=1,
                attempt_number=1,
            )
            inv_id = inv.id
            exec_id = execution.id

        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)
        run_mock = Mock()
        monkeypatch.setattr("app.plugins.registry.get_pipeline", run_mock)

        asyncio.run(
            retrieval_job(
                {"job_try": 1, "job_id": "dup-job"},
                exec_id,
                inv_id,
                "agentic rag",
                5,
            )
        )
        run_mock.assert_not_called()

    def test_worker_cancels_inflight_pipeline_when_heartbeat_loses_lease(self, monkeypatch) -> None:
        from contextlib import contextmanager

        from app.config import get_settings

        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, execution = _seed(setup_db)
            inv_id = inv.id
            exec_id = execution.id

        @contextmanager
        def _test_scope():
            db = factory()
            try:
                yield db
                db.commit()
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

        settings_override = get_settings().model_copy(
            update={
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 0.02,
                "WORKER_LEASE_TTL_SECONDS": 5.0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", _test_scope)
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_override)

        pipeline_cancelled = False

        class _SlowStuckDefinition:
            async def run(self, context, guard_fn=None):
                nonlocal pipeline_cancelled
                # External worker reclaims ownership by bumping version in DB
                with factory() as steal_db:
                    steal_db.execute(
                        update(Execution)
                        .where(Execution.id == exec_id)
                        .values(
                            owner_token="other-worker",
                            ownership_version=Execution.ownership_version + 1,
                        )
                        .execution_options(synchronize_session=False)
                    )
                    steal_db.commit()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    pipeline_cancelled = True
                    raise
                return context

        monkeypatch.setattr(
            "app.plugins.registry.get_pipeline", lambda *a, **k: _SlowStuckDefinition()
        )

        asyncio.run(
            retrieval_job(
                {"job_try": 1, "job_id": "hb-job"},
                exec_id,
                inv_id,
                "agentic rag",
                5,
            )
        )
        assert pipeline_cancelled is True
        with factory() as verify_db:
            row = ExecutionService(verify_db).get_execution(exec_id)
            assert row is not None
            assert row.status == ExecutionStatus.RUNNING
            assert row.owner_token == "other-worker"

    def test_worker_releases_lease_when_scheduling_arq_retry(self, monkeypatch) -> None:
        from arq import Retry

        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, execution = _seed(setup_db)
            inv_id = inv.id
            exec_id = execution.id

        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)

        class _ExplodingDefinition:
            async def run(self, context, guard_fn=None):
                raise RuntimeError("transient network failure")

        monkeypatch.setattr(
            "app.plugins.registry.get_pipeline", lambda *a, **k: _ExplodingDefinition()
        )

        with pytest.raises(Retry):
            asyncio.run(
                retrieval_job(
                    {"job_try": 1, "job_id": "retry-job"},
                    exec_id,
                    inv_id,
                    "agentic rag",
                    5,
                )
            )

        with factory() as verify_db:
            # Retry path cleared owner_token, bumped version, and set retry_after backoff
            row = ExecutionService(verify_db).get_execution(exec_id)
            assert row is not None
            assert row.status == ExecutionStatus.RUNNING
            assert row.owner_token is None
            assert row.ownership_version == 2
            assert row.retry_after is not None

            # Early duplicate delivery before the 5s deferred retry window cannot steal ownership
            early = ExecutionService(verify_db).claim_execution(
                exec_id,
                owner_token="worker-early-dup",
                lease_ttl_seconds=120.0,
            )
            assert early is None

            # Once the 5s deferred retry window elapses, the scheduled retry can claim cleanly
            reclaimed = ExecutionService(verify_db).claim_execution(
                exec_id,
                owner_token="worker-attempt-2",
                lease_ttl_seconds=120.0,
                now=datetime.now(UTC) + timedelta(seconds=6),
            )
            assert reclaimed is not None
            assert reclaimed.ownership_version == 3


class TestPostgreSQLExecutionConcurrency:
    def test_concurrent_claims_and_stale_worker_fencing_on_postgres(self) -> None:
        pg_url = os.getenv("TEST_POSTGRES_URL")
        if not pg_url:
            pytest.skip("TEST_POSTGRES_URL not set; skipping PostgreSQL ownership concurrency test")

        engine = create_engine(pg_url, pool_size=6, max_overflow=4)
        factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)

        with factory() as setup_db:
            inv, execution = _seed(setup_db)
            inv_id = inv.id
            exec_id = execution.id

        # 1. Three concurrent workers race to claim the same PENDING execution
        wins: list[ExecutionOwnershipContext] = []
        losses = 0
        lock = threading.Lock()
        race_barrier = threading.Barrier(3)

        def _race_claim_synchronized(idx: int) -> None:
            nonlocal losses
            with factory() as db:
                svc = ExecutionService(db)
                race_barrier.wait(timeout=10)
                claim = svc.claim_execution(
                    exec_id,
                    owner_token=f"pg-racer-{idx}",
                    lease_ttl_seconds=60.0,
                )
                with lock:
                    if claim is not None:
                        wins.append(claim)
                    else:
                        losses += 1

        exec2_id = exec_id

        threads = [threading.Thread(target=_race_claim_synchronized, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        assert len(wins) == 1
        assert losses == 2
        winner = wins[0]
        assert winner.ownership_version == 1
        assert winner.attempt_number == 1

        # 2. Simulate lease expiry and reclaim by worker B
        future = datetime.now(UTC) + timedelta(seconds=120)
        with factory() as reclaim_db:
            reclaimer = ExecutionService(reclaim_db).claim_execution(
                exec2_id,
                owner_token="pg-reclaimer",
                lease_ttl_seconds=60.0,
                now=future,
            )
            assert reclaimer is not None
            assert reclaimer.ownership_version == 2
            assert reclaimer.attempt_number == 2

            ArtifactRepository(reclaim_db, ownership=reclaimer).upsert_for_execution(
                Artifact(
                    investigation_id=inv_id,
                    execution_id=exec2_id,
                    artifact_type=ArtifactType.PAPER_COLLECTION,
                    subtype="default",
                    status=ArtifactStatus.READY,
                    payload={"owner": "reclaimer"},
                )
            )
            reclaim_db.commit()

        # 3. Stale winner attempts concurrent artifact write -> blocked by FOR UPDATE fence
        with factory() as stale_db:
            with pytest.raises(StaleOwnershipError):
                ArtifactRepository(stale_db, ownership=winner).upsert_for_execution(
                    Artifact(
                        investigation_id=inv_id,
                        execution_id=exec2_id,
                        artifact_type=ArtifactType.PAPER_COLLECTION,
                        subtype="default",
                        status=ArtifactStatus.READY,
                        payload={"owner": "stale"},
                    )
                )
            stale_db.rollback()

        with factory() as verify_db:
            payload = verify_db.scalar(
                select(Artifact.payload).where(
                    Artifact.investigation_id == inv_id,
                    Artifact.execution_id == exec2_id,
                )
            )
            assert payload == {"owner": "reclaimer"}

            # DB partial unique index blocks second active execution on same investigation
            with pytest.raises(IntegrityError):
                verify_db.execute(
                    text(
                        "INSERT INTO executions (id, investigation_id, status, trigger) "
                        "VALUES (:id, :inv_id, 'PENDING', 'manual')"
                    ),
                    {"id": uuid.uuid4(), "inv_id": inv_id},
                )
            verify_db.rollback()

        engine.dispose()

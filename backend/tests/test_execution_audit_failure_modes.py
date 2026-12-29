"""Targeted audit tests for expired leases, enqueue failures, terminal races, heartbeat contention, and retry budgets."""

from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.modules.artifact.domain.models import Artifact, ArtifactStatus, ArtifactType
from app.modules.artifact.repository.repository import ArtifactRepository
from app.modules.execution.domain.models import (
    Execution,
    ExecutionStatus,
)
from app.modules.execution.exceptions import (
    ExecutionCancelledError,
    StaleOwnershipError,
)
from app.modules.execution.ownership import ExecutionOwnershipContext
from app.modules.execution.recovery import ExecutionRecoveryService
from app.modules.execution.repository.repository import ExecutionRepository
from app.modules.execution.schemas.request import UpdateExecutionRequest
from app.modules.execution.service.service import ExecutionService, ExecutionStageService
from app.modules.extraction.domain.models import ExtractedKnowledge
from app.modules.extraction.repository.repository import ExtractionRepository
from app.modules.investigation.domain.models import Investigation, InvestigationStatus
from app.workers.retrieval_job import (
    _finalize_execution,
    _lease_heartbeat_loop,
    retrieval_job,
)
from tests.test_execution_ownership_and_recovery import _seed, _sqlite_session_factory


class TestRecoveryFaultInjectionAndRetries:
    def test_redis_enqueue_failure_reopens_execution_without_manual_fix(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime(2026, 12, 29, 1, 0, tzinfo=UTC)
        with factory() as db:
            inv, execution = _seed(
                db,
                exec_status=ExecutionStatus.RUNNING,
                owner_token="crashed-worker",
                lease_expires_at=now - timedelta(seconds=10),
                ownership_version=1,
                attempt_number=1,
                metadata={"query": "fault injection", "paper_limit": 5},
            )

            failing_enqueue = AsyncMock(side_effect=ConnectionError("Redis unavailable"))
            report1 = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    max_attempts=4,
                    grace_seconds=60.0,
                    now=now,
                    enqueue_fn=failing_enqueue,
                )
            )
            assert report1.scanned == 1
            assert report1.requeued == 0
            assert len(report1.errors) == 1

            # Grace window was immediately expired so the next sweep does NOT wait 60s
            refreshed = ExecutionService(db).get_execution(execution.id)
            assert refreshed is not None
            assert refreshed.owner_token is None
            assert refreshed.ownership_version == 2
            assert refreshed.lease_expires_at is not None
            lease_exp = (
                refreshed.lease_expires_at
                if refreshed.lease_expires_at.tzinfo is not None
                else refreshed.lease_expires_at.replace(tzinfo=UTC)
            )
            assert lease_exp < now

            # Second sweep succeeds cleanly once Redis recovers
            healthy_enqueue = AsyncMock(return_value="arq-job-recovered")
            report2 = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    max_attempts=4,
                    grace_seconds=60.0,
                    now=now + timedelta(seconds=1),
                    enqueue_fn=healthy_enqueue,
                )
            )
            assert report2.scanned == 1
            assert report2.requeued == 1
            assert not report2.errors
            healthy_enqueue.assert_awaited_once_with(
                str(execution.id), str(inv.id), "fault injection", 5
            )

    def test_process_crash_after_stage_commit_recovers_after_grace_expires(self) -> None:
        factory = _sqlite_session_factory()
        t0 = datetime(2026, 12, 29, 1, 0, tzinfo=UTC)
        with factory() as db:
            inv, execution = _seed(
                db,
                exec_status=ExecutionStatus.RUNNING,
                owner_token="crashed-worker",
                lease_expires_at=t0 - timedelta(seconds=10),
                ownership_version=1,
                attempt_number=1,
                metadata={"query": "post-commit crash", "paper_limit": 3},
            )
            # Simulate crash right after stage_for_requeue() committed (enqueue_fn=None)
            ExecutionRecoveryService(db)._exec_repo.stage_for_requeue(
                execution.id,
                expected_version=1,
                grace_seconds=30.0,
                now=t0,
            )
            db.commit()

            # During grace window, sweep does not double-enqueue
            enqueue_mock = AsyncMock(return_value="job-x")
            mid_report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    now=t0 + timedelta(seconds=10),
                    enqueue_fn=enqueue_mock,
                )
            )
            assert mid_report.scanned == 0
            enqueue_mock.assert_not_called()

            # Once grace window expires, next sweep picks it up and enqueues cleanly
            late_report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    now=t0 + timedelta(seconds=35),
                    enqueue_fn=enqueue_mock,
                )
            )
            assert late_report.scanned == 1
            assert late_report.requeued == 1
            enqueue_mock.assert_awaited_once_with(
                str(execution.id), str(inv.id), "post-commit crash", 3
            )

    def test_legacy_running_null_lease_is_recovered_not_stranded(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime(2026, 12, 29, 1, 0, tzinfo=UTC)
        with factory() as db:
            _, legacy_no_query = _seed(
                db,
                exec_status=ExecutionStatus.RUNNING,
                owner_token=None,
                lease_expires_at=None,
                ownership_version=0,
                attempt_number=0,
                metadata={},
            )
            # Seeded metadata defaults to empty dict when metadata={} explicitly -> wait _seed used `or`
            legacy_no_query._metadata = {}
            db.commit()

            report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    max_attempts=4,
                    now=now,
                    enqueue_fn=AsyncMock(return_value="unused"),
                )
            )
            assert report.scanned == 1
            assert report.failed_missing_metadata == 1
            refreshed = ExecutionService(db).get_execution(legacy_no_query.id)
            assert refreshed is not None
            assert refreshed.status == ExecutionStatus.FAILED

    def test_recovery_respects_combined_attempt_budget_across_arq_job_try_reset(
        self, monkeypatch
    ) -> None:
        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, execution = _seed(
                setup_db,
                exec_status=ExecutionStatus.RUNNING,
                owner_token=None,
                lease_expires_at=datetime.now(UTC) + timedelta(seconds=30),
                ownership_version=3,
                attempt_number=3,  # Prior attempts exhausted 3 of 4 total budget
                metadata={"query": "retry budget", "paper_limit": 5},
            )
            inv_id = inv.id
            exec_id = execution.id

        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)

        class _ExplodingPipeline:
            async def run(self, context, guard_fn=None):
                raise RuntimeError("boom on attempt 4")

        monkeypatch.setattr(
            "app.plugins.registry.get_pipeline",
            lambda *a, **k: _ExplodingPipeline(),
        )

        # Recovered ARQ job restarts at ctx["job_try"]=1, while DB attempt_number becomes 4.
        # Worker must NOT raise Retry for another 4 cycles; it must finalize FAILED.
        asyncio.run(
            retrieval_job(
                {"job_try": 1, "job_id": "recovered-job"},
                exec_id,
                inv_id,
                "retry budget",
                5,
            )
        )

        with factory() as verify_db:
            row = ExecutionService(verify_db).get_execution(exec_id)
            assert row is not None
            assert row.status == ExecutionStatus.FAILED
            assert row.attempt_number == 4

    def test_transient_heartbeat_db_error_does_not_abort_healthy_ownership(
        self, monkeypatch
    ) -> None:
        attempts = 0
        renewed_calls = 0

        class _FlakyRepo:
            def __init__(self, db) -> None:
                pass

            def renew_lease(self, ownership, *, lease_ttl_seconds: float):
                nonlocal attempts, renewed_calls
                attempts += 1
                if attempts == 1:
                    raise OperationalError("SELECT 1", {}, Exception("transient blip"))
                renewed_calls += 1
                return datetime.now(UTC) + timedelta(seconds=lease_ttl_seconds)

        @contextmanager
        def _fake_scope():
            yield object()

        monkeypatch.setattr("app.workers.retrieval_job.session_scope", _fake_scope)
        monkeypatch.setattr("app.workers.retrieval_job.ExecutionRepository", _FlakyRepo)

        async def _run() -> bool:
            lost = asyncio.Event()
            ownership = ExecutionOwnershipContext(
                execution_id=uuid.uuid4(),
                owner_token="worker-1",
                ownership_version=1,
            )
            task = asyncio.create_task(
                _lease_heartbeat_loop(
                    ownership,
                    interval_seconds=0.02,
                    lease_ttl_seconds=60.0,
                    ownership_lost_event=lost,
                )
            )
            await asyncio.sleep(0.08)
            still_ok = not lost.is_set()
            lost.set()
            await task
            return still_ok

        assert asyncio.run(_run()) is True
        assert attempts >= 2
        assert renewed_calls >= 1

    def test_retrieval_job_deferred_retry_blocks_early_duplicate_claim(self, monkeypatch) -> None:
        from arq import Retry

        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, execution = _seed(
                setup_db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "deferred arq retry", "paper_limit": 5},
            )
            inv_id = inv.id
            exec_id = execution.id

        @contextmanager
        def _fake_session_scope():
            db = factory()
            try:
                yield db
            finally:
                db.close()

        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", _fake_session_scope)
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_args, **_kwargs: object(),
        )

        class _FailPipeline:
            async def run(self, context, **_kwargs):
                raise RuntimeError("transient error triggering deferred retry")

        monkeypatch.setattr(
            "app.workers.retrieval_job.registry.get_pipeline",
            lambda *_args, **_kwargs: _FailPipeline(),
        )

        before = datetime.now(UTC)
        with pytest.raises(Retry):
            asyncio.run(
                retrieval_job(
                    {"job_try": 1, "job_id": "job-1"},
                    exec_id,
                    inv_id,
                    "deferred arq retry",
                    5,
                )
            )
        after = datetime.now(UTC)

        with factory() as check_db:
            row = ExecutionService(check_db).get_execution(exec_id)
            assert row is not None
            assert row.status == ExecutionStatus.RUNNING
            assert row.owner_token is None
            assert row.attempt_number == 1
            assert row.retry_after is not None
            retry_after_utc = (
                row.retry_after
                if row.retry_after.tzinfo is not None
                else row.retry_after.replace(tzinfo=UTC)
            )
            # For job_try=1, delay is 2**(0)*5 = 5s
            assert before + timedelta(seconds=4.5) <= retry_after_utc
            assert retry_after_utc <= after + timedelta(seconds=5.5)

            # Early duplicate delivery before retry_after must NOT claim
            early = ExecutionService(check_db).claim_execution(
                exec_id,
                owner_token="early-dup-worker",
                lease_ttl_seconds=60.0,
                now=before + timedelta(seconds=2.0),
            )
            assert early is None

            # Delivery at/after retry_after succeeds
            ready = ExecutionService(check_db).claim_execution(
                exec_id,
                owner_token="scheduled-retry-worker",
                lease_ttl_seconds=60.0,
                now=after + timedelta(seconds=5.5),
            )
            assert ready is not None
            assert ready.attempt_number == 2
            assert ready.ownership_version == row.ownership_version + 1


class TestPostgreSQLAuditFailureModes:
    @pytest.fixture
    def pg_factory(self):
        pg_url = os.getenv("TEST_POSTGRES_URL")
        if not pg_url:
            pytest.skip("TEST_POSTGRES_URL not set; skipping real PostgreSQL audit tests")
        engine = create_engine(pg_url, pool_size=8, max_overflow=4)
        factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
        try:
            yield factory
        finally:
            engine.dispose()

    def test_expired_lease_without_reclaim_blocks_all_writes(self, pg_factory) -> None:
        with pg_factory() as setup_db:
            inv, execution = _seed(setup_db)
            inv_id = inv.id
            exec_id = execution.id
            claim_a = ExecutionService(setup_db).claim_execution(
                exec_id,
                owner_token="pg-expired-worker",
                lease_ttl_seconds=60.0,
            )
            assert claim_a is not None

            # Force lease expiration in DB WITHOUT changing owner_token or ownership_version
            setup_db.execute(
                text(
                    "UPDATE executions "
                    "SET lease_expires_at = clock_timestamp() - interval '5 seconds' "
                    "WHERE id = :id"
                ),
                {"id": exec_id},
            )
            setup_db.commit()

        # 1. Artifact write rejected
        with pg_factory() as db1:
            with pytest.raises(StaleOwnershipError) as exc1:
                ArtifactRepository(db1, ownership=claim_a).upsert_for_execution(
                    Artifact(
                        investigation_id=inv_id,
                        execution_id=exec_id,
                        artifact_type=ArtifactType.PAPER_COLLECTION,
                        subtype="default",
                        status=ArtifactStatus.READY,
                        payload={"expired": True},
                    )
                )
            assert exc1.value.reason == "lease_expired"
            db1.rollback()

        # 2. Finalization rejected
        with pg_factory() as db2:
            with pytest.raises(StaleOwnershipError) as exc2:
                _finalize_execution(
                    db2,
                    exec_id,
                    inv_id,
                    ExecutionStatus.COMPLETED,
                    message="expired finish",
                    ownership=claim_a,
                )
            assert exc2.value.reason == "lease_expired"
            db2.rollback()

        # 3. Extraction persistence rejected
        with pg_factory() as db3:
            with pytest.raises(StaleOwnershipError) as exc3:
                ExtractionRepository(db3, ownership=claim_a).upsert(
                    ExtractedKnowledge(
                        investigation_id=inv_id,
                        paper_id=uuid.uuid4(),
                        execution_id=exec_id,
                        paper_title="Expired Paper",
                        summary="Expired",
                        model_used="mock",
                    )
                )
            assert exc3.value.reason == "lease_expired"
            db3.rollback()

        # 4. Stage write rejected
        with pg_factory() as db4:
            with pytest.raises(StaleOwnershipError) as exc4:
                asyncio.run(
                    ExecutionStageService(db4, ownership=claim_a).record_started(
                        exec_id, "retrieve", 1
                    )
                )
            assert exc4.value.reason == "lease_expired"
            db4.rollback()

        # 5. Long-running transaction simulation: begin TX while lease valid, expire in TX2, clock_timestamp catches expiry
        with pg_factory() as fresh_db:
            fresh_db.execute(
                text(
                    "UPDATE executions "
                    "SET lease_expires_at = clock_timestamp() + interval '10 seconds' "
                    "WHERE id = :id"
                ),
                {"id": exec_id},
            )
            fresh_db.commit()

        with pg_factory() as long_tx:
            # Start PostgreSQL transaction BEFORE lease expires
            assert (
                long_tx.scalar(select(Execution.status).where(Execution.id == exec_id))
                == ExecutionStatus.RUNNING
            )
            with pg_factory() as exp_db:
                exp_db.execute(
                    text(
                        "UPDATE executions "
                        "SET lease_expires_at = clock_timestamp() - interval '2 seconds' "
                        "WHERE id = :id"
                    ),
                    {"id": exec_id},
                )
                exp_db.commit()

            with pytest.raises(StaleOwnershipError) as exc_long:
                ArtifactRepository(long_tx, ownership=claim_a).upsert_for_execution(
                    Artifact(
                        investigation_id=inv_id,
                        execution_id=exec_id,
                        artifact_type=ArtifactType.RESEARCH_GAP_REPORT,
                        subtype="default",
                        status=ArtifactStatus.READY,
                        payload={"long_tx": True},
                    )
                )
            assert exc_long.value.reason == "lease_expired"
            long_tx.rollback()

        with pg_factory() as verify_db:
            assert (
                verify_db.scalar(select(Execution.status).where(Execution.id == exec_id))
                == ExecutionStatus.RUNNING
            )
            assert (
                verify_db.execute(
                    text("SELECT count(*) FROM artifacts WHERE execution_id = :e"),
                    {"e": exec_id},
                ).scalar_one()
                == 0
            )

    def test_concurrent_terminal_transitions_are_atomic_and_mutually_exclusive(
        self, pg_factory
    ) -> None:
        # Sub-case A: Worker completion vs API cancellation
        with pg_factory() as setup_db:
            inv, exe = _seed(setup_db)
            inv_id, exec_id = inv.id, exe.id
            claim = ExecutionService(setup_db).claim_execution(
                exec_id,
                owner_token="worker-term-race",
                lease_ttl_seconds=120.0,
            )
            assert claim is not None

        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        lock = threading.Lock()

        def _worker_complete() -> None:
            with pg_factory() as db:
                barrier.wait(timeout=10)
                try:
                    ok = _finalize_execution(
                        db,
                        exec_id,
                        inv_id,
                        ExecutionStatus.COMPLETED,
                        message="done",
                        ownership=claim,
                    )
                    with lock:
                        outcomes.append(f"complete:{ok}")
                except (ExecutionCancelledError, StaleOwnershipError) as exc:
                    db.rollback()
                    with lock:
                        outcomes.append(f"complete_blocked:{type(exc).__name__}")

        def _api_cancel() -> None:
            with pg_factory() as db:
                barrier.wait(timeout=10)
                try:
                    ExecutionService(db).update_execution(
                        exec_id,
                        UpdateExecutionRequest(status=ExecutionStatus.CANCELLED),
                    )
                    with lock:
                        outcomes.append("cancel:ok")
                except HTTPException as exc:
                    db.rollback()
                    with lock:
                        outcomes.append(f"cancel_blocked:{exc.status_code}")

        t1 = threading.Thread(target=_worker_complete)
        t2 = threading.Thread(target=_api_cancel)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        assert len(outcomes) == 2
        # Exactly one winner and one rejected/blocked
        with pg_factory() as check_db:
            final_status = check_db.scalar(select(Execution.status).where(Execution.id == exec_id))
            assert final_status in (ExecutionStatus.COMPLETED, ExecutionStatus.CANCELLED)
            if final_status == ExecutionStatus.COMPLETED:
                assert "complete:True" in outcomes
                assert "cancel_blocked:409" in outcomes
            else:
                assert "cancel:ok" in outcomes
                assert "complete_blocked:ExecutionCancelledError" in outcomes

        # Sub-case B: Two competing API terminal transitions (FAILED vs COMPLETED)
        with pg_factory() as setup_db:
            inv_b = Investigation(
                id=uuid.uuid4(),
                title="Terminal Race B",
                topic="Race B",
                status=InvestigationStatus.CREATED,
                paper_limit=5,
            )
            setup_db.add(inv_b)
            setup_db.flush()
            exe_b = Execution(
                id=uuid.uuid4(),
                investigation_id=inv_b.id,
                status=ExecutionStatus.RUNNING,
                trigger="manual",
            )
            setup_db.add(exe_b)
            setup_db.commit()
            exe_b_id = exe_b.id

        barrier_b = threading.Barrier(2)
        outcomes_b: list[str] = []

        def _finish_as(target: ExecutionStatus) -> None:
            with pg_factory() as db:
                barrier_b.wait(timeout=10)
                try:
                    ExecutionService(db).update_execution(
                        exe_b_id,
                        UpdateExecutionRequest(status=target),
                    )
                    with lock:
                        outcomes_b.append(f"won:{target.value}")
                except HTTPException as exc:
                    db.rollback()
                    with lock:
                        outcomes_b.append(f"blocked:{target.value}:{exc.status_code}")

        tb1 = threading.Thread(target=_finish_as, args=(ExecutionStatus.COMPLETED,))
        tb2 = threading.Thread(target=_finish_as, args=(ExecutionStatus.FAILED,))
        tb1.start()
        tb2.start()
        tb1.join(timeout=15)
        tb2.join(timeout=15)

        winners = [o for o in outcomes_b if o.startswith("won:")]
        blocked = [o for o in outcomes_b if o.startswith("blocked:")]
        assert len(winners) == 1
        assert len(blocked) == 1
        assert ":409" in blocked[0]

    def test_concurrent_recovery_sweeps_do_not_double_enqueue(self, pg_factory) -> None:
        exec_ids: list[uuid.UUID] = []
        with pg_factory() as setup_db:
            for i in range(2):
                inv = Investigation(
                    id=uuid.uuid4(),
                    title=f"ConcRec {i}",
                    topic="Recovery race",
                    status=InvestigationStatus.RETRIEVING,
                    paper_limit=5,
                )
                setup_db.add(inv)
                setup_db.flush()
                exe = Execution(
                    id=uuid.uuid4(),
                    investigation_id=inv.id,
                    status=ExecutionStatus.RUNNING,
                    trigger="manual",
                    owner_token=f"dead-{i}",
                    lease_expires_at=datetime.now(UTC) - timedelta(minutes=2),
                    ownership_version=1,
                    attempt_number=1,
                    _metadata={"query": f"q{i}", "paper_limit": 5},
                )
                setup_db.add(exe)
                setup_db.flush()
                exec_ids.append(exe.id)
            setup_db.commit()

        enqueued: list[str] = []
        lock = threading.Lock()
        barrier = threading.Barrier(2)

        def _sweep() -> None:
            async def _fake_enqueue(eid: str, iid: str, q: str, lim: int) -> str:
                with lock:
                    enqueued.append(eid)
                return f"job-{eid}"

            with pg_factory() as db:
                barrier.wait(timeout=10)
                svc = ExecutionRecoveryService(db)
                asyncio.run(
                    svc.recover_stale_executions(
                        max_attempts=4,
                        grace_seconds=60.0,
                        enqueue_fn=_fake_enqueue,
                    )
                )

        s1 = threading.Thread(target=_sweep)
        s2 = threading.Thread(target=_sweep)
        s1.start()
        s2.start()
        s1.join(timeout=15)
        s2.join(timeout=15)

        target_strs = {str(eid) for eid in exec_ids}
        dispatched = [e for e in enqueued if e in target_strs]
        assert len(dispatched) == 2
        assert set(dispatched) == target_strs

    def test_heartbeat_during_child_write_and_finalization(self, pg_factory) -> None:
        with pg_factory() as setup_db:
            inv, exe = _seed(setup_db)
            inv_id, exec_id = inv.id, exe.id
            claim = ExecutionService(setup_db).claim_execution(
                exec_id,
                owner_token="hb-worker",
                lease_ttl_seconds=60.0,
            )
            assert claim is not None

        # 1. Hold FOR UPDATE lock during child artifact write for 150ms while heartbeat runs concurrently
        entered_lock = threading.Event()
        hb_result: list[datetime | None] = []

        def _slow_child_write() -> None:
            with pg_factory() as db:
                ArtifactRepository(db, ownership=claim).upsert_for_execution(
                    Artifact(
                        investigation_id=inv_id,
                        execution_id=exec_id,
                        artifact_type=ArtifactType.KNOWLEDGE_PACKAGE,
                        subtype="default",
                        status=ArtifactStatus.READY,
                        payload={"hb_contention": True},
                    )
                )
                entered_lock.set()
                time.sleep(0.15)
                db.commit()

        def _concurrent_heartbeat() -> None:
            entered_lock.wait(timeout=5)
            with pg_factory() as db:
                hb_result.append(ExecutionService(db).renew_lease(claim, lease_ttl_seconds=120.0))

        tw = threading.Thread(target=_slow_child_write)
        th = threading.Thread(target=_concurrent_heartbeat)
        tw.start()
        th.start()
        tw.join(timeout=10)
        th.join(timeout=10)

        assert len(hb_result) == 1 and hb_result[0] is not None

        # 2. Heartbeat racing with finalization completes safely and never returns to RUNNING
        with pg_factory() as fin_db:
            assert (
                _finalize_execution(
                    fin_db,
                    exec_id,
                    inv_id,
                    ExecutionStatus.COMPLETED,
                    message="finished",
                    ownership=claim,
                )
                is True
            )

        with pg_factory() as late_hb_db:
            assert ExecutionService(late_hb_db).renew_lease(claim, lease_ttl_seconds=60.0) is None

    def test_deferred_retry_claim_timing_and_concurrency_on_postgres(self, pg_factory) -> None:
        """Real PostgreSQL proof for deferred retry eligibility vs recovery grace separation."""
        with pg_factory() as setup_db:
            _, execution = _seed(
                setup_db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "pg deferred retry timing", "paper_limit": 5},
            )
            exec_id = execution.id

            # 1. Worker A claims execution.
            claim_a = ExecutionService(setup_db).claim_execution(
                exec_id,
                owner_token="worker-a",
                lease_ttl_seconds=120.0,
            )
            assert claim_a is not None
            assert claim_a.attempt_number == 1

            # 2. Worker A stages a deferred retry (2s retry backoff, 122s recovery grace).
            staged_version = ExecutionRepository(setup_db).stage_for_requeue(
                exec_id,
                expected_version=claim_a.ownership_version,
                grace_seconds=122.0,
                retry_delay_seconds=2.0,
            )
            setup_db.commit()
            assert staged_version == claim_a.ownership_version + 1

        # 3. Duplicate delivery attempts immediate claim before retry_after -> MUST fail.
        with pg_factory() as dup_db:
            early_claim = ExecutionService(dup_db).claim_execution(
                exec_id,
                owner_token="early-duplicate-worker",
                lease_ttl_seconds=120.0,
            )
            assert early_claim is None
            early_row = ExecutionService(dup_db).get_execution(exec_id)
            assert early_row is not None
            assert early_row.status == ExecutionStatus.RUNNING
            assert early_row.owner_token is None
            assert early_row.ownership_version == staged_version
            assert early_row.attempt_number == 1
            assert early_row.retry_after is not None

        # 4. Stale recovery sweep while waiting for backoff -> MUST NOT prematurely reclaim.
        early_enqueues: list[str] = []

        async def _capture_early_enqueue(eid: str, *_args) -> str:
            early_enqueues.append(eid)
            return f"unexpected-{eid}"

        with pg_factory() as rec_db:
            asyncio.run(
                ExecutionRecoveryService(rec_db).recover_stale_executions(
                    enqueue_fn=_capture_early_enqueue,
                )
            )
            assert str(exec_id) not in early_enqueues
            post_sweep_row = ExecutionService(rec_db).get_execution(exec_id)
            assert post_sweep_row is not None
            assert post_sweep_row.ownership_version == staged_version

        # 5. Advance past intended 2s retry time (still well inside 122s recovery grace).
        time.sleep(2.15)

        # Still inside recovery grace -> stale recovery must not steal it before claim.
        with pg_factory() as rec_db2:
            asyncio.run(
                ExecutionRecoveryService(rec_db2).recover_stale_executions(
                    enqueue_fn=_capture_early_enqueue,
                )
            )
            assert str(exec_id) not in early_enqueues

        # 6. Concurrent eligible claims race at retry time -> strictly ONE owner wins.
        barrier = threading.Barrier(2)
        concurrent_claims: list[ExecutionOwnershipContext | None] = []
        lock = threading.Lock()

        def _claim_worker(idx: int) -> None:
            with pg_factory() as worker_db:
                barrier.wait(timeout=10)
                claimed = ExecutionService(worker_db).claim_execution(
                    exec_id,
                    owner_token=f"concurrent-retry-worker-{idx}",
                    lease_ttl_seconds=120.0,
                )
                with lock:
                    concurrent_claims.append(claimed)

        t1 = threading.Thread(target=_claim_worker, args=(1,))
        t2 = threading.Thread(target=_claim_worker, args=(2,))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        winners = [c for c in concurrent_claims if c is not None]
        losers = [c for c in concurrent_claims if c is None]
        assert len(winners) == 1
        assert len(losers) == 1
        winner = winners[0]
        assert winner.ownership_version == staged_version + 1
        assert winner.attempt_number == 2

        with pg_factory() as verify_db:
            final_row = ExecutionService(verify_db).get_execution(exec_id)
            assert final_row is not None
            assert final_row.status == ExecutionStatus.RUNNING
            assert final_row.owner_token == winner.owner_token
            assert final_row.retry_after is None

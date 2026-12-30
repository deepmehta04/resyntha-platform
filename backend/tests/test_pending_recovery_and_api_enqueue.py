"""Regression tests for abandoned PENDING execution recovery, API enqueue failures, and attempt budgets."""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from arq import Retry
from fastapi import FastAPI, status
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker

from app.api.v1 import v1_router
from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.execution.recovery import (
    ExecutionRecoveryService,
    RecoveryFailureReason,
)
from app.modules.execution.service.service import ExecutionService
from app.modules.investigation.domain.models import Investigation, InvestigationStatus
from app.workers.retrieval_job import MAX_RETRIES, retrieval_job
from tests.test_execution_ownership_and_recovery import _seed, _sqlite_session_factory


class TestAbandonedPendingRecovery:
    def test_fresh_pending_execution_not_prematurely_recovered(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime.now(UTC)
        with factory() as db:
            _, execution = _seed(db, exec_status=ExecutionStatus.PENDING)
            execution.created_at = now - timedelta(seconds=15)
            db.commit()

            enqueue_mock = AsyncMock(return_value="job-unused")
            report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    pending_timeout_seconds=120.0,
                    now=now,
                    enqueue_fn=enqueue_mock,
                )
            )
            assert report.pending_scanned == 0
            assert report.pending_requeued == 0
            enqueue_mock.assert_not_called()
            assert (
                ExecutionService(db).get_execution(execution.id).status == ExecutionStatus.PENDING
            )

    def test_old_pending_execution_with_no_arq_job_is_requeued(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime.now(UTC)
        with factory() as db:
            inv, execution = _seed(
                db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "abandoned pending rag", "paper_limit": 8},
            )
            execution.created_at = now - timedelta(minutes=5)
            db.commit()

            enqueue_mock = AsyncMock(return_value="recovered-pending-job")
            report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    pending_timeout_seconds=120.0,
                    pending_grace_seconds=60.0,
                    now=now,
                    enqueue_fn=enqueue_mock,
                )
            )

            assert report.pending_scanned == 1
            assert report.pending_requeued == 1
            assert report.requeued == 1
            enqueue_mock.assert_awaited_once_with(
                str(execution.id), str(inv.id), "abandoned pending rag", 8
            )

            refreshed = ExecutionService(db).get_execution(execution.id)
            assert refreshed is not None
            assert refreshed.status == ExecutionStatus.PENDING
            assert refreshed.ownership_version == 1
            assert refreshed.metadata["pending_recovery_attempts"] == 1
            assert refreshed.lease_expires_at is not None

            # Immediate duplicate sweep within grace window does NOT double-enqueue
            dup_report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    pending_timeout_seconds=120.0,
                    pending_grace_seconds=60.0,
                    now=now + timedelta(seconds=10),
                    enqueue_fn=enqueue_mock,
                )
            )
            assert dup_report.pending_scanned == 0
            assert enqueue_mock.await_count == 1

    def test_missing_or_malformed_pending_metadata_marked_failed(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime.now(UTC)
        bad_payloads = [
            {},
            {"query": "   ", "paper_limit": 10},
            {"query": "valid", "paper_limit": "not-an-int"},
            {"query": "valid", "paper_limit": True},
            {"query": "valid", "paper_limit": 0},
        ]
        for idx, meta in enumerate(bad_payloads):
            with factory() as db:
                inv = Investigation(
                    id=uuid.uuid4(),
                    title=f"Bad Meta {idx}",
                    topic="Topic",
                    status=InvestigationStatus.CREATED,
                    paper_limit=5,
                )
                db.add(inv)
                db.flush()
                exe = Execution(
                    id=uuid.uuid4(),
                    investigation_id=inv.id,
                    status=ExecutionStatus.PENDING,
                    trigger="manual",
                    _metadata=meta,
                    created_at=now - timedelta(minutes=10),
                )
                db.add(exe)
                db.commit()

                enqueue_mock = AsyncMock()
                report = asyncio.run(
                    ExecutionRecoveryService(db).recover_stale_executions(
                        pending_timeout_seconds=120.0,
                        now=now,
                        enqueue_fn=enqueue_mock,
                    )
                )
                assert report.pending_failed_missing_metadata == 1
                assert report.failed_missing_metadata == 1
                enqueue_mock.assert_not_called()
                row = ExecutionService(db).get_execution(exe.id)
                assert row is not None
                assert row.status == ExecutionStatus.FAILED

    def test_repeated_redis_failures_exhaust_pending_budget_and_fail(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime.now(UTC)
        with factory() as db:
            _, execution = _seed(
                db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "redis outage query", "paper_limit": 5},
            )
            execution.created_at = now - timedelta(minutes=5)
            db.commit()

            failing_enqueue = AsyncMock(side_effect=ConnectionError("Redis down"))

            # Attempts 1, 2, 3 hit Redis failure; expire_pending_requeue_grace clears grace window
            for expected_attempt in (1, 2, 3):
                report = asyncio.run(
                    ExecutionRecoveryService(db).recover_stale_executions(
                        pending_timeout_seconds=120.0,
                        max_pending_attempts=3,
                        pending_grace_seconds=60.0,
                        now=now + timedelta(seconds=expected_attempt),
                        enqueue_fn=failing_enqueue,
                    )
                )
                assert report.pending_scanned == 1
                assert report.pending_requeued == 0
                assert len(report.errors) == 1
                refreshed = ExecutionService(db).get_execution(execution.id)
                assert refreshed is not None
                assert refreshed.status == ExecutionStatus.PENDING
                assert refreshed.metadata["pending_recovery_attempts"] == expected_attempt

            # Attempt 4 sees budget (3/3) exhausted -> marks FAILED so investigation unblocks
            final_report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    pending_timeout_seconds=120.0,
                    max_pending_attempts=3,
                    pending_grace_seconds=60.0,
                    now=now + timedelta(seconds=4),
                    enqueue_fn=failing_enqueue,
                )
            )
            assert final_report.pending_failed_max_attempts == 1
            assert final_report.failed_max_attempts == 1
            row = ExecutionService(db).get_execution(execution.id)
            assert row is not None
            assert row.status == ExecutionStatus.FAILED
            assert failing_enqueue.await_count == 3

    def test_duplicate_queued_jobs_safely_handled_by_atomic_claim(self, monkeypatch) -> None:
        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, execution = _seed(
                setup_db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "dup pending", "paper_limit": 4},
            )
            inv_id = inv.id
            exec_id = execution.id

        # First worker claims execution cleanly (as if dequeuing original late job)
        with factory() as w1_db:
            claim1 = ExecutionService(w1_db).claim_execution(
                exec_id,
                owner_token="worker-original",
                lease_ttl_seconds=120.0,
            )
            assert claim1 is not None
            assert claim1.attempt_number == 1

        # Second worker receives duplicate recovery job -> exits without invoking pipeline
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)
        pipeline_mock = Mock()
        monkeypatch.setattr("app.plugins.registry.get_pipeline", pipeline_mock)
        asyncio.run(
            retrieval_job(
                {"job_try": 1, "job_id": "dup-recovery-job"},
                exec_id,
                inv_id,
                "dup pending",
                4,
            )
        )
        pipeline_mock.assert_not_called()


class TestAPIEnqueueFailuresAndRetryBudget:
    def test_api_initial_enqueue_failure_marks_failed_and_allows_retry(self, monkeypatch) -> None:
        from contextlib import contextmanager

        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv = Investigation(
                id=uuid.uuid4(),
                title="API Enqueue Failure",
                topic="Resilience",
                status=InvestigationStatus.CREATED,
                paper_limit=5,
            )
            setup_db.add(inv)
            setup_db.commit()
            inv_id = inv.id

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

        monkeypatch.setattr("app.modules.retrieval.api.routes.session_scope", _test_scope)

        # 1. Enqueue fails with Redis unavailable -> API returns 503 and marks execution FAILED
        monkeypatch.setattr(
            "app.modules.retrieval.api.routes.enqueue_retrieval",
            AsyncMock(side_effect=ConnectionError("Redis refused")),
        )
        app = FastAPI()
        app.include_router(v1_router, prefix="/api/v1")
        client = TestClient(app)

        resp1 = client.post(
            f"/api/v1/investigations/{inv_id}/retrieve",
            json={"query": "resilient retrieval", "paper_limit": 5},
        )
        assert resp1.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

        with factory() as check_db:
            rows = ExecutionService(check_db).list_executions(inv_id)
            assert len(rows) == 1
            assert rows[0].status == ExecutionStatus.FAILED
            assert rows[0].metadata.get("failure_reason") == "enqueue_failed"
            assert "ConnectionError" in rows[0].metadata.get("error", "")

        # 2. Client retries once Redis recovers -> succeeds (202 pending), not blocked
        enqueue_ok = AsyncMock(return_value="job-ok")
        monkeypatch.setattr("app.modules.retrieval.api.routes.enqueue_retrieval", enqueue_ok)
        resp2 = client.post(
            f"/api/v1/investigations/{inv_id}/retrieve",
            json={"query": "resilient retrieval", "paper_limit": 5},
        )
        assert resp2.status_code == status.HTTP_202_ACCEPTED
        assert resp2.json()["status"] == "pending"
        enqueue_ok.assert_awaited_once()

    def test_api_crash_between_commit_and_enqueue_recovered_by_sweep(self, monkeypatch) -> None:
        from contextlib import contextmanager

        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv = Investigation(
                id=uuid.uuid4(),
                title="API Crash Window",
                topic="Recovery",
                status=InvestigationStatus.CREATED,
                paper_limit=5,
            )
            setup_db.add(inv)
            setup_db.commit()
            inv_id = inv.id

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

        class _ProcessTerminatedAfterCommit(BaseException):
            pass

        monkeypatch.setattr("app.modules.retrieval.api.routes.session_scope", _test_scope)
        monkeypatch.setattr(
            "app.modules.retrieval.api.routes.enqueue_retrieval",
            AsyncMock(side_effect=_ProcessTerminatedAfterCommit()),
        )
        app = FastAPI()
        app.include_router(v1_router, prefix="/api/v1")

        # Execute through httpx.ASGITransport on a single asyncio loop rather than
        # Starlette TestClient's AnyIO BlockingPortal, whose TaskGroup teardown can race
        # a simulated BaseException into concurrent.futures.CancelledError.
        async def _invoke_crashing_post() -> None:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    f"/api/v1/investigations/{inv_id}/retrieve",
                    json={"query": "crash recovery query", "paper_limit": 6},
                )

        # Simulate API crash right after DB commit (before Redis enqueue or _mark_enqueue_failed)
        with pytest.raises(_ProcessTerminatedAfterCommit):
            asyncio.run(_invoke_crashing_post())

        with factory() as db:
            rows = list(ExecutionService(db).list_executions(inv_id))
            assert len(rows) == 1
            assert rows[0].status == ExecutionStatus.PENDING

            # Rewind created_at beyond 120s threshold and run recovery sweep
            orm_row = db.get(Execution, rows[0].id)
            assert orm_row is not None
            future = datetime.now(UTC) + timedelta(seconds=130)
            enqueue_ok = AsyncMock(return_value="recovered-from-api-crash")
            report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    pending_timeout_seconds=120.0,
                    now=future,
                    enqueue_fn=enqueue_ok,
                )
            )
            assert report.pending_requeued == 1
            enqueue_ok.assert_awaited_once_with(
                str(rows[0].id), str(inv_id), "crash recovery query", 6
            )

    def test_consecutive_crashes_and_retries_cannot_bypass_max_retries(self, monkeypatch) -> None:
        factory = _sqlite_session_factory()
        t0 = datetime.now(UTC)
        with factory() as setup_db:
            inv, exe = _seed(
                setup_db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "multi crash budget", "paper_limit": 5},
            )
            inv_id = inv.id
            exec_id = exe.id

        # 1. Crash #1 (SIGKILL after claiming attempt_number=1) -> recovered
        with factory() as db:
            c1 = ExecutionService(db).claim_execution(
                exec_id, owner_token="w1", lease_ttl_seconds=30.0, now=t0
            )
            assert c1 is not None and c1.attempt_number == 1
        with factory() as db:
            r1 = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    max_attempts=MAX_RETRIES,
                    now=t0 + timedelta(seconds=45),
                    enqueue_fn=AsyncMock(return_value="rec-1"),
                )
            )
            assert r1.requeued == 1

        # 2. Worker #2 claims (attempt_number=2), hits transient exception -> deferred Retry
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", factory)

        class _ExplodingPipeline:
            async def run(self, context, guard_fn=None):
                raise RuntimeError("transient blip")

        monkeypatch.setattr(
            "app.plugins.registry.get_pipeline",
            lambda *a, **k: _ExplodingPipeline(),
        )
        with pytest.raises(Retry):
            asyncio.run(
                retrieval_job(
                    {"job_try": 1, "job_id": "rec-1"}, exec_id, inv_id, "multi crash budget", 5
                )
            )

        with factory() as db:
            row2 = ExecutionService(db).get_execution(exec_id)
            assert row2 is not None and row2.attempt_number == 2

        # 3. Crash #2 (SIGKILL after claiming attempt_number=3) -> recovered (attempt_number stays 3)
        with factory() as db:
            c3 = ExecutionService(db).claim_execution(
                exec_id,
                owner_token="w3",
                lease_ttl_seconds=30.0,
                now=t0 + timedelta(seconds=60),
            )
            assert c3 is not None and c3.attempt_number == 3
        with factory() as db:
            r2 = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    max_attempts=MAX_RETRIES,
                    now=t0 + timedelta(seconds=100),
                    enqueue_fn=AsyncMock(return_value="rec-2"),
                )
            )
            assert r2.requeued == 1

        # 4. Recovered ARQ job starts at job_try=1, claims attempt_number=4, explodes -> must finalize FAILED!
        asyncio.run(
            retrieval_job(
                {"job_try": 1, "job_id": "rec-2"}, exec_id, inv_id, "multi crash budget", 5
            )
        )
        with factory() as db:
            final_row = ExecutionService(db).get_execution(exec_id)
            assert final_row is not None
            assert final_row.attempt_number == 4
            assert final_row.status == ExecutionStatus.FAILED
            assert final_row.metadata.get("failure_reason") == "worker_max_attempts_exhausted"

    def test_running_backlog_does_not_starve_pending_reconciliation(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime.now(UTC)
        running_ids: list[uuid.UUID] = []
        pending_ids: list[uuid.UUID] = []

        with factory() as db:
            for i in range(3):
                _, exe = _seed(
                    db,
                    exec_status=ExecutionStatus.RUNNING,
                    attempt_number=1,
                    lease_expires_at=now - timedelta(seconds=60 + i),
                    metadata={"query": f"stale running {i}", "paper_limit": 4},
                )
                running_ids.append(exe.id)
            for i in range(2):
                _, exe = _seed(
                    db,
                    exec_status=ExecutionStatus.PENDING,
                    metadata={"query": f"stale pending {i}", "paper_limit": 4},
                )
                exe.created_at = now - timedelta(seconds=300 + i)
                pending_ids.append(exe.id)
            db.commit()

        enqueue_mock = AsyncMock(return_value="job-queued")
        with factory() as db:
            report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    limit=2,
                    pending_limit=2,
                    pending_timeout_seconds=120.0,
                    now=now,
                    enqueue_fn=enqueue_mock,
                )
            )
            assert report.scanned == 4
            assert report.pending_scanned == 2
            assert report.pending_requeued == 2
            assert report.requeued == 4

        dispatched_ids = {uuid.UUID(call.args[0]) for call in enqueue_mock.await_args_list}
        assert set(pending_ids).issubset(dispatched_ids)
        assert len(dispatched_ids & set(running_ids)) == 2

    def test_recovery_failure_reasons_distinguishable_and_machine_readable(self) -> None:
        factory = _sqlite_session_factory()
        now = datetime.now(UTC)

        with factory() as db:
            _, run_exhausted = _seed(
                db,
                exec_status=ExecutionStatus.RUNNING,
                attempt_number=4,
                lease_expires_at=now - timedelta(seconds=10),
                metadata={"query": "run exhausted", "paper_limit": 5},
            )
            _, run_invalid_meta = _seed(
                db,
                exec_status=ExecutionStatus.RUNNING,
                attempt_number=1,
                lease_expires_at=now - timedelta(seconds=10),
                metadata={"query": "", "paper_limit": 5},
            )
            run_invalid_meta._metadata = {"query": "", "paper_limit": 5}

            _, pend_rec_exhausted = _seed(
                db,
                exec_status=ExecutionStatus.PENDING,
                attempt_number=0,
                metadata={
                    "query": "pend rec exhausted",
                    "paper_limit": 5,
                    "pending_recovery_attempts": 3,
                },
            )
            pend_rec_exhausted.created_at = now - timedelta(seconds=300)

            _, pend_attempt_exhausted = _seed(
                db,
                exec_status=ExecutionStatus.PENDING,
                attempt_number=4,
                metadata={"query": "pend worker exhausted", "paper_limit": 5},
            )
            pend_attempt_exhausted.created_at = now - timedelta(seconds=300)

            _, pend_invalid_meta = _seed(
                db,
                exec_status=ExecutionStatus.PENDING,
                attempt_number=0,
                metadata={"query": "bad limit", "paper_limit": "ten"},
            )
            pend_invalid_meta.created_at = now - timedelta(seconds=300)
            db.commit()

            expected_reasons = {
                run_exhausted.id: RecoveryFailureReason.RUNNING_MAX_ATTEMPTS_EXHAUSTED.value,
                run_invalid_meta.id: RecoveryFailureReason.RUNNING_INVALID_METADATA.value,
                pend_rec_exhausted.id: (
                    RecoveryFailureReason.PENDING_MAX_RECOVERY_ATTEMPTS_EXHAUSTED.value
                ),
                pend_attempt_exhausted.id: (
                    RecoveryFailureReason.PENDING_MAX_ATTEMPTS_EXHAUSTED.value
                ),
                pend_invalid_meta.id: RecoveryFailureReason.PENDING_INVALID_METADATA.value,
            }

        with factory() as db:
            report = asyncio.run(
                ExecutionRecoveryService(db).recover_stale_executions(
                    max_attempts=4,
                    pending_timeout_seconds=120.0,
                    max_pending_attempts=3,
                    now=now,
                    enqueue_fn=AsyncMock(return_value="unused"),
                )
            )
            assert report.failed_max_attempts == 3
            assert report.failed_missing_metadata == 2
            assert report.pending_failed_max_attempts == 2
            assert report.pending_failed_missing_metadata == 1

        with factory() as db:
            svc = ExecutionService(db)
            seen_reasons: set[str] = set()
            for eid, expected_reason in expected_reasons.items():
                row = svc.get_execution(eid)
                assert row is not None
                assert row.status == ExecutionStatus.FAILED
                assert row.metadata.get("failure_reason") == expected_reason
                assert row.metadata.get("error")
                seen_reasons.add(expected_reason)
            assert len(seen_reasons) == 5


class TestPostgreSQLPendingConcurrencyAndLegacyRecovery:
    @pytest.fixture
    def pg_factory(self):
        pg_url = os.getenv("TEST_POSTGRES_URL")
        if not pg_url:
            pytest.skip("TEST_POSTGRES_URL not set; skipping PostgreSQL PENDING recovery tests")
        engine = create_engine(pg_url, pool_size=8, max_overflow=4)
        factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
        try:
            yield factory
        finally:
            engine.dispose()

    def test_concurrent_pending_sweeps_do_not_double_enqueue(self, pg_factory) -> None:
        exec_ids: list[uuid.UUID] = []
        with pg_factory() as setup_db:
            for i in range(2):
                inv = Investigation(
                    id=uuid.uuid4(),
                    title=f"ConcPending {i}",
                    topic="Pending sweep race",
                    status=InvestigationStatus.CREATED,
                    paper_limit=5,
                )
                setup_db.add(inv)
                setup_db.flush()
                exe = Execution(
                    id=uuid.uuid4(),
                    investigation_id=inv.id,
                    status=ExecutionStatus.PENDING,
                    trigger="manual",
                    _metadata={"query": f"pq-{i}", "paper_limit": 5},
                )
                setup_db.add(exe)
                setup_db.flush()
                setup_db.execute(
                    text(
                        "UPDATE executions SET created_at = clock_timestamp() - interval '5 minutes' WHERE id = :id"
                    ),
                    {"id": exe.id},
                )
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
                asyncio.run(
                    ExecutionRecoveryService(db).recover_stale_executions(
                        pending_timeout_seconds=120.0,
                        pending_grace_seconds=60.0,
                        enqueue_fn=_fake_enqueue,
                    )
                )

        t1 = threading.Thread(target=_sweep)
        t2 = threading.Thread(target=_sweep)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        target_strs = {str(eid) for eid in exec_ids}
        dispatched = [e for e in enqueued if e in target_strs]
        assert len(dispatched) == 2
        assert set(dispatched) == target_strs

    def test_legacy_pending_recoverable_and_unrecoverable_rows_on_postgres(
        self, pg_factory
    ) -> None:
        with pg_factory() as setup_db:
            inv_ok = Investigation(
                id=uuid.uuid4(),
                title="Legacy Pending Recoverable",
                topic="OK",
                status=InvestigationStatus.CREATED,
                paper_limit=5,
            )
            inv_bad = Investigation(
                id=uuid.uuid4(),
                title="Legacy Pending Orphan",
                topic="Bad",
                status=InvestigationStatus.CREATED,
                paper_limit=5,
            )
            setup_db.add_all([inv_ok, inv_bad])
            setup_db.flush()

            exe_ok = Execution(
                id=uuid.uuid4(),
                investigation_id=inv_ok.id,
                status=ExecutionStatus.PENDING,
                trigger="manual",
                _metadata={"query": "legacy recoverable", "paper_limit": 5},
            )
            exe_bad = Execution(
                id=uuid.uuid4(),
                investigation_id=inv_bad.id,
                status=ExecutionStatus.PENDING,
                trigger="manual",
                _metadata={},
            )
            setup_db.add_all([exe_ok, exe_bad])
            setup_db.flush()
            setup_db.execute(
                text(
                    "UPDATE executions SET created_at = clock_timestamp() - interval '10 minutes' "
                    "WHERE id IN (:a, :b)"
                ),
                {"a": exe_ok.id, "b": exe_bad.id},
            )
            setup_db.commit()
            exe_ok_id, exe_bad_id = exe_ok.id, exe_bad.id
            inv_ok_id = inv_ok.id

        enqueue_mock = AsyncMock(return_value="legacy-ok-job")
        with pg_factory() as rec_db:
            report = asyncio.run(
                ExecutionRecoveryService(rec_db).recover_stale_executions(
                    pending_timeout_seconds=120.0,
                    enqueue_fn=enqueue_mock,
                )
            )
            assert report.pending_requeued >= 1
            assert report.pending_failed_missing_metadata >= 1
            enqueue_mock.assert_any_await(str(exe_ok_id), str(inv_ok_id), "legacy recoverable", 5)

        with pg_factory() as verify_db:
            assert (
                verify_db.scalar(select(Execution.status).where(Execution.id == exe_bad_id))
                == ExecutionStatus.FAILED
            )
            assert (
                verify_db.scalar(select(Execution.status).where(Execution.id == exe_ok_id))
                == ExecutionStatus.PENDING
            )
            # Recovered legacy PENDING row can now be claimed cleanly by a worker
            claim = ExecutionService(verify_db).claim_execution(
                exe_ok_id,
                owner_token="worker-legacy-ok",
                lease_ttl_seconds=120.0,
            )
            assert claim is not None
            assert claim.attempt_number == 1

    def test_api_crash_between_commit_and_enqueue_recovered_by_sweep_postgres(
        self, pg_factory, monkeypatch
    ) -> None:
        from contextlib import contextmanager

        with pg_factory() as setup_db:
            inv = Investigation(
                id=uuid.uuid4(),
                title="PG API Crash Window",
                topic="Recovery",
                status=InvestigationStatus.CREATED,
                paper_limit=5,
            )
            setup_db.add(inv)
            setup_db.commit()
            inv_id = inv.id

        @contextmanager
        def _test_scope():
            db = pg_factory()
            try:
                yield db
                db.commit()
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

        class _ProcessTerminatedAfterCommit(BaseException):
            pass

        monkeypatch.setattr("app.modules.retrieval.api.routes.session_scope", _test_scope)
        monkeypatch.setattr(
            "app.modules.retrieval.api.routes.enqueue_retrieval",
            AsyncMock(side_effect=_ProcessTerminatedAfterCommit()),
        )
        app = FastAPI()
        app.include_router(v1_router, prefix="/api/v1")

        async def _invoke_crashing_post() -> None:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    f"/api/v1/investigations/{inv_id}/retrieve",
                    json={"query": "pg crash recovery query", "paper_limit": 6},
                )

        with pytest.raises(_ProcessTerminatedAfterCommit):
            asyncio.run(_invoke_crashing_post())

        with pg_factory() as db:
            rows = list(ExecutionService(db).list_executions(inv_id))
            assert len(rows) == 1
            exe_id = rows[0].id
            assert rows[0].status == ExecutionStatus.PENDING
            db.execute(
                text(
                    "UPDATE executions SET created_at = clock_timestamp() - interval '5 minutes' "
                    "WHERE id = :id"
                ),
                {"id": exe_id},
            )
            db.commit()

        enqueue_ok = AsyncMock(return_value="pg-recovered-from-api-crash")
        with pg_factory() as rec_db:
            report = asyncio.run(
                ExecutionRecoveryService(rec_db).recover_stale_executions(
                    pending_timeout_seconds=120.0,
                    enqueue_fn=enqueue_ok,
                )
            )
            assert report.pending_requeued == 1
            enqueue_ok.assert_awaited_once_with(
                str(exe_id), str(inv_id), "pg crash recovery query", 6
            )

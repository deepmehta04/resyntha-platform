"""Phase 3C integration tests: durable human-in-the-loop approval, auth, outbox, and resume."""

from __future__ import annotations

import asyncio
import os
import secrets
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from arq import Retry
from fastapi.testclient import TestClient
from psycopg.rows import dict_row
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.main import app
from app.metrics import get_metrics_service, reset_metrics_service
from app.modules.approval.dispatcher import (
    dispatch_outbox_entry,
    prepare_outbox_dispatch,
    sweep_approval_dispatch_outbox,
)
from app.modules.approval.domain.models import (
    ApprovalDispatchOutbox,
    ApprovalStatus,
    ExecutionApproval,
    OutboxStatus,
)
from app.modules.approval.repository.repository import ApprovalRepository
from app.modules.artifact.domain.models import ArtifactType
from app.modules.artifact.service.service import ArtifactService
from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.execution.recovery import ExecutionRecoveryService
from app.modules.execution.schemas.request import UpdateExecutionRequest
from app.modules.execution.service.service import ExecutionService
from app.modules.investigation.domain.models import Investigation, InvestigationStatus
from app.modules.research.checkpointing import (
    close_checkpointer,
    derive_thread_id,
    ensure_checkpoint_schema,
    get_checkpoint_manager,
    initialize_checkpointer,
    normalize_psycopg_conninfo,
    reset_checkpointer_for_tests,
)
from app.modules.retrieval.service.service import RetrievalService
from app.security.auth import create_access_token
from app.workers.retrieval_job import resume_approved_execution_job, retrieval_job
from app.workers.worker import dispatch_pending_approvals_job
from tests.test_checkpoint_crash_recovery import (
    _expire_and_clear_retry,
    _RecordingLLM,
    _SimulatedCrashError,
    _standard_responses,
)
from tests.test_research_workflow import (
    _FakeRetrievalProvider,
    _paper,
    _plan_payload,
    _session_scope_for,
    _suff_payload,
    _synthesis_payload_for_first_paper,
)

_EPHEMERAL_TEST_SECRET = secrets.token_hex(24)


def _seed_owned(
    db,
    *,
    owner_id: str | None = "user-owner",
    exec_status: ExecutionStatus = ExecutionStatus.PENDING,
    metadata: dict[str, Any] | None = None,
) -> tuple[Investigation, Execution]:
    inv = Investigation(
        id=uuid.uuid4(),
        title="HITL Approval Investigation",
        topic="Scaling laws and sparse retrieval",
        status=InvestigationStatus.CREATED,
        paper_limit=5,
        owner_id=owner_id,
    )
    db.add(inv)
    db.flush()
    execution = Execution(
        id=uuid.uuid4(),
        investigation_id=inv.id,
        status=exec_status,
        trigger="manual",
        _metadata=dict(metadata)
        if metadata is not None
        else {"query": "hitl query", "paper_limit": 5},
    )
    db.add(execution)
    db.commit()
    db.refresh(inv)
    db.refresh(execution)
    return inv, execution


class TestHumanInTheLoopApprovalPG:
    @pytest.fixture
    def pg_url(self) -> str:
        url = os.getenv("TEST_POSTGRES_URL")
        if not url:
            pytest.skip("TEST_POSTGRES_URL not set; skipping PostgreSQL Phase 3C HITL tests")
        return url

    @pytest.fixture
    def pg_factory(self, pg_url: str):
        reset_checkpointer_for_tests()
        ensure_checkpoint_schema(pg_url)
        engine = create_engine(pg_url, pool_size=10, max_overflow=5)
        factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
        try:
            yield factory
        finally:
            reset_checkpointer_for_tests()
            engine.dispose()

    def _delete_thread_rows(self, pg_url: str, thread_id: str) -> None:
        conninfo = normalize_psycopg_conninfo(pg_url)
        with (
            psycopg.Connection.connect(
                conninfo, autocommit=True, prepare_threshold=0, row_factory=dict_row
            ) as conn,
            conn.cursor() as cur,
        ):
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                cur.execute(f"DELETE FROM {table} WHERE thread_id = %s", (thread_id,))

    def _configure_env(
        self,
        pg_url: str,
        pg_factory,
        monkeypatch: pytest.MonkeyPatch,
        *,
        approval_enabled: bool = True,
        checkpoint_enabled: bool = True,
        workflow_mode: str = "agentic",
    ):
        scope_fn = _session_scope_for(pg_factory)
        settings_cp = get_settings().model_copy(
            update={
                "DATABASE_URL": pg_url,
                "SECRET_KEY": _EPHEMERAL_TEST_SECRET,
                "RESEARCH_WORKFLOW_MODE": workflow_mode,
                "AGENTIC_CHECKPOINT_ENABLED": checkpoint_enabled,
                "AGENTIC_HUMAN_APPROVAL_ENABLED": approval_enabled,
                "AGENTIC_CHECKPOINT_POOL_MIN_SIZE": 1,
                "AGENTIC_CHECKPOINT_POOL_MAX_SIZE": 4,
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 5.0,
                "WORKER_LEASE_TTL_SECONDS": 30.0,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
            }
        )
        monkeypatch.setattr("app.database.session.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)
        monkeypatch.setattr("app.modules.approval.api.routes.session_scope", scope_fn)
        monkeypatch.setattr("app.workers.worker.session_scope", scope_fn)
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_cp)
        monkeypatch.setattr(
            "app.modules.approval.service.service.get_settings", lambda: settings_cp
        )
        monkeypatch.setattr("app.workers.worker.get_settings", lambda: settings_cp)
        monkeypatch.setattr("app.security.auth.get_settings", lambda: settings_cp)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_cp)
        return settings_cp

    def _auth_header(
        self,
        settings_cp,
        user_id: str,
        *,
        roles: tuple[str, ...] = (),
        expires_seconds: int = 3600,
    ) -> dict[str, str]:
        token = create_access_token(
            user_id,
            roles=roles,
            expires_seconds=expires_seconds,
            secret=settings_cp.SECRET_KEY,
        )
        return {"Authorization": f"Bearer {token}"}

    def test_interrupt_restart_approve_and_resume_end_to_end(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        reset_metrics_service()
        settings_cp = self._configure_env(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv, execution = _seed_owned(db, owner_id="researcher-1")
            inv_id, exec_id = inv.id, execution.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)
        query = "sparse retrieval scaling"
        p = _paper("SPLADE Scaling Benchmarks", "splade-1")

        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({query: [p]})]),
        )

        # Phase 1: Worker hits LangGraph interrupt before synthesis -> pauses durably
        llm1 = _RecordingLLM(
            {
                "_RawPlanPayload": _plan_payload(query),
                "_RawSufficiencyPayload": _suff_payload("sufficient"),
            }
        )
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create", lambda *_a, **_kw: llm1
        )

        async def _run_until_interrupt() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                await retrieval_job({"job_try": 1, "job_id": "hitl-1"}, exec_id, inv_id, query, 5)
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run_until_interrupt())
            assert llm1.calls == ["_RawPlanPayload", "_RawSufficiencyPayload"]

            with pg_factory() as db:
                ex = ExecutionService(db).get_execution(exec_id)
                assert ex is not None
                assert ex.status == ExecutionStatus.WAITING_FOR_APPROVAL
                assert ex.owner_token is None
                assert ex.lease_expires_at is None
                assert ex.pending_approval_id is not None

                approvals = ApprovalRepository(db).list_by_investigation(inv_id)
                assert len(approvals) == 1
                app_row = approvals[0]
                assert app_row.status == ApprovalStatus.PENDING
                assert app_row.review_payload["research_question"] == query
                assert app_row.review_payload["paper_count"] == 1
                assert "owner_token" not in str(app_row.review_payload)

            # Simulate worker process restart while WAITING_FOR_APPROVAL:
            # Verify plain recovery sweep does not corrupt or auto-resume unapproved execution,
            # and checkpoint remains intact on disk across checkpointer pool restart.
            with pg_factory() as db:
                rec = asyncio.run(ExecutionRecoveryService(db).recover_stale_executions())
                assert (
                    rec.scanned == 0
                    or ExecutionService(db).get_execution(exec_id).status
                    == ExecutionStatus.WAITING_FOR_APPROVAL
                )  # noqa: E501

            async def _inspect_after_restart() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    tup = await get_checkpoint_manager().aget_execution_checkpoint(
                        execution_id=exec_id, investigation_id=inv_id
                    )
                    assert tup is not None
                finally:
                    await close_checkpointer()

            asyncio.run(_inspect_after_restart())

            # Plain duplicate retrieval_job arriving during WAITING_FOR_APPROVAL must exit cleanly
            llm_should_not_run = _RecordingLLM({})
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: llm_should_not_run,
            )

            async def _dup_retrieval_while_waiting() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await retrieval_job(
                        {"job_try": 1, "job_id": "dup-wait"}, exec_id, inv_id, query, 5
                    )
                finally:
                    await close_checkpointer()

            asyncio.run(_dup_retrieval_while_waiting())
            assert llm_should_not_run.calls == []

            # Approve via HTTP API; capture enqueued job args without running Redis
            enqueued_resumes: list[tuple[str, str]] = []

            async def _fake_enqueue_resume(eid: str, aid: str) -> str:
                enqueued_resumes.append((eid, aid))
                return "arq-resume-1"

            monkeypatch.setattr("app.workers.worker.enqueue_approval_resume", _fake_enqueue_resume)

            client = TestClient(app, base_url="http://localhost")
            headers = self._auth_header(settings_cp, "researcher-1")
            list_resp = client.get(
                f"/api/v1/investigations/{inv_id}/approvals?status=pending",
                headers=headers,
            )
            assert list_resp.status_code == 200
            assert len(list_resp.json()) == 1
            app_id = uuid.UUID(list_resp.json()[0]["id"])

            approve_resp = client.post(
                f"/api/v1/investigations/{inv_id}/approvals/{app_id}/approve",
                json={"note": "Proceed to synthesis"},
                headers=headers,
            )
            assert approve_resp.status_code == 200
            body = approve_resp.json()
            assert body["approval"]["status"] == "approved"
            assert body["approval"]["decided_by"] == "researcher-1"
            assert body["dispatch_status"] == "dispatched"
            assert body["execution_status"] == "waiting_for_approval"
            assert enqueued_resumes == [(str(exec_id), str(app_id))]

            # Duplicate approval must return 409 without enqueueing a second job
            dup_resp = client.post(
                f"/api/v1/investigations/{inv_id}/approvals/{app_id}/approve",
                json={"note": "Second try"},
                headers=headers,
            )
            assert dup_resp.status_code == 409
            assert len(enqueued_resumes) == 1

            # Phase 2: Resume worker claims and finishes via Command(resume=...) ONLY calling synthesis
            llm2 = _RecordingLLM({"_RawSynthesisPayload": _synthesis_payload_for_first_paper})
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create", lambda *_a, **_kw: llm2
            )

            async def _run_resume_worker() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await resume_approved_execution_job(
                        {"job_try": 1, "job_id": "arq-resume-1"}, str(exec_id), str(app_id)
                    )
                    # Duplicate delivery after completion must exit cleanly
                    await resume_approved_execution_job(
                        {"job_try": 2, "job_id": "arq-resume-dup"}, str(exec_id), str(app_id)
                    )
                finally:
                    await close_checkpointer()

            asyncio.run(_run_resume_worker())
            assert llm2.calls == ["_RawSynthesisPayload"]

            with pg_factory() as db:
                done = ExecutionService(db).get_execution(exec_id)
                assert done is not None
                assert done.status == ExecutionStatus.COMPLETED
                reports = [
                    a
                    for a in ArtifactService(db).list_artifacts(inv_id)
                    if a.artifact_type == ArtifactType.FINAL_REPORT
                ]
                assert len(reports) == 1
                ob = ApprovalRepository(db).get_outbox_for_approval(app_id)
                assert ob is not None and ob.status == OutboxStatus.COMPLETED

            # Check metrics and redacted logs
            rendered = get_metrics_service().render()
            assert 'approval_requests_total{stage="synthesize_research"} 1' in rendered
            assert 'approval_decisions_total{decision="approved"} 1' in rendered
            assert 'approval_dispatch_total{outcome="dispatched"} 1' in rendered
            assert 'approval_resume_total{outcome="finished"} 1' in rendered
            out_logs = capsys.readouterr().out
            assert "approval_requested" in out_logs
            assert "approval_decided" in out_logs
            assert "approval_dispatched" in out_logs
            assert "approval_resume_claimed" in out_logs
            assert settings_cp.SECRET_KEY not in out_logs
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_auth_idor_db_constraints_and_concurrent_decisions(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_env(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv_a, exec_a = _seed_owned(db, owner_id="alice")
            inv_b, exec_b = _seed_owned(db, owner_id="bob")
            exec_a.status = ExecutionStatus.WAITING_FOR_APPROVAL
            exec_b.status = ExecutionStatus.WAITING_FOR_APPROVAL
            app_a = ExecutionApproval(
                execution_id=exec_a.id,
                investigation_id=inv_a.id,
                status=ApprovalStatus.PENDING,
                interrupt_id="int-a",
                thread_id=f"resyntha:research:exec:{exec_a.id}",
                requested_stage="synthesize_research",
                review_payload={"research_question": "Alice question"},
            )
            app_b = ExecutionApproval(
                execution_id=exec_b.id,
                investigation_id=inv_b.id,
                status=ApprovalStatus.PENDING,
                interrupt_id="int-b",
                thread_id=f"resyntha:research:exec:{exec_b.id}",
                requested_stage="synthesize_research",
                review_payload={"research_question": "Bob question"},
            )
            db.add_all([app_a, app_b])
            db.commit()

            # DB constraint tests:
            # 1) Second PENDING approval for same execution fails partial unique index
            dup_pending = ExecutionApproval(
                execution_id=exec_a.id,
                investigation_id=inv_a.id,
                status=ApprovalStatus.PENDING,
                interrupt_id="int-a-2",
                thread_id=app_a.thread_id,
                requested_stage="synthesize_research",
                review_payload={"research_question": "dup"},
            )
            db.add(dup_pending)
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()

            # 2) Cross-investigation (exec_a, inv_b) FK rejected at DB level
            cross_fk = ExecutionApproval(
                execution_id=exec_a.id,
                investigation_id=inv_b.id,
                status=ApprovalStatus.PENDING,
                interrupt_id="int-cross",
                thread_id=app_a.thread_id,
                requested_stage="synthesize_research",
                review_payload={"research_question": "cross"},
            )
            db.add(cross_fk)
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()

            inv_a_id, app_a_id = inv_a.id, app_a.id
            inv_b_id, app_b_id = inv_b.id, app_b.id

        client = TestClient(app, base_url="http://localhost")
        alice_hdr = self._auth_header(settings_cp, "alice")
        bob_hdr = self._auth_header(settings_cp, "bob")
        expired_hdr = self._auth_header(settings_cp, "alice", expires_seconds=-10)

        # Unauthenticated, invalid, expired -> 401
        assert client.get(f"/api/v1/investigations/{inv_a_id}/approvals").status_code == 401
        assert (
            client.get(
                f"/api/v1/investigations/{inv_a_id}/approvals",
                headers={"Authorization": "Bearer forged.jwt.token"},
            ).status_code
            == 401
        )
        assert (
            client.get(
                f"/api/v1/investigations/{inv_a_id}/approvals", headers=expired_hdr
            ).status_code
            == 401
        )

        # Bob trying to inspect or decide Alice's investigation -> 403 Forbidden
        assert (
            client.get(
                f"/api/v1/investigations/{inv_a_id}/approvals/{app_a_id}", headers=bob_hdr
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/investigations/{inv_a_id}/approvals/{app_a_id}/approve",
                json={},
                headers=bob_hdr,
            ).status_code
            == 403
        )

        # Cross-investigation IDOR (Alice requesting inv_a with app_b) -> 404 Not Found
        assert (
            client.get(
                f"/api/v1/investigations/{inv_a_id}/approvals/{app_b_id}", headers=alice_hdr
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/v1/investigations/{inv_a_id}/approvals/{app_b_id}/approve",
                json={},
                headers=alice_hdr,
            ).status_code
            == 404
        )

        # Arbitrary extra payload fields (e.g. owner_token / resume_state) -> 422 rejected
        assert (
            client.post(
                f"/api/v1/investigations/{inv_a_id}/approvals/{app_a_id}/approve",
                json={"owner_token": "forged", "note": "hi"},
                headers=alice_hdr,
            ).status_code
            == 422
        )

        # Concurrent approve vs reject on app_a using two threads + Barrier on real PG
        async def _noop_enqueue(_e: str, _a: str) -> str:
            return "job-concurrent"

        monkeypatch.setattr("app.workers.worker.enqueue_approval_resume", _noop_enqueue)
        barrier = threading.Barrier(2)

        def _do_approve() -> int:
            local_client = TestClient(app, base_url="http://localhost")
            barrier.wait(timeout=5)
            return local_client.post(
                f"/api/v1/investigations/{inv_a_id}/approvals/{app_a_id}/approve",
                json={"note": "race approve"},
                headers=alice_hdr,
            ).status_code

        def _do_reject() -> int:
            local_client = TestClient(app, base_url="http://localhost")
            barrier.wait(timeout=5)
            return local_client.post(
                f"/api/v1/investigations/{inv_a_id}/approvals/{app_a_id}/reject",
                json={"reason": "race reject"},
                headers=alice_hdr,
            ).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_do_approve)
            f2 = pool.submit(_do_reject)
            codes = sorted([f1.result(), f2.result()])
        assert codes == [200, 409]

        # Ensure inv_b/app_b remains PENDING
        resp_b = client.get(
            f"/api/v1/investigations/{inv_b_id}/approvals/{app_b_id}", headers=bob_hdr
        )
        assert resp_b.status_code == 200
        assert resp_b.json()["status"] == "pending"

    def test_rejection_and_cancellation_race_never_resume_synthesis(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_env(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv_rej, exec_rej = _seed_owned(db, owner_id="alice")
            inv_can, exec_can = _seed_owned(db, owner_id="alice")
            inv_rej_id, exec_rej_id = inv_rej.id, exec_rej.id
            inv_can_id, exec_can_id = inv_can.id, exec_can.id

        t_rej = derive_thread_id(exec_rej_id, investigation_id=inv_rej_id)
        t_can = derive_thread_id(exec_can_id, investigation_id=inv_can_id)
        query = "rejection test query"
        p = _paper("Rejection Evidence", "rej-1")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({query: [p]})]),
        )
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _RecordingLLM(
                {
                    "_RawPlanPayload": _plan_payload(query),
                    "_RawSufficiencyPayload": _suff_payload("sufficient"),
                }
            ),
        )

        async def _pause_both() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                await retrieval_job(
                    {"job_try": 1, "job_id": "rj-1"}, exec_rej_id, inv_rej_id, query, 5
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "cn-1"}, exec_can_id, inv_can_id, query, 5
                )
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_pause_both())
            client = TestClient(app, base_url="http://localhost")
            hdr = self._auth_header(settings_cp, "alice")

            # 1) Reject exec_rej -> REJECTED terminal, NO outbox, NO synthesis, NO FINAL_REPORT
            rej_list = client.get(
                f"/api/v1/investigations/{inv_rej_id}/approvals", headers=hdr
            ).json()
            app_rej_id = uuid.UUID(rej_list[0]["id"])
            rej_resp = client.post(
                f"/api/v1/investigations/{inv_rej_id}/approvals/{app_rej_id}/reject",
                json={"reason": "Insufficient baseline comparisons"},
                headers=hdr,
            )
            assert rej_resp.status_code == 200
            assert rej_resp.json()["execution_status"] == "rejected"
            assert rej_resp.json()["approval"]["status"] == "rejected"

            # Subsequent resume attempt after rejection must be rejected cleanly with zero LLM calls
            llm_zero = _RecordingLLM({})
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create", lambda *_a, **_kw: llm_zero
            )

            async def _try_resume_rejected() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await resume_approved_execution_job(
                        {"job_try": 1, "job_id": "rj-res"}, str(exec_rej_id), str(app_rej_id)
                    )
                finally:
                    await close_checkpointer()

            asyncio.run(_try_resume_rejected())
            assert llm_zero.calls == []
            with pg_factory() as db:
                assert ApprovalRepository(db).get_outbox_for_approval(app_rej_id) is None
                reports = [
                    a
                    for a in ArtifactService(db).list_artifacts(inv_rej_id)
                    if a.artifact_type == ArtifactType.FINAL_REPORT
                ]
                assert reports == []

            # 2) Cancel exec_can while WAITING_FOR_APPROVAL -> approve returns 409 Conflict
            can_list = client.get(
                f"/api/v1/investigations/{inv_can_id}/approvals", headers=hdr
            ).json()
            app_can_id = uuid.UUID(can_list[0]["id"])
            with pg_factory() as db:
                ExecutionService(db).update_execution(
                    exec_can_id, UpdateExecutionRequest(status=ExecutionStatus.CANCELLED)
                )
            app_after_can = client.post(
                f"/api/v1/investigations/{inv_can_id}/approvals/{app_can_id}/approve",
                json={},
                headers=hdr,
            )
            assert app_after_can.status_code == 409
            with pg_factory() as db:
                app_row = ApprovalRepository(db).get_by_id(app_can_id)
                assert app_row is not None and app_row.status == ApprovalStatus.CANCELLED
        finally:
            self._delete_thread_rows(pg_url, t_rej)
            self._delete_thread_rows(pg_url, t_can)

    def test_redis_enqueue_failure_outbox_recovery_and_crash_boundaries(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_env(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv, execution = _seed_owned(db, owner_id="alice")
            inv_id, exec_id = inv.id, execution.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)
        query = "outbox and crash boundaries"
        p = _paper("Outbox Recovery Paper", "outbox-1")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({query: [p]})]),
        )

        # Crash Boundary 1: Crash INSIDE _RecordingLLM? Wait — crash AFTER interrupt checkpoint saved
        # by injecting failure in record_pending_approval_and_pause once, then recovery reconciles!
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _RecordingLLM(
                {
                    "_RawPlanPayload": _plan_payload(query),
                    "_RawSufficiencyPayload": _suff_payload("sufficient"),
                }
            ),
        )
        from app.modules.approval.service.service import ApprovalService

        orig_record = ApprovalService.record_pending_approval_and_pause

        def _crash_before_pause(self_svc, **kwargs):
            raise _SimulatedCrashError(
                "Crash after interrupt checkpoint saved, before pause commit"
            )

        monkeypatch.setattr(
            ApprovalService, "record_pending_approval_and_pause", _crash_before_pause
        )

        async def _run_pre_pause_crash() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                with pytest.raises(Retry):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "pre-pause-crash"}, exec_id, inv_id, query, 5
                    )
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run_pre_pause_crash())
            _expire_and_clear_retry(pg_factory, exec_id)

            # Restore record_pending_approval_and_pause; next recovery worker detects PAUSE_FOR_APPROVAL
            # with zero extra LLM calls and creates durable ExecutionApproval(PENDING)!
            monkeypatch.setattr(ApprovalService, "record_pending_approval_and_pause", orig_record)
            llm_zero = _RecordingLLM({})
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create", lambda *_a, **_kw: llm_zero
            )

            async def _reconcile_pause() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await retrieval_job(
                        {"job_try": 2, "job_id": "reconcile-pause"}, exec_id, inv_id, query, 5
                    )
                finally:
                    await close_checkpointer()

            asyncio.run(_reconcile_pause())
            assert llm_zero.calls == []

            # Approve while Redis is DOWN -> approval commits, outbox stays PENDING (pending_retry)
            async def _broken_redis(_e: str, _a: str) -> str:
                raise ConnectionError("Redis unavailable")

            monkeypatch.setattr("app.workers.worker.enqueue_approval_resume", _broken_redis)
            client = TestClient(app, base_url="http://localhost")
            hdr = self._auth_header(settings_cp, "alice")
            approvals = client.get(f"/api/v1/investigations/{inv_id}/approvals", headers=hdr).json()
            app_id = uuid.UUID(approvals[0]["id"])

            approve_resp = client.post(
                f"/api/v1/investigations/{inv_id}/approvals/{app_id}/approve",
                json={"note": "Redis down during approve"},
                headers=hdr,
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["dispatch_status"] == "pending_retry"
            assert approve_resp.json()["approval"]["status"] == "approved"

            with pg_factory() as db:
                ob = ApprovalRepository(db).get_outbox_for_approval(app_id)
                assert ob is not None and ob.status == OutboxStatus.PENDING
                assert ob.attempts == 1
                # Make outbox immediately due for sweep
                ob.next_attempt_at = datetime.now(UTC) - timedelta(seconds=5)
                db.commit()

            # Redis recovers -> outbox sweep dispatches stranded approved execution cleanly
            dispatched: list[tuple[str, str]] = []

            async def _healthy_redis(eid: str, aid: str) -> str:
                dispatched.append((eid, aid))
                return "arq-recovered-job"

            monkeypatch.setattr("app.workers.worker.enqueue_approval_resume", _healthy_redis)
            asyncio.run(dispatch_pending_approvals_job({}))
            assert (str(exec_id), str(app_id)) in dispatched

            with pg_factory() as db:
                ob2 = ApprovalRepository(db).get_outbox_for_approval(app_id)
                assert ob2 is not None and ob2.status == OutboxStatus.DISPATCHED

            # Crash Boundary 2: Worker claims resume (WAITING_FOR_APPROVAL -> RUNNING), then crashes
            # inside _RawSynthesisPayload BEFORE passing request_approval/synthesis checkpoint
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM(
                    {"_RawSynthesisPayload": _synthesis_payload_for_first_paper},
                    fail_on="_RawSynthesisPayload",
                ),
            )

            async def _crash_mid_resume() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    with pytest.raises(Retry):
                        await resume_approved_execution_job(
                            {"job_try": 1, "job_id": "crash-res-1"}, str(exec_id), str(app_id)
                        )
                finally:
                    await close_checkpointer()

            asyncio.run(_crash_mid_resume())
            _expire_and_clear_retry(pg_factory, exec_id)

            # Next resume attempt reclaims RUNNING execution and completes with Command(resume=...)!
            llm_finish = _RecordingLLM({"_RawSynthesisPayload": _synthesis_payload_for_first_paper})
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: llm_finish,
            )

            async def _finish_resume() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await resume_approved_execution_job(
                        {"job_try": 2, "job_id": "finish-res-2"}, str(exec_id), str(app_id)
                    )
                finally:
                    await close_checkpointer()

            asyncio.run(_finish_resume())
            assert llm_finish.calls == ["_RawSynthesisPayload"]
            with pg_factory() as db:
                done = ExecutionService(db).get_execution(exec_id)
                assert done is not None and done.status == ExecutionStatus.COMPLETED
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_resumed_worker_fencing_and_feature_flag_compat(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_env(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv, execution = _seed_owned(db, owner_id="alice")
            inv_id, exec_id = inv.id, execution.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)
        query = "resumed fencing test"
        p = _paper("Resumed Fenced Paper", "fence-res-1")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({query: [p]})]),
        )
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _RecordingLLM(
                {
                    "_RawPlanPayload": _plan_payload(query),
                    "_RawSufficiencyPayload": _suff_payload("sufficient"),
                }
            ),
        )

        async def _pause() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                await retrieval_job({"job_try": 1, "job_id": "rf-1"}, exec_id, inv_id, query, 5)
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_pause())
            monkeypatch.setattr(
                "app.workers.worker.enqueue_approval_resume",
                lambda *_a: asyncio.sleep(0, result="job-rf"),
            )
            client = TestClient(app, base_url="http://localhost")
            hdr = self._auth_header(settings_cp, "alice")
            approvals = client.get(f"/api/v1/investigations/{inv_id}/approvals", headers=hdr).json()
            app_id = uuid.UUID(approvals[0]["id"])
            assert (
                client.post(
                    f"/api/v1/investigations/{inv_id}/approvals/{app_id}/approve",
                    json={},
                    headers=hdr,
                ).status_code
                == 200
            )

            # During _RawSynthesisPayload inside resumed worker, expire lease and reclaim via Worker B
            async def _steal_resume_lease(_prompt: str) -> None:
                await asyncio.to_thread(_expire_and_clear_retry, pg_factory, exec_id)

                def _steal() -> None:
                    with pg_factory() as db:
                        claim_b = ExecutionService(db).claim_execution_for_approval(
                            exec_id,
                            approval_id=app_id,
                            owner_token="worker-b-reclaimer",
                            lease_ttl_seconds=120.0,
                        )
                        assert claim_b is not None and claim_b.owner_token == "worker-b-reclaimer"

                await asyncio.to_thread(_steal)

            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM(
                    {"_RawSynthesisPayload": _synthesis_payload_for_first_paper},
                    on_model_hook={"_RawSynthesisPayload": _steal_resume_lease},
                ),
            )

            async def _stale_resumed_worker() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await resume_approved_execution_job(
                        {"job_try": 1, "job_id": "rf-stale"}, str(exec_id), str(app_id)
                    )
                finally:
                    await close_checkpointer()

            asyncio.run(_stale_resumed_worker())

            with pg_factory() as db:
                row = ExecutionService(db).get_execution(exec_id)
                assert row is not None
                assert row.status == ExecutionStatus.RUNNING
                assert row.owner_token == "worker-b-reclaimer"
                reports = [
                    a
                    for a in ArtifactService(db).list_artifacts(inv_id)
                    if a.artifact_type == ArtifactType.FINAL_REPORT
                ]
                assert reports == []

            # Feature flag AGENTIC_HUMAN_APPROVAL_ENABLED=false keeps Phase 3B auto-completion intact
            no_hitl_settings = self._configure_env(
                pg_url, pg_factory, monkeypatch, approval_enabled=False
            )
            with pg_factory() as db:
                inv_auto, exec_auto = _seed_owned(db, owner_id="alice")
                inv_auto_id, exec_auto_id = inv_auto.id, exec_auto.id
            t_auto = derive_thread_id(exec_auto_id, investigation_id=inv_auto_id)
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM(_standard_responses(query)),
            )

            async def _run_auto() -> None:
                await initialize_checkpointer(no_hitl_settings)
                try:
                    await retrieval_job(
                        {"job_try": 1, "job_id": "auto-1"}, exec_auto_id, inv_auto_id, query, 5
                    )
                finally:
                    await close_checkpointer()

            try:
                asyncio.run(_run_auto())
                with pg_factory() as db:
                    auto_row = ExecutionService(db).get_execution(exec_auto_id)
                    assert auto_row is not None and auto_row.status == ExecutionStatus.COMPLETED
                    assert ApprovalRepository(db).list_by_investigation(inv_auto_id) == []
            finally:
                self._delete_thread_rows(pg_url, t_auto)
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_outbox_crash_windows_racing_dispatchers_and_post_approval_cancel(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._configure_env(pg_url, pg_factory, monkeypatch)

        # 1) Two dispatchers race for the same due outbox event on real PostgreSQL
        with pg_factory() as db:
            inv_r, exec_r = _seed_owned(
                db, owner_id="alice", exec_status=ExecutionStatus.WAITING_FOR_APPROVAL
            )
            now_r = datetime.now(UTC)
            app_r = ExecutionApproval(
                execution_id=exec_r.id,
                investigation_id=inv_r.id,
                status=ApprovalStatus.APPROVED,
                interrupt_id="int-race",
                thread_id=f"resyntha:research:exec:{exec_r.id}",
                requested_stage="synthesize_research",
                review_payload={"research_question": "race q"},
                requested_at=now_r,
                decided_at=now_r,
                decided_by="alice",
            )
            db.add(app_r)
            db.flush()
            ob_r = ApprovalDispatchOutbox(
                approval_id=app_r.id,
                execution_id=exec_r.id,
                investigation_id=inv_r.id,
                status=OutboxStatus.PENDING,
                attempts=0,
                max_attempts=5,
                next_attempt_at=now_r - timedelta(seconds=1),
            )
            db.add(ob_r)
            db.commit()
            ob_r_id, app_r_id = ob_r.id, app_r.id

        race_enqueued: list[tuple[str, str]] = []
        race_lock = threading.Lock()
        barrier = threading.Barrier(2)

        async def _race_enqueue(eid: str, aid: str) -> str:
            with race_lock:
                race_enqueued.append((eid, aid))
            return f"job-race-{len(race_enqueued)}"

        def _worker_dispatch() -> tuple[bool, str]:
            with pg_factory() as local_db:
                barrier.wait(timeout=5)
                return asyncio.run(
                    dispatch_outbox_entry(local_db, ob_r_id, enqueue_fn=_race_enqueue)
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_worker_dispatch)
            f2 = pool.submit(_worker_dispatch)
            r1, r2 = f1.result(), f2.result()

        outcomes = sorted([r1[1], r2[1]])
        assert outcomes == ["dispatched", "not_due"]
        assert len(race_enqueued) == 1
        with pg_factory() as db:
            ob_checked = ApprovalRepository(db).get_outbox_by_id(ob_r_id)
            assert ob_checked is not None
            assert ob_checked.attempts == 1
            assert ob_checked.status == OutboxStatus.DISPATCHED

        # 2) Dispatcher crashes AFTER claiming outbox (prepare_outbox_dispatch) BEFORE enqueue,
        # then recovers once backoff due window elapses.
        with pg_factory() as db:
            inv_c, exec_c = _seed_owned(
                db, owner_id="alice", exec_status=ExecutionStatus.WAITING_FOR_APPROVAL
            )
            now_c = datetime.now(UTC)
            app_c = ExecutionApproval(
                execution_id=exec_c.id,
                investigation_id=inv_c.id,
                status=ApprovalStatus.APPROVED,
                interrupt_id="int-crash-claim",
                thread_id=f"resyntha:research:exec:{exec_c.id}",
                requested_stage="synthesize_research",
                review_payload={"research_question": "crash claim q"},
                requested_at=now_c,
                decided_at=now_c,
                decided_by="alice",
            )
            db.add(app_c)
            db.flush()
            ob_c = ApprovalDispatchOutbox(
                approval_id=app_c.id,
                execution_id=exec_c.id,
                investigation_id=inv_c.id,
                status=OutboxStatus.PENDING,
                attempts=0,
                max_attempts=5,
                next_attempt_at=now_c - timedelta(seconds=1),
            )
            db.add(ob_c)
            db.commit()
            ob_c_id, exec_c_id, app_c_id = ob_c.id, exec_c.id, app_c.id

        with pg_factory() as db:
            prep = prepare_outbox_dispatch(db, ob_c_id, now=now_c)
            assert prep.action == "dispatch" and prep.attempt == 1
        # Process crashes before calling enqueue_fn -> outbox remains PENDING with attempts=1

        reconciled_enqueued: list[tuple[str, str]] = []

        async def _rec_enqueue(eid: str, aid: str) -> str:
            reconciled_enqueued.append((eid, aid))
            return "job-rec-1"

        # Before backoff expires: immediate dispatch skips (not_due)
        with pg_factory() as db:
            ok_early, reason_early = asyncio.run(
                dispatch_outbox_entry(db, ob_c_id, enqueue_fn=_rec_enqueue, now=now_c)
            )
            assert not ok_early and reason_early == "not_due"

        # After backoff expires: sweep dispatches cleanly
        with pg_factory() as db:
            rep = asyncio.run(
                sweep_approval_dispatch_outbox(
                    db, enqueue_fn=_rec_enqueue, now=now_c + timedelta(seconds=10)
                )
            )
            assert rep.dispatched >= 1
            assert (str(exec_c_id), str(app_c_id)) in reconciled_enqueued

        # 3) Crash AFTER enqueue_fn BEFORE marking DISPATCHED -> if worker already claimed,
        # next sweep reconciles outbox to COMPLETED without re-enqueueing!
        with pg_factory() as db:
            ob_done = ApprovalRepository(db).get_outbox_by_id(ob_c_id)
            assert ob_done is not None
            ob_done.status = OutboxStatus.PENDING
            ob_done.next_attempt_at = now_c - timedelta(seconds=1)
            db.commit()
            claim = ExecutionService(db).claim_execution_for_approval(
                exec_c_id,
                approval_id=app_c_id,
                owner_token="worker-already-claimed",
                lease_ttl_seconds=60.0,
            )
            assert claim is not None

        reconciled_enqueued.clear()
        with pg_factory() as db:
            ok_after_claim, reason_after_claim = asyncio.run(
                dispatch_outbox_entry(db, ob_c_id, enqueue_fn=_rec_enqueue, now=now_c)
            )
            assert not ok_after_claim and reason_after_claim == "already_claimed"
            assert reconciled_enqueued == []
            ob_completed = ApprovalRepository(db).get_outbox_by_id(ob_c_id)
            assert ob_completed is not None and ob_completed.status == OutboxStatus.COMPLETED

        # 4) Delayed resume job arriving AFTER execution cancelled -> exits cleanly, no LLM calls
        with pg_factory() as db:
            inv_x, exec_x = _seed_owned(
                db, owner_id="alice", exec_status=ExecutionStatus.WAITING_FOR_APPROVAL
            )
            now_x = datetime.now(UTC)
            app_x = ExecutionApproval(
                execution_id=exec_x.id,
                investigation_id=inv_x.id,
                status=ApprovalStatus.APPROVED,
                interrupt_id="int-post-cancel",
                thread_id=f"resyntha:research:exec:{exec_x.id}",
                requested_stage="synthesize_research",
                review_payload={"research_question": "cancel after approve q"},
                requested_at=now_x,
                decided_at=now_x,
                decided_by="alice",
            )
            db.add(app_x)
            db.flush()
            ob_x = ApprovalDispatchOutbox(
                approval_id=app_x.id,
                execution_id=exec_x.id,
                investigation_id=inv_x.id,
                status=OutboxStatus.DISPATCHED,
                attempts=1,
                max_attempts=5,
                next_attempt_at=now_x,
                dispatched_at=now_x,
            )
            db.add(ob_x)
            db.commit()
            exec_x_id, app_x_id, ob_x_id = exec_x.id, app_x.id, ob_x.id

        with pg_factory() as db:
            ExecutionService(db).update_execution(
                exec_x_id, UpdateExecutionRequest(status=ExecutionStatus.CANCELLED)
            )

        llm_never = _RecordingLLM({})
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create", lambda *_a, **_kw: llm_never
        )
        asyncio.run(
            resume_approved_execution_job(
                {"job_try": 1, "job_id": "delayed-after-cancel"}, str(exec_x_id), str(app_x_id)
            )
        )
        assert llm_never.calls == []
        with pg_factory() as db:
            ex_after = ExecutionService(db).get_execution(exec_x_id)
            ob_after = ApprovalRepository(db).get_outbox_by_id(ob_x_id)
            assert ex_after is not None and ex_after.status == ExecutionStatus.CANCELLED
            assert ob_after is not None and ob_after.status == OutboxStatus.FAILED
            assert ob_after.last_error == "execution_cancelled"
            assert app_r_id is not None

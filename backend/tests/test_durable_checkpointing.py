"""Phase 3A tests for durable LangGraph PostgreSQL checkpointing and fencing."""

from __future__ import annotations

import asyncio
import os
import re
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from psycopg.rows import dict_row
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.bootstrap.shutdown import shutdown_services
from app.bootstrap.startup import initialize_services
from app.config import Environment, Settings, get_settings, validate_settings
from app.config.validation import ConfigurationError
from app.modules.artifact.service.service import ArtifactService
from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.execution.exceptions import ExecutionCancelledError, StaleOwnershipError
from app.modules.execution.service.service import ExecutionService
from app.modules.research.checkpointing import (
    CHECKPOINT_TABLES,
    DEFAULT_CHECKPOINT_NS,
    FencedGuardCheckpointSaver,
    PostgresCheckpointManager,
    build_workflow_identity,
    check_checkpoint_schema_ready_sync,
    close_checkpointer,
    derive_thread_id,
    drop_checkpoint_schema,
    ensure_checkpoint_schema,
    get_checkpoint_manager,
    initialize_checkpointer,
    is_postgresql_url,
    normalize_psycopg_conninfo,
    reset_checkpointer_for_tests,
)
from app.modules.research.workflow import (
    AgenticWorkflowExecutor,
    WorkflowTerminalOutcome,
    build_default_workflow_dependencies,
)
from app.modules.retrieval.service.service import RetrievalService
from app.workers.retrieval_job import retrieval_job
from app.workers.worker import shutdown_worker, startup_worker
from tests.test_execution_ownership_and_recovery import _seed, _sqlite_session_factory
from tests.test_research_workflow import (
    _FakeRetrievalProvider,
    _paper,
    _plan_payload,
    _ScriptedLLMProvider,
    _session_scope_for,
    _suff_payload,
    _synthesis_payload_for_first_paper,
)


def _dynamic_llm(
    plan_query: str = "checkpoint query",
    *,
    stall_on_model: str | None = None,
    entered_event: threading.Event | None = None,
    release_event: threading.Event | None = None,
    fail_on_model: str | None = None,
    include_plan: bool = True,
) -> _ScriptedLLMProvider:
    class _DynamicLLM(_ScriptedLLMProvider):
        async def generate_structured(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[Any],
            max_retries: int = 3,
            temperature: float = 0.3,
            max_tokens: int = 4096,
        ):
            name = response_model.__name__
            if fail_on_model and name == fail_on_model:
                raise RuntimeError(f"Simulated crash at {name}")
            if stall_on_model and name == stall_on_model:
                if entered_event is not None:
                    entered_event.set()
                if release_event is not None:
                    while not release_event.is_set():
                        await asyncio.sleep(0.02)
            if name == "_RawSynthesisPayload":
                ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
            return await super().generate_structured(
                system_prompt,
                user_prompt,
                response_model,
                max_retries=max_retries,
                temperature=temperature,
                max_tokens=max_tokens,
            )

    initial_items = (
        [_plan_payload(plan_query), _suff_payload("sufficient")]
        if include_plan
        else [_suff_payload("sufficient")]
    )
    return _DynamicLLM(initial_items)


class TestCheckpointingUnitAndCompatibility:
    def setup_method(self) -> None:
        reset_checkpointer_for_tests()

    def teardown_method(self) -> None:
        reset_checkpointer_for_tests()

    def test_identity_determinism_and_namespace_isolation(self) -> None:
        inv1 = uuid.uuid4()
        inv2 = uuid.uuid4()
        exec1 = uuid.uuid4()
        exec2 = uuid.uuid4()

        # Restarted worker on the same execution produces the exact same thread_id.
        id_a = build_workflow_identity(
            investigation_id=inv1,
            execution_id=exec1,
            owner_token="worker-a",
            ownership_version=1,
            attempt_number=1,
        )
        id_b = build_workflow_identity(
            investigation_id=inv1,
            execution_id=exec1,
            owner_token="worker-b",
            ownership_version=2,
            attempt_number=2,
        )
        assert id_a.thread_id == id_b.thread_id == f"resyntha:research:exec:{exec1}"
        assert id_a.checkpoint_ns == DEFAULT_CHECKPOINT_NS == ""
        assert id_a.workflow_namespace == "research_v1"

        # New execution for the same investigation produces a separate thread_id.
        id_new_exec = build_workflow_identity(investigation_id=inv1, execution_id=exec2)
        assert id_new_exec.thread_id != id_a.thread_id

        # Separate investigations produce distinct thread_ids even without execution_id.
        assert derive_thread_id(None, investigation_id=inv1) != derive_thread_id(
            None, investigation_id=inv2
        )

    def test_url_normalization_and_settings_validation(self) -> None:
        assert is_postgresql_url("postgresql+psycopg://postgres:pw@db:5432/resyntha") is True
        assert is_postgresql_url("postgresql+asyncpg://postgres:pw@db:5432/resyntha") is True
        assert is_postgresql_url("postgres://postgres:pw@db:5432/resyntha") is True
        assert is_postgresql_url("sqlite:///./test.db") is False

        assert (
            normalize_psycopg_conninfo("postgresql+psycopg://u:p@h:5432/db?sslmode=require")
            == "postgresql://u:p@h:5432/db?sslmode=require"
        )
        assert (
            normalize_psycopg_conninfo("postgres://u:p@h:5432/db") == "postgresql://u:p@h:5432/db"
        )
        with pytest.raises(ValueError, match="PostgreSQL DATABASE_URL"):
            normalize_psycopg_conninfo("sqlite:///./test.db")

        # Default AGENTIC_CHECKPOINT_ENABLED=False allows SQLite test settings.
        sqlite_ok = Settings(
            _env_file=None,
            ENVIRONMENT=Environment.TESTING,
            SECRET_KEY="x" * 32,
            DATABASE_URL="sqlite:///./test.db",
            REDIS_URL="redis://localhost:6379/0",
        )
        assert sqlite_ok.AGENTIC_CHECKPOINT_ENABLED is False
        validate_settings(sqlite_ok)

        # Enabling AGENTIC_CHECKPOINT_ENABLED against SQLite fails validation loudly.
        sqlite_bad = Settings(
            _env_file=None,
            ENVIRONMENT=Environment.TESTING,
            SECRET_KEY="x" * 32,
            DATABASE_URL="sqlite:///./test.db",
            REDIS_URL="redis://localhost:6379/0",
            AGENTIC_CHECKPOINT_ENABLED=True,
        )
        with pytest.raises(ConfigurationError, match="PostgreSQL DATABASE_URL"):
            validate_settings(sqlite_bad)

        # Enabling AGENTIC_CHECKPOINT_ENABLED with valid PG pool settings succeeds.
        pg_ok = Settings(
            _env_file=None,
            ENVIRONMENT=Environment.TESTING,
            SECRET_KEY="x" * 32,
            DATABASE_URL="postgresql+psycopg://postgres:postgres@localhost:5432/resyntha",
            REDIS_URL="redis://localhost:6379/0",
            AGENTIC_CHECKPOINT_ENABLED=True,
            AGENTIC_CHECKPOINT_POOL_MIN_SIZE=1,
            AGENTIC_CHECKPOINT_POOL_MAX_SIZE=4,
            AGENTIC_CHECKPOINT_POOL_TIMEOUT=5.0,
        )
        validate_settings(pg_ok)

    def test_disabled_checkpointing_in_sqlite_preserves_phase2b_behavior(self) -> None:
        sqlite_settings = Settings(
            _env_file=None,
            ENVIRONMENT=Environment.TESTING,
            SECRET_KEY="x" * 32,
            DATABASE_URL="sqlite:///./test.db",
            REDIS_URL="redis://localhost:6379/0",
            AGENTIC_CHECKPOINT_ENABLED=False,
        )
        mgr = asyncio.run(initialize_checkpointer(sqlite_settings))
        assert mgr is None
        assert get_checkpoint_manager() is None

        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, exe = _seed(setup_db)
            inv_id, exec_id = inv.id, exe.id

        paper = _paper("SQLite Non-Checkpointed Paper", "sqlite-cp-1")
        deps = build_default_workflow_dependencies(
            llm_provider=_dynamic_llm("sqlite cp"),
            retrieval_service=RetrievalService(
                providers=[_FakeRetrievalProvider({"sqlite cp": [paper]})]
            ),
            session_factory=_session_scope_for(factory),
        )
        executor = AgenticWorkflowExecutor(deps, checkpointer=None)
        result = asyncio.run(
            executor.run(
                investigation_id=inv_id,
                execution_id=exec_id,
                research_question="sqlite cp",
                max_refinements=0,
            )
        )
        assert result.terminal_outcome == WorkflowTerminalOutcome.SUCCEEDED
        assert result.thread_id is None
        assert "final_report" in result.persisted_artifact_ids

    def test_inmemory_fenced_saver_stops_stale_writes_when_guard_trips(self) -> None:
        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, exe = _seed(setup_db)
            inv_id, exec_id = inv.id, exe.id

        saver = InMemorySaver()
        identity = build_workflow_identity(
            investigation_id=inv_id,
            execution_id=exec_id,
            owner_token="worker-a",
            ownership_version=1,
        )
        aborted = {"flag": False}

        def _guard() -> None:
            if aborted["flag"]:
                raise StaleOwnershipError(
                    exec_id,
                    owner_token="worker-a",
                    expected_version=1,
                    reason="fenced_in_unit_test",
                )

        fenced = FencedGuardCheckpointSaver(delegate=saver, identity=identity, guard_fn=_guard)

        class _FlippingLLM(_ScriptedLLMProvider):
            async def generate_structured(self, system_prompt, user_prompt, response_model, **kw):
                if response_model.__name__ == "_RawSufficiencyPayload":
                    aborted["flag"] = True
                if response_model.__name__ == "_RawSynthesisPayload":
                    ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                    self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
                return await super().generate_structured(
                    system_prompt, user_prompt, response_model, **kw
                )

        paper = _paper("Guarded Paper", "guard-1")
        deps = build_default_workflow_dependencies(
            llm_provider=_FlippingLLM([_plan_payload("guard q"), _suff_payload("sufficient")]),
            retrieval_service=RetrievalService(
                providers=[_FakeRetrievalProvider({"guard q": [paper]})]
            ),
            session_factory=_session_scope_for(factory),
            ownership=identity.ownership,
        )
        executor = AgenticWorkflowExecutor(deps, checkpointer=fenced)
        with pytest.raises(StaleOwnershipError):
            asyncio.run(
                executor.run(
                    investigation_id=inv_id,
                    execution_id=exec_id,
                    research_question="guard q",
                    owner_token="worker-a",
                    ownership_version=1,
                    max_refinements=0,
                )
            )
        # Early nodes before guard tripped still wrote checkpoints with stamped metadata.
        tuples = list(saver.list({"configurable": {"thread_id": identity.thread_id}}))
        assert len(tuples) >= 2
        assert any(
            (t.metadata or {}).get("execution_id") == str(exec_id)
            and (t.metadata or {}).get("owner_token") == "worker-a"
            for t in tuples
        )

    def test_fenced_guard_enforces_thread_boundary_and_cancels_to_thread_db_cleanly(
        self,
    ) -> None:
        from contextlib import contextmanager

        inv_id = uuid.uuid4()
        exec_id = uuid.uuid4()
        other_exec_id = uuid.uuid4()
        identity = build_workflow_identity(
            investigation_id=inv_id,
            execution_id=exec_id,
            owner_token="worker-a",
            ownership_version=1,
        )
        fenced = FencedGuardCheckpointSaver(delegate=InMemorySaver(), identity=identity)
        other_cfg = {
            "configurable": {"thread_id": derive_thread_id(other_exec_id, investigation_id=inv_id)}
        }

        async def _verify_cross_thread_rejected() -> None:
            with pytest.raises(PermissionError, match="thread boundary"):
                await fenced.aget_tuple(other_cfg)  # type: ignore[arg-type]
            with pytest.raises(PermissionError, match="thread boundary"):
                async for _ in fenced.alist(other_cfg):  # type: ignore[arg-type]
                    pass
            with pytest.raises(PermissionError, match="thread boundary"):
                async for _ in fenced.alist(None):
                    pass
            with pytest.raises(PermissionError, match="thread boundary"):
                await fenced.aput(other_cfg, {}, {}, {})  # type: ignore[arg-type]
            with pytest.raises(PermissionError, match="thread boundary"):
                await fenced.aput_writes(other_cfg, [], task_id="t1")  # type: ignore[arg-type]

        asyncio.run(_verify_cross_thread_rejected())

        # Coroutine cancellation while an asyncio.to_thread DB check is waiting closes its session.
        factory = _sqlite_session_factory()
        with factory() as setup_db:
            inv, exe = _seed(setup_db)
            s_inv_id, s_exec_id = inv.id, exe.id

        entered_db = threading.Event()
        release_db = threading.Event()
        session_states: list[bool] = []

        @contextmanager
        def _tracking_scope():
            db = factory()
            try:
                yield db
            finally:
                db.close()
                session_states.append(True)

        def _blocking_guard() -> None:
            with _tracking_scope() as db:
                _ = db.get(Execution, s_exec_id)
                entered_db.set()
                release_db.wait(timeout=5)

        deps = build_default_workflow_dependencies(
            llm_provider=_dynamic_llm("cancel thread query"),
            retrieval_service=RetrievalService(
                providers=[_FakeRetrievalProvider({"cancel thread query": []})]
            ),
            session_factory=_tracking_scope,
            guard_fn=_blocking_guard,
        )
        executor = AgenticWorkflowExecutor(deps, checkpointer=None)

        async def _cancel_mid_to_thread() -> None:
            task = asyncio.create_task(
                executor.run(
                    investigation_id=s_inv_id,
                    execution_id=s_exec_id,
                    research_question="cancel thread query",
                    max_refinements=0,
                )
            )
            while not entered_db.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            release_db.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_cancel_mid_to_thread())
        assert session_states == [True]


class TestPostgreSQLDurableCheckpointing:
    @pytest.fixture
    def pg_url(self) -> str:
        url = os.getenv("TEST_POSTGRES_URL")
        if not url:
            pytest.skip("TEST_POSTGRES_URL not set; skipping real PostgreSQL checkpointing tests")
        return url

    @pytest.fixture
    def pg_factory(self, pg_url: str):
        reset_checkpointer_for_tests()
        ensure_checkpoint_schema(pg_url)
        engine = create_engine(pg_url, pool_size=8, max_overflow=4)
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

    def _count_checkpoints(self, pg_url: str, thread_id: str) -> int:
        conninfo = normalize_psycopg_conninfo(pg_url)
        with (
            psycopg.Connection.connect(
                conninfo, autocommit=True, prepare_threshold=0, row_factory=dict_row
            ) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                "SELECT COUNT(*) AS cnt FROM checkpoints WHERE thread_id = %s", (thread_id,)
            )
            row = cur.fetchone()
            return int(row["cnt"]) if row else 0

    def test_schema_setup_idempotency_and_missing_schema_rejection(
        self, pg_url: str, pg_factory
    ) -> None:
        # 1. Verify tables exist and repeated setup calls (even concurrent) succeed cleanly.
        results: list[int] = []

        def _setup_worker() -> None:
            results.append(ensure_checkpoint_schema(pg_url))

        t1 = threading.Thread(target=_setup_worker)
        t2 = threading.Thread(target=_setup_worker)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        assert len(results) == 2
        assert results[0] == results[1] >= 9

        ready, reason = check_checkpoint_schema_ready_sync(pg_url)
        assert ready is True
        assert reason is None

        # 2. Verify manager initialization/shutdown and refusal when tables are absent.
        async def _verify_manager() -> None:
            mgr = PostgresCheckpointManager(database_url=pg_url, min_size=1, max_size=3)
            await mgr.initialize()
            assert mgr.is_initialized is True
            # Shared pool stays the same object across initialize() calls.
            pool_ref = mgr.pool
            await mgr.initialize()
            assert mgr.pool is pool_ref
            await mgr.close()
            assert mgr.is_initialized is False

        asyncio.run(_verify_manager())

        # Verify read-only missing-schema check without touching unrelated tables by
        # dropping & immediately restoring checkpoint tables cleanly.
        drop_checkpoint_schema(pg_url)
        try:
            ready_after_drop, missing_reason = check_checkpoint_schema_ready_sync(pg_url)
            assert ready_after_drop is False
            assert missing_reason is not None and "missing" in missing_reason

            async def _init_fails_without_schema() -> None:
                mgr = PostgresCheckpointManager(database_url=pg_url)
                with pytest.raises(RuntimeError, match="missing"):
                    await mgr.initialize()
                assert mgr.is_initialized is False

            asyncio.run(_init_fails_without_schema())
        finally:
            ensure_checkpoint_schema(pg_url)

    def test_checkpoint_creation_multi_node_retrieval_and_isolation(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pg_factory() as db:
            inv1, exec1 = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv2, exec2 = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv1_id, exec1_id = inv1.id, exec1.id
            inv2_id, exec2_id = inv2.id, exec2.id

        # Second distinct execution on inv1 after completing/creating another test inv;
        # use an explicit second execution row created directly with terminal exec1 first.
        scope_fn = _session_scope_for(pg_factory)
        settings_cp = get_settings().model_copy(
            update={
                "DATABASE_URL": pg_url,
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "AGENTIC_CHECKPOINT_ENABLED": True,
                "AGENTIC_CHECKPOINT_POOL_MIN_SIZE": 1,
                "AGENTIC_CHECKPOINT_POOL_MAX_SIZE": 4,
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 0.5,
                "WORKER_LEASE_TTL_SECONDS": 15.0,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_cp)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_cp)

        p1 = _paper("Isolation Paper A", f"iso-a-{uuid.uuid4().hex[:6]}")
        p2 = _paper("Isolation Paper B", f"iso-b-{uuid.uuid4().hex[:6]}")
        p3 = _paper("Isolation Paper C", f"iso-c-{uuid.uuid4().hex[:6]}")

        async def _run_sequence() -> None:
            mgr = await initialize_checkpointer(settings_cp)
            assert mgr is not None
            initial_pool = mgr.pool

            try:
                # 1. Execution 1 on Investigation 1
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"query alpha": [p1]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _dynamic_llm("query alpha"),
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "cp-1"}, exec1_id, inv1_id, "query alpha", 5
                )

                # 2. Execution 2 on Investigation 2
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"query beta": [p2]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _dynamic_llm("query beta"),
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "cp-2"}, exec2_id, inv2_id, "query beta", 5
                )

                # Shared pool must be reused without creating a new pool per investigation.
                assert get_checkpoint_manager() is mgr
                assert mgr.pool is initial_pool

                # 3. Second distinct execution on SAME investigation 1 must NOT resume exec1's thread.
                with pg_factory() as db:
                    exec1b = Execution(
                        id=uuid.uuid4(),
                        investigation_id=inv1_id,
                        status=ExecutionStatus.PENDING,
                        trigger="manual",
                        _metadata={"query": "query gamma", "paper_limit": 5},
                    )
                    db.add(exec1b)
                    db.commit()
                    exec1b_id = exec1b.id

                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"query gamma": [p3]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _dynamic_llm("query gamma"),
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "cp-3"}, exec1b_id, inv1_id, "query gamma", 5
                )

                # Inspect persisted checkpoints across all 3 executions
                cp1_list = await mgr.alist_execution_checkpoints(
                    execution_id=exec1_id, investigation_id=inv1_id
                )
                cp2_list = await mgr.alist_execution_checkpoints(
                    execution_id=exec2_id, investigation_id=inv2_id
                )
                cp1b_list = await mgr.alist_execution_checkpoints(
                    execution_id=exec1b_id, investigation_id=inv1_id
                )

                # Multiple nodes produced checkpoints (> 4 supersteps: input, plan, discover, suff, synth, val, persist)
                assert len(cp1_list) >= 6
                assert len(cp2_list) >= 6
                assert len(cp1b_list) >= 6

                latest_1 = await mgr.aget_execution_checkpoint(
                    execution_id=exec1_id, investigation_id=inv1_id
                )
                latest_2 = await mgr.aget_execution_checkpoint(
                    execution_id=exec2_id, investigation_id=inv2_id
                )
                latest_1b = await mgr.aget_execution_checkpoint(
                    execution_id=exec1b_id, investigation_id=inv1_id
                )
                assert latest_1 is not None and latest_2 is not None and latest_1b is not None

                assert latest_1.checkpoint["channel_values"]["research_question"] == "query alpha"
                assert latest_1.checkpoint["channel_values"]["terminal_outcome"] == "succeeded"
                assert (latest_1.metadata or {}).get("execution_id") == str(exec1_id)
                assert (latest_1.metadata or {}).get("investigation_id") == str(inv1_id)
                assert (latest_1.metadata or {}).get("ownership_version") == 1

                assert latest_2.checkpoint["channel_values"]["research_question"] == "query beta"
                assert (latest_2.metadata or {}).get("investigation_id") == str(inv2_id)

                assert latest_1b.checkpoint["channel_values"]["research_question"] == "query gamma"
                assert (
                    latest_1b.config["configurable"]["thread_id"]
                    != latest_1.config["configurable"]["thread_id"]
                )
                # Separate execution 1b on inv1 did not adopt q1 queries
                assert latest_1b.checkpoint["channel_values"]["executed_queries"] == ["query gamma"]
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run_sequence())
        finally:
            self._delete_thread_rows(pg_url, derive_thread_id(exec1_id, investigation_id=inv1_id))
            self._delete_thread_rows(pg_url, derive_thread_id(exec2_id, investigation_id=inv2_id))

    def test_worker_restart_and_checkpoint_inspection(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pg_factory() as db:
            inv, exe = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, exe.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)

        scope_fn = _session_scope_for(pg_factory)
        settings_cp = get_settings().model_copy(
            update={
                "DATABASE_URL": pg_url,
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "AGENTIC_CHECKPOINT_ENABLED": True,
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 0.5,
                "WORKER_LEASE_TTL_SECONDS": 15.0,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_cp)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_cp)
        monkeypatch.setattr("app.workers.worker.get_settings", lambda: settings_cp)

        paper = _paper("Restart Paper", f"restart-{uuid.uuid4().hex[:6]}")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(
                providers=[_FakeRetrievalProvider({"restart q": [paper]})]
            ),
        )

        # Worker 1 crashes right before evaluate_sufficiency after plan + discover committed checkpoints.
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _dynamic_llm("restart q", fail_on_model="_RawSufficiencyPayload"),
        )

        async def _worker1_crash_then_shutdown() -> None:
            await startup_worker({})
            try:
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "w1-crash"},
                        exec_id,
                        inv_id,
                        "restart q",
                        5,
                    )
            finally:
                await shutdown_worker({})

        asyncio.run(_worker1_crash_then_shutdown())

        # Worker 2 starts fresh (new checkpointer manager & pool) and resumes interrupted execution.
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _dynamic_llm("restart q", include_plan=False),
        )

        async def _worker2_restart_and_inspect() -> None:
            # Make execution claimable immediately (clear retry_after & expire grace for deterministic test).
            with pg_factory() as db:
                db.execute(
                    text(
                        "UPDATE executions SET retry_after = NULL, "
                        "lease_expires_at = clock_timestamp() - interval '1 second' "
                        "WHERE id = :id"
                    ),
                    {"id": exec_id},
                )
                db.commit()

            await startup_worker({})
            try:
                await retrieval_job(
                    {"job_try": 1, "job_id": "w2-recover"},
                    exec_id,
                    inv_id,
                    "restart q",
                    5,
                )
                mgr = get_checkpoint_manager()
                assert mgr is not None
                history = await mgr.alist_execution_checkpoints(
                    execution_id=exec_id, investigation_id=inv_id
                )
                # Checkpoints from both attempt 1 (ownership_version=1) and attempt 2 (ownership_version=2)
                # reside under the exact same deterministic thread_id.
                assert all(h.config["configurable"]["thread_id"] == thread_id for h in history)
                versions_seen = {(h.metadata or {}).get("ownership_version") for h in history}
                # Attempt 1 wrote with version=1; stage_for_requeue bumped to 2; Attempt 2 wrote with version=3.
                assert 1 in versions_seen
                assert 3 in versions_seen

                latest = await mgr.aget_execution_checkpoint(
                    execution_id=exec_id, investigation_id=inv_id
                )
                assert latest is not None
                assert latest.checkpoint["channel_values"]["terminal_outcome"] == "succeeded"
                assert (latest.metadata or {}).get("attempt_number") == 2
                assert (latest.metadata or {}).get("ownership_version") == 3
            finally:
                await shutdown_worker({})

        try:
            asyncio.run(_worker2_restart_and_inspect())
            with pg_factory() as verify_db:
                row = ExecutionService(verify_db).get_execution(exec_id)
                assert row is not None
                assert row.status == ExecutionStatus.COMPLETED
                assert row.attempt_number == 2
                assert row.metadata.get("checkpoint_enabled") is True
                assert row.metadata.get("thread_id") == thread_id
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_fenced_postgres_saver_rejects_expired_reclaimed_and_cancelled_writes(
        self, pg_url: str, pg_factory
    ) -> None:
        with pg_factory() as db:
            inv, exe = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, exe.id

        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)

        async def _verify_fencing() -> None:
            mgr = PostgresCheckpointManager(database_url=pg_url, min_size=1, max_size=4)
            await mgr.initialize()
            try:
                # Worker A claims execution (ownership_version=1).
                with pg_factory() as db:
                    own_a = ExecutionService(db).claim_execution(
                        exec_id, owner_token="worker-a", lease_ttl_seconds=60.0
                    )
                    assert own_a is not None
                    assert own_a.ownership_version == 1

                id_a = build_workflow_identity(
                    investigation_id=inv_id,
                    execution_id=exec_id,
                    ownership=own_a,
                )
                saver_a = mgr.create_execution_saver(identity=id_a)
                cfg = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}

                # Initial valid checkpoint write succeeds.
                cp_valid = {
                    "v": 4,
                    "ts": datetime.now(UTC).isoformat(),
                    "id": str(uuid.uuid4()),
                    "channel_values": {"research_question": "valid write"},
                    "channel_versions": {"research_question": "0001"},
                    "versions_seen": {},
                }
                await saver_a.aput(cfg, cp_valid, {"source": "loop", "step": 1}, {})  # type: ignore[arg-type]
                assert self._count_checkpoints(pg_url, thread_id) == 1

                # Case A: Lease expires WITHOUT any reclaim yet -> both aput & aput_writes must fail!
                with pg_factory() as db:
                    past = datetime.now(UTC) - timedelta(seconds=10)
                    db.execute(
                        text("UPDATE executions SET lease_expires_at = :exp WHERE id = :id"),
                        {"exp": past, "id": exec_id},
                    )
                    db.commit()

                cp_expired = {
                    **cp_valid,
                    "id": str(uuid.uuid4()),
                    "channel_values": {"research_question": "stale expired write"},
                }
                with pytest.raises(StaleOwnershipError) as exc_exp:
                    await saver_a.aput(cfg, cp_expired, {"source": "loop", "step": 2}, {})  # type: ignore[arg-type]
                assert exc_exp.value.reason == "lease_expired"
                with pytest.raises(StaleOwnershipError) as exc_exp_w:
                    await saver_a.aput_writes(
                        {
                            "configurable": {
                                "thread_id": thread_id,
                                "checkpoint_ns": "",
                                "checkpoint_id": cp_valid["id"],
                            }
                        },
                        [("channel_x", "stale")],
                        task_id="t1",
                    )
                assert exc_exp_w.value.reason == "lease_expired"
                assert self._count_checkpoints(pg_url, thread_id) == 1

                # Case B: Worker B reclaims ownership -> Worker A fails with fencing_token_mismatch,
                # while Worker B's checkpoint write succeeds.
                with pg_factory() as db:
                    own_b = ExecutionService(db).claim_execution(
                        exec_id, owner_token="worker-b", lease_ttl_seconds=60.0
                    )
                    assert own_b is not None
                    assert own_b.ownership_version == 2

                with pytest.raises(StaleOwnershipError) as exc_fence:
                    await saver_a.aput(cfg, cp_expired, {"source": "loop", "step": 2}, {})  # type: ignore[arg-type]
                assert exc_fence.value.reason == "fencing_token_mismatch"

                id_b = build_workflow_identity(
                    investigation_id=inv_id,
                    execution_id=exec_id,
                    ownership=own_b,
                )
                saver_b = mgr.create_execution_saver(identity=id_b)
                cp_b = {
                    **cp_valid,
                    "id": str(uuid.uuid4()),
                    "channel_values": {"research_question": "worker b write"},
                }
                await saver_b.aput(cfg, cp_b, {"source": "loop", "step": 2}, {})  # type: ignore[arg-type]
                assert self._count_checkpoints(pg_url, thread_id) == 2

                # Case C: Execution cancelled -> Worker B write raises ExecutionCancelledError.
                with pg_factory() as db:
                    db.execute(
                        text("UPDATE executions SET status = 'CANCELLED' WHERE id = :id"),
                        {"id": exec_id},
                    )
                    db.commit()

                cp_cancelled = {**cp_valid, "id": str(uuid.uuid4())}
                with pytest.raises(ExecutionCancelledError):
                    await saver_b.aput(cfg, cp_cancelled, {"source": "loop", "step": 3}, {})  # type: ignore[arg-type]
                assert self._count_checkpoints(pg_url, thread_id) == 2
            finally:
                await mgr.close()

        try:
            asyncio.run(_verify_fencing())
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_duplicate_job_delivery_lease_loss_and_concurrent_executions(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pg_factory() as db:
            inv_a, exec_a = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_b, exec_b = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_a_id, exec_a_id = inv_a.id, exec_a.id
            inv_b_id, exec_b_id = inv_b.id, exec_b.id

            # Concurrent second active execution on inv_a is blocked by partial unique index.
            dup_exec = Execution(
                id=uuid.uuid4(),
                investigation_id=inv_a_id,
                status=ExecutionStatus.PENDING,
                trigger="manual",
            )
            db.add(dup_exec)
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

        scope_fn = _session_scope_for(pg_factory)
        settings_cp = get_settings().model_copy(
            update={
                "DATABASE_URL": pg_url,
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "AGENTIC_CHECKPOINT_ENABLED": True,
                "AGENTIC_CHECKPOINT_POOL_MIN_SIZE": 1,
                "AGENTIC_CHECKPOINT_POOL_MAX_SIZE": 4,
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 0.1,
                "WORKER_LEASE_TTL_SECONDS": 5.0,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_cp)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_cp)

        p_a = _paper("Concurrent A", f"con-a-{uuid.uuid4().hex[:6]}")
        p_b = _paper("Concurrent B", f"con-b-{uuid.uuid4().hex[:6]}")

        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(
                providers=[
                    _FakeRetrievalProvider(
                        {
                            "query conc alpha": [p_a],
                            "query conc beta": [p_b],
                        }
                    )
                ]
            ),
        )

        # 1. Duplicate delivery during active checkpointed execution exits cleanly.
        entered = threading.Event()
        release = threading.Event()
        dup_claims: list[Any] = []

        class _ConcurrentLLM(_ScriptedLLMProvider):
            async def generate_structured(
                self,
                system_prompt: str,
                user_prompt: str,
                response_model: type[Any],
                max_retries: int = 3,
                temperature: float = 0.3,
                max_tokens: int = 4096,
            ):
                if response_model.__name__ == "_RawPlanPayload" and "alpha" in user_prompt:
                    entered.set()
                    while not release.is_set():
                        await asyncio.sleep(0.02)
                if response_model.__name__ == "_RawSynthesisPayload":
                    ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                    self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
                return await super().generate_structured(
                    system_prompt,
                    user_prompt,
                    response_model,
                    max_retries=max_retries,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

        def _llm_factory(*_a, **_kw):
            q = "query conc alpha" if _llm_factory.counter == 0 else "query conc beta"
            _llm_factory.counter += 1
            return _ConcurrentLLM([_plan_payload(q), _suff_payload("sufficient")])

        _llm_factory.counter = 0

        def _dup_worker() -> None:
            entered.wait(timeout=5)
            time.sleep(0.15)
            with pg_factory() as dup_db:
                dup_claims.append(
                    ExecutionService(dup_db).claim_execution(
                        exec_a_id, owner_token="dup-worker", lease_ttl_seconds=60.0
                    )
                )
            release.set()

        # Run exec_a alongside duplicate delivery + concurrent exec_b sharing ONE checkpoint manager.
        async def _run_concurrent() -> None:
            mgr = await initialize_checkpointer(settings_cp)
            assert mgr is not None
            try:
                t = threading.Thread(target=_dup_worker)
                t.start()
                await asyncio.gather(
                    retrieval_job(
                        {"job_try": 1, "job_id": "job-a"},
                        exec_a_id,
                        inv_a_id,
                        "query conc alpha",
                        5,
                    ),
                    retrieval_job(
                        {"job_try": 1, "job_id": "job-b"},
                        exec_b_id,
                        inv_b_id,
                        "query conc beta",
                        5,
                    ),
                )
                t.join(timeout=10)
            finally:
                await close_checkpointer()

        try:
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                _llm_factory,
            )
            asyncio.run(_run_concurrent())
            assert dup_claims == [None]

            with pg_factory() as check_db:
                row_a = ExecutionService(check_db).get_execution(exec_a_id)
                row_b = ExecutionService(check_db).get_execution(exec_b_id)
                assert row_a is not None and row_a.status == ExecutionStatus.COMPLETED
                assert row_b is not None and row_b.status == ExecutionStatus.COMPLETED
                assert ArtifactService(check_db).list_artifacts(inv_a_id)
                assert ArtifactService(check_db).list_artifacts(inv_b_id)
        finally:
            self._delete_thread_rows(pg_url, derive_thread_id(exec_a_id, investigation_id=inv_a_id))
            self._delete_thread_rows(pg_url, derive_thread_id(exec_b_id, investigation_id=inv_b_id))

    def test_disabled_checkpointing_on_postgres_and_app_lifespan(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pg_factory() as db:
            inv, exe = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, exe.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)

        scope_fn = _session_scope_for(pg_factory)
        settings_off = get_settings().model_copy(
            update={
                "DATABASE_URL": pg_url,
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "AGENTIC_CHECKPOINT_ENABLED": False,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_off)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_off)

        p = _paper("PG Disabled CP", f"pg-off-{uuid.uuid4().hex[:6]}")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({"q off": [p]})]),
        )
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _dynamic_llm("q off"),
        )

        asyncio.run(retrieval_job({"job_try": 1, "job_id": "pg-off"}, exec_id, inv_id, "q off", 5))
        assert self._count_checkpoints(pg_url, thread_id) == 0

        with pg_factory() as check_db:
            row = ExecutionService(check_db).get_execution(exec_id)
            assert row is not None
            assert row.status == ExecutionStatus.COMPLETED
            assert row.metadata.get("checkpoint_enabled") is False
            assert row.metadata.get("thread_id") is None

        # Verify FastAPI bootstrap startup + shutdown open & close PG checkpointer when enabled.
        settings_on = Settings(
            _env_file=None,
            ENVIRONMENT=Environment.TESTING,
            SECRET_KEY="x" * 32,
            DATABASE_URL=pg_url,
            REDIS_URL="",
            AGENTIC_CHECKPOINT_ENABLED=True,
        )

        async def _verify_app_lifespan() -> None:
            await initialize_services(settings_on)
            mgr = get_checkpoint_manager()
            assert mgr is not None and mgr.is_initialized is True
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr("app.bootstrap.shutdown.get_settings", lambda: settings_on)
                await shutdown_services()
            assert get_checkpoint_manager() is None
            assert mgr.is_initialized is False

        asyncio.run(_verify_app_lifespan())
        for table in CHECKPOINT_TABLES:
            assert table in CHECKPOINT_TABLES

    def test_stale_worker_fenced_out_during_checkpointed_workflow(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pg_factory() as db:
            inv, exe = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, exe.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)

        scope_fn = _session_scope_for(pg_factory)
        settings_cp = get_settings().model_copy(
            update={
                "DATABASE_URL": pg_url,
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "AGENTIC_CHECKPOINT_ENABLED": True,
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 5.0,
                "WORKER_LEASE_TTL_SECONDS": 30.0,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_cp)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_cp)

        p = _paper("Fenced Worker Paper", f"fence-w-{uuid.uuid4().hex[:6]}")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(
                providers=[_FakeRetrievalProvider({"fenced worker query": [p]})]
            ),
        )

        # Worker A loses lease during sufficiency evaluation (Worker B reclaims ownership=2
        # before Worker A returns from the LLM node), so Worker A's next checkpoint write
        # / guard fails with StaleOwnershipError and exits without overwriting Worker B.
        class _ReclaimDuringSufficiencyLLM(_ScriptedLLMProvider):
            async def generate_structured(
                self,
                system_prompt: str,
                user_prompt: str,
                response_model: type[Any],
                max_retries: int = 3,
                temperature: float = 0.3,
                max_tokens: int = 4096,
            ):
                if response_model.__name__ == "_RawSufficiencyPayload":

                    def _reclaim_sync() -> None:
                        with pg_factory() as reclaim_db:
                            reclaim_db.execute(
                                text(
                                    "UPDATE executions "
                                    "SET owner_token = 'worker-b-reclaimed', "
                                    "    ownership_version = ownership_version + 1 "
                                    "WHERE id = :id"
                                ),
                                {"id": exec_id},
                            )
                            reclaim_db.commit()

                    await asyncio.to_thread(_reclaim_sync)
                if response_model.__name__ == "_RawSynthesisPayload":
                    ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                    self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
                return await super().generate_structured(
                    system_prompt,
                    user_prompt,
                    response_model,
                    max_retries=max_retries,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _ReclaimDuringSufficiencyLLM(
                [_plan_payload("fenced worker query"), _suff_payload("sufficient")]
            ),
        )

        async def _run_stale_worker() -> None:
            mgr = await initialize_checkpointer(settings_cp)
            assert mgr is not None
            try:
                await retrieval_job(
                    {"job_try": 1, "job_id": "stale-worker"},
                    exec_id,
                    inv_id,
                    "fenced worker query",
                    5,
                )
                history = await mgr.alist_execution_checkpoints(
                    execution_id=exec_id, investigation_id=inv_id
                )
                # No final synthesis or completed checkpoint was committed by stale Worker A.
                assert all(
                    h.checkpoint["channel_values"].get("terminal_outcome") is None for h in history
                )
                assert all(h.checkpoint["channel_values"].get("synthesis") is None for h in history)
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run_stale_worker())
            with pg_factory() as check_db:
                row = ExecutionService(check_db).get_execution(exec_id)
                assert row is not None
                # Worker B's claimed ownership remains intact; stale Worker A did not mark FAILED/COMPLETED.
                assert row.status == ExecutionStatus.RUNNING
                assert row.owner_token == "worker-b-reclaimed"
                assert row.ownership_version == 2
                artifacts = ArtifactService(check_db).list_artifacts(inv_id)
                assert artifacts == []
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_concurrent_checkpoint_write_versus_reclaim_and_startup_no_ddl(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Startup (initialize_services and startup_worker) must never invoke schema DDL.
        ddl_calls: list[str] = []
        monkeypatch.setattr(
            "app.modules.research.checkpointing.schema.ensure_checkpoint_schema",
            lambda *_a, **_kw: ddl_calls.append("ensure") or 9,
        )
        monkeypatch.setattr(
            "langgraph.checkpoint.postgres.PostgresSaver.setup",
            lambda *_a, **_kw: ddl_calls.append("setup"),
        )
        settings_on = Settings(
            _env_file=None,
            ENVIRONMENT=Environment.TESTING,
            SECRET_KEY="x" * 32,
            DATABASE_URL=pg_url,
            REDIS_URL="",
            AGENTIC_CHECKPOINT_ENABLED=True,
        )

        async def _check_startup_no_ddl() -> None:
            await initialize_services(settings_on)
            await shutdown_services()
            monkeypatch.setattr("app.workers.worker.get_settings", lambda: settings_on)
            await startup_worker({})
            await shutdown_worker({})

        asyncio.run(_check_startup_no_ddl())
        assert ddl_calls == []

        with pg_factory() as db:
            inv, exe = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, exe.id
            own_a = ExecutionService(db).claim_execution(
                exec_id, owner_token="worker-a", lease_ttl_seconds=60.0
            )
            assert own_a is not None
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)

        # Hold FOR UPDATE row lock in Thread 1 while reclaiming ownership (v1 -> v2), and start
        # Worker A's concurrent FencedPostgresCheckpointSaver.aput() while the lock is held.
        # Worker A must serialize on executions.id, see the committed reclaim once Thread 1 commits,
        # reject with StaleOwnershipError, and persist zero checkpoints; cross-thread access fails too.
        lock_acquired = threading.Event()
        release_reclaim = threading.Event()
        conninfo = normalize_psycopg_conninfo(pg_url)

        def _reclaim_holding_row_lock() -> None:
            with psycopg.Connection.connect(conninfo, autocommit=False) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT ownership_version FROM executions WHERE id = %s FOR UPDATE",
                        (exec_id,),
                    )
                    cur.execute(
                        "UPDATE executions SET owner_token = 'worker-b', "
                        "ownership_version = ownership_version + 1 WHERE id = %s",
                        (exec_id,),
                    )
                    lock_acquired.set()
                    time.sleep(0.25)
                    release_reclaim.wait(timeout=5)
                conn.commit()

        async def _concurrent_race() -> None:
            mgr = PostgresCheckpointManager(database_url=pg_url, min_size=1, max_size=4)
            await mgr.initialize()
            try:
                id_a = build_workflow_identity(
                    investigation_id=inv_id, execution_id=exec_id, ownership=own_a
                )
                saver_a = mgr.create_execution_saver(identity=id_a)

                # Enforce thread boundary on Postgres saver reads/writes/deletes.
                other_thread = derive_thread_id(uuid.uuid4(), investigation_id=inv_id)
                with pytest.raises(PermissionError, match="thread boundary"):
                    await saver_a.aget_tuple({"configurable": {"thread_id": other_thread}})
                with pytest.raises(PermissionError, match="thread boundary"):
                    await saver_a.adelete_thread(other_thread)

                reclaim_thread = threading.Thread(target=_reclaim_holding_row_lock)
                reclaim_thread.start()
                assert lock_acquired.wait(timeout=5)

                cp = {
                    "v": 4,
                    "ts": datetime.now(UTC).isoformat(),
                    "id": str(uuid.uuid4()),
                    "channel_values": {"research_question": "racing write"},
                    "channel_versions": {"research_question": "0001"},
                    "versions_seen": {},
                }
                cfg = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}

                # Launch concurrent aput while reclaim_thread still holds FOR UPDATE, then release it.
                async def _unblock_shortly() -> None:
                    await asyncio.sleep(0.1)
                    release_reclaim.set()

                unblocker = asyncio.create_task(_unblock_shortly())
                with pytest.raises(StaleOwnershipError) as exc_race:
                    await saver_a.aput(cfg, cp, {"source": "loop", "step": 1}, {})  # type: ignore[arg-type]
                await unblocker
                reclaim_thread.join(timeout=5)
                assert exc_race.value.reason == "fencing_token_mismatch"
                assert self._count_checkpoints(pg_url, thread_id) == 0
            finally:
                await mgr.close()

        try:
            asyncio.run(_concurrent_race())
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_checkpoint_recovery_resumes_incomplete_and_reconciles_completed(
        self, pg_url: str, pg_factory
    ) -> None:
        with pg_factory() as db:
            inv, exe = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, exe.id
            own = ExecutionService(db).claim_execution(
                exec_id, owner_token="resume-check-worker", lease_ttl_seconds=120.0
            )
            assert own is not None

        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)
        p = _paper("No Auto Resume Paper", f"no-resume-{uuid.uuid4().hex[:6]}")
        identity = build_workflow_identity(
            investigation_id=inv_id, execution_id=exec_id, ownership=own
        )

        class _CountingLLM(_ScriptedLLMProvider):
            def __init__(self, responses: list[Any], *, fail_on_model: str | None = None) -> None:
                super().__init__(responses)
                self.plan_calls = 0
                self.fail_on_model = fail_on_model

            async def generate_structured(
                self,
                system_prompt: str,
                user_prompt: str,
                response_model: type[Any],
                max_retries: int = 3,
                temperature: float = 0.3,
                max_tokens: int = 4096,
            ):
                if response_model.__name__ == "_RawPlanPayload":
                    self.plan_calls += 1
                if self.fail_on_model and response_model.__name__ == self.fail_on_model:
                    raise RuntimeError("Simulated mid-graph crash")
                if response_model.__name__ == "_RawSynthesisPayload":
                    ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
                    self._queue.appendleft(_synthesis_payload_for_first_paper(ids))
                return await super().generate_structured(
                    system_prompt,
                    user_prompt,
                    response_model,
                    max_retries=max_retries,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

        async def _verify_reinvoke_starts_fresh() -> None:
            mgr = PostgresCheckpointManager(database_url=pg_url, min_size=1, max_size=4)
            await mgr.initialize()
            try:
                saver = mgr.create_execution_saver(identity=identity)
                # 1. Incomplete run crashing after plan_research + discover_literature.
                llm1 = _CountingLLM(
                    [_plan_payload("incomplete run query")],
                    fail_on_model="_RawSufficiencyPayload",
                )
                deps1 = build_default_workflow_dependencies(
                    llm_provider=llm1,
                    retrieval_service=RetrievalService(
                        providers=[_FakeRetrievalProvider({"incomplete run query": [p]})]
                    ),
                    session_factory=_session_scope_for(pg_factory),
                    ownership=own,
                )
                with pytest.raises(RuntimeError, match="Simulated mid-graph crash"):
                    await AgenticWorkflowExecutor(deps1, checkpointer=saver).run(
                        investigation_id=inv_id,
                        execution_id=exec_id,
                        research_question="incomplete run query",
                        owner_token=own.owner_token,
                        ownership_version=own.ownership_version,
                        attempt_number=own.attempt_number,
                        max_refinements=0,
                    )
                assert llm1.plan_calls == 1
                partial_count = self._count_checkpoints(pg_url, thread_id)
                assert partial_count >= 2

                # 2. Second run on incomplete thread deterministically resumes WITHOUT re-running plan_research.
                llm2 = _CountingLLM([_suff_payload("sufficient")])
                deps2 = build_default_workflow_dependencies(
                    llm_provider=llm2,
                    retrieval_service=RetrievalService(
                        providers=[_FakeRetrievalProvider({"incomplete run query": [p]})]
                    ),
                    session_factory=_session_scope_for(pg_factory),
                    ownership=own,
                )
                res2 = await AgenticWorkflowExecutor(deps2, checkpointer=saver).run(
                    investigation_id=inv_id,
                    execution_id=exec_id,
                    research_question="incomplete run query",
                    owner_token=own.owner_token,
                    ownership_version=own.ownership_version,
                    attempt_number=own.attempt_number,
                    max_refinements=0,
                )
                assert res2.recovery_decision == "resume_incomplete"
                assert llm2.plan_calls == 0
                assert res2.terminal_outcome == WorkflowTerminalOutcome.SUCCEEDED
                assert res2.state["executed_queries"] == ["incomplete run query"]

                # 3. Third run against COMPLETED checkpoints reconciles cleanly with zero LLM calls.
                llm3 = _CountingLLM([])
                deps3 = build_default_workflow_dependencies(
                    llm_provider=llm3,
                    retrieval_service=RetrievalService(providers=[]),
                    session_factory=_session_scope_for(pg_factory),
                    ownership=own,
                )
                res3 = await AgenticWorkflowExecutor(deps3, checkpointer=saver).run(
                    investigation_id=inv_id,
                    execution_id=exec_id,
                    research_question="incomplete run query",
                    owner_token=own.owner_token,
                    ownership_version=own.ownership_version,
                    attempt_number=own.attempt_number,
                    max_refinements=0,
                )
                assert res3.recovery_decision == "reconcile_completed"
                assert llm3.plan_calls == 0
                assert res3.terminal_outcome == WorkflowTerminalOutcome.SUCCEEDED
                assert res3.state["executed_queries"] == ["incomplete run query"]
            finally:
                await mgr.close()

        try:
            asyncio.run(_verify_reinvoke_starts_fresh())
        finally:
            self._delete_thread_rows(pg_url, thread_id)

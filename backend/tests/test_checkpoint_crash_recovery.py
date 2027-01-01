"""Phase 3B deterministic crash-recovery and LangGraph resumption integration tests."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import psycopg_pool
import pytest
from arq import Retry
from psycopg.rows import dict_row
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.core.llm.base import BaseLLMProvider, LLMCapabilities, LLMUsage
from app.modules.artifact.domain.models import ArtifactStatus, ArtifactType
from app.modules.artifact.service.service import ArtifactService
from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.execution.recovery import ExecutionRecoveryService
from app.modules.execution.service.service import ExecutionService
from app.modules.paper.domain.models import InvestigationPaper, PaperSource
from app.modules.research.checkpointing import (
    CheckpointFailureReason,
    CheckpointRecoveryDecision,
    FencedPostgresCheckpointSaver,
    build_workflow_identity,
    close_checkpointer,
    derive_thread_id,
    ensure_checkpoint_schema,
    get_checkpoint_manager,
    initialize_checkpointer,
    normalize_psycopg_conninfo,
    reset_checkpointer_for_tests,
)
from app.modules.retrieval.service.service import RetrievalService
from app.workers.retrieval_job import retrieval_job
from tests.test_execution_ownership_and_recovery import _seed
from tests.test_research_workflow import (
    _FakeRetrievalProvider,
    _paper,
    _plan_payload,
    _session_scope_for,
    _suff_payload,
    _synthesis_payload_for_first_paper,
)


class _SimulatedCrashError(RuntimeError):
    """Distinct crash marker raised by fault-injected test providers."""


class _RecordingLLM(BaseLLMProvider):
    """Scripted provider recording exact agent model classes invoked and injecting faults."""

    def __init__(
        self,
        responses_by_model: dict[str, Any] | None = None,
        *,
        fail_on: str | None = None,
        on_model_hook: dict[str, Any] | None = None,
    ) -> None:
        self._responses = dict(responses_by_model or {})
        self._fail_on = fail_on
        self._hooks = dict(on_model_hook or {})
        self.calls: list[str] = []

    @property
    def capabilities(self) -> LLMCapabilities:
        return LLMCapabilities(
            supports_native_json_schema=True,
            supports_json_mode=True,
            min_structured_max_tokens=512,
        )

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        max_retries: int = 3,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> tuple[Any, LLMUsage]:
        name = response_model.__name__
        self.calls.append(name)

        hook = self._hooks.get(name)
        if hook is not None:
            res = hook(user_prompt)
            if asyncio.iscoroutine(res):
                await res

        if self._fail_on == name:
            raise _SimulatedCrashError(f"Injected crash inside {name}")

        if name not in self._responses:
            raise AssertionError(f"Unexpected extra LLM call to {name}")

        raw = self._responses[name]
        if name == "_RawSynthesisPayload" and callable(raw):
            ids = re.findall(r'"paper_id":\s*"([0-9a-f-]{36})"', user_prompt)
            raw = raw(ids)
        validated = raw if isinstance(raw, response_model) else response_model.model_validate(raw)
        return validated, LLMUsage(
            prompt_tokens=30, completion_tokens=15, total_tokens=45, model="fake-llm"
        )

    async def generate_stream(  # type: ignore[override]
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ):
        if False:
            yield ""


def _standard_responses(query: str) -> dict[str, Any]:
    return {
        "_RawPlanPayload": _plan_payload(query),
        "_RawSufficiencyPayload": _suff_payload("sufficient"),
        "_RawSynthesisPayload": _synthesis_payload_for_first_paper,
    }


def _expire_and_clear_retry(pg_factory, exec_id: uuid.UUID) -> None:
    with pg_factory() as db:
        db.execute(
            text(
                "UPDATE executions "
                "SET retry_after = NULL, "
                "    lease_expires_at = clock_timestamp() - interval '5 seconds' "
                "WHERE id = :id"
            ),
            {"id": exec_id},
        )
        db.commit()


class TestPostgreSQLCheckpointCrashRecovery:
    @pytest.fixture
    def pg_url(self) -> str:
        url = os.getenv("TEST_POSTGRES_URL")
        if not url:
            pytest.skip("TEST_POSTGRES_URL not set; skipping PostgreSQL Phase 3B recovery tests")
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

    def _pg_query_one(
        self, pg_url: str, sql: str, params: tuple[Any, ...]
    ) -> dict[str, Any] | None:
        conninfo = normalize_psycopg_conninfo(pg_url)
        with (
            psycopg.Connection.connect(
                conninfo, autocommit=True, prepare_threshold=0, row_factory=dict_row
            ) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(sql, params)
            return cur.fetchone()

    def _pg_exec(self, pg_url: str, sql: str, params: tuple[Any, ...]) -> None:
        conninfo = normalize_psycopg_conninfo(pg_url)
        with (
            psycopg.Connection.connect(
                conninfo, autocommit=True, prepare_threshold=0, row_factory=dict_row
            ) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(sql, params)

    def _configure_worker(self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch):
        scope_fn = _session_scope_for(pg_factory)
        settings_cp = get_settings().model_copy(
            update={
                "DATABASE_URL": pg_url,
                "RESEARCH_WORKFLOW_MODE": "agentic",
                "AGENTIC_CHECKPOINT_ENABLED": True,
                "AGENTIC_CHECKPOINT_POOL_MIN_SIZE": 1,
                "AGENTIC_CHECKPOINT_POOL_MAX_SIZE": 4,
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": 5.0,
                "WORKER_LEASE_TTL_SECONDS": 30.0,
                "AGENTIC_MAX_REFINEMENT_ITERATIONS": 0,
            }
        )
        monkeypatch.setattr("app.workers.retrieval_job.SessionLocal", pg_factory)
        monkeypatch.setattr("app.workers.retrieval_job.session_scope", scope_fn)
        monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: settings_cp)
        monkeypatch.setattr("app.config.get_settings", lambda: settings_cp)
        return settings_cp

    def test_crash_before_first_checkpoint_and_after_plan_checkpoint(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Crash before ANY checkpoint exists (e.g. failure inside initialize_checkpointer /
        # retrieval startup before graph step 0) -> Attempt 2 starts fresh cleanly.
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv0, exe0 = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv0_id, exec0_id = inv0.id, exe0.id
        t0 = derive_thread_id(exec0_id, investigation_id=inv0_id)

        with pg_factory() as db:
            inv1, exe1 = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv1_id, exec1_id = inv1.id, exe1.id
        t1 = derive_thread_id(exec1_id, investigation_id=inv1_id)

        p0 = _paper("Pre-Checkpoint Paper", f"pre-{uuid.uuid4().hex[:6]}")
        p1 = _paper("Post-Plan Paper", f"plan-{uuid.uuid4().hex[:6]}")

        async def _run() -> None:
            # --- Scenario A: Crash before first checkpoint ---
            mgr = await initialize_checkpointer(settings_cp)
            assert mgr is not None
            try:
                orig_create = mgr.create_execution_saver

                def _fail_first_saver(*_a, **_kw):
                    raise _SimulatedCrashError("Crash before first checkpoint")

                monkeypatch.setattr(mgr, "create_execution_saver", _fail_first_saver)
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(providers=[]),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _RecordingLLM({}),
                )
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "pre-1"}, exec0_id, inv0_id, "pre query", 5
                    )
                cnt = self._pg_query_one(
                    pg_url, "SELECT COUNT(*) AS cnt FROM checkpoints WHERE thread_id = %s", (t0,)
                )
                assert cnt is not None and cnt["cnt"] == 0

                monkeypatch.setattr(mgr, "create_execution_saver", orig_create)
                _expire_and_clear_retry(pg_factory, exec0_id)

                llm0 = _RecordingLLM(_standard_responses("pre query"))
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"pre query": [p0]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm0,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "pre-2"}, exec0_id, inv0_id, "pre query", 5
                )
                assert llm0.calls == [
                    "_RawPlanPayload",
                    "_RawSufficiencyPayload",
                    "_RawSynthesisPayload",
                ]

                # --- Scenario B: Crash after planning checkpoint (inside discover_literature) ---
                class _FailingRetrieval(RetrievalService):
                    async def retrieve_with_metrics(self, query: str, limit: int = 10):
                        raise _SimulatedCrashError("Crash after plan checkpoint")

                llm_crash_plan = _RecordingLLM({"_RawPlanPayload": _plan_payload("plan query")})
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: _FailingRetrieval(providers=[]),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_crash_plan,
                )
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "plan-1"}, exec1_id, inv1_id, "plan query", 5
                    )
                assert llm_crash_plan.calls == ["_RawPlanPayload"]

                _expire_and_clear_retry(pg_factory, exec1_id)

                llm_resume = _RecordingLLM(
                    {
                        "_RawSufficiencyPayload": _suff_payload("sufficient"),
                        "_RawSynthesisPayload": _synthesis_payload_for_first_paper,
                    }
                )
                fake_ret = _FakeRetrievalProvider({"plan query": [p1]})
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(providers=[fake_ret]),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_resume,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "plan-2"}, exec1_id, inv1_id, "plan query", 5
                )
                # Planning was NOT re-executed; resumed cleanly from discover_literature.
                assert llm_resume.calls == ["_RawSufficiencyPayload", "_RawSynthesisPayload"]
                assert fake_ret.queries_seen == ["plan query"]
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run())
            with pg_factory() as db:
                r0 = ExecutionService(db).get_execution(exec0_id)
                r1 = ExecutionService(db).get_execution(exec1_id)
                assert r0 is not None and r0.status == ExecutionStatus.COMPLETED
                assert (
                    r0.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.START_FRESH.value
                )
                assert r1 is not None and r1.status == ExecutionStatus.COMPLETED
                assert (
                    r1.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.RESUME_INCOMPLETE.value
                )
                assert r1.ownership_version == 3
                assert len(ArtifactService(db).list_artifacts(inv1_id)) == 6
        finally:
            self._delete_thread_rows(pg_url, t0)
            self._delete_thread_rows(pg_url, t1)

    def test_crash_after_discovery_and_replay_safe_paper_persistence(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv_a, exe_a = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_b, exe_b = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_a_id, exec_a_id = inv_a.id, exe_a.id
            inv_b_id, exec_b_id = inv_b.id, exe_b.id
        ta = derive_thread_id(exec_a_id, investigation_id=inv_a_id)
        tb = derive_thread_id(exec_b_id, investigation_id=inv_b_id)

        suf_a = uuid.uuid4().hex[:6]
        suf_b = uuid.uuid4().hex[:6]
        pa = _paper(f"Discovery Checkpoint Paper {suf_a}", f"disc-a-{suf_a}")
        pb = _paper(f"Replay Safe Paper {suf_b}", f"disc-b-{suf_b}")

        async def _run() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                # --- Scenario A: Crash AFTER discover_literature checkpoint committed (inside sufficiency) ---
                ret_a1 = _FakeRetrievalProvider({"discover alpha": [pa]})
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(providers=[ret_a1]),
                )
                llm_a1 = _RecordingLLM(
                    {"_RawPlanPayload": _plan_payload("discover alpha")},
                    fail_on="_RawSufficiencyPayload",
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_a1,
                )
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "da-1"}, exec_a_id, inv_a_id, "discover alpha", 5
                    )
                assert ret_a1.queries_seen == ["discover alpha"]

                _expire_and_clear_retry(pg_factory, exec_a_id)
                ret_a2 = _FakeRetrievalProvider({"discover alpha": [pa]})
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(providers=[ret_a2]),
                )
                llm_a2 = _RecordingLLM(
                    {
                        "_RawSufficiencyPayload": _suff_payload("sufficient"),
                        "_RawSynthesisPayload": _synthesis_payload_for_first_paper,
                    }
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_a2,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "da-2"}, exec_a_id, inv_a_id, "discover alpha", 5
                )
                # Neither planning nor discovery ran again on resume.
                assert llm_a2.calls == ["_RawSufficiencyPayload", "_RawSynthesisPayload"]
                assert ret_a2.queries_seen == []

                # --- Scenario B: Crash AFTER PaperService committed DB papers, BEFORE discover_literature
                # checkpoint committed -> Worker 2 replays discover_literature idempotently! ---
                from app.modules.research.workflow import nodes as workflow_nodes

                orig_match = workflow_nodes._match_validation_entry
                crashed_once = {"flag": False}

                def _crash_after_paper_commit(*args, **kwargs):
                    if not crashed_once["flag"]:
                        crashed_once["flag"] = True
                        raise _SimulatedCrashError("Crash right after PaperService DB commit")
                    return orig_match(*args, **kwargs)

                monkeypatch.setattr(
                    workflow_nodes, "_match_validation_entry", _crash_after_paper_commit
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"replay beta": [pb]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _RecordingLLM(
                        {"_RawPlanPayload": _plan_payload("replay beta")}
                    ),
                )
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "db-1"}, exec_b_id, inv_b_id, "replay beta", 5
                    )

                with pg_factory() as mid_db:
                    # Papers already committed in DB before crash!
                    assert (
                        mid_db.query(InvestigationPaper)
                        .filter(InvestigationPaper.investigation_id == inv_b_id)
                        .count()
                        == 1
                    )

                _expire_and_clear_retry(pg_factory, exec_b_id)
                llm_b2 = _RecordingLLM(
                    {
                        "_RawSufficiencyPayload": _suff_payload("sufficient"),
                        "_RawSynthesisPayload": _synthesis_payload_for_first_paper,
                    }
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_b2,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "db-2"}, exec_b_id, inv_b_id, "replay beta", 5
                )
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run())
            with pg_factory() as db:
                inv_links = (
                    db.query(InvestigationPaper)
                    .filter(InvestigationPaper.investigation_id == inv_b_id)
                    .all()
                )
                assert len(inv_links) == 1
                sources = (
                    db.query(PaperSource)
                    .filter(PaperSource.paper_id == inv_links[0].paper_id)
                    .all()
                )
                assert len(sources) == 1
                assert (
                    ExecutionService(db).get_execution(exec_a_id).status
                    == ExecutionStatus.COMPLETED
                )
                assert (
                    ExecutionService(db).get_execution(exec_b_id).status
                    == ExecutionStatus.COMPLETED
                )
        finally:
            self._delete_thread_rows(pg_url, ta)
            self._delete_thread_rows(pg_url, tb)

    def test_crash_after_synthesis_after_artifacts_and_after_graph_completion(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv_s, exe_s = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_a, exe_a = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_c, exe_c = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_s_id, exec_s_id = inv_s.id, exe_s.id
            inv_a_id, exec_a_id = inv_a.id, exe_a.id
            inv_c_id, exec_c_id = inv_c.id, exe_c.id

        ts = derive_thread_id(exec_s_id, investigation_id=inv_s_id)
        ta = derive_thread_id(exec_a_id, investigation_id=inv_a_id)
        tc = derive_thread_id(exec_c_id, investigation_id=inv_c_id)

        ps = _paper("Synth Crash Paper", f"syn-{uuid.uuid4().hex[:6]}")
        pa = _paper("Artifact Crash Paper", f"art-{uuid.uuid4().hex[:6]}")
        pc = _paper("Completed Graph Crash Paper", f"cmp-{uuid.uuid4().hex[:6]}")

        async def _run() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                # --- A. Crash AFTER synthesize_research checkpoint committed (before persist_artifacts) ---
                from app.modules.research.validation.citation_verifier import CitationVerifier

                orig_verify = CitationVerifier.verify_synthesis
                crashed_val = {"flag": False}

                def _crash_validate(self_v, **kwargs):
                    if not crashed_val["flag"]:
                        crashed_val["flag"] = True
                        raise _SimulatedCrashError("Crash after synthesis checkpoint")
                    return orig_verify(self_v, **kwargs)

                monkeypatch.setattr(CitationVerifier, "verify_synthesis", _crash_validate)
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"synth q": [ps]})]
                    ),
                )
                llm_s1 = _RecordingLLM(_standard_responses("synth q"))
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_s1,
                )
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "s-1"}, exec_s_id, inv_s_id, "synth q", 5
                    )
                assert llm_s1.calls == [
                    "_RawPlanPayload",
                    "_RawSufficiencyPayload",
                    "_RawSynthesisPayload",
                ]

                _expire_and_clear_retry(pg_factory, exec_s_id)
                llm_s2 = _RecordingLLM({})
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_s2,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "s-2"}, exec_s_id, inv_s_id, "synth q", 5
                )
                # Zero LLM calls on resume! Only validate_citations + persist_artifacts executed.
                assert llm_s2.calls == []

                # --- B. Crash AFTER artifact persistence in DB, BEFORE persist_artifacts checkpoint ---
                from app.workers import retrieval_job as rj_mod

                orig_finalize = rj_mod._finalize_execution
                crashed_fin = {"flag": False}

                def _crash_before_finalize(session, execution_id, investigation_id, status, **kw):
                    if execution_id == exec_a_id and not crashed_fin["flag"]:
                        crashed_fin["flag"] = True
                        raise _SimulatedCrashError("Crash after artifacts before finalization")
                    return orig_finalize(session, execution_id, investigation_id, status, **kw)

                monkeypatch.setattr(rj_mod, "_finalize_execution", _crash_before_finalize)
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"art q": [pa]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _RecordingLLM(_standard_responses("art q")),
                )
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "a-1"}, exec_a_id, inv_a_id, "art q", 5
                    )

                with pg_factory() as db:
                    pre_arts = ArtifactService(db).list_artifacts(inv_a_id)
                    assert len(pre_arts) == 6
                    pre_ids = {a.id for a in pre_arts}

                _expire_and_clear_retry(pg_factory, exec_a_id)
                llm_a2 = _RecordingLLM({})
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_a2,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "a-2"}, exec_a_id, inv_a_id, "art q", 5
                )
                assert llm_a2.calls == []
                with pg_factory() as db:
                    post_arts = ArtifactService(db).list_artifacts(inv_a_id)
                    assert len(post_arts) == 6
                    assert {a.id for a in post_arts} == pre_ids
                    assert all(a.version == 1 for a in post_arts)

                # --- C. Crash AFTER graph completion (checkpoint next=(), before _finalize_execution) ---
                crashed_comp = {"flag": False}

                def _crash_after_complete(session, execution_id, investigation_id, status, **kw):
                    if execution_id == exec_c_id and not crashed_comp["flag"]:
                        crashed_comp["flag"] = True
                        raise _SimulatedCrashError("Crash after graph completion")
                    return orig_finalize(session, execution_id, investigation_id, status, **kw)

                monkeypatch.setattr(rj_mod, "_finalize_execution", _crash_after_complete)
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"complete q": [pc]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _RecordingLLM(_standard_responses("complete q")),
                )
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "c-1"}, exec_c_id, inv_c_id, "complete q", 5
                    )

                _expire_and_clear_retry(pg_factory, exec_c_id)
                llm_c2 = _RecordingLLM({})
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_c2,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "c-2"}, exec_c_id, inv_c_id, "complete q", 5
                )
                assert llm_c2.calls == []
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run())
            with pg_factory() as db:
                rs = ExecutionService(db).get_execution(exec_s_id)
                ra = ExecutionService(db).get_execution(exec_a_id)
                rc = ExecutionService(db).get_execution(exec_c_id)
                assert rs is not None and rs.status == ExecutionStatus.COMPLETED
                assert ra is not None and ra.status == ExecutionStatus.COMPLETED
                assert rc is not None and rc.status == ExecutionStatus.COMPLETED
                assert (
                    rs.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.RESUME_INCOMPLETE.value
                )
                assert (
                    ra.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.RECONCILE_COMPLETED.value
                )
                assert (
                    rc.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.RECONCILE_COMPLETED.value
                )
                final_reports = [
                    a
                    for a in ArtifactService(db).list_artifacts(inv_s_id)
                    if a.artifact_type == ArtifactType.FINAL_REPORT
                ]
                assert len(final_reports) == 1
                assert final_reports[0].status == ArtifactStatus.READY
        finally:
            self._delete_thread_rows(pg_url, ts)
            self._delete_thread_rows(pg_url, ta)
            self._delete_thread_rows(pg_url, tc)

    def test_recovery_cron_reclaim_stale_worker_duplicate_delivery_and_cancellation(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv1, exe1 = _seed(
                db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "reclaim q", "paper_limit": 5},
            )
            inv2, exe2 = _seed(
                db,
                exec_status=ExecutionStatus.PENDING,
                metadata={"query": "cancel recovery q", "paper_limit": 5},
            )
            inv1_id, exec1_id = inv1.id, exe1.id
            inv2_id, exec2_id = inv2.id, exe2.id

        t1 = derive_thread_id(exec1_id, investigation_id=inv1_id)
        t2 = derive_thread_id(exec2_id, investigation_id=inv2_id)
        p1 = _paper("Reclaim Recovery Paper", f"rec-{uuid.uuid4().hex[:6]}")
        p2 = _paper("Cancel Recovery Paper", f"can-{uuid.uuid4().hex[:6]}")

        requeued: list[tuple[str, str, str, int]] = []
        dup_claim_results: list[Any] = []

        async def _fake_enqueue(eid: str, iid: str, q: str, limit: int) -> str:
            requeued.append((eid, iid, q, limit))
            return "recovered-job-1"

        async def _run() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                # 1. Worker 1 completes plan_research & discover_literature, then stalls inside sufficiency.
                entered_w1 = asyncio.Event()
                release_w1 = asyncio.Event()

                async def _stall_w1(_u: str) -> None:
                    entered_w1.set()
                    await asyncio.wait_for(release_w1.wait(), timeout=10.0)

                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"reclaim q": [p1]})]
                    ),
                )
                w1_llm = _RecordingLLM(
                    {
                        "_RawPlanPayload": _plan_payload("reclaim q"),
                        "_RawSufficiencyPayload": _suff_payload("sufficient"),
                        "_RawSynthesisPayload": _synthesis_payload_for_first_paper,
                    },
                    on_model_hook={"_RawSufficiencyPayload": _stall_w1},
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: w1_llm,
                )

                # Launch Worker 1 on the shared asyncio loop so pool & barriers stay on one loop.
                w1_task = asyncio.create_task(
                    retrieval_job({"job_try": 1, "job_id": "w1"}, exec1_id, inv1_id, "reclaim q", 5)
                )
                await asyncio.wait_for(entered_w1.wait(), timeout=5.0)

                # Duplicate delivery while Worker 1 holds active lease must exit cleanly.
                with pg_factory() as dup_db:
                    dup_claim_results.append(
                        ExecutionService(dup_db).claim_execution(
                            exec1_id, owner_token="dup-delivery", lease_ttl_seconds=30.0
                        )
                    )
                assert dup_claim_results == [None]

                # Expire Worker 1's lease and invoke ExecutionRecoveryService sweep.
                with pg_factory() as exp_db:
                    exp_db.execute(
                        text("UPDATE executions SET lease_expires_at = :past WHERE id = :id"),
                        {"past": datetime.now(UTC) - timedelta(seconds=30), "id": exec1_id},
                    )
                    exp_db.commit()

                with pg_factory() as rec_db:
                    report = await ExecutionRecoveryService(rec_db).recover_stale_executions(
                        enqueue_fn=_fake_enqueue
                    )
                assert report.requeued >= 1
                assert (str(exec1_id), str(inv1_id), "reclaim q", 5) in requeued

                # Worker 2 claims recovered execution and finishes via resumed checkpoint.
                w2_llm = _RecordingLLM(
                    {
                        "_RawSufficiencyPayload": _suff_payload("sufficient"),
                        "_RawSynthesisPayload": _synthesis_payload_for_first_paper,
                    }
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: w2_llm,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "w2"}, exec1_id, inv1_id, "reclaim q", 5
                )
                assert w2_llm.calls == ["_RawSufficiencyPayload", "_RawSynthesisPayload"]

                # Release old stalled Worker 1 -> it must be fenced out cleanly without mutating state.
                release_w1.set()
                await asyncio.wait_for(w1_task, timeout=10.0)

                # 2. Cancellation during recovery prevents resumption cleanly.
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"cancel recovery q": [p2]})]
                    ),
                )
                cancel_llm = _RecordingLLM(
                    {"_RawPlanPayload": _plan_payload("cancel recovery q")},
                    fail_on="_RawSufficiencyPayload",
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: cancel_llm,
                )
                with pytest.raises(Exception):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "c1"},
                        exec2_id,
                        inv2_id,
                        "cancel recovery q",
                        5,
                    )

                with pg_factory() as cancel_db:
                    cancel_db.execute(
                        text("UPDATE executions SET status = 'CANCELLED' WHERE id = :id"),
                        {"id": exec2_id},
                    )
                    cancel_db.commit()

                # Recovery attempt against cancelled execution must not run or overwrite CANCELLED.
                await retrieval_job(
                    {"job_try": 1, "job_id": "c2"},
                    exec2_id,
                    inv2_id,
                    "cancel recovery q",
                    5,
                )
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run())
            with pg_factory() as verify_db:
                r1 = ExecutionService(verify_db).get_execution(exec1_id)
                r2 = ExecutionService(verify_db).get_execution(exec2_id)
                assert r1 is not None
                assert r1.status == ExecutionStatus.COMPLETED
                assert r1.ownership_version == 3
                assert r1.attempt_number == 2
                assert len(ArtifactService(verify_db).list_artifacts(inv1_id)) == 6
                assert r2 is not None and r2.status == ExecutionStatus.CANCELLED
                assert ArtifactService(verify_db).list_artifacts(inv2_id) == []
        finally:
            self._delete_thread_rows(pg_url, t1)
            self._delete_thread_rows(pg_url, t2)

    def test_corrupt_incompatible_and_cross_investigation_checkpoints_fail_explicitly(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)

        async def _seed_and_tamper(tamper_kind: str) -> tuple[uuid.UUID, uuid.UUID, str]:
            with pg_factory() as db:
                inv, exe = _seed(db, exec_status=ExecutionStatus.PENDING)
                inv_id, exec_id = inv.id, exe.id
            thread_id = derive_thread_id(exec_id, investigation_id=inv_id)

            p = _paper(f"Tamper {tamper_kind}", f"tmp-{tamper_kind}-{uuid.uuid4().hex[:5]}")
            monkeypatch.setattr(
                "app.workers.retrieval_job.RetrievalService",
                lambda *_a, **_kw: RetrievalService(
                    providers=[_FakeRetrievalProvider({f"tamper {tamper_kind}": [p]})]
                ),
            )
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM(
                    {"_RawPlanPayload": _plan_payload(f"tamper {tamper_kind}")},
                    fail_on="_RawSufficiencyPayload",
                ),
            )
            with pytest.raises(Exception):
                await retrieval_job(
                    {"job_try": 1, "job_id": f"t-{tamper_kind}"},
                    exec_id,
                    inv_id,
                    f"tamper {tamper_kind}",
                    5,
                )

            if tamper_kind == "incompatible":
                self._pg_exec(
                    pg_url,
                    "UPDATE checkpoints SET metadata = jsonb_set(metadata, '{graph_version}', '\"research_v999.0\"') "
                    "WHERE thread_id = %s",
                    (thread_id,),
                )
            elif tamper_kind == "identity":
                fake_inv = str(uuid.uuid4())
                self._pg_exec(
                    pg_url,
                    "UPDATE checkpoints SET metadata = jsonb_set(metadata, '{investigation_id}', %s::jsonb) "
                    "WHERE thread_id = %s",
                    (json.dumps(fake_inv), thread_id),
                )
            elif tamper_kind == "malformed":
                # Corrupt channel_values / research_question type in latest checkpoint.
                self._pg_exec(
                    pg_url,
                    "UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{v}', '-1') "
                    "WHERE thread_id = %s",
                    (thread_id,),
                )

            _expire_and_clear_retry(pg_factory, exec_id)

            # Recovery attempt MUST fail loudly without silently falling back to fresh LLM calls.
            no_calls_llm = _RecordingLLM({})
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: no_calls_llm,
            )
            await retrieval_job(
                {"job_try": 1, "job_id": f"rec-{tamper_kind}"},
                exec_id,
                inv_id,
                f"tamper {tamper_kind}",
                5,
            )
            assert no_calls_llm.calls == []
            return inv_id, exec_id, thread_id

        threads: list[str] = []

        async def _run_all() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                inv_inc, exec_inc, t_inc = await _seed_and_tamper("incompatible")
                threads.append(t_inc)
                inv_idn, exec_idn, t_idn = await _seed_and_tamper("identity")
                threads.append(t_idn)
                inv_mal, exec_mal, t_mal = await _seed_and_tamper("malformed")
                threads.append(t_mal)

                with pg_factory() as db:
                    r_inc = ExecutionService(db).get_execution(exec_inc)
                    r_idn = ExecutionService(db).get_execution(exec_idn)
                    r_mal = ExecutionService(db).get_execution(exec_mal)
                    assert r_inc is not None and r_inc.status == ExecutionStatus.FAILED
                    assert (
                        r_inc.failure_reason == CheckpointFailureReason.INCOMPATIBLE_VERSION.value
                    )
                    assert r_idn is not None and r_idn.status == ExecutionStatus.FAILED
                    assert r_idn.failure_reason == CheckpointFailureReason.IDENTITY_MISMATCH.value
                    assert r_mal is not None and r_mal.status == ExecutionStatus.FAILED
                    assert r_mal.failure_reason == CheckpointFailureReason.MALFORMED.value
                    for inv_x in (inv_inc, inv_idn, inv_mal):
                        assert (
                            ArtifactService(db).list_artifacts(inv_x)
                            if False
                            else not any(
                                a.artifact_type == ArtifactType.FINAL_REPORT
                                for a in ArtifactService(db).list_artifacts(inv_x)
                            )
                        )
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run_all())
        finally:
            for t in threads:
                self._delete_thread_rows(pg_url, t)

    def test_same_investigation_isolated_threads_legacy_compat_and_log_redaction(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv, exec1 = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec1_id = inv.id, exec1.id
        t1 = derive_thread_id(exec1_id, investigation_id=inv_id)
        t2_holder: list[str] = []

        p = _paper("Multi Exec Paper", f"mexec-{uuid.uuid4().hex[:6]}")
        secret_query_marker = "CONFIDENTIAL_SECRET_QUERY_9911"

        async def _run() -> uuid.UUID:
            await initialize_checkpointer(settings_cp)
            try:
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({secret_query_marker: [p]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _RecordingLLM(_standard_responses(secret_query_marker)),
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "e1"}, exec1_id, inv_id, secret_query_marker, 5
                )

                # Create second independent execution on the SAME investigation.
                with pg_factory() as db:
                    exec2 = Execution(
                        id=uuid.uuid4(),
                        investigation_id=inv_id,
                        status=ExecutionStatus.PENDING,
                        trigger="manual",
                        _metadata={"query": "second independent execution", "paper_limit": 5},
                    )
                    db.add(exec2)
                    db.commit()
                    exec2_id = exec2.id
                t2_holder.append(derive_thread_id(exec2_id, investigation_id=inv_id))

                llm2 = _RecordingLLM(_standard_responses("second independent execution"))
                monkeypatch.setattr(
                    "app.workers.retrieval_job.RetrievalService",
                    lambda *_a, **_kw: RetrievalService(
                        providers=[_FakeRetrievalProvider({"second independent execution": [p]})]
                    ),
                )
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm2,
                )
                await retrieval_job(
                    {"job_try": 1, "job_id": "e2"},
                    exec2_id,
                    inv_id,
                    "second independent execution",
                    5,
                )
                # Second execution ran from START (version=2 artifacts), never touching exec1's thread.
                assert llm2.calls == [
                    "_RawPlanPayload",
                    "_RawSufficiencyPayload",
                    "_RawSynthesisPayload",
                ]
                return exec2_id
            finally:
                await close_checkpointer()

        try:
            exec2_id = asyncio.run(_run())
            captured = capsys.readouterr().out
            # Recovery and worker-lifecycle logs must never expose owner_token or private query text.
            recovery_lines = [
                line
                for line in captured.splitlines()
                if any(
                    evt in line
                    for evt in (
                        "retrieval_job_started",
                        "agentic_checkpoint_recovery_evaluated",
                        "agentic_workflow_started",
                        "agentic_workflow_finished",
                        "checkpoint_recovery_failed",
                    )
                )
            ]
            assert recovery_lines
            assert all(secret_query_marker not in line for line in recovery_lines)
            assert all("owner_token=" not in line for line in recovery_lines)
            assert "agentic_checkpoint_recovery_evaluated" in captured

            with pg_factory() as db:
                r1 = ExecutionService(db).get_execution(exec1_id)
                r2 = ExecutionService(db).get_execution(exec2_id)
                assert r1 is not None and r1.status == ExecutionStatus.COMPLETED
                assert r2 is not None and r2.status == ExecutionStatus.COMPLETED
                assert (
                    r2.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.START_FRESH.value
                )
                reports = [
                    a
                    for a in ArtifactService(db).list_artifacts(inv_id)
                    if a.artifact_type == ArtifactType.FINAL_REPORT
                ]
                assert {a.version for a in reports} == {1, 2}

            # Legacy mode with checkpointing off ignores checkpoint subsystem cleanly.
            with pg_factory() as db:
                inv_leg, exec_leg = _seed(db, exec_status=ExecutionStatus.PENDING)
                inv_leg_id, exec_leg_id = inv_leg.id, exec_leg.id
            legacy_settings = get_settings().model_copy(
                update={
                    "DATABASE_URL": pg_url,
                    "RESEARCH_WORKFLOW_MODE": "legacy",
                    "AGENTIC_CHECKPOINT_ENABLED": False,
                }
            )
            monkeypatch.setattr("app.workers.retrieval_job.get_settings", lambda: legacy_settings)
            monkeypatch.setattr("app.config.get_settings", lambda: legacy_settings)
            monkeypatch.setattr(
                "app.workers.retrieval_job.RetrievalService",
                lambda *_a, **_kw: RetrievalService(
                    providers=[_FakeRetrievalProvider({"legacy compat": [p]})]
                ),
            )
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM({}),
            )
            # Mock legacy pipeline runner cleanly so we don't require real extraction prompts.
            from app.pipeline.context import PipelineContext
            from app.workers import retrieval_job as rj_mod

            class _FakePipeline:
                async def run(self, context: PipelineContext, guard_fn=None):
                    context.metrics["paper_count"] = 1
                    context.metrics["retrieval"] = {"total": 1}
                    return context

            monkeypatch.setattr(rj_mod.registry, "get_pipeline", lambda *_a, **_kw: _FakePipeline())
            asyncio.run(
                retrieval_job(
                    {"job_try": 1, "job_id": "leg-1"}, exec_leg_id, inv_leg_id, "legacy compat", 5
                )
            )
            with pg_factory() as db:
                rl = ExecutionService(db).get_execution(exec_leg_id)
                assert rl is not None and rl.status == ExecutionStatus.COMPLETED
                cnt = self._pg_query_one(
                    pg_url,
                    "SELECT COUNT(*) AS cnt FROM checkpoints WHERE thread_id = %s",
                    (derive_thread_id(exec_leg_id, investigation_id=inv_leg_id),),
                )
                assert cnt is not None and cnt["cnt"] == 0
        finally:
            self._delete_thread_rows(pg_url, t1)
            for t in t2_holder:
                self._delete_thread_rows(pg_url, t)

    def test_transient_checkpoint_store_errors_retry_without_corrupting_or_restarting(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv, execution = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, execution.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)
        query = "transient store outage audit"
        p = _paper("Store Outage Paper", "store-outage-1")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({query: [p]})]),
        )

        # 1. Crash after plan_research commits checkpoint.
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _RecordingLLM(
                _standard_responses(query), fail_on="_RawSufficiencyPayload"
            ),
        )

        async def _run_initial() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                with pytest.raises(Retry):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "tso-1"}, exec_id, inv_id, query, 5
                    )
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_run_initial())
            _expire_and_clear_retry(pg_factory, exec_id)

            # 2. Inject psycopg.OperationalError during aget_tuple -> must raise Retry (not FAILED/START_FRESH).
            orig_aget_tuple = FencedPostgresCheckpointSaver.aget_tuple

            async def _failing_aget_tuple_op(self_saver, config):
                raise psycopg.OperationalError("simulated transient PG disconnect")

            monkeypatch.setattr(FencedPostgresCheckpointSaver, "aget_tuple", _failing_aget_tuple_op)
            llm_should_not_run = _RecordingLLM(_standard_responses(query))
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: llm_should_not_run,
            )

            async def _run_transient_op() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    with pytest.raises(Retry):
                        await retrieval_job(
                            {"job_try": 1, "job_id": "tso-2"}, exec_id, inv_id, query, 5
                        )
                finally:
                    await close_checkpointer()

            asyncio.run(_run_transient_op())
            assert llm_should_not_run.calls == []
            with pg_factory() as db:
                row = ExecutionService(db).get_execution(exec_id)
                assert row is not None
                assert row.status == ExecutionStatus.RUNNING
                assert row.failure_reason is None
            _expire_and_clear_retry(pg_factory, exec_id)

            # 3. Restore aget_tuple, inject PoolTimeout in aget_state -> also retries cleanly.
            monkeypatch.setattr(FencedPostgresCheckpointSaver, "aget_tuple", orig_aget_tuple)
            from langgraph.pregel import Pregel

            async def _failing_aget_state_pool(self_pregel, config, **kw):
                raise psycopg_pool.PoolTimeout("simulated transient pool exhaustion")

            orig_aget_state = Pregel.aget_state
            monkeypatch.setattr(Pregel, "aget_state", _failing_aget_state_pool)

            async def _run_transient_pool() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    with pytest.raises(Retry):
                        await retrieval_job(
                            {"job_try": 2, "job_id": "tso-3"}, exec_id, inv_id, query, 5
                        )
                finally:
                    await close_checkpointer()

            asyncio.run(_run_transient_pool())
            assert llm_should_not_run.calls == []
            with pg_factory() as db:
                row = ExecutionService(db).get_execution(exec_id)
                assert row is not None and row.status == ExecutionStatus.RUNNING
            _expire_and_clear_retry(pg_factory, exec_id)

            # 4. Restore store health -> resumes from discover_literature result without re-planning.
            monkeypatch.setattr(Pregel, "aget_state", orig_aget_state)
            llm_resume = _RecordingLLM(_standard_responses(query))
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: llm_resume,
            )

            async def _run_resume() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await retrieval_job(
                        {"job_try": 3, "job_id": "tso-4"}, exec_id, inv_id, query, 5
                    )
                finally:
                    await close_checkpointer()

            asyncio.run(_run_resume())
            assert llm_resume.calls == ["_RawSufficiencyPayload", "_RawSynthesisPayload"]
            with pg_factory() as db:
                row = ExecutionService(db).get_execution(exec_id)
                assert row is not None and row.status == ExecutionStatus.COMPLETED
                assert (
                    row.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.RESUME_INCOMPLETE.value
                )
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_semantic_invariants_and_missing_state_fields_fail_as_corrupted(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        query = "semantic corruption check"
        p = _paper("Semantic Audit Paper", "sem-1")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({query: [p]})]),
        )

        threads: list[str] = []
        try:
            cases: list[tuple[str, str]] = [
                ("missing_key", "plan"),
                ("bad_bool_int", "refinement_iteration"),
                ("outcome_contradiction", "succeeded_without_synthesis"),
            ]
            exec_ids: list[tuple[uuid.UUID, str]] = []
            for label, _ in cases:
                with pg_factory() as db:
                    inv, execution = _seed(db, exec_status=ExecutionStatus.PENDING)
                    eid, iid = execution.id, inv.id
                threads.append(derive_thread_id(eid, investigation_id=iid))
                exec_ids.append((eid, label))

                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: _RecordingLLM(
                        _standard_responses(query), fail_on="_RawSufficiencyPayload"
                    ),
                )

                async def _seed_ckpt(e_id=eid, i_id=iid, lbl=label) -> None:
                    await initialize_checkpointer(settings_cp)
                    try:
                        with pytest.raises(Retry):
                            await retrieval_job(
                                {"job_try": 1, "job_id": f"sem-{lbl}"}, e_id, i_id, query, 5
                            )
                    finally:
                        await close_checkpointer()

                asyncio.run(_seed_ckpt())
                _expire_and_clear_retry(pg_factory, eid)

                t_id = derive_thread_id(eid, investigation_id=iid)
                if label == "missing_key":
                    self._pg_exec(
                        pg_url,
                        "UPDATE checkpoints SET checkpoint = jsonb_set("
                        "  checkpoint, '{channel_values}', (checkpoint->'channel_values') - 'plan'"
                        ") WHERE thread_id = %s",
                        (t_id,),
                    )
                    self._pg_exec(
                        pg_url,
                        "DELETE FROM checkpoint_blobs WHERE thread_id = %s AND channel = 'plan'",
                        (t_id,),
                    )
                elif label == "bad_bool_int":
                    self._pg_exec(
                        pg_url,
                        "UPDATE checkpoints SET checkpoint = jsonb_set("
                        "  checkpoint, '{channel_values,refinement_iteration}', 'true'::jsonb"
                        ") WHERE thread_id = %s",
                        (t_id,),
                    )
                elif label == "outcome_contradiction":
                    # Completed checkpoint claiming succeeded while synthesis is NULL and no citation_verification
                    self._pg_exec(
                        pg_url,
                        "UPDATE checkpoints SET checkpoint = jsonb_set("
                        "  checkpoint, '{channel_values,terminal_outcome}', '\"succeeded\"'::jsonb"
                        ") WHERE thread_id = %s",
                        (t_id,),
                    )

            for eid, _lbl in exec_ids:
                with pg_factory() as db:
                    row = ExecutionService(db).get_execution(eid)
                    assert row is not None
                    iid = row.investigation_id

                llm_none = _RecordingLLM({})
                monkeypatch.setattr(
                    "app.workers.retrieval_job.ProviderFactory.create",
                    lambda *_a, **_kw: llm_none,
                )

                async def _recover_tampered(e_id=eid, i_id=iid) -> None:
                    await initialize_checkpointer(settings_cp)
                    try:
                        await retrieval_job(
                            {"job_try": 1, "job_id": f"sem-rec-{e_id}"}, e_id, i_id, query, 5
                        )
                    finally:
                        await close_checkpointer()

                asyncio.run(_recover_tampered())
                assert llm_none.calls == []
                with pg_factory() as db:
                    failed = ExecutionService(db).get_execution(eid)
                    assert failed is not None
                    assert failed.status == ExecutionStatus.FAILED
                    assert failed.failure_reason == CheckpointFailureReason.MALFORMED.value
        finally:
            for tid in threads:
                self._delete_thread_rows(pg_url, tid)

    def test_pending_writes_recovery_after_interrupted_node_writes_in_postgresql(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv, execution = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, execution.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)
        query = "pending writes durability audit"
        p = _paper("Pending Writes Paper", "pw-1")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({query: [p]})]),
        )

        # Crash inside _RawSufficiencyPayload after discover_literature saved checkpoint.
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _RecordingLLM(
                _standard_responses(query), fail_on="_RawSufficiencyPayload"
            ),
        )

        async def _seed_and_add_pending_write() -> int:
            await initialize_checkpointer(settings_cp)
            try:
                with pytest.raises(Retry):
                    await retrieval_job({"job_try": 1, "job_id": "pw-1"}, exec_id, inv_id, query, 5)
                _expire_and_clear_retry(pg_factory, exec_id)
                with pg_factory() as db:
                    claim_pw = ExecutionService(db).claim_execution(
                        exec_id,
                        owner_token="worker-pw-writer",
                        lease_ttl_seconds=60.0,
                    )
                    assert claim_pw is not None
                    identity = build_workflow_identity(
                        investigation_id=inv_id,
                        execution_id=exec_id,
                        ownership=claim_pw,
                    )
                    saver = get_checkpoint_manager().create_execution_saver(identity=identity)
                    cfg: dict[str, Any] = {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": "",
                        }
                    }
                    latest = await saver.aget_tuple(cfg)  # type: ignore[arg-type]
                    assert latest is not None
                    # Persist an explicit pending write (simulating crash mid-superstep write flush)
                    await saver.aput_writes(
                        latest.config,
                        [("__error__", "Simulated mid-superstep node crash")],
                        task_id="evaluate_sufficiency_interrupted_task",
                    )
                    inspected = await saver.aget_tuple(cfg)  # type: ignore[arg-type]
                    assert inspected is not None
                    return len(inspected.pending_writes or ())
            finally:
                await close_checkpointer()

        try:
            pending_count = asyncio.run(_seed_and_add_pending_write())
            assert pending_count >= 1
            _expire_and_clear_retry(pg_factory, exec_id)

            llm_resume = _RecordingLLM(_standard_responses(query))
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: llm_resume,
            )

            async def _resume() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await retrieval_job({"job_try": 2, "job_id": "pw-2"}, exec_id, inv_id, query, 5)
                finally:
                    await close_checkpointer()

            asyncio.run(_resume())
            assert llm_resume.calls == ["_RawSufficiencyPayload", "_RawSynthesisPayload"]
            with pg_factory() as db:
                done = ExecutionService(db).get_execution(exec_id)
                assert done is not None and done.status == ExecutionStatus.COMPLETED
                assert (
                    done.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.RESUME_INCOMPLETE.value
                )
        finally:
            self._delete_thread_rows(pg_url, thread_id)

    def test_reconcile_completed_verifies_outcomes_and_detects_missing_artifacts(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        threads: list[str] = []

        def _crash_on_finalize(session, execution_id, investigation_id, final_status, **kwargs):
            raise _SimulatedCrashError("Crash after artifacts/checkpoint, before finalization")

        try:
            # --- Case A: INSUFFICIENT_EVIDENCE crash after completion -> RECONCILE_COMPLETED ---
            with pg_factory() as db:
                inv_ins, exec_ins = _seed(db, exec_status=ExecutionStatus.PENDING)
                inv_ins_id, exec_ins_id = inv_ins.id, exec_ins.id
            threads.append(derive_thread_id(exec_ins_id, investigation_id=inv_ins_id))
            q_ins = "insufficient reconcile query"
            p_ins = _paper("Partial Paper", "ins-rec-1")
            monkeypatch.setattr(
                "app.workers.retrieval_job.RetrievalService",
                lambda *_a, **_kw: RetrievalService(
                    providers=[_FakeRetrievalProvider({q_ins: [p_ins]})]
                ),
            )
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM(
                    {
                        "_RawPlanPayload": _plan_payload(q_ins),
                        "_RawSufficiencyPayload": _suff_payload("insufficient_and_exhausted"),
                    }
                ),
            )
            from app.workers import retrieval_job as rj_mod

            orig_finalize = rj_mod._finalize_execution
            monkeypatch.setattr(rj_mod, "_finalize_execution", _crash_on_finalize)

            async def _run_job(
                jid: str, eid: uuid.UUID, iid: uuid.UUID, q: str, expect_crash: bool
            ):
                await initialize_checkpointer(settings_cp)
                try:
                    if expect_crash:
                        with pytest.raises(Retry):
                            await retrieval_job({"job_try": 1, "job_id": jid}, eid, iid, q, 5)
                    else:
                        await retrieval_job({"job_try": 1, "job_id": jid}, eid, iid, q, 5)
                finally:
                    await close_checkpointer()

            asyncio.run(_run_job("ins-1", exec_ins_id, inv_ins_id, q_ins, True))
            _expire_and_clear_retry(pg_factory, exec_ins_id)

            monkeypatch.setattr(rj_mod, "_finalize_execution", orig_finalize)
            llm_zero = _RecordingLLM({})
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create", lambda *_a, **_kw: llm_zero
            )
            asyncio.run(_run_job("ins-2", exec_ins_id, inv_ins_id, q_ins, False))
            assert llm_zero.calls == []
            with pg_factory() as db:
                res = ExecutionService(db).get_execution(exec_ins_id)
                assert res is not None and res.status == ExecutionStatus.COMPLETED
                assert (
                    res.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.RECONCILE_COMPLETED.value
                )
                assert res.metadata.get("terminal_outcome") == "insufficient_evidence"

            # --- Case B: VALIDATION_FAILED crash after completion -> RECONCILE_COMPLETED preserves FAILED ---
            with pg_factory() as db:
                inv_val, exec_val = _seed(db, exec_status=ExecutionStatus.PENDING)
                inv_val_id, exec_val_id = inv_val.id, exec_val.id
            threads.append(derive_thread_id(exec_val_id, investigation_id=inv_val_id))
            q_val = "validation failed reconcile query"
            p_val = _paper("Hallucinated Cit Target", "val-rec-1")
            unknown_pid = str(uuid.uuid4())
            monkeypatch.setattr(
                "app.workers.retrieval_job.RetrievalService",
                lambda *_a, **_kw: RetrievalService(
                    providers=[_FakeRetrievalProvider({q_val: [p_val]})]
                ),
            )
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM(
                    {
                        "_RawPlanPayload": _plan_payload(q_val),
                        "_RawSufficiencyPayload": _suff_payload("sufficient"),
                        "_RawSynthesisPayload": _synthesis_payload_for_first_paper([unknown_pid]),
                    }
                ),
            )
            monkeypatch.setattr(rj_mod, "_finalize_execution", _crash_on_finalize)
            asyncio.run(_run_job("val-1", exec_val_id, inv_val_id, q_val, True))
            _expire_and_clear_retry(pg_factory, exec_val_id)

            monkeypatch.setattr(rj_mod, "_finalize_execution", orig_finalize)
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create", lambda *_a, **_kw: llm_zero
            )
            asyncio.run(_run_job("val-2", exec_val_id, inv_val_id, q_val, False))
            assert llm_zero.calls == []
            with pg_factory() as db:
                res_val = ExecutionService(db).get_execution(exec_val_id)
                assert res_val is not None and res_val.status == ExecutionStatus.FAILED
                assert res_val.failure_reason == "citation_validation_failed"
                assert (
                    res_val.metadata.get("recovery_decision")
                    == CheckpointRecoveryDecision.RECONCILE_COMPLETED.value
                )
                reports = [
                    a
                    for a in ArtifactService(db).list_artifacts(inv_val_id)
                    if a.artifact_type == ArtifactType.FINAL_REPORT
                ]
                assert reports == []

            # --- Case C: Deleted FINAL_REPORT detected on SUCCEEDED RECONCILE_COMPLETED ---
            with pg_factory() as db:
                inv_miss, exec_miss = _seed(db, exec_status=ExecutionStatus.PENDING)
                inv_miss_id, exec_miss_id = inv_miss.id, exec_miss.id
            threads.append(derive_thread_id(exec_miss_id, investigation_id=inv_miss_id))
            q_miss = "missing artifact detection query"
            p_miss = _paper("Valid Paper Missing Report", "miss-art-1")
            monkeypatch.setattr(
                "app.workers.retrieval_job.RetrievalService",
                lambda *_a, **_kw: RetrievalService(
                    providers=[_FakeRetrievalProvider({q_miss: [p_miss]})]
                ),
            )
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM(_standard_responses(q_miss)),
            )
            monkeypatch.setattr(rj_mod, "_finalize_execution", _crash_on_finalize)
            asyncio.run(_run_job("miss-1", exec_miss_id, inv_miss_id, q_miss, True))
            _expire_and_clear_retry(pg_factory, exec_miss_id)

            # Delete FINAL_REPORT artifact row from DB before reconciliation
            with pg_factory() as db:
                db.execute(
                    text(
                        "DELETE FROM artifacts "
                        "WHERE execution_id = :eid AND artifact_type = 'FINAL_REPORT'"
                    ),
                    {"eid": exec_miss_id},
                )
                db.commit()

            monkeypatch.setattr(rj_mod, "_finalize_execution", orig_finalize)
            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create", lambda *_a, **_kw: llm_zero
            )
            asyncio.run(_run_job("miss-2", exec_miss_id, inv_miss_id, q_miss, False))
            assert llm_zero.calls == []
            with pg_factory() as db:
                res_miss = ExecutionService(db).get_execution(exec_miss_id)
                assert res_miss is not None
                assert res_miss.status == ExecutionStatus.FAILED
                assert res_miss.failure_reason == CheckpointFailureReason.MALFORMED.value
        finally:
            for tid in threads:
                self._delete_thread_rows(pg_url, tid)

    def test_resumed_worker_losing_ownership_mid_resume_is_fenced_out(
        self, pg_url: str, pg_factory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_cp = self._configure_worker(pg_url, pg_factory, monkeypatch)
        with pg_factory() as db:
            inv, execution = _seed(db, exec_status=ExecutionStatus.PENDING)
            inv_id, exec_id = inv.id, execution.id
        thread_id = derive_thread_id(exec_id, investigation_id=inv_id)
        query = "mid resume reclaim query"
        p = _paper("Mid Resume Reclaim Paper", "mrr-1")
        monkeypatch.setattr(
            "app.workers.retrieval_job.RetrievalService",
            lambda *_a, **_kw: RetrievalService(providers=[_FakeRetrievalProvider({query: [p]})]),
        )

        # Worker 1 finishes plan & discovery, then crashes at sufficiency.
        monkeypatch.setattr(
            "app.workers.retrieval_job.ProviderFactory.create",
            lambda *_a, **_kw: _RecordingLLM(
                _standard_responses(query), fail_on="_RawSufficiencyPayload"
            ),
        )

        async def _worker1() -> None:
            await initialize_checkpointer(settings_cp)
            try:
                with pytest.raises(Retry):
                    await retrieval_job(
                        {"job_try": 1, "job_id": "mrr-1"}, exec_id, inv_id, query, 5
                    )
            finally:
                await close_checkpointer()

        try:
            asyncio.run(_worker1())
            _expire_and_clear_retry(pg_factory, exec_id)

            # Worker 2 resumes, then during _RawSynthesisPayload lease is stolen by Worker 3.
            async def _steal_during_synthesis(_prompt: str) -> None:
                await asyncio.to_thread(_expire_and_clear_retry, pg_factory, exec_id)

                def _recover_and_claim3() -> None:
                    async def _do_recover() -> None:
                        with pg_factory() as db:
                            rec = await ExecutionRecoveryService(db).recover_stale_executions(
                                now=datetime.now(UTC) + timedelta(minutes=5),
                                enqueue_fn=None,
                            )
                            assert rec.requeued >= 1
                            claim3 = ExecutionService(db).claim_execution(
                                exec_id,
                                owner_token="worker-3-thief",
                                lease_ttl_seconds=120.0,
                            )
                            assert claim3 is not None and claim3.owner_token == "worker-3-thief"

                    asyncio.run(_do_recover())

                await asyncio.to_thread(_recover_and_claim3)

            monkeypatch.setattr(
                "app.workers.retrieval_job.ProviderFactory.create",
                lambda *_a, **_kw: _RecordingLLM(
                    _standard_responses(query),
                    on_model_hook={"_RawSynthesisPayload": _steal_during_synthesis},
                ),
            )

            async def _worker2() -> None:
                await initialize_checkpointer(settings_cp)
                try:
                    await retrieval_job(
                        {"job_try": 2, "job_id": "mrr-2"}, exec_id, inv_id, query, 5
                    )
                finally:
                    await close_checkpointer()

            asyncio.run(_worker2())

            # Execution stays RUNNING under worker-3-thief; worker 2 did NOT finalize or write FINAL_REPORT.
            with pg_factory() as db:
                row = ExecutionService(db).get_execution(exec_id)
                assert row is not None
                assert row.status == ExecutionStatus.RUNNING
                assert row.owner_token == "worker-3-thief"
                reports = [
                    a
                    for a in ArtifactService(db).list_artifacts(inv_id)
                    if a.artifact_type == ArtifactType.FINAL_REPORT
                ]
                assert reports == []
        finally:
            self._delete_thread_rows(pg_url, thread_id)

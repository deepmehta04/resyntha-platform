"""Gated live infrastructure verification tests.

Skipped by default in deterministic CI runs.  Enable explicitly with::

    RUN_LIVE_INFRA_TESTS=1 pytest tests/test_live_infrastructure.py -v
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest
from pydantic import BaseModel, Field

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_INFRA_TESTS") != "1",
        reason="Gated live infrastructure tests (set RUN_LIVE_INFRA_TESTS=1 to run)",
    ),
]


class _LivePlanProbe(BaseModel):
    topic: str = Field(...)
    sub_queries: list[str] = Field(..., min_length=1)


def test_live_postgres_and_alembic_status() -> None:
    from alembic.config import Config
    from alembic.runtime.migration import MigrationContext
    from alembic.script import ScriptDirectory
    from sqlalchemy import text

    from app.database.session import engine

    with engine.connect() as conn:
        assert conn.execute(text("SELECT 1")).scalar() == 1
        ctx = MigrationContext.configure(conn)
        current_rev = ctx.get_current_revision()

    cfg = Config("alembic.ini")
    script = ScriptDirectory.from_config(cfg)
    head_rev = script.get_current_head()
    assert current_rev is not None
    assert head_rev is not None


def test_live_redis_ping() -> None:
    import redis

    from app.config import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        pytest.skip("REDIS_URL not configured")
    client = redis.from_url(settings.REDIS_URL)
    try:
        assert client.ping() is True
    finally:
        client.close()


def test_live_groq_structured_and_streaming() -> None:
    from groq import AsyncGroq

    from app.config import get_settings

    settings = get_settings()
    if not settings.GROQ_API_KEY:
        pytest.skip("GROQ_API_KEY not configured")

    async def _run() -> None:
        client = AsyncGroq(api_key=settings.GROQ_API_KEY)
        try:
            # 1. Bounded native strict json_schema output request
            # (Reasoning models like openai/gpt-oss-120b consume reasoning tokens
            # before emitting JSON, so keep max_tokens >= 512.)
            resp = await client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "Return a concise research plan JSON object.",
                    },
                    {"role": "user", "content": "Topic: graph rag"},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "live_plan_probe",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "topic": {"type": "string"},
                                "sub_queries": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": ["topic", "sub_queries"],
                            "additionalProperties": False,
                        },
                    },
                },
                temperature=0.0,
                max_tokens=1024,
                timeout=30,
            )
            content = resp.choices[0].message.content or "{}"
            parsed = _LivePlanProbe.model_validate(json.loads(content))
            assert parsed.sub_queries

            # 2. Bounded streaming request verifying usage reporting on final chunk
            stream = await client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[{"role": "user", "content": "Reply with OK"}],
                temperature=0.0,
                max_tokens=256,
                stream=True,
                timeout=30,
            )
            tokens: list[str] = []
            usage_seen = False
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    tokens.append(chunk.choices[0].delta.content)
                if getattr(chunk, "usage", None) is not None or (
                    getattr(chunk, "x_groq", None) is not None
                    and getattr(chunk.x_groq, "usage", None) is not None
                ):
                    usage_seen = True
            assert "".join(tokens).strip()
            assert usage_seen
        finally:
            await client.close()

    asyncio.run(_run())


async def _arq_probe_job(ctx: dict, value: str) -> str:
    return f"ok:{value}"


def test_live_arq_worker_roundtrip() -> None:
    import uuid

    from arq import create_pool
    from arq.worker import Worker

    from app.workers.worker import _redis_settings

    redis_settings = _redis_settings()
    if redis_settings is None:
        pytest.skip("REDIS_URL not configured")

    async def _run() -> None:
        queue_name = f"resyntha:live-probe:{uuid.uuid4().hex}"
        pool = await create_pool(redis_settings, default_queue_name=queue_name)
        worker = Worker(
            functions=[_arq_probe_job],
            redis_settings=redis_settings,
            queue_name=queue_name,
            burst=True,
            poll_delay=0.05,
            handle_signals=False,
        )
        try:
            job = await pool.enqueue_job("_arq_probe_job", "ping", _queue_name=queue_name)
            assert job is not None
            await worker.async_run()
            result = await job.result(timeout=5)
            assert result == "ok:ping"
        finally:
            await pool.delete(queue_name)
            await worker.close()
            await pool.aclose()

    asyncio.run(_run())


def test_live_retrieval_service_search() -> None:
    from app.modules.retrieval.service.service import RetrievalService

    async def _run() -> None:
        service = RetrievalService()
        try:
            papers = await service.retrieve("attention is all you need", paper_limit=2)
            assert len(papers) >= 1
            assert all(paper.title.strip() for paper in papers)
        finally:
            await service.aclose()

    asyncio.run(_run())


def test_live_arq_reclaims_abandoned_pending_with_duplicate_jobs() -> None:
    """Controlled live Redis/ARQ test: recovery enqueues abandoned PENDING and duplicate job is safely ignored."""
    import uuid
    from datetime import UTC, datetime, timedelta

    from arq import create_pool
    from arq.worker import Worker, func

    from app.modules.execution.domain.models import ExecutionStatus
    from app.modules.execution.recovery import ExecutionRecoveryService
    from app.modules.execution.service.service import ExecutionService
    from app.workers.worker import _redis_settings
    from tests.test_execution_ownership_and_recovery import _seed, _sqlite_session_factory

    redis_settings = _redis_settings()
    if redis_settings is None:
        pytest.skip("REDIS_URL not configured")

    factory = _sqlite_session_factory()
    now = datetime.now(UTC)
    with factory() as setup_db:
        inv, execution = _seed(
            setup_db,
            exec_status=ExecutionStatus.PENDING,
            metadata={"query": "live arq pending recovery", "paper_limit": 3},
        )
        execution.created_at = now - timedelta(minutes=5)
        setup_db.commit()
        inv_id = inv.id
        exec_id = execution.id

    async def _claim_and_complete(ctx: dict, eid: str, iid: str, q: str, lim: int) -> str:
        with factory() as db:
            svc = ExecutionService(db)
            claim = svc.claim_execution(
                uuid.UUID(eid),
                owner_token=f"live-arq-{ctx.get('job_id', '')}",
                lease_ttl_seconds=60.0,
            )
            if claim is None:
                return "duplicate_skipped"
            return f"claimed:v{claim.ownership_version}:a{claim.attempt_number}"

    async def _run() -> None:
        queue_name = f"resyntha:live-pending-probe:{uuid.uuid4().hex}"
        pool = await create_pool(redis_settings, default_queue_name=queue_name)

        async def _enqueue(eid: str, iid: str, q: str, lim: int) -> str:
            job = await pool.enqueue_job(
                "_claim_and_complete",
                eid,
                iid,
                q,
                lim,
                _queue_name=queue_name,
            )
            return job.job_id if job else ""

        worker = Worker(
            functions=[func(_claim_and_complete, name="_claim_and_complete")],
            redis_settings=redis_settings,
            queue_name=queue_name,
            burst=True,
            poll_delay=0.05,
            handle_signals=False,
        )
        try:
            # 1. Recovery detects abandoned PENDING row and enqueues via live Redis
            with factory() as rec_db:
                report = await ExecutionRecoveryService(rec_db).recover_stale_executions(
                    pending_timeout_seconds=120.0,
                    now=now,
                    enqueue_fn=_enqueue,
                )
                assert report.pending_requeued == 1

            # 2. Enqueue a duplicate job for the same execution_id directly into Redis
            dup_job_id = await _enqueue(str(exec_id), str(inv_id), "live arq pending recovery", 3)
            assert dup_job_id

            # 3. ARQ worker processes both jobs: strictly 1 claims, 1 skips
            await worker.async_run()
            with factory() as verify_db:
                row = ExecutionService(verify_db).get_execution(exec_id)
                assert row is not None
                assert row.status == ExecutionStatus.RUNNING
                assert row.attempt_number == 1
                assert row.ownership_version == 2
        finally:
            await pool.delete(queue_name)
            await worker.close()
            await pool.aclose()

    asyncio.run(_run())


def test_live_groq_agentic_planning_and_bounded_workflow() -> None:
    """Controlled live test: invokes ResearchPlanningAgent + bounded graph with GroqProvider."""
    from contextlib import contextmanager

    from app.config import get_settings
    from app.contracts import ExecutionContextContract, ResearchPlanInput
    from app.core.llm.groq import GroqProvider
    from app.modules.execution.domain.models import ExecutionStatus
    from app.modules.execution.service.service import ExecutionService
    from app.modules.research.agents import ResearchPlanningAgent, StructuredLLMRunner
    from app.modules.research.workflow import (
        AgenticWorkflowExecutor,
        WorkflowTerminalOutcome,
        build_default_workflow_dependencies,
    )
    from app.modules.retrieval.service.service import RetrievalService
    from tests.test_execution_ownership_and_recovery import _seed, _sqlite_session_factory

    settings = get_settings()
    if not settings.GROQ_API_KEY:
        pytest.skip("GROQ_API_KEY not configured")

    factory = _sqlite_session_factory()
    with factory() as setup_db:
        inv, exe = _seed(setup_db, exec_status=ExecutionStatus.PENDING)
        inv_id, exec_id = inv.id, exe.id
        ownership = ExecutionService(setup_db).claim_execution(
            exec_id, owner_token="live-agentic-worker", lease_ttl_seconds=120.0
        )
        assert ownership is not None

    @contextmanager
    def _scope():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    async def _run() -> None:
        provider = GroqProvider()
        runner = StructuredLLMRunner(
            provider,
            max_retries=2,
            timeout_seconds=60.0,
            max_tokens=2048,
        )
        planner = ResearchPlanningAgent(runner, max_queries=2)
        plan, _ = await planner.plan(
            ResearchPlanInput(
                context=ExecutionContextContract(
                    investigation_id=inv_id,
                    execution_id=exec_id,
                ),
                research_question="retrieval augmented generation evaluation benchmarks",
                paper_limit=2,
                max_refinements=0,
            )
        )
        assert plan.objective
        assert 1 <= len(plan.sub_queries) <= 2

        retrieval_svc = RetrievalService()
        try:
            deps = build_default_workflow_dependencies(
                llm_provider=provider,
                retrieval_service=retrieval_svc,
                session_factory=_scope,
                ownership=ownership,
            )
            executor = AgenticWorkflowExecutor(deps)
            result = await executor.run(
                investigation_id=inv_id,
                research_question="retrieval augmented generation evaluation benchmarks",
                execution_id=exec_id,
                ownership_version=ownership.ownership_version,
                owner_token=ownership.owner_token,
                attempt_number=ownership.attempt_number,
                paper_limit=2,
                max_total_papers=4,
                max_refinements=0,
            )
            assert result.terminal_outcome in (
                WorkflowTerminalOutcome.SUCCEEDED,
                WorkflowTerminalOutcome.INSUFFICIENT_EVIDENCE,
            )
            assert result.token_usage.model_calls >= 2
            assert result.token_usage.total_tokens > 0
            assert "research_plan" in result.persisted_artifact_ids
        finally:
            await retrieval_svc.aclose()

    asyncio.run(_run())

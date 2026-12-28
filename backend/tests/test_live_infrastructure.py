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

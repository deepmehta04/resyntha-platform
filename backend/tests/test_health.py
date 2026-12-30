"""Tests for health-check and runtime-diagnostics endpoints.

Uses ``TestClient`` against the full FastAPI application so that
middleware, routing, and response serialisation are exercised end
to end.  Dependencies are mocked to avoid external services.
"""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.config.settings import get_settings
from app.health.models import (
    ComponentHealth,
    HealthResponse,
    LivenessResponse,
    MetricsInfoResponse,
    ReadinessResponse,
)
from app.health.service import get_uptime, record_startup_time


@pytest.fixture
def client() -> TestClient:
    from app.main import app

    return TestClient(app, base_url="http://localhost")


@pytest.fixture
def app_version() -> str:
    return get_settings().APP_VERSION


class TestLiveness:
    def test_returns_alive(self, client: TestClient) -> None:
        resp = client.get("/api/v1/live")
        assert resp.status_code == status.HTTP_200_OK
        assert resp.json() == {"status": "alive"}

    def test_response_schema(self) -> None:
        model = LivenessResponse()
        assert model.status == "alive"


class TestHealth:
    def test_returns_healthy(self, client: TestClient, app_version: str) -> None:
        resp = client.get("/api/v1/health")
        assert resp.status_code == status.HTTP_200_OK
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["application"] == "resyntha"
        assert body["version"] == app_version
        assert body["environment"] in ("development", "testing", "production")
        assert "uptime" in body

    def test_uptime_is_non_empty_string(self) -> None:
        uptime = get_uptime()
        assert isinstance(uptime, str)
        assert len(uptime) > 0

    def test_uptime_format(self) -> None:
        record_startup_time()
        uptime = get_uptime()
        assert "s" in uptime  # should always contain seconds

    def test_response_schema(self) -> None:
        model = HealthResponse(
            application="test",
            version="1.0",
            environment="testing",
            uptime="10s",
            status="healthy",
        )
        assert model.application == "test"


class TestMetricsInfo:
    def test_returns_runtime_info(self, client: TestClient, app_version: str) -> None:
        resp = client.get("/api/v1/metrics/info")
        assert resp.status_code == status.HTTP_200_OK
        body = resp.json()
        assert body["application"] == "resyntha"
        assert body["version"] == app_version
        assert "git_commit" in body
        assert "build_time" in body
        assert "python_version" in body
        assert "environment" in body
        assert "debug" in body

    def test_response_schema(self) -> None:
        model = MetricsInfoResponse(
            application="test",
            version="1.0",
            git_commit="abc123",
            build_time="2026-01-01T00:00:00",
            python_version="3.14",
            environment="testing",
            debug=False,
        )
        assert model.git_commit == "abc123"


class TestReadiness:
    def test_ready_success(self, client: TestClient) -> None:
        with (
            patch("app.health.service._check_db", return_value=True),
            patch("app.health.service._check_schema", return_value=(True, None)),
            patch("app.health.service._check_redis", AsyncMock(return_value=True)),
            patch(
                "app.health.service.check_llm",
                AsyncMock(return_value=ComponentHealth(status="configured")),
            ),
        ):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_200_OK
        body = resp.json()
        assert body["status"] == "ready"
        components = body["components"]
        assert "database" in components
        assert "schema" in components
        assert "redis" in components
        assert "llm" in components
        assert "embedding" in components
        assert "worker" in components

    def test_ready_database_failure(self, client: TestClient) -> None:
        with patch("app.health.service._check_db", return_value=False):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        body = resp.json()
        assert body["status"] == "not_ready"
        assert body["components"]["database"]["status"] == "unhealthy"

    def test_ready_redis_failure(self, client: TestClient) -> None:
        with patch("app.health.service._check_redis", AsyncMock(return_value=False)):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        body = resp.json()
        assert body["status"] == "not_ready"
        assert body["components"]["redis"]["status"] == "unhealthy"

    def test_ready_database_exception(self, client: TestClient) -> None:
        with patch("app.health.service._check_db", side_effect=Exception("db error")):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        body = resp.json()
        assert body["components"]["database"]["status"] == "unhealthy"

    def test_ready_no_stack_trace_leak(self, client: TestClient) -> None:
        with patch("app.health.service._check_db", side_effect=Exception("internal details")):
            resp = client.get("/api/v1/ready")
        body = resp.json()
        # The reason should not contain the full traceback — just the error message
        reason = body["components"]["database"].get("reason", "")
        assert "Traceback" not in reason

    def test_response_schema(self) -> None:
        model = ReadinessResponse(
            status="ready",
            components={
                "database": ComponentHealth(status="healthy"),
                "redis": ComponentHealth(status="unhealthy", reason="timeout"),
            },
        )
        assert model.status == "ready"
        assert model.components["redis"].reason == "timeout"

    def test_llm_configured_is_considered_healthy(self, client: TestClient) -> None:
        with (
            patch("app.health.service._check_db", return_value=True),
            patch("app.health.service._check_schema", return_value=(True, None)),
            patch("app.health.service._check_redis", AsyncMock(return_value=True)),
            patch(
                "app.health.service.check_llm",
                AsyncMock(return_value=ComponentHealth(status="configured")),
            ),
        ):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_200_OK
        llm_status = resp.json()["components"]["llm"]["status"]
        assert llm_status in ("healthy", "configured")

    def test_ready_schema_mismatch_returns_503(self, client: TestClient) -> None:
        with (
            patch("app.health.service._check_db", return_value=True),
            patch(
                "app.health.service._check_schema",
                return_value=(
                    False,
                    "database schema revision mismatch (current=old, expected=head)",
                ),
            ),
            patch("app.health.service._check_redis", AsyncMock(return_value=True)),
            patch(
                "app.health.service.check_llm",
                AsyncMock(return_value=ComponentHealth(status="configured")),
            ),
        ):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        body = resp.json()
        assert body["status"] == "not_ready"
        assert body["components"]["schema"]["status"] == "unhealthy"
        assert "mismatch" in body["components"]["schema"]["reason"]

    def test_ready_probe_timeouts_return_503(self, client: TestClient) -> None:
        with (
            patch("app.health.service._check_db", side_effect=TimeoutError("timed out")),
            patch(
                "app.health.service._check_redis", AsyncMock(side_effect=TimeoutError("timed out"))
            ),
            patch(
                "app.health.service.check_llm",
                AsyncMock(return_value=ComponentHealth(status="configured")),
            ),
        ):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        body = resp.json()
        assert body["components"]["database"]["status"] == "unhealthy"
        assert "timed out" in body["components"]["database"]["reason"]
        assert body["components"]["redis"]["status"] == "unhealthy"
        assert "timed out" in body["components"]["redis"]["reason"]
        assert body["components"]["schema"]["status"] == "unhealthy"

    def test_live_and_health_unaffected_by_missing_llm_key(self, client: TestClient) -> None:
        with (
            patch("app.health.service._check_db", return_value=False),
            patch("app.health.service._check_redis", AsyncMock(return_value=False)),
        ):
            assert client.get("/api/v1/live").status_code == status.HTTP_200_OK
            assert client.get("/api/v1/health").status_code == status.HTTP_200_OK

    def test_ready_allows_disabled_embeddings(self, client: TestClient) -> None:
        with (
            patch("app.health.service._check_db", return_value=True),
            patch("app.health.service._check_schema", return_value=(True, None)),
            patch("app.health.service._check_redis", AsyncMock(return_value=True)),
            patch(
                "app.health.service.check_llm",
                AsyncMock(return_value=ComponentHealth(status="configured")),
            ),
            patch(
                "app.health.service.get_settings",
                return_value=type(
                    "_S",
                    (),
                    {
                        "HEALTH_CHECK_TIMEOUT_SECONDS": 2.5,
                        "EMBEDDING_PROVIDER": "none",
                        "REDIS_URL": "redis://localhost:6379/0",
                        "LLM_PROVIDER": "groq",
                        "GROQ_API_KEY": "k",
                    },
                )(),
            ),
        ):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_200_OK
        assert resp.json()["components"]["embedding"]["status"] == "disabled"

    def test_ready_unhealthy_when_local_embeddings_package_missing(
        self, client: TestClient
    ) -> None:
        with (
            patch("app.health.service._check_db", return_value=True),
            patch("app.health.service._check_schema", return_value=(True, None)),
            patch("app.health.service._check_redis", AsyncMock(return_value=True)),
            patch(
                "app.health.service.check_llm",
                AsyncMock(return_value=ComponentHealth(status="configured")),
            ),
            patch("app.health.service.importlib.util.find_spec", return_value=None),
        ):
            resp = client.get("/api/v1/ready")
        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        emb = resp.json()["components"]["embedding"]
        assert emb["status"] == "unhealthy"
        assert "sentence-transformers" in emb["reason"]

    def test_ready_delayed_postgres_bounded_by_deadline(self, client: TestClient) -> None:
        release_db = threading.Event()

        def _slow_db() -> bool:
            release_db.wait(timeout=5.0)
            return True

        fake_settings = type(
            "_S",
            (),
            {
                "HEALTH_CHECK_TIMEOUT_SECONDS": 0.25,
                "EMBEDDING_PROVIDER": "local",
                "REDIS_URL": "redis://localhost:6379/0",
                "LLM_PROVIDER": "groq",
                "GROQ_API_KEY": "k",
            },
        )()

        try:
            with (
                patch("app.health.service.get_settings", return_value=fake_settings),
                patch("app.health.service._check_db", side_effect=_slow_db),
                patch("app.health.service._check_redis", AsyncMock(return_value=True)),
            ):
                start = time.monotonic()
                resp = client.get("/api/v1/ready")
                elapsed = time.monotonic() - start
                live = client.get("/api/v1/live")
        finally:
            release_db.set()

        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert elapsed < 0.75
        body = resp.json()
        assert body["components"]["database"]["status"] == "unhealthy"
        assert body["components"]["schema"]["status"] == "unhealthy"
        assert live.status_code == status.HTTP_200_OK

    def test_ready_delayed_schema_shares_overall_deadline(self, client: TestClient) -> None:
        release_schema = threading.Event()

        def _delayed_db() -> bool:
            time.sleep(0.12)
            return True

        def _slow_schema() -> tuple[bool, str | None]:
            release_schema.wait(timeout=5.0)
            return True, None

        fake_settings = type(
            "_S",
            (),
            {
                "HEALTH_CHECK_TIMEOUT_SECONDS": 0.30,
                "EMBEDDING_PROVIDER": "local",
                "REDIS_URL": "redis://localhost:6379/0",
                "LLM_PROVIDER": "groq",
                "GROQ_API_KEY": "k",
            },
        )()

        try:
            with (
                patch("app.health.service.get_settings", return_value=fake_settings),
                patch("app.health.service._check_db", side_effect=_delayed_db),
                patch("app.health.service._check_schema", side_effect=_slow_schema),
                patch("app.health.service._check_redis", AsyncMock(return_value=True)),
            ):
                start = time.monotonic()
                resp = client.get("/api/v1/ready")
                elapsed = time.monotonic() - start
        finally:
            release_schema.set()

        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert elapsed < 0.75
        body = resp.json()
        assert body["components"]["database"]["status"] == "healthy"
        assert body["components"]["schema"]["status"] == "unhealthy"

    def test_ready_delayed_redis_bounded_and_single_ping(self, client: TestClient) -> None:
        async def _slow_redis() -> bool:
            await asyncio.sleep(5.0)
            return True

        redis_mock = AsyncMock(side_effect=_slow_redis)
        fake_settings = type(
            "_S",
            (),
            {
                "HEALTH_CHECK_TIMEOUT_SECONDS": 0.25,
                "EMBEDDING_PROVIDER": "local",
                "REDIS_URL": "redis://localhost:6379/0",
                "LLM_PROVIDER": "groq",
                "GROQ_API_KEY": "k",
            },
        )()

        with (
            patch("app.health.service.get_settings", return_value=fake_settings),
            patch("app.health.service._check_db", return_value=True),
            patch("app.health.service._check_schema", return_value=(True, None)),
            patch("app.health.service._check_redis", redis_mock),
        ):
            start = time.monotonic()
            resp = client.get("/api/v1/ready")
            elapsed = time.monotonic() - start

        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert elapsed < 0.75
        assert redis_mock.await_count == 1
        body = resp.json()
        assert body["components"]["redis"]["status"] == "unhealthy"
        assert body["components"]["worker"]["status"] == "unhealthy"

    def test_ready_combined_dependency_delays_share_single_deadline(
        self, client: TestClient
    ) -> None:
        release_db = threading.Event()

        def _slow_db() -> bool:
            release_db.wait(timeout=5.0)
            return True

        async def _slow_redis() -> bool:
            await asyncio.sleep(5.0)
            return True

        fake_settings = type(
            "_S",
            (),
            {
                "HEALTH_CHECK_TIMEOUT_SECONDS": 0.25,
                "EMBEDDING_PROVIDER": "local",
                "REDIS_URL": "redis://localhost:6379/0",
                "LLM_PROVIDER": "groq",
                "GROQ_API_KEY": "k",
            },
        )()

        try:
            with (
                patch("app.health.service.get_settings", return_value=fake_settings),
                patch("app.health.service._check_db", side_effect=_slow_db),
                patch("app.health.service._check_redis", AsyncMock(side_effect=_slow_redis)),
            ):
                start = time.monotonic()
                resp = client.get("/api/v1/ready")
                elapsed = time.monotonic() - start
        finally:
            release_db.set()

        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert elapsed < 0.75
        body = resp.json()
        assert body["components"]["database"]["status"] == "unhealthy"
        assert body["components"]["schema"]["status"] == "unhealthy"
        assert body["components"]["redis"]["status"] == "unhealthy"
        assert body["components"]["worker"]["status"] == "unhealthy"


class TestComponentHealth:
    def test_default_reason_is_none(self) -> None:
        ch = ComponentHealth(status="healthy")
        assert ch.reason is None

    def test_with_reason(self) -> None:
        ch = ComponentHealth(status="unhealthy", reason="ping failed")
        assert ch.reason == "ping failed"

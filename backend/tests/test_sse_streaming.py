"""ASGI integration tests for SSE streaming, timeouts, disconnect, and cancellation."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from app.api.v1 import v1_router
from app.config import get_settings
from app.core.middleware.timeout import TimeoutMiddleware
from app.modules.copilot.api.routes import _get_service
from app.modules.copilot.retrieval.models import RetrievalResult, RetrievedSection
from app.modules.copilot.schemas.response import StreamToken
from app.modules.copilot.service.service import CopilotService


def _run(coro):
    return asyncio.run(coro)


def _make_copilot_app(service: CopilotService | MagicMock) -> FastAPI:
    app = FastAPI()
    app.add_middleware(TimeoutMiddleware)
    app.include_router(v1_router, prefix="/api/v1")
    app.dependency_overrides[_get_service] = lambda: service
    return app


class TestTimeoutMiddlewareSSE:
    def test_streaming_succeeds_beyond_ordinary_request_timeout(self) -> None:
        from app.core.middleware import timeout as timeout_module

        app = FastAPI()

        @app.post("/api/v1/investigations/123/copilot/chat/stream")
        async def slow_stream() -> StreamingResponse:
            async def gen():
                for i in range(3):
                    await asyncio.sleep(0.03)
                    yield f'data: {{"type":"token","content":"c{i}"}}\n\n'

            return StreamingResponse(gen(), media_type="text/event-stream")

        app.add_middleware(TimeoutMiddleware)

        async def _run_test() -> None:
            with patch.object(timeout_module, "get_settings") as mock_gs:
                mock_gs.return_value = get_settings().model_copy(
                    update={
                        "REQUEST_TIMEOUT_SECONDS": 0.02,
                        "STREAM_OVERALL_TIMEOUT_SECONDS": 1.0,
                    }
                )
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post("/api/v1/investigations/123/copilot/chat/stream")
                    assert resp.status_code == 200
                    assert '"content":"c0"' in resp.text
                    assert '"content":"c2"' in resp.text

        _run(_run_test())

    def test_overall_streaming_deadline_does_not_send_duplicate_response_start(self) -> None:
        from app.core.middleware import timeout as timeout_module

        async def trickle_app(scope, receive, send) -> None:
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            await asyncio.sleep(0.2)

        mw = TimeoutMiddleware(trickle_app)
        sent_messages: list[dict] = []

        async def capture_send(message: dict) -> None:
            sent_messages.append(message)

        async def receive() -> dict:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _run_test() -> None:
            with patch.object(timeout_module, "get_settings") as mock_gs:
                mock_gs.return_value = get_settings().model_copy(
                    update={
                        "REQUEST_TIMEOUT_SECONDS": 0.01,
                        "STREAM_OVERALL_TIMEOUT_SECONDS": 0.03,
                    }
                )
                await mw(
                    {
                        "type": "http",
                        "method": "POST",
                        "path": "/api/v1/investigations/123/copilot/chat/stream",
                        "headers": [],
                    },
                    receive,
                    capture_send,
                )

        _run(_run_test())
        starts = [m for m in sent_messages if m["type"] == "http.response.start"]
        assert len(starts) == 1
        assert starts[0]["status"] == 200


class TestCopilotStreamingRouteASGI:
    def test_upstream_idle_timeout_emits_stream_error_and_closes_generator(self) -> None:
        from app.modules.copilot.api import routes as copilot_routes

        closed = False

        class IdleService:
            async def chat_stream(self, investigation_id, question):
                nonlocal closed
                try:
                    yield StreamToken(content="part1")
                    await asyncio.sleep(1.0)
                    yield StreamToken(content="never")
                finally:
                    closed = True

        app = _make_copilot_app(IdleService())  # type: ignore[arg-type]
        inv_id = uuid.uuid4()

        async def _run_test() -> None:
            with patch.object(copilot_routes, "get_settings") as mock_gs:
                mock_gs.return_value = get_settings().model_copy(
                    update={
                        "STREAM_IDLE_TIMEOUT_SECONDS": 0.03,
                        "STREAM_OVERALL_TIMEOUT_SECONDS": 1.0,
                    }
                )
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post(
                        f"/api/v1/investigations/{inv_id}/copilot/chat/stream",
                        json={"question": "Test idle timeout"},
                    )
                    assert resp.status_code == 200
                    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
                    events = [json.loads(ln[6:]) for ln in lines]
                    assert events[0] == {"type": "token", "content": "part1"}
                    assert events[-1] == {"type": "error", "message": "Stream timed out"}

        _run(_run_test())
        assert closed is True

    def test_exception_after_headers_emits_stream_error_without_crashing(self) -> None:
        closed = False

        class FailingAfterHeaderService:
            async def chat_stream(self, investigation_id, question):
                nonlocal closed
                try:
                    yield StreamToken(content="hello")
                    raise RuntimeError("boom mid-stream")
                finally:
                    closed = True

        app = _make_copilot_app(FailingAfterHeaderService())  # type: ignore[arg-type]
        inv_id = uuid.uuid4()

        async def _run_test() -> None:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    f"/api/v1/investigations/{inv_id}/copilot/chat/stream",
                    json={"question": "Test mid-stream exception"},
                )
                assert resp.status_code == 200
                lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
                events = [json.loads(ln[6:]) for ln in lines]
                assert events[0] == {"type": "token", "content": "hello"}
                assert events[-1]["type"] == "error"

        _run(_run_test())
        assert closed is True

    def test_client_disconnect_stops_and_closes_upstream_stream(self) -> None:
        closed = False
        yielded_count = 0

        class DisconnectService:
            async def chat_stream(self, investigation_id, question):
                nonlocal closed, yielded_count
                try:
                    for i in range(10):
                        yielded_count += 1
                        yield StreamToken(content=f"t{i}")
                        await asyncio.sleep(0.01)
                finally:
                    closed = True

        app = _make_copilot_app(DisconnectService())  # type: ignore[arg-type]
        inv_id = uuid.uuid4()

        async def _run_test() -> None:
            with patch(
                "starlette.requests.Request.is_disconnected",
                new=AsyncMock(side_effect=[False, True]),
            ):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post(
                        f"/api/v1/investigations/{inv_id}/copilot/chat/stream",
                        json={"question": "Test disconnect"},
                    )
                    assert resp.status_code == 200
                    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
                    assert len(lines) == 1

        _run(_run_test())
        assert closed is True
        assert yielded_count <= 2

    def test_generator_cancellation_closes_stream_and_owns_per_step_sessions(self) -> None:
        session_events: list[str] = []

        @contextmanager
        def tracking_scope():
            session_events.append("open")
            fake_db = MagicMock()
            fake_db.execute.return_value.scalars.return_value.all.return_value = []
            try:
                yield fake_db
                session_events.append("commit")
            except Exception:
                session_events.append("rollback")
                raise
            finally:
                session_events.append("close")

        class SlowLLM:
            provider_name = "mock"

            async def generate_stream(self, **kwargs):
                # Session from _prepare_chat_turn must ALREADY be closed before LLM streams
                assert session_events == ["open", "commit", "close"]
                yield '{"answer": "Hel'
                await asyncio.sleep(1.0)
                yield 'lo"}'

            async def generate_structured(self, **kwargs):
                raise NotImplementedError

        svc = CopilotService(
            session=None,
            llm_provider=SlowLLM(),  # type: ignore[arg-type]
            session_factory=tracking_scope,
        )

        # Patch _retrieve_with_fallback_for_session so no DB tables are needed
        with (
            patch("app.modules.copilot.service.service.CopilotRepository") as mock_repo_cls,
            patch.object(
                svc,
                "_retrieve_with_fallback_for_session",
                return_value=(
                    RetrievalResult(
                        sections=[
                            RetrievedSection(
                                source="KP", label="Summary", content="Context", score=1.0
                            )
                        ]
                    ),
                    SimpleNamespace(
                        intent=SimpleNamespace(value="general_research_question"),
                        is_comparison=False,
                    ),
                ),
            ),
        ):
            mock_repo = mock_repo_cls.return_value
            mock_repo.get_conversation_by_investigation.return_value = SimpleNamespace(
                id=uuid.uuid4()
            )
            mock_repo.get_messages.return_value = []

            async def _cancel_mid_stream() -> None:
                agen = svc.chat_stream(uuid.uuid4(), "Hello?")
                first = await agen.__anext__()
                assert isinstance(first, StreamToken)
                await agen.aclose()

            _run(_cancel_mid_stream())

        # Still only 1 session opened/closed; zero sessions held across LLM stream or cancel
        assert session_events == ["open", "commit", "close"]

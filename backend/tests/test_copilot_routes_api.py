from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, status
from fastapi.testclient import TestClient

from app.api.v1 import v1_router
from app.modules.copilot.api.routes import _get_service
from app.modules.copilot.schemas.response import Citation, CopilotMessageResponse


@pytest.fixture
def test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(v1_router)
    return app


@pytest.fixture
def client(test_app: FastAPI) -> TestClient:
    return TestClient(test_app)


def _override_service(app: FastAPI, service: MagicMock) -> None:
    app.dependency_overrides[_get_service] = lambda: service


def test_get_history_returns_empty_list_when_missing_conversation(
    test_app: FastAPI,
    client: TestClient,
) -> None:
    service = MagicMock()
    service.get_history.return_value = []
    _override_service(test_app, service)

    investigation_id = uuid.uuid4()
    response = client.get(f"/investigations/{investigation_id}/copilot/messages")

    assert response.status_code == status.HTTP_200_OK
    assert response.json() == []


def test_get_history_returns_ordered_messages(
    test_app: FastAPI,
    client: TestClient,
) -> None:
    service = MagicMock()
    service.get_history.return_value = [
        CopilotMessageResponse(
            id="msg-1",
            role="user",
            content="What is the summary?",
            created_at="2026-07-07T10:00:00+00:00",
        ),
        CopilotMessageResponse(
            id="msg-2",
            role="assistant",
            content="Here is the summary.",
            sources=[
                Citation(
                    paper_title="Paper One",
                    paper_id="paper-1",
                    relevance="Highly relevant",
                )
            ],
            suggested_questions=["What methods dominate?"],
            created_at="2026-07-07T10:00:05+00:00",
        ),
    ]
    _override_service(test_app, service)

    investigation_id = uuid.uuid4()
    response = client.get(f"/investigations/{investigation_id}/copilot/messages")

    assert response.status_code == status.HTTP_200_OK
    body = response.json()
    assert [message["id"] for message in body] == ["msg-1", "msg-2"]
    assert body[1]["sources"][0]["paper_title"] == "Paper One"
    assert body[1]["suggested_questions"] == ["What methods dominate?"]


def test_with_timeout_emits_valid_stream_error_and_closes_generator() -> None:
    import asyncio
    import json

    from app.modules.copilot.api.routes import _with_timeout

    closed = False

    async def slow_gen():
        nonlocal closed
        try:
            await asyncio.sleep(1.0)
            yield "data: never\n\n"
        finally:
            closed = True

    async def collect() -> list[str]:
        items: list[str] = []
        async for chunk in _with_timeout(slow_gen(), idle_timeout=0.01, overall_timeout=1.0):
            items.append(chunk)
        return items

    chunks = asyncio.run(collect())
    assert len(chunks) == 1
    assert chunks[0].startswith("data: ")
    payload = json.loads(chunks[0][len("data: ") :].strip())
    assert payload == {"type": "error", "message": "Stream timed out"}
    assert closed is True


def test_get_db_sync_generator_commits_and_rolls_back() -> None:
    from unittest.mock import patch

    from app.database.dependencies import get_db

    fake_session = MagicMock()
    with patch("app.database.dependencies.SessionLocal", return_value=fake_session):
        gen = get_db()
        yielded = next(gen)
        assert yielded is fake_session
        with pytest.raises(StopIteration):
            next(gen)
        fake_session.commit.assert_called_once()
        fake_session.close.assert_called_once()

    fake_session_err = MagicMock()
    with patch("app.database.dependencies.SessionLocal", return_value=fake_session_err):
        gen_err = get_db()
        next(gen_err)
        with pytest.raises(RuntimeError):
            gen_err.throw(RuntimeError("boom"))
        fake_session_err.rollback.assert_called_once()
        fake_session_err.close.assert_called_once()

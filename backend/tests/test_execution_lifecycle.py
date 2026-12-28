"""Tests for execution status transitions and skipped-stage recording."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException

from app.modules.execution.domain.models import ExecutionStageStatus, ExecutionStatus
from app.modules.execution.schemas.request import UpdateExecutionRequest
from app.modules.execution.service.service import ExecutionService


def _run(coro):
    return asyncio.run(coro)


def _execution(status: ExecutionStatus) -> SimpleNamespace:
    now = datetime.now(UTC)
    return SimpleNamespace(
        id=uuid.uuid4(),
        investigation_id=uuid.uuid4(),
        status=status,
        trigger="manual",
        created_by=None,
        started_at=None,
        completed_at=None,
        created_at=now,
        updated_at=now,
        _metadata={},
    )


def _service(repo: Mock) -> ExecutionService:
    session = Mock()
    with patch(
        "app.modules.execution.service.service.ExecutionRepository",
        return_value=repo,
    ):
        return ExecutionService(session)


class TestExecutionTransitions:
    def test_pending_to_running_sets_started_at(self) -> None:
        execution = _execution(ExecutionStatus.PENDING)
        repo = Mock()
        repo.get_by_id.return_value = execution
        repo.update.side_effect = lambda e: e
        service = _service(repo)

        result = service.update_execution(
            uuid.uuid4(), UpdateExecutionRequest(status=ExecutionStatus.RUNNING)
        )

        assert result is not None
        assert execution.status == ExecutionStatus.RUNNING
        assert execution.started_at is not None

    def test_running_to_completed_sets_completed_at(self) -> None:
        execution = _execution(ExecutionStatus.RUNNING)
        repo = Mock()
        repo.get_by_id.return_value = execution
        repo.update.side_effect = lambda e: e
        service = _service(repo)

        service.update_execution(
            uuid.uuid4(), UpdateExecutionRequest(status=ExecutionStatus.COMPLETED)
        )

        assert execution.status == ExecutionStatus.COMPLETED
        assert execution.completed_at is not None

    def test_terminal_cannot_transition_back_to_running(self) -> None:
        execution = _execution(ExecutionStatus.COMPLETED)
        repo = Mock()
        repo.get_by_id.return_value = execution
        service = _service(repo)

        with pytest.raises(HTTPException) as exc:
            service.update_execution(
                uuid.uuid4(), UpdateExecutionRequest(status=ExecutionStatus.RUNNING)
            )

        assert exc.value.status_code == 409
        assert execution.status == ExecutionStatus.COMPLETED

    def test_same_status_is_idempotent(self) -> None:
        execution = _execution(ExecutionStatus.FAILED)
        repo = Mock()
        repo.get_by_id.return_value = execution
        repo.update.side_effect = lambda e: e
        service = _service(repo)

        service.update_execution(
            uuid.uuid4(), UpdateExecutionRequest(status=ExecutionStatus.FAILED)
        )

        assert execution.status == ExecutionStatus.FAILED

    def test_started_at_is_not_overwritten(self) -> None:
        original_start = datetime(2026, 1, 1, tzinfo=UTC)
        execution = _execution(ExecutionStatus.RUNNING)
        execution.started_at = original_start
        repo = Mock()
        repo.get_by_id.return_value = execution
        repo.update.side_effect = lambda e: e
        service = _service(repo)

        service.update_execution(
            uuid.uuid4(), UpdateExecutionRequest(status=ExecutionStatus.RUNNING)
        )

        assert execution.started_at == original_start


class TestRecordSkipped:
    def test_records_skipped_status(self) -> None:
        session = Mock()
        stage = SimpleNamespace(
            status=ExecutionStageStatus.RUNNING,
            started_at=datetime.now(UTC),
            completed_at=None,
            duration_ms=None,
            error_message=None,
            _metadata=None,
        )
        repo = Mock()
        repo.get_active_stage.return_value = stage
        with patch(
            "app.modules.execution.service.service.ExecutionStageRepository",
            return_value=repo,
        ):
            service = __import__(
                "app.modules.execution.service.service", fromlist=["ExecutionStageService"]
            ).ExecutionStageService(session)

        _run(service.record_skipped(uuid.uuid4(), "extract"))

        assert stage.status == ExecutionStageStatus.SKIPPED
        assert stage.completed_at is not None

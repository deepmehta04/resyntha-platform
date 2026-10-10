"""Tests for the execution stage recorder — one row per stage per execution.

The stage recorder must keep stage state consistent with the execution's
terminal state.  Retries (within a pipeline run or across a worker-crash
requeue) reset the existing stage row instead of inserting duplicates, so
a crash can never leave stale ``RUNNING`` stage rows or duplicate rows
behind.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from unittest.mock import Mock, patch

import pytest

from app.modules.execution.domain.models import ExecutionStageStatus
from app.modules.execution.service.service import ExecutionStageService


def _run(coro):
    return asyncio.run(coro)


def _stage(**overrides: object) -> Mock:
    stage = Mock()
    stage.status = ExecutionStageStatus.COMPLETED
    stage.attempt = 1
    stage.started_at = datetime.now(UTC)
    stage.completed_at = datetime.now(UTC)
    stage.duration_ms = 123
    stage.error_message = None
    stage._metadata = {"k": "v"}
    for key, value in overrides.items():
        setattr(stage, key, value)
    return stage


def _service(repo: Mock) -> ExecutionStageService:
    session = Mock()
    with patch(
        "app.modules.execution.service.service.ExecutionStageRepository",
        return_value=repo,
    ):
        return ExecutionStageService(session)


class TestStageRecorderKeepsSingleRowPerStage:
    def test_creates_row_when_none_exists(self) -> None:
        repo = Mock()
        repo.get_latest_stage.return_value = None
        service = _service(repo)

        _run(service.record_started(uuid.uuid4(), "retrieve", 1))

        repo.create.assert_called_once()
        repo.update.assert_not_called()

    def test_resets_existing_row_on_new_attempt(self) -> None:
        repo = Mock()
        existing = _stage(status=ExecutionStageStatus.COMPLETED)
        repo.get_latest_stage.return_value = existing
        service = _service(repo)
        execution_id = uuid.uuid4()

        _run(service.record_started(execution_id, "retrieve", 2))

        repo.create.assert_not_called()
        repo.update.assert_called_once_with(existing)
        assert existing.status == ExecutionStageStatus.RUNNING
        assert existing.attempt == 2
        assert existing.completed_at is None
        assert existing.duration_ms is None
        assert existing.error_message is None
        assert existing._metadata is None

    def test_retry_after_failure_reuses_row(self) -> None:
        repo = Mock()
        existing = _stage(status=ExecutionStageStatus.FAILED, error_message="boom")
        repo.get_latest_stage.return_value = existing
        service = _service(repo)

        _run(service.record_started(uuid.uuid4(), "extract", 3))

        assert existing.status == ExecutionStageStatus.RUNNING
        assert existing.error_message is None
        repo.create.assert_not_called()

    def test_full_lifecycle_keeps_single_row(self) -> None:
        execution_id = uuid.uuid4()
        row: Mock | None = None

        def get_latest(execution_id: uuid.UUID, stage_name: str) -> Mock | None:
            return row

        def create(stage: Mock) -> Mock:
            nonlocal row
            row = stage
            return stage

        repo = Mock()
        repo.get_latest_stage.side_effect = get_latest
        repo.get_active_stage.side_effect = get_latest
        repo.create.side_effect = create
        repo.update.side_effect = lambda stage: stage
        service = _service(repo)

        _run(service.record_started(execution_id, "retrieve", 1))
        _run(service.record_completed(execution_id, "retrieve"))
        _run(service.record_started(execution_id, "retrieve", 2))
        _run(service.record_completed(execution_id, "retrieve"))

        assert row is not None
        assert row.status == ExecutionStageStatus.COMPLETED
        assert row.attempt == 2
        assert row.completed_at is not None
        assert repo.create.call_count == 1

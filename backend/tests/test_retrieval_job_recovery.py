"""Tests for terminal finalization and crash reconciliation in the worker.

These cover the guarantees that a crashed or retried job can never leave
an execution, its stage rows, its timeline and its investigation in
contradictory states.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.modules.execution.domain.models import ExecutionStageStatus, ExecutionStatus
from app.modules.investigation.domain.models import InvestigationStatus
from app.modules.investigation.timeline.models import TimelineStage, TimelineStatus
from app.plugins import registry
from app.workers.retrieval_job import (
    PIPELINE_NAME,
    _finalize_execution,
    _reconcile_completed_pipeline,
)

EXPECTED = registry.stage_names(PIPELINE_NAME)


def _stage(name: str, status: ExecutionStageStatus) -> SimpleNamespace:
    return SimpleNamespace(
        stage_name=name,
        status=status,
        started_at=datetime.now(UTC),
        completed_at=None,
        duration_ms=None,
        error_message=None,
    )


def _all_stages(status: ExecutionStageStatus = ExecutionStageStatus.COMPLETED):
    return [_stage(name, status) for name in EXPECTED]


class TestPipelineRegistryStageNames:
    def test_returns_ordered_stage_names(self) -> None:
        assert EXPECTED[0] == "retrieve"
        assert EXPECTED[-1] == "timeline"
        assert len(EXPECTED) == 9


class TestCrashReconciliation:
    def test_partial_stage_list_is_not_completed(self) -> None:
        stage_service = Mock()
        stage_service.list_stages.return_value = [
            _stage("retrieve", ExecutionStageStatus.COMPLETED)
        ]
        with patch("app.workers.retrieval_job._finalize_execution") as finalize:
            outcome = _reconcile_completed_pipeline(
                Mock(), stage_service, uuid.uuid4(), uuid.uuid4()
            )
        assert outcome is None
        finalize.assert_not_called()

    def test_running_stage_blocks_reconciliation(self) -> None:
        stages = _all_stages()
        stages[4] = _stage("analyze", ExecutionStageStatus.RUNNING)
        stage_service = Mock()
        stage_service.list_stages.return_value = stages
        with patch("app.workers.retrieval_job._finalize_execution") as finalize:
            outcome = _reconcile_completed_pipeline(
                Mock(), stage_service, uuid.uuid4(), uuid.uuid4()
            )
        assert outcome is None
        finalize.assert_not_called()

    def test_all_terminal_completes_execution(self) -> None:
        stage_service = Mock()
        stage_service.list_stages.return_value = _all_stages()
        with patch("app.workers.retrieval_job._finalize_execution", return_value=True) as finalize:
            outcome = _reconcile_completed_pipeline(
                Mock(), stage_service, uuid.uuid4(), uuid.uuid4()
            )
        assert outcome == "completed"
        assert finalize.call_args.args[3] == ExecutionStatus.COMPLETED

    def test_failed_stage_marks_execution_failed(self) -> None:
        stages = _all_stages()
        stages[3] = _stage("extract", ExecutionStageStatus.FAILED)
        stage_service = Mock()
        stage_service.list_stages.return_value = stages
        with patch("app.workers.retrieval_job._finalize_execution", return_value=True) as finalize:
            outcome = _reconcile_completed_pipeline(
                Mock(), stage_service, uuid.uuid4(), uuid.uuid4()
            )
        assert outcome == "failed"
        assert finalize.call_args.args[3] == ExecutionStatus.FAILED

    def test_finalize_noop_returns_none(self) -> None:
        stage_service = Mock()
        stage_service.list_stages.return_value = _all_stages()
        with patch("app.workers.retrieval_job._finalize_execution", return_value=False):
            outcome = _reconcile_completed_pipeline(
                Mock(), stage_service, uuid.uuid4(), uuid.uuid4()
            )
        assert outcome is None


class TestFinalizeExecution:
    def _session(self, execution, stages, events, investigation):
        session = Mock()
        session.get.side_effect = [execution, investigation]
        session.scalars.side_effect = [stages, events]
        return session

    def test_already_terminal_is_noop(self) -> None:
        execution = SimpleNamespace(status=ExecutionStatus.COMPLETED)
        session = Mock()
        session.get.return_value = execution
        assert (
            _finalize_execution(
                session, uuid.uuid4(), uuid.uuid4(), ExecutionStatus.FAILED, message="x"
            )
            is False
        )
        session.commit.assert_not_called()

    def test_missing_execution_is_noop(self) -> None:
        session = Mock()
        session.get.return_value = None
        assert (
            _finalize_execution(
                session, uuid.uuid4(), uuid.uuid4(), ExecutionStatus.COMPLETED, message="x"
            )
            is False
        )
        session.commit.assert_not_called()

    def test_closes_running_stage_and_timeline_and_syncs_investigation(self) -> None:
        execution = SimpleNamespace(
            status=ExecutionStatus.RUNNING,
            started_at=datetime.now(UTC),
            completed_at=None,
            _metadata=None,
        )
        running_stage = _stage("extract", ExecutionStageStatus.RUNNING)
        running_stage.duration_ms = None
        completed_stage = _stage("retrieve", ExecutionStageStatus.COMPLETED)
        failed_event = SimpleNamespace(
            stage=TimelineStage.EXTRACTING, status=TimelineStatus.RUNNING
        )
        success_event = SimpleNamespace(
            stage=TimelineStage.RETRIEVING, status=TimelineStatus.RUNNING
        )
        investigation = SimpleNamespace(status=InvestigationStatus.RETRIEVING)
        session = self._session(
            execution,
            [running_stage, completed_stage],
            [failed_event, success_event],
            investigation,
        )

        assert (
            _finalize_execution(
                session,
                uuid.uuid4(),
                uuid.uuid4(),
                ExecutionStatus.FAILED,
                message="boom",
            )
            is True
        )

        assert execution.status == ExecutionStatus.FAILED
        assert execution.completed_at is not None
        assert running_stage.status == ExecutionStageStatus.FAILED
        assert running_stage.error_message == "boom"
        assert running_stage.duration_ms is not None
        # The event mapped to the failed stage is FAILURE; the one mapped to
        # the completed stage is SUCCESS.
        assert failed_event.status == TimelineStatus.FAILURE
        assert success_event.status == TimelineStatus.SUCCESS
        assert investigation.status == InvestigationStatus.FAILED
        session.add.assert_called_once()  # one terminal timeline event
        session.commit.assert_called_once()

    def test_completed_execution_marks_events_success(self) -> None:
        execution = SimpleNamespace(
            status=ExecutionStatus.RUNNING,
            started_at=datetime.now(UTC),
            completed_at=None,
            _metadata=None,
        )
        finished = _stage("extract", ExecutionStageStatus.PARTIAL_SUCCESS)
        running_event = SimpleNamespace(
            stage=TimelineStage.EXTRACTING, status=TimelineStatus.RUNNING
        )
        investigation = SimpleNamespace(status=InvestigationStatus.RETRIEVING)
        session = self._session(execution, [finished], [running_event], investigation)

        assert (
            _finalize_execution(
                session,
                uuid.uuid4(),
                uuid.uuid4(),
                ExecutionStatus.COMPLETED,
                message="done",
                extra_metadata={"partial": True},
            )
            is True
        )

        assert execution.status == ExecutionStatus.COMPLETED
        assert running_event.status == TimelineStatus.SUCCESS
        assert investigation.status == InvestigationStatus.COMPLETED
        assert execution._metadata == {"partial": True}

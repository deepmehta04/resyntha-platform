"""Response schemas for the Execution API."""

import uuid
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.modules.execution.domain.models import ExecutionStageStatus, ExecutionStatus


class ExecutionOutcome(StrEnum):
    """Machine-readable API outcome distinguishing lifecycle from research result."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    RETRY_SCHEDULED = "retry_scheduled"
    SUCCEEDED = "succeeded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CITATION_VALIDATION_FAILED = "citation_validation_failed"
    STRUCTURED_OUTPUT_FAILED = "invalid_structured_output"
    RETRY_EXHAUSTED = "retry_exhausted"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


_RETRY_EXHAUSTED_REASONS = frozenset(
    {
        "worker_max_attempts_exhausted",
        "running_max_attempts_exhausted",
        "pending_max_attempts_exhausted",
        "pending_max_recovery_attempts_exhausted",
    }
)


class ExecutionResponse(BaseModel):
    """Public representation of an execution."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    investigation_id: uuid.UUID
    status: ExecutionStatus
    outcome: ExecutionOutcome = ExecutionOutcome.PENDING
    workflow_mode: str = "legacy"
    failure_reason: str | None = None
    pending_approval_id: uuid.UUID | None = None
    trigger: str
    created_by: str | None
    started_at: datetime | None
    completed_at: datetime | None
    owner_token: str | None = None
    lease_expires_at: datetime | None = None
    heartbeat_at: datetime | None = None
    retry_after: datetime | None = None
    ownership_version: int = 0
    attempt_number: int = 0
    created_at: datetime
    updated_at: datetime
    metadata: dict = Field(default={}, validation_alias="_metadata")

    @model_validator(mode="after")
    def _derive_outcome_fields(self) -> "ExecutionResponse":
        meta = self.metadata or {}
        raw_mode = meta.get("workflow_mode")
        self.workflow_mode = raw_mode if isinstance(raw_mode, str) and raw_mode else "legacy"

        raw_reason = meta.get("failure_reason")
        self.failure_reason = (
            raw_reason
            if self.status == ExecutionStatus.FAILED and isinstance(raw_reason, str) and raw_reason
            else None
        )

        if self.status == ExecutionStatus.PENDING:
            self.outcome = ExecutionOutcome.PENDING
        elif self.status == ExecutionStatus.WAITING_FOR_APPROVAL:
            self.outcome = ExecutionOutcome.WAITING_FOR_APPROVAL
            raw_app_id = meta.get("pending_approval_id")
            if isinstance(raw_app_id, str) and raw_app_id:
                try:
                    self.pending_approval_id = uuid.UUID(raw_app_id)
                except ValueError:
                    self.pending_approval_id = None
        elif self.status == ExecutionStatus.RUNNING:
            self.outcome = (
                ExecutionOutcome.RETRY_SCHEDULED
                if self.retry_after is not None
                else ExecutionOutcome.RUNNING
            )
        elif self.status == ExecutionStatus.CANCELLED:
            self.outcome = ExecutionOutcome.CANCELLED
        elif self.status == ExecutionStatus.REJECTED:
            self.outcome = ExecutionOutcome.REJECTED
        elif self.status == ExecutionStatus.COMPLETED:
            insufficient = bool(meta.get("insufficient_evidence")) or (
                meta.get("terminal_outcome") == ExecutionOutcome.INSUFFICIENT_EVIDENCE.value
            )
            self.outcome = (
                ExecutionOutcome.INSUFFICIENT_EVIDENCE
                if insufficient
                else ExecutionOutcome.SUCCEEDED
            )
        elif self.status == ExecutionStatus.FAILED:
            if self.failure_reason == ExecutionOutcome.CITATION_VALIDATION_FAILED.value:
                self.outcome = ExecutionOutcome.CITATION_VALIDATION_FAILED
            elif self.failure_reason == ExecutionOutcome.STRUCTURED_OUTPUT_FAILED.value:
                self.outcome = ExecutionOutcome.STRUCTURED_OUTPUT_FAILED
            elif self.failure_reason in _RETRY_EXHAUSTED_REASONS:
                self.outcome = ExecutionOutcome.RETRY_EXHAUSTED
            else:
                self.outcome = ExecutionOutcome.FAILED
        return self


class ExecutionStageResponse(BaseModel):
    """Public representation of a single pipeline stage execution."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    execution_id: uuid.UUID
    stage_name: str
    status: ExecutionStageStatus
    attempt: int
    started_at: datetime
    completed_at: datetime | None
    duration_ms: int | None
    error_message: str | None
    created_at: datetime

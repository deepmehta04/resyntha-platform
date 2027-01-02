"""Response schemas for Human-in-the-Loop Approval APIs."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.modules.approval.domain.models import ApprovalStatus, OutboxStatus
from app.modules.execution.domain.models import ExecutionStatus


class ExecutionApprovalResponse(BaseModel):
    """Public representation of a durable human approval checkpoint."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    execution_id: uuid.UUID
    investigation_id: uuid.UUID
    status: ApprovalStatus
    interrupt_id: str
    checkpoint_id: str | None = None
    thread_id: str
    requested_stage: str
    review_payload: dict
    requested_at: datetime
    decided_at: datetime | None = None
    decided_by: str | None = None
    decision_reason: str | None = None
    decision_note: str | None = None
    dispatch_status: OutboxStatus | None = None
    dispatch_attempts: int | None = None
    created_at: datetime
    updated_at: datetime


class ApprovalDecisionResponse(BaseModel):
    """Response returned after recording an approval or rejection decision."""

    approval: ExecutionApprovalResponse
    execution_status: ExecutionStatus
    dispatch_status: str

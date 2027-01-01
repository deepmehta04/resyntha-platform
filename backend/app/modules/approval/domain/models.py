"""Human-in-the-loop approval and transactional dispatch outbox ORM models."""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class ApprovalStatus(StrEnum):
    """Lifecycle states for a durable human-in-the-loop approval request."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


class OutboxStatus(StrEnum):
    """Dispatch lifecycle states for approved-execution resume jobs."""

    PENDING = "pending"
    DISPATCHED = "dispatched"
    COMPLETED = "completed"
    FAILED = "failed"


class ExecutionApproval(Base):
    """Durable approval checkpoint record bound atomically to an execution and investigation."""

    __tablename__ = "execution_approvals"

    __table_args__ = (
        ForeignKeyConstraint(
            ["execution_id", "investigation_id"],
            ["executions.id", "executions.investigation_id"],
            name="fk_execution_approvals_exec_inv",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "execution_id",
            "interrupt_id",
            name="uq_execution_approvals_execution_interrupt",
        ),
        Index(
            "uq_execution_approvals_pending_per_execution",
            "execution_id",
            unique=True,
            postgresql_where=text("status = 'PENDING'"),
            sqlite_where=text("status = 'PENDING'"),
        ),
        CheckConstraint(
            "(status = 'PENDING' AND decided_at IS NULL AND decided_by IS NULL "
            "AND decision_reason IS NULL) "
            "OR (status = 'APPROVED' AND decided_at IS NOT NULL AND decided_by IS NOT NULL) "
            "OR (status = 'REJECTED' AND decided_at IS NOT NULL AND decided_by IS NOT NULL "
            "AND decision_reason IS NOT NULL) "
            "OR (status = 'CANCELLED' AND decided_at IS NOT NULL)",
            name="ck_execution_approvals_decision_consistency",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    execution_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("executions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    investigation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("investigations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[ApprovalStatus] = mapped_column(
        SAEnum(
            ApprovalStatus,
            name="approval_status",
            create_constraint=True,
        ),
        default=ApprovalStatus.PENDING,
        nullable=False,
        index=True,
    )
    interrupt_id: Mapped[str] = mapped_column(String(128), nullable=False)
    checkpoint_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    thread_id: Mapped[str] = mapped_column(String(255), nullable=False)
    requested_stage: Mapped[str] = mapped_column(
        String(64),
        default="synthesize_research",
        server_default="synthesize_research",
        nullable=False,
    )
    review_payload: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    decided_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    decision_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    decision_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    decision_payload: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class ApprovalDispatchOutbox(Base):
    """Transactional outbox guaranteeing Redis ARQ resume enqueue durability."""

    __tablename__ = "approval_dispatch_outbox"

    __table_args__ = (Index("ix_approval_dispatch_outbox_due", "status", "next_attempt_at"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    approval_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("execution_approvals.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    execution_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("executions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    investigation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("investigations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[OutboxStatus] = mapped_column(
        SAEnum(
            OutboxStatus,
            name="approval_dispatch_status",
            create_constraint=True,
        ),
        default=OutboxStatus.PENDING,
        nullable=False,
    )
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    max_attempts: Mapped[int] = mapped_column(
        Integer, default=5, server_default="5", nullable=False
    )
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    arq_job_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    dispatched_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

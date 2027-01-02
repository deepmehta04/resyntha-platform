"""Execution ORM model and status enum.

An ``Execution`` represents a single pipeline run against an
investigation.  Artifacts and timeline events produced during the
run reference the execution that created them.
"""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    DateTime,
    ForeignKey,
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


class ExecutionStatus(StrEnum):
    """Lifecycle states for an execution."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    FAILED = "failed"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class ExecutionStageStatus(StrEnum):
    """Lifecycle states for a single pipeline stage within an execution."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    SKIPPED = "skipped"


class Execution(Base):
    """A single pipeline execution run."""

    __tablename__ = "executions"

    __table_args__ = (
        Index("ix_executions_active_lease", "status", "lease_expires_at"),
        Index(
            "uq_executions_active_per_investigation",
            "investigation_id",
            unique=True,
            postgresql_where=text("status IN ('PENDING', 'RUNNING', 'WAITING_FOR_APPROVAL')"),
            sqlite_where=text("status IN ('PENDING', 'RUNNING', 'WAITING_FOR_APPROVAL')"),
        ),
        UniqueConstraint("id", "investigation_id", name="uq_executions_id_investigation"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    investigation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("investigations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[ExecutionStatus] = mapped_column(
        SAEnum(
            ExecutionStatus,
            name="execution_status",
            create_constraint=True,
        ),
        default=ExecutionStatus.PENDING,
        nullable=False,
    )
    trigger: Mapped[str] = mapped_column(String(50), nullable=False)
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    owner_token: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    retry_after: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    ownership_version: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
    )
    attempt_number: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
    )
    _metadata: Mapped[dict | None] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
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


class ExecutionStage(Base):
    """A single stage within an execution run.

    Each stage keeps exactly one row per execution; the pipeline runner
    records its lifecycle by resetting that row to ``RUNNING`` when a
    new attempt begins and updating its terminal state on completion or
    failure.  Keeping a single row per stage keeps the recorded stage
    state consistent with the execution's terminal state, even across
    retries and worker-crash requeues.
    """

    __tablename__ = "execution_stages"

    __table_args__ = (
        UniqueConstraint(
            "execution_id",
            "stage_name",
            name="uq_execution_stages_execution_stage",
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
    stage_name: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[ExecutionStageStatus] = mapped_column(
        SAEnum(
            ExecutionStageStatus,
            name="execution_stage_status",
            create_constraint=True,
        ),
        default=ExecutionStageStatus.PENDING,
        nullable=False,
    )
    attempt: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    _metadata: Mapped[dict | None] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

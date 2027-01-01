"""add human approval lifecycle statuses, approvals table, and dispatch outbox

Revision ID: 5f1b6d843b36
Revises: 5f1b6d843b35
Create Date: 2027-01-01 14:35:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "5f1b6d843b36"
down_revision: str | None = "5f1b6d843b35"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    if is_pg:
        with op.get_context().autocommit_block():
            op.execute("ALTER TYPE execution_status ADD VALUE IF NOT EXISTS 'WAITING_FOR_APPROVAL'")
            op.execute("ALTER TYPE execution_status ADD VALUE IF NOT EXISTS 'REJECTED'")
            op.execute(
                "ALTER TYPE investigation_status ADD VALUE IF NOT EXISTS 'WAITING_FOR_APPROVAL'"
            )
            op.execute("ALTER TYPE investigation_status ADD VALUE IF NOT EXISTS 'REJECTED'")
            op.execute("ALTER TYPE timeline_stage ADD VALUE IF NOT EXISTS 'WAITING_FOR_APPROVAL'")
            op.execute("ALTER TYPE timeline_stage ADD VALUE IF NOT EXISTS 'REJECTED'")

    op.add_column(
        "investigations",
        sa.Column("owner_id", sa.String(length=255), nullable=True),
    )
    op.create_index("ix_investigations_owner_id", "investigations", ["owner_id"], unique=False)

    op.create_unique_constraint(
        "uq_executions_id_investigation",
        "executions",
        ["id", "investigation_id"],
    )

    op.drop_index("uq_executions_active_per_investigation", table_name="executions")
    op.create_index(
        "uq_executions_active_per_investigation",
        "executions",
        ["investigation_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('PENDING', 'RUNNING', 'WAITING_FOR_APPROVAL')"),
        sqlite_where=sa.text("status IN ('PENDING', 'RUNNING', 'WAITING_FOR_APPROVAL')"),
    )

    approval_status_enum = sa.Enum(
        "PENDING",
        "APPROVED",
        "REJECTED",
        "CANCELLED",
        name="approval_status",
    )
    outbox_status_enum = sa.Enum(
        "PENDING",
        "DISPATCHED",
        "COMPLETED",
        "FAILED",
        name="approval_dispatch_status",
    )

    op.create_table(
        "execution_approvals",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("execution_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("investigation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("status", approval_status_enum, nullable=False),
        sa.Column("interrupt_id", sa.String(length=128), nullable=False),
        sa.Column("checkpoint_id", sa.String(length=128), nullable=True),
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column(
            "requested_stage",
            sa.String(length=64),
            server_default="synthesize_research",
            nullable=False,
        ),
        sa.Column("review_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "requested_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("decided_by", sa.String(length=255), nullable=True),
        sa.Column("decision_reason", sa.Text(), nullable=True),
        sa.Column("decision_note", sa.Text(), nullable=True),
        sa.Column("decision_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["execution_id"], ["executions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["investigation_id"], ["investigations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["execution_id", "investigation_id"],
            ["executions.id", "executions.investigation_id"],
            name="fk_execution_approvals_exec_inv",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "execution_id",
            "interrupt_id",
            name="uq_execution_approvals_execution_interrupt",
        ),
        sa.CheckConstraint(
            "(status = 'PENDING' AND decided_at IS NULL AND decided_by IS NULL "
            "AND decision_reason IS NULL) "
            "OR (status = 'APPROVED' AND decided_at IS NOT NULL AND decided_by IS NOT NULL) "
            "OR (status = 'REJECTED' AND decided_at IS NOT NULL AND decided_by IS NOT NULL "
            "AND decision_reason IS NOT NULL) "
            "OR (status = 'CANCELLED' AND decided_at IS NOT NULL)",
            name="ck_execution_approvals_decision_consistency",
        ),
    )
    op.create_index("ix_execution_approvals_execution_id", "execution_approvals", ["execution_id"])
    op.create_index(
        "ix_execution_approvals_investigation_id",
        "execution_approvals",
        ["investigation_id"],
    )
    op.create_index("ix_execution_approvals_status", "execution_approvals", ["status"])
    op.create_index(
        "uq_execution_approvals_pending_per_execution",
        "execution_approvals",
        ["execution_id"],
        unique=True,
        postgresql_where=sa.text("status = 'PENDING'"),
        sqlite_where=sa.text("status = 'PENDING'"),
    )

    op.create_table(
        "approval_dispatch_outbox",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("approval_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("execution_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("investigation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("status", outbox_status_enum, nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default="5", nullable=False),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("arq_job_id", sa.String(length=255), nullable=True),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["approval_id"], ["execution_approvals.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["execution_id"], ["executions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["investigation_id"], ["investigations.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("approval_id"),
        sa.UniqueConstraint("execution_id"),
    )
    op.create_index(
        "ix_approval_dispatch_outbox_investigation_id",
        "approval_dispatch_outbox",
        ["investigation_id"],
    )
    op.create_index(
        "ix_approval_dispatch_outbox_due",
        "approval_dispatch_outbox",
        ["status", "next_attempt_at"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    op.drop_index("ix_approval_dispatch_outbox_due", table_name="approval_dispatch_outbox")
    op.drop_index(
        "ix_approval_dispatch_outbox_investigation_id",
        table_name="approval_dispatch_outbox",
    )
    op.drop_table("approval_dispatch_outbox")

    op.drop_index(
        "uq_execution_approvals_pending_per_execution",
        table_name="execution_approvals",
    )
    op.drop_index("ix_execution_approvals_status", table_name="execution_approvals")
    op.drop_index(
        "ix_execution_approvals_investigation_id",
        table_name="execution_approvals",
    )
    op.drop_index("ix_execution_approvals_execution_id", table_name="execution_approvals")
    op.drop_table("execution_approvals")

    if is_pg:
        op.execute("DROP TYPE IF EXISTS approval_dispatch_status")
        op.execute("DROP TYPE IF EXISTS approval_status")
        # Non-destructively close paused/rejected rows before reverting active index
        op.execute(
            """
            UPDATE executions
            SET status = 'FAILED',
                completed_at = COALESCE(completed_at, now()),
                lease_expires_at = NULL,
                metadata = COALESCE(metadata, '{}'::jsonb) ||
                    '{"migration_note": "Closed paused/rejected execution during downgrade"}'::jsonb
            WHERE status::text IN ('WAITING_FOR_APPROVAL', 'REJECTED')
            """
        )

    op.drop_index("uq_executions_active_per_investigation", table_name="executions")
    op.create_index(
        "uq_executions_active_per_investigation",
        "executions",
        ["investigation_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('PENDING', 'RUNNING')"),
        sqlite_where=sa.text("status IN ('PENDING', 'RUNNING')"),
    )

    op.drop_constraint("uq_executions_id_investigation", "executions", type_="unique")
    op.drop_index("ix_investigations_owner_id", table_name="investigations")
    op.drop_column("investigations", "owner_id")

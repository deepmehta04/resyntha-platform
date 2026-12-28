"""add execution ownership lease columns and active execution index

Revision ID: 5f1b6d843b33
Revises: 5f1b6d843b32
Create Date: 2026-12-29 00:15:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "5f1b6d843b33"
down_revision: str | None = "5f1b6d843b32"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "executions",
        sa.Column("owner_token", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "executions",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "executions",
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "executions",
        sa.Column(
            "ownership_version",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.add_column(
        "executions",
        sa.Column(
            "attempt_number",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )

    # Non-destructively reconcile any pre-existing duplicate active executions
    # per investigation before enforcing uq_executions_active_per_investigation:
    # keep only the most recent active row (RUNNING preferred over PENDING) and
    # mark older superseded active rows FAILED without deleting records.
    op.execute(
        """
        WITH ranked_active AS (
            SELECT
                id,
                ROW_NUMBER() OVER (
                    PARTITION BY investigation_id
                    ORDER BY
                        CASE WHEN status::text = 'RUNNING' THEN 0 ELSE 1 END ASC,
                        created_at DESC,
                        id::text DESC
                ) AS rn
            FROM executions
            WHERE status::text IN ('PENDING', 'RUNNING')
        )
        UPDATE executions e
        SET status = 'FAILED',
            completed_at = COALESCE(e.completed_at, now()),
            lease_expires_at = NULL,
            metadata = COALESCE(e.metadata, '{}'::jsonb) ||
                '{"migration_note": "Superseded duplicate active execution during ownership migration"}'::jsonb
        FROM ranked_active r
        WHERE e.id = r.id
          AND r.rn > 1
        """
    )

    # Assign a bounded recovery window to surviving legacy RUNNING executions
    # (which predate leases and have NULL lease_expires_at / owner_token): any
    # truly active legacy worker gets 120s to finish COMPLETED, after which
    # ExecutionRecoveryService deterministically reconciles or closes orphaned
    # runs (list_stale_running also catches any RUNNING row with NULL lease).
    op.execute(
        """
        UPDATE executions
        SET lease_expires_at = clock_timestamp() + interval '120 seconds'
        WHERE status::text = 'RUNNING'
          AND lease_expires_at IS NULL
        """
    )

    op.create_index(
        "ix_executions_active_lease",
        "executions",
        ["status", "lease_expires_at"],
        unique=False,
    )
    op.create_index(
        "uq_executions_active_per_investigation",
        "executions",
        ["investigation_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('PENDING', 'RUNNING')"),
    )


def downgrade() -> None:
    op.drop_index("uq_executions_active_per_investigation", table_name="executions")
    op.drop_index("ix_executions_active_lease", table_name="executions")
    op.drop_column("executions", "attempt_number")
    op.drop_column("executions", "ownership_version")
    op.drop_column("executions", "heartbeat_at")
    op.drop_column("executions", "lease_expires_at")
    op.drop_column("executions", "owner_token")

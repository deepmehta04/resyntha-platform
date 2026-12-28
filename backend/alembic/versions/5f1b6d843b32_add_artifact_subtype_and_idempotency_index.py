"""add artifact subtype column and execution-scoped idempotency index

Revision ID: 5f1b6d843b32
Revises: 5f1b6d843b31
Create Date: 2026-12-28 23:20:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "5f1b6d843b32"
down_revision: str | None = "5f1b6d843b31"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "artifacts",
        sa.Column(
            "subtype",
            sa.String(length=64),
            nullable=False,
            server_default="default",
        ),
    )

    # Disambiguate existing RESEARCH_LANDSCAPE artifacts by payload format
    # (intelligence produces markdown + json; analysis produces analysis).
    op.execute(
        """
        UPDATE artifacts
        SET subtype = CASE
            WHEN payload IS NOT NULL AND payload->>'format' IN ('markdown', 'json')
                THEN payload->>'format'
            WHEN artifact_type::text IN ('RESEARCH_LANDSCAPE', 'research_landscape')
                THEN 'analysis'
            ELSE 'default'
        END
        """
    )

    # Preserve any pre-existing historical duplicate rows without destroying data:
    # keep the winning row (preferring READY status, then latest updated_at/version/id)
    # linked to its execution_id, and detach execution_id (NULL) on superseded rows so
    # they remain intact under investigation_id while satisfying the partial unique index.
    op.execute(
        """
        WITH ranked AS (
            SELECT
                id,
                ROW_NUMBER() OVER (
                    PARTITION BY investigation_id, execution_id, artifact_type, subtype
                    ORDER BY
                        CASE WHEN status::text IN ('READY', 'ready') THEN 0 ELSE 1 END ASC,
                        updated_at DESC,
                        version DESC,
                        id::text DESC
                ) AS rn
            FROM artifacts
            WHERE execution_id IS NOT NULL
        )
        UPDATE artifacts a
        SET execution_id = NULL
        FROM ranked r
        WHERE a.id = r.id
          AND r.rn > 1
        """
    )

    op.create_index(
        "uq_artifacts_investigation_execution_type_subtype",
        "artifacts",
        ["investigation_id", "execution_id", "artifact_type", "subtype"],
        unique=True,
        postgresql_where=sa.text("execution_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_artifacts_investigation_execution_type_subtype",
        table_name="artifacts",
    )
    op.drop_column("artifacts", "subtype")

"""enforce one execution_stage row per (execution_id, stage_name)

``ExecutionStageService.record_started`` reuses and resets the existing
stage row when a stage is retried (within a pipeline run or after a
worker-crash requeue).  Nothing at the database level enforced that
invariant, so concurrent writers could still create duplicate rows and
contradictory stage state.  Any pre-existing duplicates are collapsed to
the most recent row before the constraint is added.

Revision ID: 5f1b6d843b30
Revises: 5f1b6d843b29
Create Date: 2026-10-09 12:01:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "5f1b6d843b30"
down_revision: str | None = "5f1b6d843b29"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Collapse any duplicate stage rows, keeping the most recently created.
    op.execute(
        """
        DELETE FROM execution_stages a
            USING execution_stages b
        WHERE a.execution_id = b.execution_id
          AND a.stage_name = b.stage_name
          AND (a.created_at < b.created_at
               OR (a.created_at = b.created_at AND a.id::text < b.id::text))
        """
    )

    op.create_unique_constraint(
        "uq_execution_stages_execution_stage",
        "execution_stages",
        ["execution_id", "stage_name"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_execution_stages_execution_stage",
        "execution_stages",
        type_="unique",
    )

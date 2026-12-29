"""add execution retry_after eligibility timestamp

Revision ID: 5f1b6d843b34
Revises: 5f1b6d843b33
Create Date: 2026-12-29 16:15:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "5f1b6d843b34"
down_revision: str | None = "5f1b6d843b33"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "executions",
        sa.Column("retry_after", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("executions", "retry_after")

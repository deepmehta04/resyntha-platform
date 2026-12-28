"""add RESEARCH_LANDSCAPE / RESEARCH_GAP_REPORT artifact_type enum names

The initial schema created ``artifact_type`` with uppercase enum member
names, matching how SQLAlchemy's ``Enum`` persists Python enum members.
Migrations ``5f1b6d843b23`` and ``5f1b6d843b24`` later added the lowercase
*values* (``research_landscape`` / ``research_gap_report``) instead of the
names, so inserting ``ArtifactType.RESEARCH_LANDSCAPE`` failed with
``invalid input value for enum artifact_type``.  This migration adds the
missing names.  The stray lowercase values are left in place because
PostgreSQL cannot drop enum values without rebuilding the type.

Revision ID: 5f1b6d843b31
Revises: 5f1b6d843b30
Create Date: 2026-10-09 17:40:00.000000
"""

from collections.abc import Sequence

from alembic import op

revision: str = "5f1b6d843b31"
down_revision: str | None = "5f1b6d843b30"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TYPE artifact_type ADD VALUE IF NOT EXISTS 'RESEARCH_LANDSCAPE'")
    op.execute("ALTER TYPE artifact_type ADD VALUE IF NOT EXISTS 'RESEARCH_GAP_REPORT'")


def downgrade() -> None:
    # PostgreSQL does not support removing a value from an enum.
    pass

"""add langgraph checkpoint tables

Revision ID: 5f1b6d843b35
Revises: 5f1b6d843b34
Create Date: 2026-12-31 12:45:00.000000

Initializes LangGraph's official PostgreSQL checkpoint schema
(``checkpoint_migrations``, ``checkpoints``, ``checkpoint_blobs``,
``checkpoint_writes`` and their ``thread_id`` indexes) via
``ensure_checkpoint_schema`` under a PostgreSQL session advisory lock
with ``autocommit=True`` so ``CREATE INDEX CONCURRENTLY`` runs safely
outside API/worker replica startup.

WARNING — DESTRUCTIVE DOWNGRADE:
    ``downgrade()`` drops ``checkpoint_writes``, ``checkpoint_blobs``,
    ``checkpoints``, and ``checkpoint_migrations`` with ``CASCADE``,
    permanently deleting all persisted LangGraph checkpoint history.
"""

from collections.abc import Sequence

from alembic import context, op
from app.modules.research.checkpointing.schema import (
    drop_checkpoint_schema,
    ensure_checkpoint_schema,
)

revision: str = "5f1b6d843b35"
down_revision: str | None = "5f1b6d843b34"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _resolve_postgres_url() -> str | None:
    if context.is_offline_mode():
        return None
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return None
    return bind.engine.url.render_as_string(hide_password=False)


def upgrade() -> None:
    url = _resolve_postgres_url()
    if url is None:
        return
    ensure_checkpoint_schema(url)


def downgrade() -> None:
    """DESTRUCTIVE: drops all LangGraph checkpoint tables and deletes history."""
    url = _resolve_postgres_url()
    if url is None:
        return
    drop_checkpoint_schema(url)

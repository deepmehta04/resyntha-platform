"""Standalone controlled CLI for initializing LangGraph PostgreSQL checkpoint tables.

Usage::

    python -m app.modules.research.checkpointing.setup
"""

from __future__ import annotations

import sys

from app.config import get_settings
from app.modules.research.checkpointing.schema import (
    ensure_checkpoint_schema,
    is_postgresql_url,
)


def main() -> int:
    """Initialize LangGraph checkpoint schema idempotently under PG advisory lock."""
    settings = get_settings()
    if not is_postgresql_url(settings.DATABASE_URL):
        print(
            "Error: DATABASE_URL must point to PostgreSQL to initialize checkpoint tables.",
            file=sys.stderr,
        )
        return 1
    version = ensure_checkpoint_schema(settings.DATABASE_URL)
    print(f"LangGraph checkpoint schema initialized at version {version}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

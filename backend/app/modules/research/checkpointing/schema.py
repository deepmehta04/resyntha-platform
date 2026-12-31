"""Controlled schema setup, rollback, and read-only verification for Postgres checkpoints."""

from __future__ import annotations

from urllib.parse import urlparse

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import dict_row

from app.observability.logger import get_logger

logger = get_logger(__name__)

CHECKPOINT_TABLES: tuple[str, ...] = (
    "checkpoint_migrations",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
)

_SETUP_LOCK_KEY = "resyntha_langgraph_checkpoint_schema_lock"


def is_postgresql_url(database_url: str) -> bool:
    """Return ``True`` when *database_url* targets PostgreSQL."""
    scheme = urlparse(database_url.strip()).scheme.lower()
    return scheme in {
        "postgres",
        "postgresql",
        "postgresql+psycopg",
        "postgresql+psycopg2",
        "postgresql+asyncpg",
    }


def normalize_psycopg_conninfo(database_url: str) -> str:
    """Normalize SQLAlchemy/PostgreSQL URLs into a ``psycopg`` connection string."""
    stripped = database_url.strip()
    if not is_postgresql_url(stripped):
        raise ValueError("PostgreSQL checkpointing requires a PostgreSQL DATABASE_URL")

    for prefix in (
        "postgresql+psycopg://",
        "postgresql+psycopg2://",
        "postgresql+asyncpg://",
        "postgres://",
    ):
        if stripped.startswith(prefix):
            return "postgresql://" + stripped[len(prefix) :]
    return stripped


def ensure_checkpoint_schema(database_url: str) -> int:
    """Run serialized, idempotent ``PostgresSaver.setup()`` under a PG advisory lock.

    Uses ``autocommit=True`` so LangGraph's ``CREATE INDEX CONCURRENTLY`` steps
    succeed safely outside transaction blocks, ``prepare_threshold=0`` for Neon
    / PgBouncer compatibility, and ``pg_advisory_lock`` to prevent concurrent DDL
    races across replicas or scripts.
    """
    conninfo = normalize_psycopg_conninfo(database_url)
    with psycopg.Connection.connect(
        conninfo,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(hashtext(%s))", (_SETUP_LOCK_KEY,))
        try:
            saver = PostgresSaver(conn=conn)
            saver.setup()
            with conn.cursor() as cur:
                cur.execute("SELECT COALESCE(MAX(v), -1) AS max_v FROM checkpoint_migrations")
                row = cur.fetchone()
                version = int(row["max_v"]) if row is not None else -1
            logger.info("langgraph_checkpoint_schema_ready", schema_version=version)
            return version
        finally:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_unlock(hashtext(%s))", (_SETUP_LOCK_KEY,))


def drop_checkpoint_schema(database_url: str) -> None:
    """Drop all LangGraph checkpoint tables under advisory lock (migration downgrade)."""
    conninfo = normalize_psycopg_conninfo(database_url)
    with psycopg.Connection.connect(
        conninfo,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(hashtext(%s))", (_SETUP_LOCK_KEY,))
        try:
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS checkpoint_writes CASCADE")
                cur.execute("DROP TABLE IF EXISTS checkpoint_blobs CASCADE")
                cur.execute("DROP TABLE IF EXISTS checkpoints CASCADE")
                cur.execute("DROP TABLE IF EXISTS checkpoint_migrations CASCADE")
            logger.info("langgraph_checkpoint_schema_dropped")
        finally:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_unlock(hashtext(%s))", (_SETUP_LOCK_KEY,))


_CATALOG_REGCLASS_SQL = """
SELECT
    to_regclass('checkpoint_migrations') AS migrations_tbl,
    to_regclass('checkpoints') AS checkpoints_tbl,
    to_regclass('checkpoint_blobs') AS blobs_tbl,
    to_regclass('checkpoint_writes') AS writes_tbl
"""
_MAX_VERSION_SQL = "SELECT COALESCE(MAX(v), -1) AS max_v FROM checkpoint_migrations"


def _evaluate_schema_catalog(
    reg: dict[str, object] | None,
    current_v: int | None,
) -> tuple[bool, str | None]:
    if reg is None:
        return False, "unable to inspect PostgreSQL checkpoint catalog"

    missing = [
        name
        for key, name in (
            ("migrations_tbl", "checkpoint_migrations"),
            ("checkpoints_tbl", "checkpoints"),
            ("blobs_tbl", "checkpoint_blobs"),
            ("writes_tbl", "checkpoint_writes"),
        )
        if reg.get(key) is None
    ]
    if missing:
        return (
            False,
            f"LangGraph checkpoint tables missing ({', '.join(missing)}); "
            "run 'alembic upgrade head' or 'python -m app.modules.research.checkpointing.setup'",
        )

    expected_min_version = len(PostgresSaver.MIGRATIONS) - 1
    version = -1 if current_v is None else int(current_v)
    if version < expected_min_version:
        return (
            False,
            "LangGraph checkpoint schema out of date "
            f"(current={version}, expected>={expected_min_version})",
        )
    return True, None


async def check_checkpoint_schema_ready(conn: AsyncConnection) -> tuple[bool, str | None]:
    """Read-only check verifying required LangGraph checkpoint tables & version exist.

    Safe to call from every API and worker replica on startup without issuing DDL.
    """
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(_CATALOG_REGCLASS_SQL)
        reg = await cur.fetchone()
        if reg is None or any(
            reg.get(k) is None
            for k in ("migrations_tbl", "checkpoints_tbl", "blobs_tbl", "writes_tbl")
        ):
            return _evaluate_schema_catalog(reg, None)

        await cur.execute(_MAX_VERSION_SQL)
        ver_row = await cur.fetchone()
        current_v = int(ver_row["max_v"]) if ver_row is not None else -1
        return _evaluate_schema_catalog(reg, current_v)


def check_checkpoint_schema_ready_sync(database_url: str) -> tuple[bool, str | None]:
    """Synchronous variant of ``check_checkpoint_schema_ready`` for health/tests."""
    conninfo = normalize_psycopg_conninfo(database_url)
    with (
        psycopg.Connection.connect(
            conninfo,
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(_CATALOG_REGCLASS_SQL)
        reg = cur.fetchone()
        if reg is None or any(
            reg.get(k) is None
            for k in ("migrations_tbl", "checkpoints_tbl", "blobs_tbl", "writes_tbl")
        ):
            return _evaluate_schema_catalog(reg, None)

        cur.execute(_MAX_VERSION_SQL)
        ver_row = cur.fetchone()
        current_v = int(ver_row["max_v"]) if ver_row is not None else -1
        return _evaluate_schema_catalog(reg, current_v)

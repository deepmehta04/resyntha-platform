"""Database connectivity and migration-readiness checks.

Provides:
  - ``check_database`` — executes ``SELECT 1`` and returns ``True``/``False``.
  - ``check_database_schema`` — verifies that the live database's
    ``alembic_version`` matches the codebase Alembic script heads.
"""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, text

from app.config import get_settings
from app.database.session import engine


def _resolve_alembic_paths() -> tuple[Path, Path] | None:
    """Locate ``alembic.ini`` and its script directory regardless of CWD."""
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parents[2],
        Path("/app"),
    ]
    for root in candidates:
        ini_path = root / "alembic.ini"
        script_dir = root / "alembic"
        if ini_path.is_file() and script_dir.is_dir():
            return ini_path, script_dir
    return None


def check_database() -> bool:
    """Return ``True`` if the database is reachable, ``False`` otherwise."""
    try:
        with engine.connect() as conn, conn.begin():
            if conn.dialect.name == "postgresql":
                conn.execute(text("SET LOCAL statement_timeout = 5000"))
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def check_database_schema() -> tuple[bool, str | None]:
    """Verify the database schema revision matches Alembic's head revision(s).

    Returns ``(True, None)`` when current database heads match expected
    Alembic heads. On non-production SQLite databases created directly via
    ``Base.metadata.create_all()`` without ``alembic_version``, returns
    ``(True, None)`` so local SQLite test harnesses stay compatible.
    """
    paths = _resolve_alembic_paths()
    if paths is None:
        return False, "alembic migration metadata not found"

    ini_path, script_dir = paths
    cfg = Config(str(ini_path))
    cfg.set_main_option("script_location", str(script_dir))
    expected_heads = tuple(sorted(ScriptDirectory.from_config(cfg).get_heads()))

    try:
        with engine.connect() as conn, conn.begin():
            if conn.dialect.name == "postgresql":
                conn.execute(text("SET LOCAL statement_timeout = 5000"))
            dialect = conn.dialect.name
            has_version_table = inspect(conn).has_table("alembic_version")
            if not has_version_table:
                if dialect == "sqlite" and not get_settings().ENVIRONMENT.is_production:
                    return True, None
                return False, "alembic_version table is missing (migrations not applied)"

            context = MigrationContext.configure(conn)
            current_heads = tuple(sorted(context.get_current_heads()))
    except Exception as exc:  # noqa: BLE001
        return False, f"schema check failed: {str(exc).splitlines()[0][:200]}"

    if current_heads != expected_heads:
        current_str = ",".join(current_heads) or "none"
        expected_str = ",".join(expected_heads) or "none"
        return (
            False,
            f"database schema revision mismatch (current={current_str}, expected={expected_str})",
        )

    return True, None

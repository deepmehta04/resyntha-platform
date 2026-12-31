"""Managed process-wide PostgreSQL checkpointer lifecycle and pool manager."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable

from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import Settings, get_settings
from app.modules.research.checkpointing.fenced_saver import FencedPostgresCheckpointSaver
from app.modules.research.checkpointing.identity import (
    DEFAULT_CHECKPOINT_NS,
    WorkflowIdentity,
    derive_thread_id,
)
from app.modules.research.checkpointing.schema import (
    check_checkpoint_schema_ready,
    is_postgresql_url,
    normalize_psycopg_conninfo,
)
from app.observability.logger import get_logger

logger = get_logger(__name__)


class PostgresCheckpointManager:
    """Owns one ``AsyncConnectionPool`` + ``AsyncPostgresSaver`` for a process."""

    def __init__(
        self,
        *,
        database_url: str,
        min_size: int = 1,
        max_size: int = 5,
        timeout: float = 10.0,
    ) -> None:
        self._conninfo = normalize_psycopg_conninfo(database_url)
        self._min_size = min_size
        self._max_size = max_size
        self._timeout = timeout
        self._pool: AsyncConnectionPool[AsyncConnection[DictRow]] | None = None
        self._saver: AsyncPostgresSaver | None = None
        self._lock = asyncio.Lock()

    @property
    def is_initialized(self) -> bool:
        return self._pool is not None and self._saver is not None

    @property
    def pool(self) -> AsyncConnectionPool[AsyncConnection[DictRow]]:
        if self._pool is None:
            raise RuntimeError("PostgresCheckpointManager is not initialized")
        return self._pool

    async def initialize(self) -> None:
        """Open the shared pool and verify checkpoint schema readiness (read-only)."""
        async with self._lock:
            if self.is_initialized:
                return

            pool: AsyncConnectionPool[AsyncConnection[DictRow]] = AsyncConnectionPool(
                conninfo=self._conninfo,
                min_size=self._min_size,
                max_size=self._max_size,
                timeout=self._timeout,
                open=False,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                },
            )
            try:
                await pool.open(wait=True, timeout=self._timeout)
                async with pool.connection() as conn:
                    ready, reason = await check_checkpoint_schema_ready(conn)
                    if not ready:
                        raise RuntimeError(reason or "LangGraph checkpoint schema not ready")
                self._pool = pool
                self._saver = AsyncPostgresSaver(conn=pool)
                logger.info(
                    "postgres_checkpointer_initialized",
                    min_size=self._min_size,
                    max_size=self._max_size,
                )
            except Exception:
                await pool.close()
                self._pool = None
                self._saver = None
                raise

    async def close(self) -> None:
        """Gracefully close the underlying connection pool."""
        async with self._lock:
            pool = self._pool
            self._pool = None
            self._saver = None
            if pool is not None:
                await pool.close()
                logger.info("postgres_checkpointer_closed")

    def get_saver(self) -> AsyncPostgresSaver:
        if self._saver is None:
            raise RuntimeError("PostgresCheckpointManager is not initialized")
        return self._saver

    def create_execution_saver(
        self,
        *,
        identity: WorkflowIdentity,
        fast_abort_check: Callable[[], None] | None = None,
    ) -> FencedPostgresCheckpointSaver:
        """Return a per-execution fenced wrapper sharing this manager's pool."""
        if self._pool is None or self._saver is None:
            raise RuntimeError("PostgresCheckpointManager is not initialized")
        return FencedPostgresCheckpointSaver(
            delegate=self._saver,
            pool=self._pool,
            identity=identity,
            ownership=identity.ownership,
            fast_abort_check=fast_abort_check,
        )

    async def aget_execution_checkpoint(
        self,
        *,
        execution_id: uuid.UUID,
        investigation_id: uuid.UUID,
    ) -> CheckpointTuple | None:
        """Inspect the latest checkpoint for a given logical execution."""
        saver = self.get_saver()
        thread_id = derive_thread_id(execution_id, investigation_id=investigation_id)
        return await saver.aget_tuple(
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": DEFAULT_CHECKPOINT_NS,
                }
            }
        )

    async def alist_execution_checkpoints(
        self,
        *,
        execution_id: uuid.UUID,
        investigation_id: uuid.UUID,
        limit: int | None = None,
    ) -> list[CheckpointTuple]:
        """List stored checkpoints for an execution newest-first."""
        saver = self.get_saver()
        thread_id = derive_thread_id(execution_id, investigation_id=investigation_id)
        items: list[CheckpointTuple] = []
        async for tup in saver.alist(
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": DEFAULT_CHECKPOINT_NS,
                }
            },
            limit=limit,
        ):
            items.append(tup)
        return items


_manager: PostgresCheckpointManager | None = None


async def initialize_checkpointer(
    settings: Settings | None = None,
) -> PostgresCheckpointManager | None:
    """Initialize the shared PostgreSQL checkpointer when enabled and supported."""
    global _manager
    if settings is None:
        settings = get_settings()

    if not settings.AGENTIC_CHECKPOINT_ENABLED:
        return None

    if not is_postgresql_url(settings.DATABASE_URL):
        raise RuntimeError("AGENTIC_CHECKPOINT_ENABLED requires a PostgreSQL DATABASE_URL")

    expected_conninfo = normalize_psycopg_conninfo(settings.DATABASE_URL)
    if _manager is not None and _manager._conninfo != expected_conninfo:
        await _manager.close()
        _manager = None

    if _manager is None:
        _manager = PostgresCheckpointManager(
            database_url=settings.DATABASE_URL,
            min_size=settings.AGENTIC_CHECKPOINT_POOL_MIN_SIZE,
            max_size=settings.AGENTIC_CHECKPOINT_POOL_MAX_SIZE,
            timeout=settings.AGENTIC_CHECKPOINT_POOL_TIMEOUT,
        )
    await _manager.initialize()
    return _manager


def get_checkpoint_manager() -> PostgresCheckpointManager | None:
    """Return the active process-wide checkpointer manager, if initialized."""
    return _manager


async def close_checkpointer() -> None:
    """Close and clear the process-wide checkpointer manager."""
    global _manager
    mgr = _manager
    _manager = None
    if mgr is not None:
        await mgr.close()


def reset_checkpointer_for_tests() -> None:
    """Reset module singleton cleanly between synchronous test cases."""
    global _manager
    _manager = None

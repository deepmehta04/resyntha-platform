"""Ownership-fenced LangGraph checkpoint saver wrappers.

Standard ``AsyncPostgresSaver`` performs unconditional upserts into
``checkpoints``, ``checkpoint_blobs``, and ``checkpoint_writes``.  Without an
application fence, a stalled worker whose lease expired or was reclaimed by a
newer worker could continue advancing checkpoint state for the same ``thread_id``.

``FencedPostgresCheckpointSaver`` closes that gap at the PostgreSQL transaction
boundary: every ``aput`` and ``aput_writes`` locks the parent ``executions``
row ``FOR UPDATE``, verifies ``status = 'RUNNING'``, matching ``owner_token``
and ``ownership_version``, and ``lease_expires_at > clock_timestamp()``, and
executes the checkpoint write inside that exact transaction so stale owners roll
back atomically with zero persisted checkpoint rows.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, cast

from langchain_core.runnables import ConfigurableFieldSpec, RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
)
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from app.modules.execution.domain.models import ExecutionStatus
from app.modules.execution.exceptions import (
    ExecutionCancelledError,
    StaleOwnershipError,
)
from app.modules.execution.ownership import ExecutionOwnershipContext
from app.modules.research.checkpointing.identity import WorkflowIdentity

_VERIFY_OWNERSHIP_FOR_UPDATE_SQL = """
SELECT
    status::text AS status,
    owner_token,
    ownership_version,
    lease_expires_at,
    clock_timestamp() AS db_now
FROM executions
WHERE id = %s
FOR UPDATE
"""


async def _verify_ownership_in_tx(
    conn: AsyncConnection[DictRow],
    ownership: ExecutionOwnershipContext,
) -> None:
    """Lock ``executions.id`` ``FOR UPDATE`` and validate active worker lease."""
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(_VERIFY_OWNERSHIP_FOR_UPDATE_SQL, (ownership.execution_id,))
        row = await cur.fetchone()

    if row is None:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            reason="execution_not_found",
        )

    exec_status = str(row["status"])
    current_token = row["owner_token"]
    current_version = int(row["ownership_version"])
    lease_expires_at: datetime | None = row["lease_expires_at"]
    db_now: datetime = row["db_now"]

    if exec_status == ExecutionStatus.CANCELLED.name:
        raise ExecutionCancelledError(ownership.execution_id)
    if exec_status != ExecutionStatus.RUNNING.name:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            actual_version=current_version,
            reason=f"execution_not_running:{exec_status.lower()}",
        )
    if current_token != ownership.owner_token or current_version != ownership.ownership_version:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            actual_version=current_version,
            reason="fencing_token_mismatch",
        )
    if lease_expires_at is None:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            actual_version=current_version,
            reason="lease_missing",
        )

    expires_utc = (
        lease_expires_at
        if lease_expires_at.tzinfo is not None
        else lease_expires_at.replace(tzinfo=UTC)
    )
    now_utc = db_now if db_now.tzinfo is not None else db_now.replace(tzinfo=UTC)
    if expires_utc <= now_utc:
        raise StaleOwnershipError(
            ownership.execution_id,
            owner_token=ownership.owner_token,
            expected_version=ownership.ownership_version,
            actual_version=current_version,
            reason="lease_expired",
        )


def _assert_thread_id_value(thread_id: object, identity: WorkflowIdentity) -> None:
    if not isinstance(thread_id, str) or thread_id != identity.thread_id:
        raise PermissionError(
            "Checkpoint access rejected across thread boundary: "
            f"expected {identity.thread_id!r}, got {thread_id!r}"
        )


def _assert_thread_boundary(
    config: RunnableConfig | None,
    identity: WorkflowIdentity,
) -> None:
    configurable = (config or {}).get("configurable") or {}
    _assert_thread_id_value(configurable.get("thread_id"), identity)


def _merge_checkpoint_metadata(
    metadata: CheckpointMetadata,
    identity: WorkflowIdentity,
) -> CheckpointMetadata:
    merged = dict(metadata)
    merged.update(identity.checkpoint_metadata())
    return cast(CheckpointMetadata, merged)


class FencedPostgresCheckpointSaver(BaseCheckpointSaver[str]):
    """PostgreSQL checkpointer enforcing per-execution lease & token fencing."""

    def __init__(
        self,
        *,
        delegate: AsyncPostgresSaver,
        pool: AsyncConnectionPool[AsyncConnection[DictRow]],
        identity: WorkflowIdentity,
        ownership: ExecutionOwnershipContext | None = None,
        fast_abort_check: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(serde=delegate.serde)
        self._delegate = delegate
        self._pool = pool
        self._identity = identity
        self._ownership = ownership if ownership is not None else identity.ownership
        self._fast_abort_check = fast_abort_check

    @property
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        return self._delegate.config_specs

    def get_next_version(self, current: str | None, channel: None) -> str:
        return self._delegate.get_next_version(current, channel)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        _assert_thread_boundary(config, self._identity)
        return await self._delegate.aget_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        _assert_thread_boundary(config, self._identity)
        async for item in self._delegate.alist(config, filter=filter, before=before, limit=limit):
            yield item

    async def aget_delta_channel_history(
        self,
        *,
        config: RunnableConfig,
        channels: Sequence[str],
    ) -> Mapping[str, DeltaChannelHistory]:
        _assert_thread_boundary(config, self._identity)
        return await self._delegate.aget_delta_channel_history(config=config, channels=channels)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        _assert_thread_boundary(config, self._identity)
        if self._fast_abort_check is not None:
            self._fast_abort_check()

        stamped_metadata = _merge_checkpoint_metadata(metadata, self._identity)
        async with self._pool.connection() as conn, conn.transaction():
            if self._ownership is not None:
                await _verify_ownership_in_tx(conn, self._ownership)
            tx_saver = AsyncPostgresSaver(conn=conn, serde=self._delegate.serde)
            tx_saver.supports_pipeline = False
            return await tx_saver.aput(config, checkpoint, stamped_metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        _assert_thread_boundary(config, self._identity)
        if self._fast_abort_check is not None:
            self._fast_abort_check()

        async with self._pool.connection() as conn, conn.transaction():
            if self._ownership is not None:
                await _verify_ownership_in_tx(conn, self._ownership)
            tx_saver = AsyncPostgresSaver(conn=conn, serde=self._delegate.serde)
            tx_saver.supports_pipeline = False
            await tx_saver.aput_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        _assert_thread_id_value(thread_id, self._identity)
        if self._fast_abort_check is not None:
            self._fast_abort_check()
        async with self._pool.connection() as conn, conn.transaction():
            if self._ownership is not None:
                await _verify_ownership_in_tx(conn, self._ownership)
            tx_saver = AsyncPostgresSaver(conn=conn, serde=self._delegate.serde)
            tx_saver.supports_pipeline = False
            await tx_saver.adelete_thread(thread_id)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        _assert_thread_boundary(config, self._identity)
        return self._delegate.get_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        _assert_thread_boundary(config, self._identity)
        return self._delegate.list(config, filter=filter, before=before, limit=limit)


class FencedGuardCheckpointSaver(BaseCheckpointSaver[Any]):
    """Checkpointer adapter applying an arbitrary guard check around a delegate saver.

    Intended for unit tests wrapping non-PostgreSQL checkpointers (e.g.
    ``InMemorySaver``) with ownership / cancellation guards.
    """

    def __init__(
        self,
        *,
        delegate: BaseCheckpointSaver[Any],
        identity: WorkflowIdentity,
        guard_fn: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(serde=delegate.serde)
        self._delegate = delegate
        self._identity = identity
        self._guard_fn = guard_fn

    @property
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        return self._delegate.config_specs

    def get_next_version(self, current: Any | None, channel: None) -> Any:
        return self._delegate.get_next_version(current, channel)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        _assert_thread_boundary(config, self._identity)
        return await self._delegate.aget_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        _assert_thread_boundary(config, self._identity)
        async for item in self._delegate.alist(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        _assert_thread_boundary(config, self._identity)
        if self._guard_fn is not None:
            self._guard_fn()
        stamped = _merge_checkpoint_metadata(metadata, self._identity)
        return await self._delegate.aput(config, checkpoint, stamped, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        _assert_thread_boundary(config, self._identity)
        if self._guard_fn is not None:
            self._guard_fn()
        await self._delegate.aput_writes(config, writes, task_id, task_path)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        _assert_thread_boundary(config, self._identity)
        return self._delegate.get_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        _assert_thread_boundary(config, self._identity)
        return self._delegate.list(config, filter=filter, before=before, limit=limit)

# ADR-0005: Durable PostgreSQL Checkpointing Foundation (Phase 3A)

- **Status:** Accepted / Implemented (Feature-Flagged Off by Default)
- **Date:** 2026-12-31
- **Builds On:** [ADR-0001](./0001-langgraph-orchestration.md), [ADR-0002](./0002-execution-ownership-and-agent-contracts.md), [ADR-0003](./0003-bounded-agentic-workflow.md)
- **Dependencies Added:** `langgraph-checkpoint-postgres>=3.3,<4.0` (`3.3.1` verified), `psycopg-pool>=3.2,<4.0` (`3.3.4` verified) on `langgraph==1.3.6`, `langgraph-checkpoint==4.4.2`, `psycopg[binary]==3.3.11`

---

## 1. Scope & Intent

Phase 3A adds **PostgreSQL-backed durable LangGraph checkpointing** behind `AGENTIC_CHECKPOINT_ENABLED` (default `false`) while preserving `RESEARCH_WORKFLOW_MODE=legacy` as the default execution path. It establishes persistent workflow inspection and ownership-fenced checkpoint writes; human approval endpoints, `WAITING_FOR_APPROVAL`, and automatic crash-point resumption (`ainvoke(None, ...)`) remain intentionally deferred to Phase 3B.

---

## 2. Deterministic Workflow Identity

- **`thread_id` (`app/modules/research/checkpointing/identity.py`):**
  - Tracked executions (`execution_id is not None`): `resyntha:research:exec:<execution_id>`. Worker restarts and recovery re-enqueues for the same logical execution always target the exact same `thread_id`, whereas any subsequent execution for the same investigation receives a new `execution_id` (`uq_executions_active_per_investigation` permits at most one active `PENDING`/`RUNNING` execution per investigation) and never collides with historical checkpoints.
  - Ephemeral untracked runs (`execution_id is None`): `resyntha:research:inv:<investigation_id>:ephemeral:<uuid>`.
- **`checkpoint_ns`:** `""` (`DEFAULT_CHECKPOINT_NS`). LangGraph root `StateGraph` instances normalize root checkpoints to `""`; non-empty namespaces are reserved for future subgraphs.
- **Stamped Checkpoint Metadata:** Every saved checkpoint merges `workflow_namespace="research_v1"`, `workflow_mode="agentic"`, `investigation_id`, `execution_id`, `thread_id`, `owner_token`, `ownership_version`, and `attempt_number`.
- **Compact State (`AgenticResearchState`):** Stores only UUID strings, primitive counters, and bounded JSON-serializable dicts/lists; DB sessions, locks, clients, and providers remain in `AgenticWorkflowDependencies`.

---

## 3. Managed Pool Lifecycle & Non-Blocking Node DB Access

- **`PostgresCheckpointManager` (`app/modules/research/checkpointing/manager.py`):**
  - Maintains one shared `psycopg_pool.AsyncConnectionPool` per process (`AGENTIC_CHECKPOINT_POOL_MIN_SIZE=1`, `max_size=5`, `timeout=10.0`) configured with `kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}` for Neon/PgBouncer transaction-pooling compatibility.
  - Initialized once during FastAPI startup (`app/bootstrap/startup.py`) and ARQ worker `WorkerSettings.on_startup` (`app/workers/worker.py`) when `AGENTIC_CHECKPOINT_ENABLED=true`, and closed cleanly during shutdown (`shutdown_services`, `shutdown_worker`).
  - Performs **read-only schema verification** (`check_checkpoint_schema_ready`) at startup — never concurrent DDL from replicas.
- **Event-loop safety (`app/modules/research/workflow/nodes.py`):** Sync SQLAlchemy guards (`_acheck_guard`), paper persistence (`PaperService`), citation corpus lookups, and artifact persistence (`ArtifactService`) execute inside `asyncio.to_thread()` with scoped sessions so overlapping async checkpoint commits and sync `FOR UPDATE` row locks cannot deadlock the event loop.

---

## 4. Schema Management & Alembic Integration

- **Tables introduced by `langgraph-checkpoint-postgres==3.3.1` (`MIGRATIONS[0..9]`):**
  - `checkpoint_migrations` (`v INTEGER PRIMARY KEY`, latest version `9`)
  - `checkpoints` (`PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)`, `checkpoints_thread_id_idx` via `CREATE INDEX CONCURRENTLY`)
  - `checkpoint_blobs` (`PRIMARY KEY (thread_id, checkpoint_ns, channel, version)`, `checkpoint_blobs_thread_id_idx` via `CREATE INDEX CONCURRENTLY`)
  - `checkpoint_writes` (`PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)`, `task_path TEXT NOT NULL DEFAULT ''`, `checkpoint_writes_thread_id_idx` via `CREATE INDEX CONCURRENTLY`)
- **Controlled initialization:** Alembic revision `5f1b6d843b35` calls `ensure_checkpoint_schema(url)` on PostgreSQL binds, which acquires PostgreSQL session advisory lock `pg_advisory_lock(hashtext('resyntha_langgraph_checkpoint_schema_lock'))` on an `autocommit=True` connection and runs `PostgresSaver.setup()` safely outside multi-replica startup. Standalone CLI: `python -m app.modules.research.checkpointing.setup`. `alembic/env.py` excludes the 4 tables from autogenerate diffs. **Warning — Destructive Downgrade:** `alembic downgrade 5f1b6d843b34` drops all 4 checkpoint tables (`CASCADE`) and permanently deletes stored checkpoint history.

---

## 5. Ownership, Write Fencing & Known Limitations

- **`FencedPostgresCheckpointSaver` (`app/modules/research/checkpointing/fenced_saver.py`):**
  - Standard `AsyncPostgresSaver` performs unconditional upserts with zero awareness of application leases.
  - Our wrapper enforces per-execution thread boundaries (`_assert_thread_boundary` rejecting reads, lists, writes, or deletes targeting any other `thread_id`), executes an optional in-memory heartbeat abort check, then opens a single `conn.transaction()` that acquires `SELECT status::text, owner_token, ownership_version, lease_expires_at, clock_timestamp() FROM executions WHERE id = %s FOR UPDATE` before performing `aput` / `aput_writes` inside that same transaction (`supports_pipeline = False`). Expired leases (`lease_expires_at <= db_now`), mismatched `(owner_token, ownership_version)`, or `CANCELLED` rows raise `StaleOwnershipError` / `ExecutionCancelledError` and roll back atomically with zero checkpoint rows written.
- **Serialization, Graph Compatibility & Async Thread/Timeout Assumptions:**
  - `AsyncPostgresSaver` uses `JsonPlusSerializer` (`msgpack` blobs in `checkpoint_blobs` + `JSONB` metadata/checkpoint headers in `checkpoints`), requiring `AgenticResearchState` fields to remain primitive/JSON-serializable. Stored checkpoints encode node names and channel versions tied to the graph topology; checkpoints written on one topology/state version must not be resumed blindly after incompatible graph/state schema changes in future phases.
  - `asyncio.to_thread()` wraps bounded synchronous SQLAlchemy units (`_acheck_guard`, `PaperService`, `InvestigationPaper` lookup, `ArtifactService`), each opening and closing its own `Session` inside the worker thread with `connect_timeout=5`. If an outer coroutine is cancelled while a synchronous thread is mid-query, the thread finishes/rolls back and closes its `Session` in `finally`, while `verify_owned_execution_for_write()` prevents stale commits if ownership expired or transferred. `PostgresCheckpointManager`'s `AsyncConnectionPool` uses `AGENTIC_CHECKPOINT_POOL_TIMEOUT=10.0s` (`autocommit=True`, `prepare_threshold=0`); statement/lock waits otherwise inherit PostgreSQL session defaults.
- **Unresolved / Deferred Limitations (Target for Phase 3B):**
  1. **No automatic partial-graph resumption yet:** `ainvoke(initial_state, ...)` overwrites all `AgenticResearchState` channels and runs from `plan_research`, even when incomplete or completed checkpoints already exist on the `thread_id`. Crashed executions recovered via ARQ never resume mid-graph automatically in Phase 3A, and Phase 3A does not claim exactly-once execution across external LLM/search calls.
  2. **Checkpoint retention / pruning:** No scheduled pruning cron (`aprune`) is enabled yet; checkpoints remain retained for Phase 3B inspection.
  3. **Duplicate-DOI global `Paper` insertion race across separate concurrent investigations:** Unrelated investigations ingesting an identical unpersisted DOI concurrently remain governed by existing `PaperRepository` transaction handling rather than checkpointing.

# ADR-0006: Durable Crash Recovery & Deterministic LangGraph Resumption (Phase 3B)

- **Status:** Accepted / Implemented (Feature-Flagged Under `AGENTIC_CHECKPOINT_ENABLED`)
- **Date:** 2026-12-31
- **Builds On:** [ADR-0002](./0002-execution-ownership-and-agent-contracts.md), [ADR-0003](./0003-bounded-agentic-workflow.md), [ADR-0005](./0005-durable-langgraph-checkpointing.md)

---

## 1. Context

Phase 3A added durable PostgreSQL LangGraph checkpointing (`AsyncPostgresSaver` wrapped in `FencedPostgresCheckpointSaver`), deterministic per-execution thread IDs (`resyntha:research:exec:<execution_id>`), and Alembic migration `5f1b6d843b35`. However, restarted workers still invoked `ainvoke(initial_state)` from node 1 rather than safely inspecting and resuming interrupted supersteps.

Phase 3B enables **deterministic, fenced crash recovery and graph resumption** when `RESEARCH_WORKFLOW_MODE=agentic` and `AGENTIC_CHECKPOINT_ENABLED=true`, while keeping legacy workflows (`RESEARCH_WORKFLOW_MODE=legacy`) and checkpoint-disabled configurations unchanged.

---

## 2. Explicit Recovery Policy (`checkpointing/recovery.py`)

Before executing a graph, `AgenticWorkflowExecutor.run()` calls `inspect_checkpoint_for_recovery()` under the claimed worker's `WorkflowIdentity` and active thread boundary:

| Persisted State Observed | Validation Checks | Decision | Execution Path |
|---|---|---|---|
| No checkpoint (`aget_tuple` returns `None`) | Thread boundary check | `START_FRESH` | `compiled.ainvoke(initial_state, config)` |
| Checkpoint present, `snap.next` non-empty | Envelope, `investigation_id`, `execution_id`, `thread_id`, `checkpoint_ns`, `workflow_namespace`, `graph_version`, required state keys, strict types, semantic invariants & `next_nodes` preconditions | `RESUME_INCOMPLETE` | `compiled.ainvoke(None, config)` from last valid checkpoint (including interrupted `pending_writes`) |
| Checkpoint present, `snap.next` empty (`()`), valid `terminal_outcome` | Same identity/compatibility/schema/semantic checks + non-cancelled `terminal_outcome` + `verify_completed_checkpoint_artifacts()` DB cross-check | `RECONCILE_COMPLETED` | Reuse validated `completed_state` cleanly; run `_finalize_execution()` idempotently with zero LLM/search calls |
| Corrupt msgpack/envelope, missing `terminal_outcome` on `next=()`, missing DB artifact on `RECONCILE_COMPLETED`, identity mismatch, or unsupported `graph_version` / node | Fails fast — **no silent fallback to fresh execution and no blind ARQ retries** | `CheckpointRecoveryError` | Transitions execution to `ExecutionStatus.FAILED` with explicit `failure_reason` (`checkpoint_corrupted`, `checkpoint_identity_mismatch`, `checkpoint_incompatible`) |
| Transient store/DB outage during inspection (`psycopg.Error`, `PoolTimeout`, `PoolClosed`, `TimeoutError`, `OSError`) | Explicitly distinguished from decode errors and re-raised | Worker retry (`Retry`) | Retries under attempt budget without misclassifying DB outages as `checkpoint_corrupted` or falling back to `START_FRESH` |
| Terminal execution in DB (`COMPLETED`, `FAILED`, `CANCELLED`) or checkpoint `terminal_outcome == "cancelled"` | Checked atomically in `retrieval_job` and `claim_execution()` | Abort / Reconcile Cancel | Never claims or resumes terminal executions |

---

## 3. Versioning, Serialization & Context Binding

- **Graph Compatibility Version (`GRAPH_VERSION = "research_v1.0"`):** Stamped into `checkpoint.metadata["graph_version"]` on every checkpoint write (`FencedPostgresCheckpointSaver.aput`) and validated strictly against `SUPPORTED_GRAPH_VERSIONS` prior to resumption.
- **Pure JSON Checkpoint State:** `discover_literature` converts `ValidationResultResponse` (`ValidationStatus` `StrEnum` values) via `.model_dump(mode="json")` before storing `validated_papers` in `AgenticResearchState`, eliminating custom Python enum tags in `msgpack` blobs and maintaining forward compatibility with `LANGGRAPH_STRICT_MSGPACK=true`.
- **Current Attempt Ownership Propagation:** Resumed nodes resolve `ExecutionContextContract` (`_context_from_state`) from active `deps.ownership` (`ownership_version`, `attempt_number`) rather than trusting historical ownership counters embedded inside the initial checkpoint.

---

## 4. Ownership & Replay Side-Effect Boundaries

1. **External LLM & Retrieval Calls (At-Least-Once):** A crash after an LLM/provider response returns and before `FencedPostgresCheckpointSaver.aput` commits will replay that node on recovery. Resyntha explicitly guarantees **at-least-once node execution with fenced idempotent persistence**, not exactly-once external API invocation.
2. **Paper Persistence Replay Safety:** `PaperService.persist_retrieved_papers()` uses batched DOI/title lookup plus `PaperRepository.create_source()` (`(paper_id, provider, provider_identifier)`) and `attach_to_investigation()` (`(investigation_id, paper_id)`) idempotent checks under `verify_owned_execution_for_write()` (`FOR UPDATE`), ensuring crashes after DB commit and before checkpoint commit do not duplicate `InvestigationPaper` or `PaperSource` rows for a retried query.
3. **Artifact Persistence & Finalization:** `ArtifactRepository.upsert_for_execution()` locks per-`(investigation_id, artifact_type, subtype)` via advisory xact lock and performs `ON CONFLICT DO UPDATE` on `(investigation_id, execution_id, artifact_type, subtype)`, preserving artifact UUIDs and monotonically allocated `version` numbers across replays. `_finalize_execution()` remains atomic and fenced. `RECONCILE_COMPLETED` cross-verifies persisted PostgreSQL `Artifact` rows (`verify_completed_checkpoint_artifacts()`) so deleted or contradictory artifacts fail cleanly instead of blindly marking execution `COMPLETED`.
4. **Fenced Checkpoint Writes & Pending Writes:** `FencedPostgresCheckpointSaver` continues verifying `(status='RUNNING', owner_token, ownership_version, lease_expires_at > clock_timestamp())` `FOR UPDATE` inside the checkpoint write transaction so reclaimed workers cannot advance state. Persisted `pending_writes` (`checkpoint_writes`) from interrupted supersteps or failed parallel tasks replay unfinished tasks deterministically via `ainvoke(None, config)` without re-running completed branches.

---

## 5. Observability & Data Redaction

- Worker/recovery logs emit `agentic_checkpoint_recovery_evaluated`, `agentic_workflow_started`, `agentic_workflow_finished`, and `checkpoint_recovery_failed` containing `execution_id`, `investigation_id`, `thread_id`, `checkpoint_id`, `recovery_attempt`, `ownership_version`, `decision`, `next_nodes`, and `failure_reason`.
- `retrieval_job_started` and recovery logs never log `owner_token`, credentials, or research query text.
- Prometheus counter `workflow_checkpoint_resumptions_total(decision, outcome)` tracks recovery decisions without modifying public API schemas (`ExecutionResponse`).

---

## 6. Explicitly Deferred Capabilities

Human-in-the-loop pause/approval (`interrupt()`, `WAITING_FOR_APPROVAL`, approval/reject REST endpoints), checkpoint pruning/retention schedules, and automatic migration across breaking graph topology changes remain out of scope for Phase 3B.

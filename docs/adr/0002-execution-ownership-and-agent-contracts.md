# ADR-0002: Execution Ownership, Lease Recovery, and Typed Agent Contracts

- **Status:** Accepted and Implemented (Phase 2A)
- **Date:** 2026-12-29
- **Supersedes / Implements Portions Of:** [ADR-0001](./0001-langgraph-orchestration.md) (Worker Leases, Fencing Tokens, Side-Effect Protection, and Research Contracts)

---

## 1. Context

Resyntha uses FastAPI as the HTTP application layer, PostgreSQL as persistent system-of-record storage, and ARQ on Redis as the background job queue. ARQ provides **at-least-once** delivery, not **exactly-once** delivery: a worker crash (`SIGKILL`, OOM, spot eviction) or timeout overrun can cause duplicate job delivery, stalled `RUNNING` executions that permanently block future investigation runs, or split-brain writes if an older worker resumes after a replacement worker has already claimed the execution.

In parallel, pipeline stages previously passed untyped dictionaries (`PipelineContext.artifacts` / `metadata`) without unified source provenance, explicit retry ownership, or component classification separating autonomous agents from deterministic services.

---

## 2. Decisions Implemented

### A. Database-Backed Execution Ownership & Active Uniqueness
- **`executions` lease & fencing schema (`5f1b6d843b33`):**
  - `owner_token: VARCHAR(128)` — unique per worker attempt (`{hostname}:{pid}:{nonce}`).
  - `lease_expires_at: TIMESTAMPTZ` — bounded lease horizon (default `WORKER_LEASE_TTL_SECONDS = 120.0`).
  - `heartbeat_at: TIMESTAMPTZ` — last successful lease renewal.
  - `ownership_version: INTEGER DEFAULT 0` — monotonically incremented fencing token on every claim or reclaim.
  - `attempt_number: INTEGER DEFAULT 0` — cumulative worker claim count.
- **Indexes:**
  - `ix_executions_active_lease` on `(status, lease_expires_at)` for indexed stale-execution sweeps.
  - Partial unique index `uq_executions_active_per_investigation` on `(investigation_id) WHERE status IN ('PENDING', 'RUNNING')` so concurrent `POST /investigations/{id}/retrieve` requests cannot create two active executions even when zero active rows exist prior to commit (`ExecutionService.create_execution()` maps `IntegrityError` to HTTP `409 Conflict`).

### B. Atomic Claim, Lease Renewal, Heartbeat, and Fencing
- **Atomic Claim (`ExecutionRepository.claim_execution`):**
  Single SQL `UPDATE executions ... SET status='RUNNING', owner_token=:tok, lease_expires_at=:exp, heartbeat_at=:now, ownership_version=ownership_version+1, attempt_number=attempt_number+1 WHERE id=:id AND (status='PENDING' OR (status='RUNNING' AND (owner_token IS NULL OR lease_expires_at IS NULL OR lease_expires_at < :now))) RETURNING ownership_version, attempt_number`.
  Two workers racing to claim the same execution serialize on PostgreSQL's row lock; only one receives a row back, and duplicate ARQ deliveries exit cleanly with zero side effects.
- **Isolated-Session Heartbeat (`_lease_heartbeat_loop`):**
  Runs every `WORKER_HEARTBEAT_INTERVAL_SECONDS` (`30.0s`) inside `retrieval_job`, opening its own short `session_scope()` per tick via `asyncio.to_thread()` (never sharing the pipeline worker's `Session`). Isolated transient DB errors during a single heartbeat log `lease_heartbeat_error` and retry on the next tick within the `120s` lease window rather than aborting healthy runs on momentary network blips; if `renew_lease()` updates 0 rows (lease reclaimed, expired, or cancelled), it sets `ownership_lost_event`, immediately cancelling the in-flight pipeline asyncio task and verifying before every stage in `PipelineRunner` (`guard_fn`).
- **Write-Path Row-Level Fencing (`verify_owned_execution_for_write`):**
  Fencing the `executions` row alone leaves child tables exposed to stale writers. Every worker write path — `ArtifactRepository.upsert_for_execution` (plus all artifact builders), `ExtractionRepository.upsert`, `ExecutionStageService`, `PaperService.persist_retrieved_papers`, `TimelineService.record_event`, `ExecutionService.update_execution` / `update_metadata`, and `_finalize_execution` — accepts `ExecutionOwnershipContext` and locks the parent `executions` row `FOR UPDATE` inside its transaction before mutating records. On PostgreSQL, it checks `status == 'RUNNING'`, matching `(owner_token, ownership_version)`, and `lease_expires_at > func.clock_timestamp()` (wall-clock statement time rather than transaction-start `now()` so long transactions cannot bypass expiry), raising `StaleOwnershipError` or `ExecutionCancelledError` when expired, cancelled, or fenced out.
- **Mutually Exclusive Terminal Transitions:**
  API status updates (`ExecutionService.update_execution`) and worker/recovery finalizers (`_finalize_execution`) acquire `FOR UPDATE` on the `executions` row before validating `_ALLOWED_TRANSITIONS`, preventing concurrent completion vs cancellation or competing terminal transitions from overwriting a terminal status under PostgreSQL `READ COMMITTED`.

### C. Explicit Execution State Machine

```
PENDING ──(claim_execution)──────────────▶ RUNNING
PENDING ──(enqueue_failed / abort)───────▶ FAILED
PENDING ──(reconcile all stages done)────▶ COMPLETED
PENDING ──(API cancel)───────────────────▶ CANCELLED
RUNNING ──(heartbeat renew / reclaim)────▶ RUNNING   (ownership_version += 1)
RUNNING ──(pipeline success, fenced)─────▶ COMPLETED
RUNNING ──(pipeline/max retry fail)──────▶ FAILED
RUNNING ──(API cancel / guard detected)──▶ CANCELLED
```

- **Terminal protection:** `COMPLETED`, `FAILED`, and `CANCELLED` can never transition back to `PENDING` or `RUNNING` (`_ALLOWED_TRANSITIONS` enforces HTTP `409 Conflict`, and `claim_execution()` excludes terminal states).
- **Deferred states:** `WAITING_FOR_APPROVAL` and `EXPIRED` are intentionally deferred to Milestone 3 (human-in-the-loop approval). Expired leases today either recover into `RUNNING` (`attempt_number < MAX_RETRIES`) or finalize cleanly as `FAILED`.

### D. Stale Execution Recovery (`ExecutionRecoveryService` + ARQ Cron)
- **Chosen Strategy:** Periodic ARQ cron sweep (`recover_stale_executions_job` on `WorkerSettings.cron_jobs` running every minute) + lease-expiry reclaim on duplicate ARQ delivery. Zero extra distributed lock servers, Celery, or Temporal infrastructure required.
- **Recovery cases on expired or unleased `RUNNING` rows (`lease_expires_at IS NULL OR lease_expires_at < clock_timestamp()`, handled one locked row per transaction via `FOR UPDATE SKIP LOCKED`):**
  1. All expected pipeline stages are terminal → finalize atomically (`COMPLETED` or `FAILED`) without re-running stages.
  2. `attempt_number >= MAX_RETRIES` or query metadata missing → finalize atomically as `FAILED`.
  3. Mid-pipeline crash within retry budget → `stage_for_requeue()` clears `owner_token = NULL`, increments `ownership_version` (immediately fencing stalled worker), extends `lease_expires_at` by a `30s` recovery grace window (preventing concurrent cron sweeps from double-enqueuing), commits, and enqueues `retrieval_job` (`enqueue_retrieval` uses ARQ auto-generated UUID job IDs so no `_job_id` deduplication suppresses recovery). If Redis enqueue fails, `expire_requeue_grace()` guarded by `(status='RUNNING', owner_token IS NULL, ownership_version=new_version)` resets `lease_expires_at` immediately so the next sweep retries without waiting out the grace period (and a crash between commit and reset falls back cleanly once the 30s grace lapses).
- **Combined retry budget:** `retrieval_job` computes `effective_attempt = max(job_try, ownership.attempt_number)` against `MAX_RETRIES = 4` so recovery re-enqueues (which reset ARQ `job_try` to `1`) cannot reset the cumulative retry budget, and ARQ `max_tries` exhaustion leaves expired `attempt_number >= 4` executions for deterministic `FAILED` cleanup by `ExecutionRecoveryService`.
- **Transient ARQ retries (`Retry(defer=delay)`):** Before raising `arq.Retry`, `retrieval_job` calls `stage_for_requeue(..., grace_seconds=delay + WORKER_LEASE_TTL_SECONDS)` so the scheduled retry is immediately claimable before the prior 120s TTL elapses.

### E. Typed Agent & Service Contracts (`app/contracts/`)
- Separates capabilities explicitly via `ContractComponentKind` (`AGENT`, `LLM_SERVICE`, `DETERMINISTIC_SERVICE`, `EXTERNAL_CLIENT`, `PERSISTENCE_SERVICE`, `ORCHESTRATOR`) and `COMPONENT_BOUNDARIES` registry:
  - **Agents (Contracts ready; graph pilot deferred):** `ResearchPlanInput`/`ResearchPlanOutput`, `QueryGenerationInput`/`QueryGenerationOutput`, `SynthesisInput`/`ResearchSynthesisOutput`.
  - **External / LLM / Deterministic services (Adapted via `*_contract()` methods):** `SourceDiscovery*`, `SourceRanking*`, `EvidenceValidation*`, `EvidenceExtraction*`, `CitationVerification*`, `GapAnalysis*`, `ReportGeneration*`.
- Composes existing domain models (`Paper`, `ValidatedPaper`, `ExtractionOutput`, `ResearchLandscape`, `ResearchGapReport`, `LLMUsage`) without duplication; adds `ExecutionContextContract`, `SourceProvenance`, `ContractError(retryable=...)`, `ConfidenceScore`, and `schema_version`.

### F. Structured Outputs and Layered Retry Ownership
- Added `LLMCapabilities` (`supports_native_json_schema`, `supports_json_mode`, `supports_tool_calling`, `supports_streaming`, `min_structured_max_tokens`) to `BaseLLMProvider`, `GroqProvider` (`min_structured_max_tokens=512` for reasoning models like `openai/gpt-oss-120b`), and `OpenAIProvider` (aligned permanent 4xx fail-fast behavior).
- **Explicit Retry Ownership:**
  - `Provider` (`GroqProvider` / `OpenAIProvider`): rate limits (`429`), timeouts, malformed JSON/schema retries (`max_retries=3`), fail-fast on permanent `4xx`.
  - `Service` (`ExtractionService`): per-paper failure isolation into `ExtractionFailure` so one bad paper yields `PARTIAL_SUCCESS` instead of failing a batch.
  - `PipelineRunner`: stage-level transient exception / `PipelineResult.RETRY` policy (`max_retries=2`), while immediately propagating `ExecutionOwnershipError` and `asyncio.CancelledError`.
  - `Worker` (`retrieval_job` + `ExecutionRecoveryService`): infrastructure/crash retries (`MAX_RETRIES=4`) bounded by leases and fencing tokens.

---

## 3. Alternatives Considered & Trade-Offs

| Alternative | Why Rejected for Resyntha's Current Scale |
|---|---|
| **Redis Redlock / distributed lock library** | Adds split-clock failure modes and separate lock state that can drift from PostgreSQL `executions` rows; row-level `FOR UPDATE` + `ownership_version` keeps state and locks transactional in one database. |
| **Temporal / Celery replacement** | Rewrites existing ARQ worker and FastAPI dependencies unnecessarily when ARQ + PostgreSQL leases satisfy at-least-once recovery cleanly. |
| **Fencing only the `executions` row** | Insufficient because stalled workers could still overwrite newer `artifacts`, `extracted_knowledge`, or `execution_stages` rows between execution checks. |

---

## 4. Compatibility with Future LangGraph Integration

- The PostgreSQL `executions` table remains the **single authoritative source** for execution ownership, active status, cancellation, and leases.
- Future LangGraph `checkpoints` tables (Milestone 3) will store internal graph superstep state keyed by `thread_id = str(execution_id)` inside worker runs already gated by `ExecutionOwnershipContext` and `verify_owned_execution_for_write`, never forming a second competing execution state machine.

---

## 5. Known Limitations & Production Deployment Ordering

1. **Migration ordering & legacy execution behavior (`5f1b6d843b33`):** Migrations `5f1b6d843b32` and `5f1b6d843b33` (`alembic upgrade head`) must complete before rolling out updated API and worker processes. Surviving legacy `COMPLETED`/`FAILED`/`CANCELLED` and `PENDING` rows remain unchanged (legacy `PENDING` remains claimable if its ARQ job exists); any colliding duplicate active `PENDING`/`RUNNING` rows per investigation are **irreversibly** marked `FAILED` with `metadata.migration_note`; surviving legacy `RUNNING` rows receive `lease_expires_at = clock_timestamp() + interval '120 seconds'` (and `list_stale_running` matches `lease_expires_at IS NULL`) so orphaned runs cannot remain stranded.
2. **Active pipeline contract integration boundary:** Typed `*_contract()` adapters exist on `RetrievalService`, `ValidationService`, `ExtractionService`, and `GapDetectionService`; however, the active 9-stage `PipelineRunner` (`app/pipeline/stages/*.py`) still exchanges untyped values via `PipelineContext.artifacts`/`metadata` until Milestone 2B/3 graph migration.
3. **At-least-once semantics & deferred features:** Mid-stage external side effects remain at-least-once; DB persistence is idempotent and fenced. Human approval (`WAITING_FOR_APPROVAL`) and LangGraph checkpoints remain deferred to Milestone 3.

# ADR-0001: Stateful Agent Orchestration with LangGraph (Architecture Proof)

- **Status:** Proposed (Architecture Proof — **Not Yet Implemented**)
- **Date:** 2026-12-28
- **Target Stack:** Python 3.12+, FastAPI, PostgreSQL + `pgvector` (Neon/Docker), Redis + ARQ, Pydantic v2, Groq SDK (`openai/gpt-oss-120b` / configurable)
- **Scope:** Architecture proof prior to installing `langgraph`, `langgraph-checkpoint-postgres`, or `langchain-core` / `langchain-groq`.

---

## Context

Resyntha currently executes its 9-stage research pipeline (`retrieve -> validate -> persist -> extract -> analyze -> intelligence -> gap_detection -> artifact -> timeline`) inside an ARQ worker ([retrieval_job.py](file:///Users/deepmehta/Documents/Projects/Resyntha/backend/app/workers/retrieval_job.py)) via [PipelineRunner](file:///Users/deepmehta/Documents/Projects/Resyntha/backend/app/pipeline/runner.py) and an untyped `PipelineContext`. While crash reconciliation (`_reconcile_completed_pipeline`) and atomic terminalization (`_finalize_execution`) exist, mid-pipeline crashes restart from stage 1, there is no stage-level checkpointing, no conditional branching, and no human-in-the-loop pause/resume.

This ADR resolves the 7 architectural proof questions required before adopting LangGraph (and selectively `langchain-core` / `langchain-groq`).

---

## 1. Durable Execution Semantics

### What ARQ Guarantees vs. Does Not Guarantee (`[VERIFIED]`)
- **ARQ guarantees:** At-least-once job delivery from Redis, configurable retries (`WorkerSettings.max_tries = 4`), job timeout enforcement (`WorkerSettings.job_timeout = 1800`), and deferred retries via `arq.Retry(defer=...)`.
- **ARQ does NOT guarantee:** Exactly-once execution. If a worker dies mid-job (SIGKILL, OOM, spot eviction) or loses its Redis lock/heartbeat after `job_timeout`, the job can be re-delivered or left unacknowledged, re-running `retrieval_job` with the same `(execution_id, investigation_id)`.

### Concurrent Duplicate Job Prevention (`[VERIFIED]`)
- **Implemented today:** `POST /api/v1/investigations/{id}/retrieve` calls `ExecutionService.has_active_execution(investigation_id)` which executes `SELECT ... FROM executions WHERE investigation_id = :id AND status IN ('pending', 'running') LIMIT 1 FOR UPDATE`, and `retrieval_job` exits early if `execution.status in _TERMINAL_EXECUTION_STATUSES`.
- **Gap (Proposed — Not Yet Implemented):** Because `FOR UPDATE` only locks existing rows, two simultaneous `POST /retrieve` calls when **zero** active rows exist can both insert `PENDING` executions unless backed by a PostgreSQL partial unique index: `CREATE UNIQUE INDEX uq_executions_active_per_investigation ON executions (investigation_id) WHERE status IN ('pending', 'running', 'waiting_for_approval')`. Likewise, the worker does not yet acquire an atomic per-`execution_id` lease (`status = 'pending' -> 'running'`).

### Worker Crash Recovery, Leases, Fencing & Checkpoint Interaction
- **Current ARQ Recovery Gaps (`[VERIFIED]`):**
  - `_reconcile_completed_pipeline()` only reconciles crashes occurring *after* all 9 `ExecutionStage` rows are terminal. Crashes mid-pipeline restart `PipelineRunner` from `retrieve`.
  - **Stale `RUNNING` Executions:** If an ARQ worker receives `SIGKILL` / OOM and exceeds `max_tries`, or loses its Redis key, `Execution.status` can remain `RUNNING` forever, blocking future runs via `has_active_execution()`.
  - **Zombie / Split-Brain Worker Continuing After Reclaim:** Without a fencing token or lease check, if worker W1 stalls past `job_timeout` (1800s) and ARQ re-delivers to worker W2, W1 can still wake up and write to `executions` / `artifacts` / `investigations` concurrently with W2.
- **Recommended Recovery Mechanism (Proposed — Not Yet Implemented; Smallest Justified Design Before or With LangGraph):**
  - **Atomic Claim + Fencing Token (`worker_epoch` / `lease_token`):**
    1. Add `lease_owner: str | None`, `lease_expires_at: datetime | None`, and `fence_token: int` (default `0`, incremented atomically on every claim) to `executions`.
    2. Worker claims an execution atomically:
       ```sql
       UPDATE executions
       SET status = 'running',
           started_at = COALESCE(started_at, now()),
           lease_owner = :worker_id,
           lease_expires_at = now() + interval '120 seconds',
           fence_token = fence_token + 1
       WHERE id = :execution_id
         AND (
             status = 'pending'
             OR (status = 'running' AND (lease_expires_at IS NULL OR lease_expires_at < now()))
         )
       RETURNING fence_token;
       ```
       If 0 rows return, another live worker owns a valid lease -> exit cleanly without touching anything.
    3. **Heartbeat:** A lightweight background task inside `retrieval_job` refreshes `lease_expires_at` every 30s **only while `fence_token = :my_token AND status = 'running'`** (if 0 rows updated, another worker reclaimed or execution was cancelled -> cancel the local job task immediately).
    4. **Fenced Writes & Finalization:** `_finalize_execution()` and stage checkpoints include `AND fence_token = :my_token` so a stale zombie worker W1 can never overwrite W2's state.
    5. **Justification over heavier distributed locks:** Pure PostgreSQL atomic claim + `fence_token` requires zero extra Redis lock libraries (no Redlock pitfalls), works identically across Neon & Docker, and handles stale `RUNNING` recovery cleanly after `lease_expires_at` lapses.
- **With LangGraph:** `retrieval_job` invokes the compiled graph with `config={"configurable": {"thread_id": str(execution_id)}}`:
  - On fresh start (`status == PENDING`): graph starts from entry node with initial input state.
  - On crash/retry (`status == RUNNING` with existing checkpoint): worker calls `graph.aget_state(config)`. If `state.next` is non-empty, `graph.ainvoke(None, config=config)` resumes from the last committed superstep checkpoint instead of restarting at stage 1.
- **Authoritative Status Ownership:**
  - **PostgreSQL `executions` table:** Authoritative for external API lifecycle (`PENDING`, `RUNNING`, `WAITING_FOR_APPROVAL`, `COMPLETED`, `FAILED`, `CANCELLED`).
  - **PostgreSQL `execution_stages` table:** Authoritative for UI stage progress (`PENDING`, `RUNNING`, `COMPLETED`, `PARTIAL_SUCCESS`, `FAILED`, `SKIPPED`, `attempt`, `duration_ms`, `error_message`), updated by a thin node-lifecycle wrapper around each LangGraph node.
  - **LangGraph `checkpoints` tables:** Authoritative for internal workflow state, pending interrupts, and superstep resumption cursor (`thread_id = execution_id`).
- **Terminal-State Reconciliation:** Existing `_finalize_execution()` remains authoritative for atomically closing `Execution`, open `ExecutionStage` rows, open `InvestigationTimeline` events, and `Investigation.status` in a single transaction.
- **Cancellation Propagation:**
  1. `POST /executions/{id}/cancel` (or `PATCH`) sets `Execution.status = CANCELLED` (if `PENDING`, `RUNNING`, or `WAITING_FOR_APPROVAL`).
  2. Before each LangGraph node begins (and before/after long external calls), a cancellation check reads `Execution.status` from DB; if `CANCELLED`, raises a `WorkflowCancelledError` that bypasses ARQ `Retry` and invokes `_finalize_execution(..., ExecutionStatus.CANCELLED)`.
  3. Any in-flight `httpx` / LLM async tasks are cancelled via `asyncio.Task` cancellation inside the node when a periodic cancellation watcher or timeout triggers.

---

## 2. Human Approval Lifecycle (Design Only — Not Implemented)

### State-Transition Diagram

```mermaid
stateDiagram-v2
    [*] --> PENDING : POST /retrieve
    PENDING --> RUNNING : Worker claims job
    RUNNING --> WAITING_FOR_APPROVAL : LangGraph interrupt() + checkpoint saved (worker exits cleanly)
    WAITING_FOR_APPROVAL --> RUNNING : POST /approve -> enqueue resume_job -> worker resumes thread_id
    WAITING_FOR_APPROVAL --> CANCELLED : POST /reject or expire TTL or POST /cancel
    RUNNING --> COMPLETED : All graph nodes finish -> _finalize_execution()
    RUNNING --> FAILED : Unrecoverable error / retries exhausted
    RUNNING --> CANCELLED : Cancellation detected between nodes
    COMPLETED --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
```

### End-to-End Lifecycle
1. **Checkpoint & Pause:** When a graph node hits `interrupt(payload)` (e.g., after `plan` node generates `ExecutionPlan`), `AsyncPostgresSaver` commits the checkpoint with `state.next = ("retrieve", ...)` and `state.tasks[0].interrupts`.
2. **Transition & Release Worker:** The worker catches the interrupt return (`__interrupt__` in graph result), updates `Execution.status = WAITING_FOR_APPROVAL`, records an `ExecutionApproval` row (`status='pending'`, `expires_at`, `payload_json`), updates `Investigation.status = PLANNING` (or `WAITING_FOR_APPROVAL`), commits, and **returns normally from `retrieval_job`**, freeing the ARQ worker slot immediately without holding a Redis lock or Python coroutine.
3. **Endpoints (New):**
   - `POST /api/v1/executions/{execution_id}/approve` (body: optional edited plan / decision note)
   - `POST /api/v1/executions/{execution_id}/reject` (body: reason)
   - `GET /api/v1/executions/{execution_id}/approval` (returns pending interrupt payload, expiry, and decision state)
4. **Ownership & Authorization:** Once authentication lands (Milestone 5), all approval endpoints must enforce `execution.investigation.owner_id == current_user.id` (or role check) before mutating state.
5. **Preventing Duplicate Approvals & Concurrent Resumes:**
   - Use an atomic conditional DB update inside a transaction:
     `UPDATE execution_approvals SET status = 'approved', decided_at = now(), decided_by = :user_id WHERE execution_id = :id AND status = 'pending' AND expires_at > now() RETURNING id`
   - Simultaneously transition `executions`:
     `UPDATE executions SET status = 'running' WHERE id = :id AND status = 'waiting_for_approval' RETURNING id`
   - If 0 rows updated -> return HTTP `409 Conflict` (already decided, expired, or cancelled).
   - Enqueue a dedicated ARQ job `resume_workflow_job(execution_id, approval_decision)` passing `Command(resume=decision)` with `thread_id = str(execution_id)`. If enqueue fails, roll back or mark `FAILED` (`503`).
6. **Expired / Rejected / Cancelled Approvals:**
   - **Rejected:** `execution_approvals.status = 'rejected'` + `_finalize_execution(..., ExecutionStatus.CANCELLED, message="Rejected by reviewer")`.
   - **Expired:** A periodic cleanup / lazy check on `approve` or `GET /executions` transitions expired `WAITING_FOR_APPROVAL` rows to `CANCELLED` (or `FAILED` with reason `"Approval expired"`).
   - **Cancelled:** `Execution.status` moves to `CANCELLED`; any late `approve` fails the `WHERE status = 'waiting_for_approval'` check with `409`.

### Proposed Schema / API Additions (Future Milestone 3)
- Extend `ExecutionStatus` enum: add `waiting_for_approval`.
- New table `execution_approvals`: `(id, execution_id FK, checkpoint_id, node_name, status [pending|approved|rejected|expired], payload JSONB, decision JSONB, decided_by, expires_at, created_at, decided_at)` with partial unique index on `(execution_id) WHERE status = 'pending'`.

---

## 3. Idempotency and Side-Effect Safety

| Side-Effecting Stage | Current Protection (`[VERIFIED]`) | Missing Protection / Gap (`[VERIFIED]`) | Proposed Hardening |
|---|---|---|---|
| **Paper Persistence** (`PersistStage`) | `Paper.doi` unique constraint; `PaperSource` idempotent lookup; `InvestigationPaper` PK `(investigation_id, paper_id)` check in `PaperRepository`. | Concurrent workers could race on `Paper` insert if duplicate jobs run. | Keep existing repo guards + enforce single active worker per `execution_id` + `ON CONFLICT DO NOTHING` upsert. |
| **Extraction Persistence** (`ExtractStage`) | Partial unique index `ix_extracted_knowledge_paper_execution` on `(paper_id, execution_id)` + `ExtractionRepository.upsert()` + skip-already-extracted check in `ExtractionService`. | None for same `execution_id`; re-runs with *new* `execution_id` intentionally re-extract. | Preserved as-is; well-hardened. |
| **Artifact Generation** (`ArtifactStage`, `AnalysisService`, `GapDetectionService`, `IntelligenceStage`) | Partial unique index `uq_artifacts_investigation_execution_type_subtype` (`5f1b6d843b32`), `subtype` disambiguation, and `ArtifactRepository.upsert_for_execution()` (PostgreSQL `pg_advisory_xact_lock` + atomic `INSERT ... ON CONFLICT DO UPDATE`). | Pending application of migration `5f1b6d843b32` on target environments before rollout. | Migration `5f1b6d843b32` non-destructively detaches superseded historical duplicates (`execution_id = NULL`) rather than deleting rows. |
| **Report Generation** (Future `FINAL_REPORT`) | Not yet implemented. | Needs idempotency key `(execution_id, artifact_type='final_report')`. | Upsert `FINAL_REPORT` keyed by `(investigation_id, execution_id, artifact_type)`. |
| **Token & Usage Accounting** | Stored per row on `ExtractedKnowledge.tokens_used` and `CopilotMessage._metadata`. | Missing on streaming Copilot and missing aggregate `llm_calls` ledger. | Key `llm_calls` rows by `(execution_id, node_name, attempt, item_key)` idempotency key (`ON CONFLICT DO NOTHING`) so replayed steps don't double-count tokens. |
| **External API Calls** (`SemanticScholar`, `arXiv`, `OpenAlex`, Groq) | `CachedProvider` exists in `RetrievalCoordinator` (currently unwired in worker: `redis=None`). | Unwired Redis cache in worker; re-running `retrieve` re-hits external APIs. | Wire Redis into `RetrievalService(redis=...)` in `retrieval_job.py` and checkpoint retrieved canonical `Paper` list in LangGraph state so resumed runs never re-fetch. |

### Artifact Identity & Subtype Model (Implemented in Phase 1 Merge-Gate)
- `artifacts` distinguishes:
  - **Artifact identity:** `Artifact.id` (UUID PK)
  - **Investigation identity:** `investigation_id`
  - **Execution identity:** `execution_id` (nullable for manual API calls and detached superseded duplicates)
  - **Artifact type + subtype:** `(artifact_type, subtype)` — disambiguating `"analysis"`, `"markdown"`, and `"json"` under `RESEARCH_LANDSCAPE` and `"default"` elsewhere
  - **Artifact revision:** `version` monotonically incremented per `(investigation_id, artifact_type, subtype)` across executions (serialized on PostgreSQL via `pg_advisory_xact_lock`)
  - **DB Idempotency Guard:** Partial unique index `uq_artifacts_investigation_execution_type_subtype` on `(investigation_id, execution_id, artifact_type, subtype) WHERE execution_id IS NOT NULL` + PostgreSQL atomic `INSERT ... ON CONFLICT DO UPDATE` in `ArtifactRepository.upsert_for_execution()` (with SQLite `begin_nested()` savepoint fallback).
- **Production Deployment Ordering for `5f1b6d843b32`:**
  1. Run `alembic upgrade head` (`5f1b6d843b32`) *before* starting new API/worker containers or rolling out application code referencing `artifacts.subtype`.
  2. The migration non-destructively backfills `subtype` and sets `execution_id = NULL` on any older superseded duplicate rows (preferring `READY` status, latest `updated_at`, highest `version`) before creating `uq_artifacts_investigation_execution_type_subtype`, so zero historical artifact payloads are deleted.

### Side-Effect Committed, Checkpoint Not Committed Failure Mode
- **Scenario:** A node writes `ExtractedKnowledge` / `Artifact` to PostgreSQL and commits, then the worker crashes *before* `PostgresSaver` writes the LangGraph superstep checkpoint.
- **Recovery:** On retry, LangGraph replays that node from the prior checkpoint. Because every DB side effect uses idempotent upserts keyed by `(execution_id, ...)`, replaying the node updates/reuses existing rows cleanly without `IntegrityError` or duplicate artifacts; for LLM nodes (`ExtractStage`), checking `ExtractionRepository.list_by_execution(execution_id)` before calling the LLM avoids re-billing Groq tokens for papers already committed.
- **Better alignment:** Where a node only mutates application tables using the *same* PostgreSQL database as LangGraph checkpoints, idempotent upserts remain mandatory because `AsyncPostgresSaver` manages its own checkpoint connection pool independently of SQLAlchemy's `Session`.

---

## 4. Checkpoint Integration Compatibility (`langgraph-checkpoint-postgres`)

| Factor | Verified Stack Fact (`[VERIFIED]`) | Compatibility & Operational Requirement (`[INFERRED]` / `[UNVERIFIED]`) |
|---|---|---|
| **Python Runtime** | Docker: `3.12`; CI: `3.12`, `3.13`; Local `.venv`: `3.14.3` | Local `.venv` must be aligned to Python `3.12` (`.python-version` added). LangGraph + `langgraph-checkpoint-postgres` target `3.10–3.13` cleanly; `3.14` wheel availability is `[UNVERIFIED]` without PyPI access. |
| **Driver & Pool** | `psycopg 3.3.4` (`psycopg[binary]`) installed; `psycopg2` not used. | `langgraph-checkpoint-postgres` requires `psycopg` v3 + `psycopg-pool` (`AsyncConnectionPool` with `autocommit=True` and `row_factory=dict_row`). Compatible with existing `psycopg[binary]`. |
| **Neon Connection Compatibility** | `backend/.env` targets Neon (`ep-...aws.neon.tech/neondb?sslmode=require`). | Neon PgBouncer (`-pooler` endpoints) runs in transaction pooling mode: **`prepare_threshold=None`** (disabling prepared statements) is required on `psycopg_pool` if using a `-pooler` Neon URL, whereas direct Neon endpoints support prepared statements. Prefer a direct endpoint for worker checkpointer or explicitly set `kwargs={"autocommit": True, "prepare_threshold": 0}` on `AsyncConnectionPool`. |
| **Checkpointer Setup & Migrations** | Alembic owns `app` tables (14 migrations). | `AsyncPostgresSaver.setup()` creates its own `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations` tables idempotently (`CREATE TABLE IF NOT EXISTS`). **Ownership boundary:** Keep LangGraph's checkpoint tables isolated from Alembic `autogenerate` (`include_object` filter in `alembic/env.py`) so `alembic check` / autogenerate never tries to drop them. Run `setup()` in a startup/migration hook, not on every job. |
| **Connection Lifecycle in ARQ** | `WorkerSettings` runs an asyncio event loop (`on_startup` / `on_shutdown` hooks supported by ARQ). | Create a single `AsyncConnectionPool` in ARQ `on_startup` (`ctx["pg_pool"]`) and close it in `on_shutdown` — do **not** open/close a new pool per `retrieval_job` execution. |
| **Concurrent Resume Safety** | ARQ runs concurrent tasks up to `max_jobs`. | Guarded by `UPDATE executions SET status='running' WHERE id=:id AND status='waiting_for_approval'` before invoking `ainvoke(Command(resume=...))`. |
| **Retention & Cleanup** | Neon free tier has strict storage limits (~0.5 GB). | Checkpoints store serialized paper lists and extracted payloads per superstep. Add a retention policy (e.g., prune `checkpoints` / `checkpoint_blobs` / `checkpoint_writes` for terminal executions older than 14–30 days via a scheduled ARQ cron or cleanup script). |

---

## 5. Incremental Migration Strategy

Do **not** rewrite the 9-stage pipeline at once. Target **one bounded, high-value agentic workflow** first:

> **Candidate Bounded Workflow (Milestone 2 Pilot):**
> `Research Question -> Structured Research Plan (Planner) -> Retrieve Evidence (RetrievalCoordinator) -> Assess Evidence Sufficiency (Evaluator) -> [Conditional: Refine Queries & Re-retrieve OR Proceed] -> Cited Synthesis (Synthesizer + CitationVerifier)`

### Comparison of Implementation Options

| Dimension | Option A: Existing Python (`PipelineRunner` + custom loops) | Option B: **LangGraph + Existing `BaseLLMProvider` (`GroqProvider`)** | Option C: LangGraph + `langchain-core` + `langchain-groq` |
|---|---|---|---|
| **Conditional loop & checkpointing** | Must hand-roll state persistence, loop limits, and resume cursor. | Built-in `StateGraph`, `add_conditional_edges`, `PostgresSaver`, `interrupt()`. | Built-in `StateGraph`, `PostgresSaver`, `interrupt()`. |
| **Provider / Structured Output** | Uses existing `GroqProvider` + `parse_llm_json` (plus optional native `response_format`). | Uses existing `GroqProvider` (zero LLM refactoring needed to start). | Adds `ChatGroq` + `with_structured_output()` + `@tool` binding. |
| **Dependencies added** | 0 | `langgraph`, `langgraph-checkpoint-postgres`, `psycopg-pool`. | Option B + `langchain-core`, `langchain-groq`. |
| **Migration risk** | Low initially, high maintenance debt as loops/HITL grow. | **Lowest migration risk** — isolates orchestration upgrade from LLM provider layer. | Medium — couples LLM calls to LangChain message/retry semantics. |

**Recommendation — Smallest Justified Approach:**
Start with **Option B (`LangGraph` + existing `BaseLLMProvider` enhanced with native Groq `response_format`)** for the bounded **Research Plan + Iterative Retrieval + Cited Synthesis** workflow, keeping the existing 9-stage `retrieval_job` intact until the pilot passes all acceptance tests. Introduce `langchain-core` + `langchain-groq` **only if** the pilot requires multi-turn `@tool` calling loops where `with_structured_output` + `bind_tools` eliminates significant boilerplate.

### Proposed Pydantic Contracts for the Bounded Research-Planning Pilot (Design Only)

```python
class ResearchPlanInput(BaseModel):
    investigation_id: uuid.UUID
    execution_id: uuid.UUID
    research_question: str = Field(..., min_length=3)
    paper_limit: int = Field(default=10, ge=1, le=50)
    max_refinements: int = Field(default=2, ge=0, le=5)

class PlannedSubQuery(BaseModel):
    query: str = Field(..., min_length=2)
    rationale: str
    target_providers: list[str] = Field(default_factory=lambda: ["semantic_scholar", "openalex", "arxiv"])

class ResearchPlanOutput(BaseModel):
    objective: str
    sub_queries: list[PlannedSubQuery] = Field(..., min_length=1, max_length=5)
    inclusion_criteria: list[str] = Field(default_factory=list)
    expected_evidence_types: list[str] = Field(default_factory=list)

class EvidenceSufficiencyOutput(BaseModel):
    is_sufficient: bool
    coverage_score: float = Field(..., ge=0.0, le=1.0)
    missing_aspects: list[str] = Field(default_factory=list)
    refined_queries: list[str] = Field(default_factory=list)

class CitedClaim(BaseModel):
    claim: str
    paper_ids: list[uuid.UUID] = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)

class CitedSynthesisOutput(BaseModel):
    executive_summary: str
    claims: list[CitedClaim] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unresolved_gaps: list[str] = Field(default_factory=list)
```

---

## 6. Structured Output and Provider Compatibility (`groq 1.5.0`)

Inspected against the installed `groq` SDK (`1.7.0` in Python 3.12 / `1.5.0` in Python 3.14) and **live-tested against `openai/gpt-oss-120b`**:

- **Native JSON Schema Structured Outputs (`[VERIFIED]` in SDK and live on `openai/gpt-oss-120b`):**
  - `AsyncCompletions.create` accepts `response_format` typed as `ResponseFormatText | ResponseFormatJsonObject | ResponseFormatResponseFormatJsonSchema` where `json_schema` takes `{"name": str, "schema": dict, "strict": bool | None}`.
  - *Verified live caveat:* `openai/gpt-oss-120b` supports both `json_object` and strict `json_schema` (`strict=True`), **and** consumes internal reasoning tokens (~300–450 total tokens) before emitting JSON. With tight token budgets (`max_tokens=128`), reasoning exhausts the limit, `content` is empty, and Groq rejects the response with HTTP `400 json_validate_failed`. Structured calls must allocate `max_tokens >= 512` (currently `4096` in `GroqProvider`), and keeping `parse_llm_json` as fallback protects models without native `json_schema`.
- **Tool Calling (`[VERIFIED]` in SDK):**
  - `AsyncCompletions.create` supports `tools`, `tool_choice`, and `parallel_tool_calls`.
- **Structured Outputs + Tool Calling Combined (`[UNVERIFIED]` live):**
  - Groq models sometimes restrict simultaneous `tools` and `response_format={"type": "json_schema"}`. A two-step pattern (tool loop -> final structured synthesis call) is safer than relying on simultaneous `tools` + `json_schema`.
- **Streaming & Token Usage (`[VERIFIED]` in SDK):**
  - `AsyncCompletions.create` in `groq 1.5.0` does **not** expose an `openai`-style `stream_options` parameter. Instead, `ChatCompletionChunk` exposes `chunk.usage` and `chunk.x_groq.usage` (`CompletionUsage` + `UsageBreakdown`) on the final chunk! `GroqProvider.generate_stream()` currently yields raw `str` tokens and discards `chunk.usage` / `chunk.x_groq.usage`; capturing final chunk usage will enable streaming token accounting without switching SDKs.
- **Exception Translation (`[VERIFIED]`):**
  - Existing `GroqProvider` maps `RateLimitError -> LLMRateLimitError`, `APITimeoutError -> LLMTimeoutError`, `APIError -> LLMAPIError` (with `4xx` non-retry guard and `Retry-After` parsing).

### Minimal Reproducible Live Integration Test (Proposed Before Replacing Provider)
Create a gated `@pytest.mark.integration` test (skipped unless `RUN_LIVE_LLM_TESTS=1` and `GROQ_API_KEY` is set) that tests `AsyncGroq` with `Settings.LLM_MODEL`:
1. `response_format={"type": "json_schema", "json_schema": ...}` validating into `ExtractionOutput`.
2. `tools=[...]` returning a valid `tool_calls` response.
3. Streaming (`stream=True`) asserting final chunk `usage` / `x_groq.usage` population (`total_tokens > 0`).

---

## 7. Dependency and Deployment Impact

- **Inspected Packaging (`[VERIFIED]`):** [backend/pyproject.toml](file:///Users/deepmehta/Documents/Projects/Resyntha/backend/pyproject.toml) declares 17 direct dependencies (`fastapi`, `uvicorn[standard]`, `sqlalchemy`, `alembic`, `psycopg[binary]`, `pydantic`, `pydantic-settings`, `redis`, `arq`, `python-dotenv`, `structlog`, `httpx`, `groq`, `pgvector`, `numpy`, `sentence-transformers`). Note: `backend/` has **no `requirements.txt` or `uv.lock` / `poetry.lock`** — dependencies are unpinned in `pyproject.toml`.
- **Supported Runtime (`[VERIFIED]`):** Docker (`python:3.12-slim`), CI (`3.12`, `3.13`), local host currently `.venv` `3.14.3` (`.python-version` = `3.12` added).
- **Impact on Free-Tier Deployment Constraints:**
  - **Render (Free/Starter Web + Worker):** `langgraph` + `langchain-core` add ~15–25 MB pure-Python deps (negligible vs existing `torch` + `sentence-transformers`, which already dominate container size and RAM — note `sentence-transformers` + `torch` CPU often exceeds Render's 512 MB free-tier RAM limit!).
  - **Neon (Free Tier, ~0.5 GB storage, compute auto-suspend):** LangGraph adds 4 checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`). Storing full paper texts in checkpoint blobs will bloat Neon storage quickly -> store **paper IDs / compact summaries** in graph state and full payloads in `papers` / `extracted_knowledge` / `artifacts`, plus add a 14-day checkpoint TTL cleanup. Use `prepare_threshold=0` if connecting via Neon's PgBouncer `-pooler` host.
  - **Redis (Upstash / Free Tier, limited commands & memory):** Keep Redis strictly for ARQ job queuing, rate limiting, and short-TTL caching. Never store LangGraph checkpoints in Redis.
  - **Reverse-Proxy SSE & Streaming Timeouts (`[VERIFIED]`):**
    - **Backend ASGI:** `TimeoutMiddleware` enforces `STREAM_OVERALL_TIMEOUT_SECONDS` (`300s`) on `/chat/stream` without sending duplicate `http.response.start`, and `_with_timeout()` enforces `STREAM_IDLE_TIMEOUT_SECONDS` (`120s`).
    - **Docker Nginx (`frontend/nginx.conf`):** Dedicated `location ~ ^/api/.*/chat/stream$` disables `proxy_buffering`/`proxy_cache`/`gzip` and sets `proxy_read_timeout 150s` (`proxy_send_timeout 150s`) > `120s` backend idle timeout so the backend emits structured `StreamError` events cleanly.
    - **Render Edge Proxy Limitation:** No `render.yaml` proxy configuration is managed in the repository; Render's external load balancer enforces platform-managed request/idle timeouts outside Nginx/FastAPI control. Pipeline execution is decoupled into background ARQ workers, while Copilot SSE streams hosted directly on Render remain bounded by Render's platform HTTP proxy limits.

---

## 8. Acceptance Tests Required for Future LangGraph Integration

Before shipping any LangGraph workflow to production, the test suite must verify:

1. **Successful execution:** Full graph completes end-to-end; `Execution`, `ExecutionStage`, `InvestigationTimeline`, and `Artifact` reach expected terminal states.
2. **Conditional routing:** Thin retrieval triggers query refinement branch up to `max_refinements`, then proceeds to synthesis.
3. **Node retry:** Transient node failure retries per `RetryPolicy` and succeeds without duplicating side effects.
4. **Worker termination:** Simulated process termination mid-graph leaves checkpoint intact and `Execution` recoverable.
5. **Resume from checkpoint:** Re-invoking with `thread_id = execution_id` resumes from the first incomplete node without re-running already-checkpointed upstream nodes (`retrieve` / `extract` call counts verified `== 1`).
6. **Human approval:** `interrupt()` transitions `Execution` to `WAITING_FOR_APPROVAL`, creates pending `execution_approvals` row, releases worker; `POST /approve` transitions to `RUNNING` and resumes to `COMPLETED`.
7. **Duplicate resume request:** Concurrent or repeated `POST /approve` returns `409 Conflict` and enqueues at most 1 resume job.
8. **Duplicate side-effect prevention:** Replaying a node whose DB write committed before checkpoint commit produces zero duplicate `Paper`, `ExtractedKnowledge`, or `Artifact` rows.
9. **Cancellation:** Setting `Execution.status = CANCELLED` stops execution before the next node and finalizes as `CANCELLED`.
10. **Database failure:** Simulated DB error rolls back cleanly, marks execution `FAILED` (or retries safely), and leaves no poisoned session.
11. **Partial-result recovery:** Partial extraction failure (`PARTIAL_SUCCESS`) continues to synthesis/gap detection and records `partial: true` metadata.
12. **Token and latency accounting:** Every LLM node call (including streaming) persists `prompt_tokens`, `completion_tokens`, `total_tokens`, `model`, and `latency_ms` without double-counting on retries.

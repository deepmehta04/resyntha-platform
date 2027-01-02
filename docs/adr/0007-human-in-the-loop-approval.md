# ADR-0007: Durable Human-in-the-Loop Approval (Phase 3C)

- **Status:** Accepted / Implemented (Feature-Flagged Under `AGENTIC_HUMAN_APPROVAL_ENABLED`)
- **Date:** 2027-01-01
- **Builds On:** [ADR-0001](./0001-langgraph-orchestration.md), [ADR-0002](./0002-execution-ownership-and-agent-contracts.md), [ADR-0005](./0005-durable-langgraph-checkpointing.md), [ADR-0006](./0006-checkpoint-crash-recovery-and-resumption.md)

---

## 1. Context & Motivation

With durable PostgreSQL checkpointing (Phase 3A) and crash recovery (Phase 3B) in place, long-running multi-agent research workflows can pause at a meaningful domain boundary before committing expensive synthesis LLM calls and final report artifacts. Human researchers need a deterministic, inspectable review gate to verify the planned scope, retrieved evidence, sufficiency assessment, and warnings—and either approve resumption or reject the run safely.

---

## 2. Approval Lifecycle & Rejection Model

We extended `ExecutionStatus`, `InvestigationStatus`, and `TimelineStage` with explicit lifecycle states:

- `ExecutionStatus.WAITING_FOR_APPROVAL`: Paused at LangGraph `interrupt()`; non-terminal and included in PostgreSQL's `uq_executions_active_per_investigation` partial unique index (`status IN ('PENDING', 'RUNNING', 'WAITING_FOR_APPROVAL')`), blocking concurrent duplicate runs on the same investigation while freeing the ARQ worker completely.
- `ExecutionStatus.REJECTED`: Chosen as a **distinct terminal status** rather than conflating rejection with `FAILED` or `CANCELLED`. Human rejection is an intentional governance outcome ("evidence/plan declined before synthesis"), not an infrastructure/model failure (`FAILED`) and not an execution-level abort (`CANCELLED`).

Valid approval-related transitions enforced under PostgreSQL row locks:

```text
RUNNING ──(interrupt)──▶ WAITING_FOR_APPROVAL
WAITING_FOR_APPROVAL ──(approve committed + resume worker claims)──▶ RUNNING
WAITING_FOR_APPROVAL ──(reject committed)──▶ REJECTED (terminal)
WAITING_FOR_APPROVAL ──(cancel committed)──▶ CANCELLED (terminal)
```

Crucially, `HTTP POST .../approve` records `ExecutionApproval.status = APPROVED` and inserts an `ApprovalDispatchOutbox` row while keeping `Execution.status = WAITING_FOR_APPROVAL` until the ARQ worker atomically executes `claim_execution_for_approval()`. This avoids mistaking an un-dispatched HTTP approval for an actively running leased worker if Redis fails.

---

## 3. LangGraph `interrupt()` & `Command(resume=...)` Integration

- **Review Boundary:** When `RESEARCH_WORKFLOW_MODE=agentic`, `AGENTIC_CHECKPOINT_ENABLED=true`, and `AGENTIC_HUMAN_APPROVAL_ENABLED=true`, `route_after_sufficiency()` routes `SUFFICIENT` runs into node `request_approval` before `synthesize_research`. When any flag is disabled, legacy and Phase 3B auto-completion behavior remain unchanged.
- **Idempotent Re-entry:** Inside `request_approval(state)`, `ApprovalReviewPayload` is constructed deterministically from compacted graph state (research question, plan objective/key questions/sub-queries, executed queries, sanitized paper metadata, validation summary, sufficiency rationale, warnings) without calling any LLM or writing DB side effects. Zero secrets, owner tokens, or internal connection strings enter the payload.
- **Strict Resume Validation:** Calling `Command(resume=ApprovalResumeDecision.model_dump(mode="json"))` re-enters `request_approval()`, retrieves the resume payload from `interrupt()`, validates it strictly with `ApprovalResumeDecision` (`extra="forbid"`), and routes `APPROVED` → `synthesize_research` via `route_after_approval()`.

---

## 4. Transactional Outbox & Crash-Recovery Guarantees

Because Redis ARQ enqueue cannot participate in PostgreSQL ACID transactions, `POST .../approve` commits:
1. Locked `ExecutionApproval` row (`status = APPROVED`, `decided_at`, `decided_by`, `decision_note`, `decision_payload`).
2. `ApprovalDispatchOutbox` row (`status = PENDING`, `max_attempts = APPROVAL_DISPATCH_MAX_ATTEMPTS`).

After the DB commit succeeds, the API attempts immediate best-effort dispatch (`enqueue_approval_resume` → `resume_approved_execution_job`). If Redis is unavailable, the HTTP request does not strand the execution: the outbox stays `PENDING` with backoff (`next_attempt_at`), and ARQ cron jobs (`recover_stale_executions_job` and 15-second `dispatch_pending_approvals_job`) drain due `PENDING` entries—as well as stale `DISPATCHED` entries whose execution remained `WAITING_FOR_APPROVAL` beyond `APPROVAL_DISPATCH_STALE_SECONDS`. Both `sweep_approval_dispatch_outbox()` and `prepare_outbox_dispatch()` hold row locks (`FOR UPDATE SKIP LOCKED` / `FOR UPDATE`) and re-verify `next_attempt_at <= now` / stale `DISPATCHED` age inside the same transaction before committing backoff bump, preventing concurrent dispatchers from racing or double-enqueueing.

### Recovery Matrix Around Interrupt & Resume
- **Crash after `interrupt()` checkpoint save, before DB `WAITING_FOR_APPROVAL`:** `inspect_checkpoint_for_recovery()` sees non-empty `snap.interrupts` → `CheckpointRecoveryDecision.PAUSE_FOR_APPROVAL` → reconciles `ExecutionApproval(PENDING)` + `WAITING_FOR_APPROVAL` idempotently on `(execution_id, interrupt_id)`.
- **Crash after `approve()` DB commit, before Redis enqueue:** Outbox cron sweeps `PENDING` row cleanly.
- **Crash after resume claim (`WAITING_FOR_APPROVAL → RUNNING`), before graph leaves `request_approval`:** Phase A stale lease recovery re-enqueues execution, `retrieval_job`/`resume_approved_execution_job` loads the persisted `APPROVED` `ExecutionApproval` row, and re-supplies `Command(resume=...)`.
- **Duplicate approval / concurrent decide / cancel race:** `ExecutionApproval FOR UPDATE` + `uq_execution_approvals_pending_per_execution` + `ck_execution_approvals_decision_consistency` guarantee at most one active pending approval per execution and a single immutable decision (`409 Conflict` for losing contenders or cancelled executions).

---

## 5. Authorization & IDOR Protections

- `Investigation` carries nullable `owner_id`, stamped automatically when authenticated callers create investigations.
- All approval endpoints (`/api/v1/investigations/{investigation_id}/approvals...`) enforce HS256 bearer authentication (`require_authenticated_actor` → `401 Unauthorized` when missing/invalid/expired), investigation ownership (`authorize_investigation_access` → `403 Forbidden` for unauthorized actors), strict investigation-to-approval scoping (`404 Not Found` on cross-investigation IDOR), composite DB foreign key `fk_execution_approvals_exec_inv`, and strict `extra="forbid"` request bodies rejecting forged `owner_token` or `resume_state`.

---

## 6. Known Limitations

- Investigations created anonymously (legacy `owner_id IS NULL`) allow any authenticated caller with a valid bearer token to inspect/decide approvals unless assigned an owner or restricted further when full user/RBAC management lands.
- When Redis outages persist past `APPROVAL_DISPATCH_MAX_ATTEMPTS`, the outbox marks the execution `FAILED` (`failure_reason = "approval_dispatch_exhausted"`) rather than retrying indefinitely.
- Single fixed review gate before synthesis (`synthesize_research`); arbitrary multi-stage user-configured pause points and UI authentication login screens remain deferred.

# ADR-0003: Bounded Agentic Research Workflow with LangGraph (Phase 2B)

- **Status:** Accepted / Implemented (Feature-Flagged Pilot)
- **Date:** 2026-12-29
- **Builds On:** [ADR-0001](./0001-langgraph-orchestration.md), [ADR-0002](./0002-execution-ownership-and-agent-contracts.md)
- **Dependencies Added:** `langgraph>=1.3,<2.0` (`1.3.6` verified), `langchain-core>=1.9,<2.0` (`1.9.8` verified) on Python 3.12+

---

## 1. Decision Summary

Resyntha introduces a **bounded, stateful agentic research workflow** under `app/modules/research/` orchestrated by a compiled **LangGraph** `StateGraph`, while keeping the existing 9-stage deterministic pipeline (`PipelineRunner`) intact as the default (`RESEARCH_WORKFLOW_MODE=legacy`).

The pilot demonstrates structured planning, conditional evidence sufficiency evaluation, bounded follow-up query refinement, grounded cross-paper synthesis, and deterministic citation ID verification, executing safely inside Phase 2A's PostgreSQL ownership, lease, fencing, cancellation, and recovery architecture.

---

## 2. Why LangGraph + Selective LangChain Core

| Choice | Justification |
|---|---|
| **LangGraph (`StateGraph`)** | Provides explicit typed state transitions (`AgenticResearchState`), inspectable conditional edges (`route_after_sufficiency`, `route_after_refinement`), native cycle control (discovery ↔ refinement loop capped by `AGENTIC_MAX_REFINEMENT_ITERATIONS` + LangGraph `recursion_limit`), and a clean migration path to durable checkpointing/human approval in Milestone 3. |
| **Selective `langchain-core`** | Only `langchain_core.prompts.ChatPromptTemplate` is adopted for schema-grounded prompt construction in `StructuredLLMRunner`. |
| **No `langchain-groq` / legacy `langchain`** | Existing `GroqProvider` / `OpenAIProvider` (`app/core/llm/`) already implement JSON parsing repair (`parse_llm_json`), reasoning-model token floors (`min_structured_max_tokens=512`), `RateLimitError` backoff headers, `LLMUsage` telemetry, and Resyntha's exception hierarchy (`LLMParsingError`, `LLMRateLimitError`, `LLMTimeoutError`, `LLMAPIError`). Wrapping `BaseLLMProvider` avoids maintaining two disconnected client/retry/configuration systems. |
| **Alternatives rejected** | Hand-rolled `while` loops in `PipelineRunner` obscure conditional routing and complicate future pause/resume; full autonomous multi-agent frameworks or unconstrained tool-calling loops sacrifice determinism and introduce unbounded API/token costs. |

---

## 3. Agent vs. Deterministic Service Boundaries

| Component | Classification | Module | Responsibility |
|---|---|---|---|
| **ResearchPlanningAgent** | `AGENT` (LLM + Pydantic) | `app/modules/research/agents/planning.py` | Decomposes the research question into objective, scope, key questions, search concepts, and deduplicated bounded `sub_queries` (`ResearchPlanOutput`). |
| **Literature Discovery** | `DETERMINISTIC_SERVICE` / `EXTERNAL_CLIENT` | `RetrievalService` (`RetrievalCoordinator`) + `ValidationService` + `PaperService` | Concurrent multi-provider search (`semantic_scholar`, `openalex`, `arxiv`), normalization, DOI/title dedup, ranking, metadata validation, and fenced `Paper` persistence. Raises `SourceDiscoveryProviderError` when every search provider fails so upstream outages trigger retry/failure instead of false `insufficient_evidence`. (Empty-result bug fixed in `RankingEngine`.) |
| **EvidenceSufficiencyAgent** | `AGENT` + Deterministic Guards | `app/modules/research/agents/sufficiency.py` | Evaluates coverage (`sufficient`, `insufficient_but_refinable`, `insufficient_and_exhausted`) with hard code-level invariants: empty usable evidence cannot be marked `sufficient`, and `refinement_iteration >= max_refinements` forces `insufficient_and_exhausted`. |
| **QueryRefinementAgent** | `AGENT` (LLM + Deterministic Dedup) | `app/modules/research/agents/refinement.py` | Generates targeted follow-up queries from missing aspects and strips case/whitespace duplicates against `executed_queries`. |
| **ResearchSynthesisAgent** | `AGENT` (LLM + Pydantic) | `app/modules/research/agents/synthesis.py` | Produces grounded claims with required `EvidenceReference(paper_id=...)` anchors, contradictions, limitations, and unresolved gaps (`ResearchSynthesisOutput`). |
| **CitationVerifier** | `DETERMINISTIC_SERVICE` | `app/modules/research/validation/citation_verifier.py` | Verifies every cited `paper_id` is in the intersection of `synthesis_evidence_ids` (exact `SynthesisInput` evidence) and DB `InvestigationPaper` rows for `investigation_id` (`VERIFIED` / `AMBIGUOUS` / `UNSUPPORTED`). Rejects unknown, cross-investigation, or un-supplied corpus citations before `FINAL_REPORT` readiness. *(Claim-level semantic entailment belongs to Milestone 4.)* |
| **Artifact Persistence** | `PERSISTENCE_SERVICE` | `ArtifactService` + `ArtifactRepository` | Fenced, versioned, idempotent upserts (`EXECUTION_PLAN/research_plan`, `PAPER_COLLECTION/default`, `VALIDATED_COLLECTION/{default,sufficiency_assessment,citation_verification}`, `FINAL_REPORT/agentic_synthesis`). |

---

## 4. Graph Topology & Conditional Routing

```text
START
  └─► plan_research
        └─► discover_literature ◄────────────────────────┐
              └─► evaluate_sufficiency                   │
                    ├─ sufficient & usable papers ──► synthesize_research
                    │                                   └─► validate_citations ──► persist_artifacts ─► END
                    ├─ insufficient_but_refinable        │
                    │  & iteration < max_refinements ──► refine_queries ───(novel queries)─┘
                    │                                      └─(all duplicates)──────────────► persist_artifacts ─► END
                    └─ insufficient_and_exhausted / limit reached ─────────────────────────► persist_artifacts ─► END
```

- **Hard Loop Bounds:** `AGENTIC_MAX_REFINEMENT_ITERATIONS` (`default=2`, validated `0..5`) is enforced deterministically in `EvidenceSufficiencyAgent`, `route_after_sufficiency`, and `route_after_refinement`, backed by LangGraph `recursion_limit = max(20, 8 + max_refinements * 4)`.
- **Compact Graph State (`AgenticResearchState`):** Stores only UUID strings, compact `WorkflowEvidenceRef` summaries (`abstract_snippet <= 1200`), plan/sufficiency/synthesis/verification contract dicts, token/latency counters, and outcomes. **Never** stores SQLAlchemy sessions, ORM objects, PDFs, embeddings, provider clients, or credentials.

---

## 5. Execution Ownership, Session Scope, and Failure Semantics

- **Integration Point (`app/workers/retrieval_job.py`):** Branching happens after `claim_execution()`, metadata update, and `_lease_heartbeat_loop` startup, governed by `RESEARCH_WORKFLOW_MODE` (`"legacy"` default vs `"agentic"`). Invalid configuration fails loudly (`PipelineException` -> `FAILED`), with **no silent fallback** from a failed agentic run to legacy.
- **Session Lifetime Isolation:** `retrieval_job` closes its setup SQLAlchemy session before entering `AgenticWorkflowExecutor.run()`. Asynchronous LLM nodes hold **zero** database connections; deterministic persistence (`PaperService` in `discover_literature`, `ArtifactService` in `persist_artifacts`) opens short `session_scope()` transactions wrapped in `is_execution_cancelled()` + `verify_owned_execution_for_write()`.
- **Heartbeat & Cancellation:** Every node checks `_guard_execution()`, and `asyncio.wait({workflow_task, ownership_lost_event.wait()})` cancels in-flight graph work immediately on lease loss.
- **Terminal Outcomes & Exception Classification:**
  - `SUCCEEDED` -> `FINAL_REPORT` (`READY`, `validated=True`) -> `ExecutionStatus.COMPLETED`.
  - `INSUFFICIENT_EVIDENCE` -> `FINAL_REPORT` (`READY`, `insufficient_evidence=True`, `synthesis=None`) -> `ExecutionStatus.COMPLETED` (exhausted evidence is an honest research result, not an infrastructure failure).
  - `VALIDATION_FAILED` (hallucinated citation `paper_id`s) -> `VALIDATED_COLLECTION/citation_verification` (`FAILED`, `validated=False`), **no** `READY` `FINAL_REPORT` persisted -> `ExecutionStatus.FAILED` (`failure_reason="citation_validation_failed"`).
  - `ValidationError` / `LLMParsingError` -> permanent `ExecutionStatus.FAILED` (`failure_reason="invalid_structured_output"`) after bounded `AGENTIC_STRUCTURED_OUTPUT_RETRIES` (`default=2`).
  - Transient `LLMRateLimitError` / `LLMTimeoutError` / `SourceDiscoveryProviderError` -> reuses existing `retrieval_job` backoff + `stage_for_requeue(..., retry_delay_seconds=delay)` (`retry_after`) bounded by `MAX_RETRIES = 4`.
  - API responses (`ExecutionResponse` in `app/modules/execution/schemas/response.py`) derive a machine-readable `outcome` (`ExecutionOutcome`: `pending`, `running`, `retry_scheduled`, `succeeded`, `insufficient_evidence`, `citation_validation_failed`, `invalid_structured_output`, `retry_exhausted`, `failed`, `cancelled`), `workflow_mode`, and `failure_reason` cleanly without altering `ExecutionStatus` DB enums.

---

## 6. Known Limitations & Explicitly Deferred Capabilities

1. **In-memory graph execution (no persistent LangGraph checkpoints yet):** Adding `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`) for superstep resume and `WAITING_FOR_APPROVAL` interrupts/endpoints belongs to Milestone 3.
2. **At-least-once external calls:** Crashes between external LLM/search calls and DB persistence still re-invoke upstream calls on recovery; DB artifacts and paper links remain idempotent and fenced.
3. **Structured-output & reasoning sensitivity:** Groq reasoning models (`openai/gpt-oss-120b`) use prompt-injected JSON Schemas + `parse_llm_json` rather than strict provider-specific tool calling; `min_structured_max_tokens=512` mitigates truncation.
4. **Deferred:** Human-in-the-loop approval endpoints, extraction-stage fusion inside the graph, claim-level entailment evaluation (Milestone 4), and external tracing platforms (LangSmith/OTel).

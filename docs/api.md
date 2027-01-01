# API Reference

All endpoints are prefixed with `/api/v1` (configurable via `API_V1_PREFIX`). Interactive docs available at `/api/v1/docs` (Swagger UI) and `/api/v1/redoc` (ReDoc) when `DOCS_ENABLED=true` and `REDOC_ENABLED=true`.

---

## Health

### GET `/health`
Full system health check. Reports the application's own status.

**Response `200`**
```json
{
  "application": "resyntha",
  "version": "1.0.0",
  "environment": "development",
  "uptime": "47m 52s",
  "status": "healthy"
}
```

### GET `/live`
Kubernetes-style liveness probe. Lightweight check that the server is running.

**Response `200`**
```json
{"status": "alive"}
```

### GET `/ready`
Kubernetes-style readiness probe. Checks that all dependencies are reachable.

**Response `200`**
```json
{
  "status": "ready",
  "components": {
    "database": {"status": "healthy", "reason": null},
    "redis": {"status": "healthy", "reason": null},
    "llm": {"status": "configured", "reason": null},
    "embedding": {"status": "healthy", "reason": null},
    "worker": {"status": "healthy", "reason": null}
  }
}
```

**Response `503`** — one or more dependencies unreachable
```json
{
  "status": "not_ready",
  "components": {
    "database": {"status": "healthy", "reason": null},
    "redis": {"status": "unhealthy", "reason": "redis ping failed"}
  }
}
```

### GET `/metrics/info`
Build metadata.

**Response `200`**
```json
{
  "application": "resyntha",
  "version": "1.0.0",
  "environment": "development",
  "git_commit": "ddb9b68",
  "build_time": "2026-10-09T13:19:41.462301+00:00",
  "python_version": "3.14.3",
  "debug": false
}
```

### GET `/metrics`
Prometheus-compatible metrics in exposition format. Labels are `endpoint`, `method`, `status`; histogram buckets start at `le="0.01"`.

**Response `200`** — Content-Type: `text/plain; version=0.0.4`
```
# HELP resyntha_backend_http_requests_total Total HTTP requests
# TYPE resyntha_backend_http_requests_total counter
resyntha_backend_http_requests_total{endpoint="/api/v1/live",method="GET",status="200"} 1
# HELP resyntha_backend_http_request_duration_seconds HTTP request duration
# TYPE resyntha_backend_http_request_duration_seconds histogram
resyntha_backend_http_request_duration_seconds_bucket{endpoint="/api/v1/live",le="0.01",method="GET"} 1
...
```

---

## Investigations

### POST `/investigations`
Create a research investigation.

**Request**
```json
{
  "title": "LLM Agents for Code Generation",
  "topic": "Large language model agents for automated code generation",
  "paper_limit": 15
}
```

**Response `201`**
```json
{
  "id": "uuid",
  "title": "LLM Agents for Code Generation",
  "topic": "Large language model agents for automated code generation",
  "status": "created",
  "paper_limit": 15,
  "created_at": "2026-08-08T16:38:53.241387+05:30",
  "updated_at": "2026-08-08T16:38:53.241387+05:30",
  "metadata": {}
}
```

> Use the trailing-slash URL `POST /investigations/` — a POST to `/investigations` returns `307`.

### GET `/investigations`
List all investigations.

**Query params**: `skip` (default 0), `limit` (default 100)

> **Note**: the collection route is registered at `/investigations/` (with trailing slash). Requests without it — `POST` or `GET` `/investigations` — return `307` and must follow the redirect to the slash-suffixed path.

**Response `200`** — a bare JSON array (no envelope)
```json
[
  {
    "id": "uuid",
    "title": "LLM Agents for Code Generation",
    "topic": "Large language model agents for automated code generation",
    "status": "created",
    "paper_limit": 15,
    "created_at": "2026-08-08T16:38:53.241387+05:30",
    "updated_at": "2026-08-08T16:38:53.241387+05:30",
    "metadata": {}
  }
]
```

### GET `/investigations/{investigation_id}`
Get investigation details.

**Response `200`**
```json
{
  "id": "uuid",
  "title": "LLM Agents for Code Generation",
  "topic": "Large language model agents for automated code generation",
  "status": "completed",
  "paper_limit": 15,
  "created_at": "2026-08-08T16:38:53.241387+05:30",
  "updated_at": "2026-08-08T16:38:53.241387+05:30",
  "metadata": {}
}
```

> `InvestigationResponse` has no `paper_count` — the paper count is the length of `GET /investigations/{id}/papers`.

**Errors**: `404` — investigation not found

### DELETE `/investigations/{investigation_id}`
Delete an investigation and all associated data.

**Response `204`** — No content

**Errors**: `404` — investigation not found

### GET `/investigations/{investigation_id}/timeline`
Get investigation timeline events.

**Response `200`**
```json
[
  {
    "stage": "retrieving",
    "status": "running",
    "message": "Querying Semantic Scholar...",
    "execution_id": "uuid",
    "created_at": "2026-08-08T16:38:53.241387+05:30"
  }
]
```

---

## Retrieval

### POST `/investigations/{investigation_id}/retrieve`
Trigger a retrieval pipeline execution. Runs asynchronously via ARQ worker.

**Request**
```json
{
  "query": "LLM agents code generation",
  "paper_limit": 15
}
```

> `paper_limit` (1–100, default 10) is passed to **each** configured provider (`semantic_scholar`, `arxiv`, `openalex`), not applied as a global cap. The number of persisted papers can therefore exceed `paper_limit` before/after de-duplication. Likewise, an investigation's `paper_limit` field is the default passed to retrieval, not a hard maximum on stored papers.
**Response `202`**
```json
{
  "execution_id": "uuid",
  "status": "pending",
  "message": null,
  "queue_position": 1
}
```
(`message`/`queue_position` are null unless the pipeline was already running for this investigation.)

**Errors**: `404` — investigation not found · `422` — missing/invalid `query` · `503` — enqueue failed (Redis/worker unavailable)

### GET `/investigations/{investigation_id}/papers`
List retrieved papers for an investigation.

**Query params**: none

**Response `200`** — a bare JSON array (no pagination, no envelope)
```json
[
  {
    "id": "uuid",
    "title": "A Paper Title",
    "abstract": "…",
    "authors": ["Author A", "Author B"],
    "year": 2025,
    "venue": "Conference Name",
    "doi": "10.1234/example",
    "citation_count": 42,
    "url": "https://…",
    "source": "semantic_scholar",
    "score": 85.5,
    "created_at": "2026-08-08T16:38:53.241387+05:30",
    "updated_at": "2026-08-08T16:38:53.241387+05:30"
  }
]
```
> There is no `status` field on a paper; `score` is the investigation-specific relevance score.

**Errors**: `404` — investigation not found

---

## Executions

### POST `/investigations/{investigation_id}/executions`
Create a new execution for an investigation (manual trigger).

**Request**
```json
{
  "trigger": "manual",
  "created_by": "user"
}
```
(`trigger` is required; `created_by` is optional.)

**Response `201`**
```json
{
  "id": "uuid",
  "investigation_id": "uuid",
  "status": "pending",
  "trigger": "manual",
  "created_by": "user",
  "started_at": null,
  "completed_at": null,
  "created_at": "2026-08-08T16:38:53.241387+05:30",
  "updated_at": "2026-08-08T16:38:53.241387+05:30",
  "metadata": {}
}
```

### GET `/investigations/{investigation_id}/executions`
List executions for an investigation.

**Response `200`** — a bare JSON array (no envelope)
```json
[
  {
    "id": "uuid",
    "investigation_id": "uuid",
    "status": "completed",
    "trigger": "retrieve",
    "created_by": null,
    "started_at": "2026-08-08T16:38:53.241387+05:30",
    "completed_at": "2026-08-08T16:40:00.000000+05:30",
    "created_at": "2026-08-08T16:38:53.241387+05:30",
    "updated_at": "2026-08-08T16:40:00.000000+05:30",
    "metadata": {}
  }
]
```

### GET `/executions/{execution_id}`
Get execution details.

**Response `200`**
```json
{
  "id": "uuid",
  "investigation_id": "uuid",
  "status": "completed",
  "trigger": "retrieve",
  "created_by": null,
  "started_at": "2026-08-08T16:38:53.241387+05:30",
  "completed_at": "2026-08-08T16:40:00.000000+05:30",
  "created_at": "2026-08-08T16:38:53.241387+05:30",
  "updated_at": "2026-08-08T16:40:00.000000+05:30",
  "metadata": {}
}
```

> There is no `pipeline_name` or `result` field. `status` is one of `pending`, `running`, `failed`, `completed`, `cancelled`.

**Errors**: `404` — execution not found

### PATCH `/executions/{execution_id}`
Update execution status.

**Request**
```json
{
  "status": "running"
}
```

**Response `200`** — Updated execution

### GET `/executions/{execution_id}/stages`
List stage attempts for an execution.

**Response `200`**
```json
[
  {
    "id": "uuid",
    "execution_id": "uuid",
    "stage_name": "retrieve",
    "status": "completed",
    "attempt": 1,
    "started_at": "2026-08-08T16:38:53.241387+05:30",
    "completed_at": "2026-08-08T16:38:56.000000+05:30",
    "duration_ms": 3200,
    "error_message": null,
    "created_at": "2026-08-08T16:38:53.241387+05:30"
  }
]
```
> `status` is one of `pending`, `running`, `completed`, `partial_success`, `failed`, `skipped`; `attempt` is the retry attempt number.

---

## Artifacts

### POST `/investigations/{investigation_id}/artifacts`
Create an artifact.

**Request**
```json
{
  "artifact_type": "knowledge_package",
  "version": 1,
  "payload": {}
}
```
(`artifact_type` is required and must be a known `ArtifactType`; `execution_id` is optional.)

**Response `201`**
```json
{
  "id": "uuid",
  "investigation_id": "uuid",
  "execution_id": "uuid",
  "artifact_type": "knowledge_package",
  "version": 1,
  "status": "pending",
  "payload": {},
  "created_at": "2026-08-08T16:38:53.241387+05:30",
  "updated_at": "2026-08-08T16:38:53.241387+05:30"
}
```
> The request/response field is `artifact_type`, not `type`.

### GET `/investigations/{investigation_id}/artifacts`
List artifacts for an investigation.

**Response `200`** — a bare JSON array (no envelope)
```json
[
  {
    "id": "uuid",
    "investigation_id": "uuid",
    "execution_id": "uuid",
    "artifact_type": "knowledge_package",
    "version": 1,
    "status": "ready",
    "payload": {},
    "created_at": "2026-08-08T16:38:53.241387+05:30",
    "updated_at": "2026-08-08T16:38:53.241387+05:30"
  }
]
```

### GET `/artifacts/{artifact_id}`
Get single artifact with payload.

**Response `200`**
```json
{
  "id": "uuid",
  "investigation_id": "uuid",
  "execution_id": "uuid",
  "artifact_type": "knowledge_package",
  "version": 1,
  "status": "ready",
  "payload": {},
  "created_at": "2026-08-08T16:38:53.241387+05:30",
  "updated_at": "2026-08-08T16:40:00.000000+05:30"
}
```

**Errors**: `404` — artifact not found

### PATCH `/artifacts/{artifact_id}`
Update artifact status or payload.

**Request**
```json
{
  "status": "ready",
  "payload": {}
}
```

**Response `200`** — Updated artifact

---

## Copilot

### GET `/investigations/{investigation_id}/copilot/messages`
List copilot conversation messages.

**Response `200`** — a bare JSON array (no envelope)
```json
[
  {
    "id": "uuid",
    "role": "user",
    "content": "What methodologies are used?",
    "sources": [],
    "suggested_questions": [],
    "created_at": "2026-08-08T16:38:53.241387+05:30"
  },
  {
    "id": "uuid",
    "role": "assistant",
    "content": "Based on the papers...",
    "sources": [{"paper_id": "uuid", "title": "...", "excerpt": "..."}],
    "suggested_questions": ["What are the key limitations?"],
    "created_at": "2026-08-08T16:39:10.000000+05:30"
  }
]
```

### POST `/investigations/{investigation_id}/copilot/chat`
Send a message and get a response.

**Request**
```json
{
  "question": "What methodologies are most commonly used in this research area?"
}
```

**Response `200`**
```json
{
  "answer": "Based on the papers in this investigation...",
  "citations": [
    {"paper_title": "...", "paper_id": "uuid", "relevance": "Describes methodology X"}
  ],
  "confidence": 0.88,
  "reasoning": "The user asked about methodologies...",
  "suggested_questions": [
    "What are the key limitations?",
    "Which papers have the highest citation count?"
  ],
  "message_id": "uuid",
  "conversation_id": "uuid"
}
```

**Errors**: `404` — investigation not found

### POST `/investigations/{investigation_id}/copilot/chat/stream`
Stream a copilot response token-by-token.

**Request**
```json
{
  "question": "What methodologies are most commonly used?"
}
```

**Response** — Server-sent events (SSE) stream:
```
data: {"type": "token", "content": "Based"}
data: {"type": "token", "content": " on"}
data: {"type": "token", "content": " the"}
...
data: {"type": "done", "message_id": "uuid", "conversation_id": "uuid", "citations": [...], "confidence": 0.85}
```

**Errors** (streamed):
```
data: {"type": "error", "message": "Failed to retrieve investigation context."}
```

---

## Intelligence

> The endpoints below are the core intelligence surface. Additional institution endpoints exist (`/institution-profiles`, `/institutions/ranking`, `/institutions/trends`, `/institutions/filter`, `/institutions/compare-v2`, etc.) — see `/api/v1/docs` for the complete, always-current list.

### GET `/investigations/{investigation_id}/landscape`
Research landscape data.

**Response `200`** — Landscape with clusters, keywords, distributions

### GET `/investigations/{investigation_id}/landscape/markdown`
Landscape rendered as Markdown.

**Response `200`** — `text/markdown`

### GET `/investigations/{investigation_id}/landscape/json`
Landscape as raw JSON.

**Response `200`** — `application/json`

### GET `/investigations/{investigation_id}/overview`
Research overview.

**Response `200`** — Overview text and metrics

### GET `/investigations/{investigation_id}/institutions`
Institution analysis.

**Response `200`** — List of institutions with paper counts

### GET `/investigations/{investigation_id}/methodologies`
Methodology analysis.

**Response `200`** — Methodology clusters with frequency

### GET `/investigations/{investigation_id}/technologies`
Technology analysis.

**Response `200`** — Technology mentions with frequency

### GET `/investigations/{investigation_id}/datasets`
Dataset analysis.

**Response `200`** — Dataset references with frequency

### GET `/investigations/{investigation_id}/temporal`
Temporal analysis (publications over time).

**Response `200`** — Year-by-year publication counts

### GET `/investigations/{investigation_id}/collaborations`
Collaboration network analysis.

**Response `200`** — Collaboration frequency data

### GET `/investigations/{investigation_id}/graph`
Full research knowledge graph.

**Response `200`**
```json
{
  "nodes": [{"id": "...", "label": "...", "type": "paper|method|dataset|...", "group": "..."}],
  "edges": [{"source": "...", "target": "...", "relation": "...", "weight": 1}]
}
```

---

## Notes

### GET `/investigations/{investigation_id}/notes`
List notes.

**Response `200`** — Note list

### POST `/investigations/{investigation_id}/notes`
Create a note.

**Request**
```json
{
  "title": "Key finding",
  "content": "Interesting finding about...",
  "tags": ["methodology"],
  "source_type": "paper",
  "source_id": "uuid",
  "source_context": "Discussion section"
}
```
(`title` and `content` are required; the source/tag fields are optional.)

**Response `201`**
```json
{
  "id": "uuid",
  "investigation_id": "uuid",
  "title": "Key finding",
  "content": "Interesting finding about...",
  "tags": ["methodology"],
  "source_type": "paper",
  "source_id": "uuid",
  "source_context": "Discussion section",
  "created_at": "2026-08-08T16:38:53.241387+05:30",
  "updated_at": "2026-08-08T16:38:53.241387+05:30"
}
```

### GET `/investigations/{investigation_id}/notes/search`
Search notes.

**Query params**: `q` (search term)

**Response `200`** — Matching notes

### GET `/notes/{note_id}`
Get single note.

**Response `200`**

### PATCH `/notes/{note_id}`
Update note.

**Request**
```json
{
  "content": "Updated content"
}
```

**Response `200`**

### DELETE `/notes/{note_id}`
Delete note.

**Response `204`**

### GET `/notes/{note_id}/links`
List note links.

**Response `200`**

### POST `/notes/{note_id}/links`
Add a link to a note.

**Request**
```json
{
  "target_type": "note",
  "target_id": "uuid",
  "label": "related"
}
```
(`target_type` and `target_id` are required; `label` is optional.)

**Response `201`**
```json
{
  "id": "uuid",
  "note_id": "uuid",
  "target_type": "note",
  "target_id": "uuid",
  "label": "related",
  "created_at": "2026-08-08T16:38:53.241387+05:30"
}
```

### DELETE `/links/{link_id}`
Delete a note link.

**Response `204`**

---

## Bookmarks

### GET `/investigations/{investigation_id}/bookmarks`
List bookmarks.

**Response `200`** — Bookmarked papers

### POST `/investigations/{investigation_id}/bookmarks`
Add bookmark.

**Request**
```json
{
  "paper_id": "uuid"
}
```

**Response `201`**

### DELETE `/bookmarks/{bookmark_id}`
Remove bookmark.

**Response `204`**

---

## Collections

### GET `/investigations/{investigation_id}/collections`
List collections.

**Response `200`** — Collection list

### POST `/investigations/{investigation_id}/collections`
Create collection.

**Request**
```json
{
  "name": "My Collection",
  "description": "Papers about..."
}
```

**Response `201`**

### GET `/collections/{collection_id}`
Get collection with papers.

**Response `200`**

### PATCH `/collections/{collection_id}`
Update collection.

**Response `200`**

### DELETE `/collections/{collection_id}`
Delete collection.

**Response `204`**

### POST `/collections/{collection_id}/papers`
Add paper to collection.

**Request**
```json
{
  "paper_id": "uuid"
}
```

**Response `200`**

### DELETE `/collections/{collection_id}/papers/{paper_id}`
Remove paper from collection.

**Response `204`**

---

## Reading Status

### GET `/investigations/{investigation_id}/papers/{paper_id}/reading-status`
Get reading status for a paper.

**Response `200`**
```json
{
  "investigation_id": "uuid",
  "paper_id": "uuid",
  "status": "unread",
  "updated_at": "2026-08-08T16:38:53.241387+05:30"
}
```

### PUT `/investigations/{investigation_id}/papers/{paper_id}/reading-status`
Set reading status.

**Request**
```json
{
  "status": "reading"
}
```

**Values**: `unread`, `reading`, `completed`, `skipped`

**Response `200`**
```json
{
  "investigation_id": "uuid",
  "paper_id": "uuid",
  "status": "reading",
  "updated_at": "2026-08-08T16:39:00.000000+05:30"
}
```

---

## Root

### GET `/`
Application metadata.

**Response `200`**
```json
{
  "application": "resyntha",
  "version": "1.0.0",
  "environment": "development",
  "git_commit": "abc1234",
  "build_time": "2026-07-10T12:00:00Z",
  "status": "running"
}
```

---

## Human-in-the-Loop Approvals

All approval endpoints require a valid `Authorization: Bearer <jwt>` token and enforce investigation-scoped ownership (`owner_id`) and cross-investigation IDOR protection.

### GET `/investigations/{investigation_id}/approvals`
List approval requests for an investigation (newest first).

**Query params**: `status` (`pending` | `approved` | `rejected` | `cancelled`, optional)

**Response `200`** — Array of `ExecutionApprovalResponse` objects including `review_payload`, `status`, `requested_at`, `decided_at`, `decided_by`, `decision_reason`, `decision_note`, `dispatch_status`, and `dispatch_attempts`.

### GET `/investigations/{investigation_id}/approvals/{approval_id}`
Fetch a single approval request and its sanitized review payload scoped to `investigation_id`.

**Errors**: `401 Unauthorized`, `403 Forbidden`, `404 Not Found` (including cross-investigation IDOR).

### POST `/investigations/{investigation_id}/approvals/{approval_id}/approve`
Atomically record an approval decision in PostgreSQL, insert a durable outbox dispatch entry, and schedule ARQ resumption (`Command(resume=...)`).

**Request**
```json
{
  "note": "Proceed to synthesis"
}
```

**Response `200`**
```json
{
  "approval": { "id": "uuid", "status": "approved", "decided_by": "researcher-1" },
  "execution_status": "waiting_for_approval",
  "dispatch_status": "dispatched"
}
```
(`execution_status` remains `waiting_for_approval` until the ARQ resume worker atomically claims the execution into `running`; `dispatch_status` is `"pending_retry"` if Redis enqueue is temporarily unavailable and scheduled for outbox recovery.)

**Errors**: `401`, `403`, `404`, `409 Conflict` (already decided, cancelled, or terminal), `422 Unprocessable Entity`.

### POST `/investigations/{investigation_id}/approvals/{approval_id}/reject`
Atomically reject a paused execution with a required structured reason and transition execution/investigation to terminal `rejected` without resuming synthesis.

**Request**
```json
{
  "reason": "Missing primary baseline benchmarks",
  "note": "Re-run with expanded query"
}
```

**Response `200`**
```json
{
  "approval": { "id": "uuid", "status": "rejected", "decision_reason": "Missing primary baseline benchmarks" },
  "execution_status": "rejected",
  "dispatch_status": "rejected"
}
```

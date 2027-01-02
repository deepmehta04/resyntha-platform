import type { StatusVariant } from "@/components/ui/status-badge";

/* ── Enums ──────────────────────────────────────────────────── */

export type InvestigationStatus =
  | "created"
  | "planning"
  | "retrieving"
  | "validating"
  | "extracting"
  | "analyzing"
  | "waiting_for_approval"
  | "generating"
  | "completed"
  | "failed"
  | "cancelled"
  | "rejected";

export type TimelineStage =
  | "created"
  | "planning"
  | "retrieving"
  | "validating"
  | "extracting"
  | "analyzing"
  | "waiting_for_approval"
  | "generating"
  | "completed"
  | "failed"
  | "cancelled"
  | "rejected";

export type TimelineStatus =
  | "success"
  | "failure"
  | "pending"
  | "running";

export type ArtifactType =
  | "execution_plan"
  | "paper_collection"
  | "validated_collection"
  | "knowledge_package"
  | "research_landscape"
  | "research_gap_report"
  | "comparison_matrix"
  | "trend_report"
  | "opportunity_report"
  | "research_ideas"
  | "final_report";

export type ArtifactStatus =
  | "pending"
  | "generating"
  | "ready"
  | "failed";

export type ExecutionStatus =
  | "pending"
  | "running"
  | "waiting_for_approval"
  | "failed"
  | "completed"
  | "cancelled"
  | "rejected";

export type ApprovalStatus =
  | "pending"
  | "approved"
  | "rejected"
  | "cancelled";

export type ApprovalOutboxStatus =
  | "pending"
  | "dispatched"
  | "completed"
  | "failed";

export type ExecutionStageStatus =
  | "pending"
  | "running"
  | "completed"
  | "partial_success"
  | "failed"
  | "skipped";

/* ── Domain models ──────────────────────────────────────────── */

export interface Investigation {
  id: string;
  title: string;
  topic: string;
  status: InvestigationStatus;
  paper_limit: number;
  created_at: string;
  updated_at: string;
  metadata: Record<string, unknown> | null;
}

export interface CreateInvestigationRequest {
  title: string;
  topic: string;
  paper_limit?: number;
}

export interface TimelineEvent {
  stage: TimelineStage;
  status: TimelineStatus;
  message: string;
  created_at: string;
}

export interface Artifact {
  id: string;
  investigation_id: string;
  artifact_type: ArtifactType;
  version: number;
  status: ArtifactStatus;
  payload: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface Paper {
  id: string;
  title: string;
  abstract: string | null;
  authors: string[];
  doi: string | null;
  venue: string | null;
  year: number | null;
  citation_count: number | null;
  url: string | null;
  source: string;
  score: number;
  created_at: string;
  updated_at: string;
}

export interface RetrieveRequest {
  query: string;
  paper_limit?: number;
}

export interface RetrieveAcceptedResponse {
  execution_id: string;
  status: string;
  message?: string | null;
  queue_position?: number | null;
}

export interface Execution {
  id: string;
  investigation_id: string;
  status: ExecutionStatus;
  outcome?: string;
  workflow_mode?: string;
  failure_reason?: string | null;
  pending_approval_id?: string | null;
  trigger: string;
  created_by: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
  metadata: Record<string, unknown>;
}

export interface ApprovalPaperSummary {
  paper_id: string;
  title: string;
  abstract_snippet?: string;
  year: number | null;
  venue: string | null;
  source: string;
  score: number;
  validation_status: string | null;
  doi: string | null;
  url: string | null;
}

export interface ApprovalSufficiencyContext {
  sufficiency_status?: string;
  sufficient_for_synthesis?: boolean;
  usable_paper_count?: number;
  provider_diversity_count?: number;
  covered_questions?: string[];
  uncovered_questions?: string[];
  missing_aspects?: string[];
  rationale?: string;
  deterministic_override_reason?: string | null;
}

export interface ApprovalReviewPayload {
  execution_id: string | null;
  investigation_id: string;
  requested_stage: string;
  research_question: string;
  plan_objective: string | null;
  key_questions: string[];
  sub_queries: string[];
  executed_queries: string[];
  paper_count: number;
  usable_paper_count: number;
  papers: ApprovalPaperSummary[];
  validation_summary: Record<string, unknown> | null;
  sufficiency: ApprovalSufficiencyContext | null;
  refinement_history: Record<string, unknown>[];
  warnings: string[];
  requested_at: string;
}

export interface ExecutionApproval {
  id: string;
  execution_id: string;
  investigation_id: string;
  status: ApprovalStatus;
  interrupt_id: string;
  checkpoint_id: string | null;
  thread_id: string;
  requested_stage: string;
  review_payload: ApprovalReviewPayload;
  requested_at: string;
  decided_at: string | null;
  decided_by: string | null;
  decision_reason: string | null;
  decision_note: string | null;
  dispatch_status?: ApprovalOutboxStatus | null;
  dispatch_attempts?: number | null;
  created_at: string;
  updated_at: string;
}

export interface ApproveExecutionRequest {
  note?: string | null;
}

export interface RejectExecutionRequest {
  reason: string;
  note?: string | null;
}

export interface ApprovalDecisionResponse {
  approval: ExecutionApproval;
  execution_status: ExecutionStatus;
  dispatch_status: string;
}

export interface ExecutionStage {
  id: string;
  execution_id: string;
  stage_name: string;
  status: ExecutionStageStatus;
  attempt: number;
  started_at: string;
  completed_at: string | null;
  duration_ms: number | null;
  error_message: string | null;
  created_at: string;
}

/* ── Status mappers (API → StatusBadge) ─────────────────────── */

const INVESTIGATION_MAP: Record<InvestigationStatus, StatusVariant> = {
  created: "pending",
  planning: "pending",
  retrieving: "running",
  validating: "running",
  extracting: "running",
  analyzing: "running",
  waiting_for_approval: "warning",
  generating: "running",
  completed: "success",
  failed: "failure",
  cancelled: "skipped",
  rejected: "failure",
};

export function mapInvestigationStatus(s: InvestigationStatus): StatusVariant {
  return INVESTIGATION_MAP[s];
}

const TIMELINE_MAP: Record<TimelineStatus, StatusVariant> = {
  success: "success",
  failure: "failure",
  pending: "pending",
  running: "running",
};

export function mapTimelineStatus(s: TimelineStatus): StatusVariant {
  return TIMELINE_MAP[s];
}

const ARTIFACT_MAP: Record<ArtifactStatus, StatusVariant> = {
  pending: "pending",
  generating: "running",
  ready: "success",
  failed: "failure",
};

export function mapArtifactStatus(s: ArtifactStatus): StatusVariant {
  return ARTIFACT_MAP[s];
}

const EXECUTION_MAP: Record<ExecutionStatus, StatusVariant> = {
  pending: "pending",
  running: "running",
  waiting_for_approval: "warning",
  failed: "failure",
  completed: "success",
  cancelled: "skipped",
  rejected: "failure",
};

export function mapExecutionStatus(s: ExecutionStatus): StatusVariant {
  return EXECUTION_MAP[s];
}

const STAGE_MAP: Record<ExecutionStageStatus, StatusVariant> = {
  pending: "pending",
  running: "running",
  completed: "success",
  partial_success: "warning",
  failed: "failure",
  skipped: "skipped",
};

export function mapStageStatus(s: ExecutionStageStatus): StatusVariant {
  return STAGE_MAP[s];
}

export type ReadingStatusValue = "unread" | "reading" | "completed" | "skipped";

export function isExecutionTerminal(s: ExecutionStatus): boolean {
  return (
    s === "completed" ||
    s === "failed" ||
    s === "cancelled" ||
    s === "rejected"
  );
}

/* ── Query key factory ──────────────────────────────────────── */

export const queryKeys = {
  investigations: {
    all: ["investigations"] as const,
    detail: (id: string) => ["investigations", id] as const,
    timeline: (id: string) => ["investigations", id, "timeline"] as const,
  },
  artifacts: {
    byInvestigation: (id: string) => ["investigations", id, "artifacts"] as const,
  },
  papers: {
    byInvestigation: (id: string) => ["investigations", id, "papers"] as const,
  },
  executions: {
    byInvestigation: (id: string) => ["investigations", id, "executions"] as const,
    detail: (id: string) => ["executions", id] as const,
    stages: (id: string) => ["executions", id, "stages"] as const,
  },
  approvals: {
    byInvestigation: (id: string) => ["investigations", id, "approvals"] as const,
    detail: (invId: string, approvalId: string) =>
      ["investigations", invId, "approvals", approvalId] as const,
  },
  graph: {
    byInvestigation: (id: string) => ["investigations", id, "graph"] as const,
  },
  copilot: {
    chat: (id: string) => ["investigations", id, "copilot", "chat"] as const,
    history: (id: string) => ["investigations", id, "copilot", "messages"] as const,
  },
} as const;

/* ── Copilot types ──────────────────────────────────────────── */

export interface CopilotMessageDisplay {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Citation[];
  suggested_questions?: string[];
  created_at: string;
}

export interface Citation {
  paper_title: string;
  paper_id: string;
  relevance: string;
}

export interface ChatRequest {
  question: string;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  confidence: number;
  reasoning: string;
  suggested_questions: string[];
  message_id: string;
  conversation_id: string;
}

export type StreamChunk =
  | { type: "token"; content: string }
  | {
      type: "done";
      message_id: string;
      conversation_id: string;
      citations: Citation[];
      suggested_questions: string[];
      confidence: number;
      reasoning: string;
    }
  | { type: "error"; message: string };

export interface StreamingMessage {
  id: string;
  role: "assistant";
  content: string;
  sources: Citation[];
  suggested_questions: string[];
  created_at: string;
}

import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  ShieldAlert,
  XCircle,
} from "lucide-react";

import { AppError } from "@/api/errors";
import { StatusBadge, type StatusVariant } from "@/components/ui/status-badge";
import {
  useApproveExecution,
  useRejectExecution,
} from "@/hooks/useApprovals";
import { formatDateTime } from "@/lib/format";
import type { ApprovalStatus, ExecutionApproval } from "@/types";

export interface ApprovalReviewPanelProps {
  investigationId: string;
  approval: ExecutionApproval;
}

const APPROVAL_STATUS_VARIANT: Record<ApprovalStatus, StatusVariant> = {
  pending: "warning",
  approved: "success",
  rejected: "failure",
  cancelled: "skipped",
};

function formatDecisionError(err: unknown): string {
  if (err instanceof AppError) {
    if (err.kind === "conflict") {
      return `This approval is no longer pending: ${err.message}. State has been refreshed.`;
    }
    if (err.kind === "unauthorized" || err.kind === "forbidden") {
      return "You must be authenticated with permission to decide this approval.";
    }
    return err.message;
  }
  if (err instanceof Error) return err.message;
  return "Failed to submit decision.";
}

export function ApprovalReviewPanel({
  investigationId,
  approval,
}: ApprovalReviewPanelProps) {
  const [note, setNote] = useState("");
  const [rejectMode, setRejectMode] = useState(false);
  const [rejectReason, setRejectReason] = useState("");
  const [validationError, setValidationError] = useState<string | null>(null);

  const approveMutation = useApproveExecution(investigationId);
  const rejectMutation = useRejectExecution(investigationId);
  const isSubmitting = approveMutation.isPending || rejectMutation.isPending;

  const payload = approval.review_payload;
  const isPending = approval.status === "pending";
  const serverError = approveMutation.error ?? rejectMutation.error;
  const errorBanner = validationError ?? (serverError ? formatDecisionError(serverError) : null);

  function handleApprove() {
    setValidationError(null);
    approveMutation.mutate({
      approvalId: approval.id,
      body: note.trim() ? { note: note.trim() } : {},
    });
  }

  function handleRejectSubmit() {
    const cleaned = rejectReason.trim();
    if (cleaned.length < 3) {
      setValidationError(
        "Please provide a rejection reason (at least 3 characters).",
      );
      return;
    }
    setValidationError(null);
    rejectMutation.mutate({
      approvalId: approval.id,
      body: {
        reason: cleaned,
        note: note.trim() || undefined,
      },
    });
  }

  return (
    <section
      aria-label="Human Approval Review"
      className="space-y-4 rounded-lg border border-border bg-surface-card p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border pb-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-warning" />
            <h3 className="text-sm font-semibold text-text-primary">
              Human Review Before Synthesis
            </h3>
            <StatusBadge
              status={APPROVAL_STATUS_VARIANT[approval.status]}
              label={approval.status}
              className="capitalize"
            />
          </div>
          <p className="text-xs text-text-muted">
            Stage: <span className="font-mono">{approval.requested_stage}</span>{" "}
            · Requested: {formatDateTime(approval.requested_at)}
          </p>
        </div>

        {approval.dispatch_status && (
          <span className="rounded bg-surface-active px-2 py-0.5 text-xs text-text-secondary">
            Dispatch: {approval.dispatch_status}
          </span>
        )}
      </div>

      {/* Research question & plan */}
      <div className="space-y-2 text-sm">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-text-muted">
            Research Question
          </p>
          <p className="mt-0.5 text-text-primary">{payload.research_question}</p>
        </div>

        {payload.plan_objective && (
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-text-muted">
              Plan Objective
            </p>
            <p className="mt-0.5 text-text-secondary">
              {payload.plan_objective}
            </p>
          </div>
        )}

        {payload.key_questions?.length > 0 && (
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-text-muted">
              Key Questions
            </p>
            <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs text-text-secondary">
              {payload.key_questions.map((q) => (
                <li key={q}>{q}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {/* Evidence summary & sufficiency */}
      <div className="grid grid-cols-2 gap-3 rounded-md bg-surface p-3 text-xs sm:grid-cols-4">
        <div>
          <span className="text-text-muted">Total Papers</span>
          <p className="mt-0.5 font-semibold text-text-primary">
            {payload.paper_count}
          </p>
        </div>
        <div>
          <span className="text-text-muted">Usable Papers</span>
          <p className="mt-0.5 font-semibold text-text-primary">
            {payload.usable_paper_count}
          </p>
        </div>
        <div>
          <span className="text-text-muted">Queries Run</span>
          <p className="mt-0.5 font-semibold text-text-primary">
            {payload.executed_queries?.length ?? 0}
          </p>
        </div>
        <div>
          <span className="text-text-muted">Sufficiency</span>
          <p className="mt-0.5 font-semibold text-text-primary capitalize">
            {payload.sufficiency?.sufficiency_status?.replace(/_/g, " ") ??
              "n/a"}
          </p>
        </div>
      </div>

      {payload.sufficiency?.rationale && (
        <p className="text-xs text-text-secondary">
          <span className="font-medium text-text-primary">Rationale: </span>
          {payload.sufficiency.rationale}
        </p>
      )}

      {/* Warnings */}
      {payload.warnings?.length > 0 && (
        <div
          role="note"
          className="rounded-md border border-warning/30 bg-warning/5 p-3 text-xs text-warning"
        >
          <div className="flex items-center gap-1.5 font-medium">
            <AlertTriangle className="h-3.5 w-3.5" />
            <span>Warnings & Evidence Gaps</span>
          </div>
          <ul className="mt-1.5 list-disc space-y-0.5 pl-4">
            {payload.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Evidence papers preview */}
      {payload.papers?.length > 0 && (
        <div className="space-y-1.5">
          <p className="text-xs font-medium uppercase tracking-wider text-text-muted">
            Evidence Preview ({payload.papers.length})
          </p>
          <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
            {payload.papers.slice(0, 8).map((paper) => (
              <div
                key={paper.paper_id}
                className="flex items-start justify-between gap-2 rounded border border-border bg-surface px-3 py-2 text-xs"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5 font-medium text-text-primary">
                    <FileText className="h-3.5 w-3.5 shrink-0 text-text-muted" />
                    <span className="truncate">{paper.title}</span>
                  </div>
                  <p className="mt-0.5 text-text-muted">
                    {paper.source}
                    {paper.year ? ` · ${paper.year}` : ""}
                    {paper.venue ? ` · ${paper.venue}` : ""}
                    {paper.validation_status
                      ? ` · ${paper.validation_status}`
                      : ""}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {errorBanner && (
        <div
          role="alert"
          className="rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive"
        >
          {errorBanner}
        </div>
      )}

      {/* Interactive decision form when PENDING, audit summary once decided */}
      {isPending ? (
        <div className="space-y-3 border-t border-border pt-3">
          <div>
            <label
              htmlFor={`approval-note-${approval.id}`}
              className="block text-xs font-medium text-text-secondary"
            >
              Reviewer Note (optional)
            </label>
            <input
              id={`approval-note-${approval.id}`}
              type="text"
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Optional instructions or review notes..."
              disabled={isSubmitting}
              className="mt-1 w-full rounded-md border border-border bg-surface px-3 py-1.5 text-sm text-text-primary focus:outline-none focus:ring-2 focus:ring-accent-default"
            />
          </div>

          {rejectMode && (
            <div>
              <label
                htmlFor={`reject-reason-${approval.id}`}
                className="block text-xs font-medium text-text-secondary"
              >
                Rejection Reason (required)
              </label>
              <textarea
                id={`reject-reason-${approval.id}`}
                rows={2}
                value={rejectReason}
                onChange={(e) => setRejectReason(e.target.value)}
                placeholder="Explain why synthesis should not proceed..."
                disabled={isSubmitting}
                className="mt-1 w-full rounded-md border border-border bg-surface px-3 py-1.5 text-sm text-text-primary focus:outline-none focus:ring-2 focus:ring-destructive"
              />
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleApprove}
              disabled={isSubmitting}
              className="inline-flex items-center gap-1.5 rounded-md bg-success px-3 py-1.5 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              {approveMutation.isPending ? "Approving..." : "Approve & Resume"}
            </button>

            {!rejectMode ? (
              <button
                type="button"
                onClick={() => setRejectMode(true)}
                disabled={isSubmitting}
                className="inline-flex items-center gap-1.5 rounded-md border border-destructive/40 px-3 py-1.5 text-xs font-medium text-destructive hover:bg-destructive/10 disabled:opacity-50"
              >
                <XCircle className="h-3.5 w-3.5" />
                Reject
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={handleRejectSubmit}
                  disabled={isSubmitting}
                  className="inline-flex items-center gap-1.5 rounded-md bg-destructive px-3 py-1.5 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50"
                >
                  <XCircle className="h-3.5 w-3.5" />
                  {rejectMutation.isPending
                    ? "Rejecting..."
                    : "Confirm Rejection"}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setRejectMode(false);
                    setValidationError(null);
                  }}
                  disabled={isSubmitting}
                  className="rounded-md px-2.5 py-1.5 text-xs text-text-secondary hover:bg-surface-active"
                >
                  Cancel
                </button>
              </>
            )}
          </div>
        </div>
      ) : (
        <div className="space-y-1 border-t border-border pt-3 text-xs text-text-secondary">
          <p>
            <span className="font-medium text-text-primary">Decided by: </span>
            {approval.decided_by ?? "unknown"}
            {approval.decided_at
              ? ` · ${formatDateTime(approval.decided_at)}`
              : ""}
          </p>
          {approval.decision_reason && (
            <p>
              <span className="font-medium text-text-primary">Reason: </span>
              {approval.decision_reason}
            </p>
          )}
          {approval.decision_note && (
            <p>
              <span className="font-medium text-text-primary">Note: </span>
              {approval.decision_note}
            </p>
          )}
        </div>
      )}
    </section>
  );
}

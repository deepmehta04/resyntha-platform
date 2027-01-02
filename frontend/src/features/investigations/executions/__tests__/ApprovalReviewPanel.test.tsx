import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AppError } from "@/api/errors";
import type { ExecutionApproval } from "@/types";

import { ApprovalReviewPanel } from "../components/ApprovalReviewPanel";

afterEach(cleanup);

const mockApproveMutate = vi.fn();
const mockRejectMutate = vi.fn();

vi.mock("@/hooks/useApprovals", () => ({
  useApproveExecution: vi.fn(),
  useRejectExecution: vi.fn(),
}));

import {
  useApproveExecution,
  useRejectExecution,
} from "@/hooks/useApprovals";

const basePendingApproval: ExecutionApproval = {
  id: "app-1",
  execution_id: "exec-1",
  investigation_id: "inv-1",
  status: "pending",
  interrupt_id: "int-1",
  checkpoint_id: "ckpt-1",
  thread_id: "resyntha:research:exec:exec-1",
  requested_stage: "synthesize_research",
  review_payload: {
    execution_id: "exec-1",
    investigation_id: "inv-1",
    requested_stage: "synthesize_research",
    research_question: "What are the scaling laws of sparse retrieval?",
    plan_objective: "Evaluate retrieval efficiency vs accuracy.",
    key_questions: ["How does index size affect recall?"],
    sub_queries: ["sparse retrieval scaling laws"],
    executed_queries: ["sparse retrieval scaling laws"],
    paper_count: 3,
    usable_paper_count: 2,
    papers: [
      {
        paper_id: "p-1",
        title: "SPLADE Scaling Benchmarks",
        year: 2025,
        venue: "SIGIR",
        source: "arxiv",
        score: 0.92,
        validation_status: "valid",
        doi: "10.1000/splade",
        url: "https://example.org/splade",
      },
    ],
    validation_summary: { valid: 2, invalid: 1 },
    sufficiency: {
      sufficiency_status: "sufficient",
      sufficient_for_synthesis: true,
      usable_paper_count: 2,
      rationale: "Covers empirical recall and latency measurements.",
    },
    refinement_history: [],
    warnings: ["1 retrieved paper(s) failed metadata validation."],
    requested_at: "2027-01-01T10:00:00Z",
  },
  requested_at: "2027-01-01T10:00:00Z",
  decided_at: null,
  decided_by: null,
  decision_reason: null,
  decision_note: null,
  dispatch_status: null,
  dispatch_attempts: null,
  created_at: "2027-01-01T10:00:00Z",
  updated_at: "2027-01-01T10:00:00Z",
};

describe("ApprovalReviewPanel", () => {
  beforeEach(() => {
    mockApproveMutate.mockReset();
    mockRejectMutate.mockReset();
    vi.mocked(useApproveExecution).mockReturnValue({
      mutate: mockApproveMutate,
      isPending: false,
      error: null,
    } as unknown as ReturnType<typeof useApproveExecution>);
    vi.mocked(useRejectExecution).mockReturnValue({
      mutate: mockRejectMutate,
      isPending: false,
      error: null,
    } as unknown as ReturnType<typeof useRejectExecution>);
  });

  it("displays research context, evidence preview, and warnings for pending approval", () => {
    render(
      <ApprovalReviewPanel
        investigationId="inv-1"
        approval={basePendingApproval}
      />,
    );

    expect(screen.getByText("Human Review Before Synthesis")).toBeInTheDocument();
    expect(
      screen.getByText("What are the scaling laws of sparse retrieval?"),
    ).toBeInTheDocument();
    expect(screen.getByText("SPLADE Scaling Benchmarks")).toBeInTheDocument();
    expect(
      screen.getByText("1 retrieved paper(s) failed metadata validation."),
    ).toBeInTheDocument();
  });

  it("submits approve mutation with optional reviewer note", () => {
    render(
      <ApprovalReviewPanel
        investigationId="inv-1"
        approval={basePendingApproval}
      />,
    );

    const noteInput = screen.getByLabelText("Reviewer Note (optional)");
    fireEvent.change(noteInput, { target: { value: "Looks solid" } });
    fireEvent.click(screen.getByRole("button", { name: /Approve & Resume/i }));

    expect(mockApproveMutate).toHaveBeenCalledWith({
      approvalId: "app-1",
      body: { note: "Looks solid" },
    });
  });

  it("requires a rejection reason before submitting reject mutation", () => {
    render(
      <ApprovalReviewPanel
        investigationId="inv-1"
        approval={basePendingApproval}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /^Reject$/i }));
    fireEvent.click(screen.getByRole("button", { name: /Confirm Rejection/i }));

    expect(
      screen.getByText(/Please provide a rejection reason/i),
    ).toBeInTheDocument();
    expect(mockRejectMutate).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Rejection Reason (required)"), {
      target: { value: "Missing primary benchmarks" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Confirm Rejection/i }));

    expect(mockRejectMutate).toHaveBeenCalledWith({
      approvalId: "app-1",
      body: { reason: "Missing primary benchmarks", note: undefined },
    });
  });

  it("renders conflict error banner when stale approval is submitted", () => {
    vi.mocked(useApproveExecution).mockReturnValue({
      mutate: mockApproveMutate,
      isPending: false,
      error: new AppError("conflict", "Approval already decided", 409),
    } as unknown as ReturnType<typeof useApproveExecution>);

    render(
      <ApprovalReviewPanel
        investigationId="inv-1"
        approval={basePendingApproval}
      />,
    );

    expect(screen.getByRole("alert")).toHaveTextContent(
      /no longer pending/i,
    );
  });

  it("renders decided audit metadata when already rejected", () => {
    const rejected: ExecutionApproval = {
      ...basePendingApproval,
      status: "rejected",
      decided_by: "researcher-1",
      decided_at: "2027-01-01T10:05:00Z",
      decision_reason: "Insufficient benchmarks",
      decision_note: "Re-run with ArXiv",
    };

    render(
      <ApprovalReviewPanel investigationId="inv-1" approval={rejected} />,
    );

    expect(screen.getByText(/researcher-1/)).toBeInTheDocument();
    expect(screen.getByText(/Insufficient benchmarks/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Approve & Resume/i })).toBeNull();
  });
});

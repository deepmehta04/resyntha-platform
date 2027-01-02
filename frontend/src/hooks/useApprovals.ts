import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  approveExecutionApproval,
  fetchInvestigationApprovals,
  rejectExecutionApproval,
} from "@/services/approvals";
import { useNotificationsStore } from "@/stores/notifications";
import type {
  ApprovalDecisionResponse,
  ApprovalStatus,
  ApproveExecutionRequest,
  ExecutionApproval,
  RejectExecutionRequest,
} from "@/types";
import { queryKeys } from "@/types";

export function useApprovals(
  investigationId: string | undefined,
  options?: { status?: ApprovalStatus; refetchWhileWaiting?: boolean },
) {
  return useQuery<ExecutionApproval[]>({
    queryKey: queryKeys.approvals.byInvestigation(investigationId!),
    queryFn: () => fetchInvestigationApprovals(investigationId!, options?.status),
    enabled: !!investigationId,
    retry: false,
    refetchInterval: options?.refetchWhileWaiting ? 3000 : false,
  });
}

export function useApproveExecution(investigationId: string | undefined) {
  const qc = useQueryClient();
  const notify = useNotificationsStore((s) => s.addNotification);

  return useMutation<
    ApprovalDecisionResponse,
    Error,
    { approvalId: string; body?: ApproveExecutionRequest }
  >({
    mutationFn: ({ approvalId, body }) =>
      approveExecutionApproval(investigationId!, approvalId, body),
    onSuccess: (res) => {
      if (investigationId) {
        qc.invalidateQueries({
          queryKey: queryKeys.approvals.byInvestigation(investigationId),
        });
        qc.invalidateQueries({
          queryKey: queryKeys.executions.byInvestigation(investigationId),
        });
        qc.invalidateQueries({
          queryKey: queryKeys.investigations.detail(investigationId),
        });
        qc.invalidateQueries({
          queryKey: queryKeys.investigations.timeline(investigationId),
        });
      }
      qc.invalidateQueries({
        queryKey: queryKeys.executions.detail(res.approval.execution_id),
      });
      notify({
        type: "success",
        title: "Approval recorded",
        message:
          res.dispatch_status === "pending_retry"
            ? "Approved. Resume job queued for recovery retry."
            : "Approved. Workflow resumption has been queued.",
      });
    },
    onError: () => {
      if (investigationId) {
        qc.invalidateQueries({
          queryKey: queryKeys.approvals.byInvestigation(investigationId),
        });
        qc.invalidateQueries({
          queryKey: queryKeys.executions.byInvestigation(investigationId),
        });
      }
    },
  });
}

export function useRejectExecution(investigationId: string | undefined) {
  const qc = useQueryClient();
  const notify = useNotificationsStore((s) => s.addNotification);

  return useMutation<
    ApprovalDecisionResponse,
    Error,
    { approvalId: string; body: RejectExecutionRequest }
  >({
    mutationFn: ({ approvalId, body }) =>
      rejectExecutionApproval(investigationId!, approvalId, body),
    onSuccess: (res) => {
      if (investigationId) {
        qc.invalidateQueries({
          queryKey: queryKeys.approvals.byInvestigation(investigationId),
        });
        qc.invalidateQueries({
          queryKey: queryKeys.executions.byInvestigation(investigationId),
        });
        qc.invalidateQueries({
          queryKey: queryKeys.investigations.detail(investigationId),
        });
        qc.invalidateQueries({
          queryKey: queryKeys.investigations.timeline(investigationId),
        });
      }
      qc.invalidateQueries({
        queryKey: queryKeys.executions.detail(res.approval.execution_id),
      });
      notify({
        type: "info",
        title: "Execution rejected",
        message: "The workflow was stopped before final synthesis.",
      });
    },
    onError: () => {
      if (investigationId) {
        qc.invalidateQueries({
          queryKey: queryKeys.approvals.byInvestigation(investigationId),
        });
        qc.invalidateQueries({
          queryKey: queryKeys.executions.byInvestigation(investigationId),
        });
      }
    },
  });
}

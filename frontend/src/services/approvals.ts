import api from "@/lib/api";
import type {
  ApprovalDecisionResponse,
  ApprovalStatus,
  ApproveExecutionRequest,
  ExecutionApproval,
  RejectExecutionRequest,
} from "@/types";

export async function fetchInvestigationApprovals(
  investigationId: string,
  status?: ApprovalStatus,
): Promise<ExecutionApproval[]> {
  const params = status ? { status } : undefined;
  const { data } = await api.get<ExecutionApproval[]>(
    `/investigations/${investigationId}/approvals`,
    { params },
  );
  return data;
}

export async function fetchApprovalDetail(
  investigationId: string,
  approvalId: string,
): Promise<ExecutionApproval> {
  const { data } = await api.get<ExecutionApproval>(
    `/investigations/${investigationId}/approvals/${approvalId}`,
  );
  return data;
}

export async function approveExecutionApproval(
  investigationId: string,
  approvalId: string,
  body: ApproveExecutionRequest = {},
): Promise<ApprovalDecisionResponse> {
  const { data } = await api.post<ApprovalDecisionResponse>(
    `/investigations/${investigationId}/approvals/${approvalId}/approve`,
    body,
  );
  return data;
}

export async function rejectExecutionApproval(
  investigationId: string,
  approvalId: string,
  body: RejectExecutionRequest,
): Promise<ApprovalDecisionResponse> {
  const { data } = await api.post<ApprovalDecisionResponse>(
    `/investigations/${investigationId}/approvals/${approvalId}/reject`,
    body,
  );
  return data;
}

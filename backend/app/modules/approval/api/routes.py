"""Authenticated, investigation-scoped Human-in-the-Loop Approval REST API."""

from __future__ import annotations

import asyncio
import uuid

from fastapi import APIRouter, Depends, Query, status

from app.cache import CacheService
from app.cache.keys import all_investigation_pattern
from app.database.session import session_scope
from app.modules.approval.dispatcher import (
    finalize_outbox_dispatch_error,
    finalize_outbox_dispatch_success,
    prepare_outbox_dispatch,
)
from app.modules.approval.domain.models import ApprovalStatus
from app.modules.approval.schemas.request import (
    ApproveExecutionRequest,
    RejectExecutionRequest,
)
from app.modules.approval.schemas.response import (
    ApprovalDecisionResponse,
    ExecutionApprovalResponse,
)
from app.modules.approval.service.service import ApprovalService
from app.security.auth import AuthenticatedActor, require_authenticated_actor

router = APIRouter(tags=["approvals"])


async def _invalidate_investigation_cache(investigation_id: uuid.UUID) -> None:
    try:
        await CacheService().delete_pattern(all_investigation_pattern(str(investigation_id)))
    except Exception:
        pass


@router.get(
    "/investigations/{investigation_id}/approvals",
    response_model=list[ExecutionApprovalResponse],
)
async def list_investigation_approvals(
    investigation_id: uuid.UUID,
    status_filter: ApprovalStatus | None = Query(default=None, alias="status"),
    actor: AuthenticatedActor = Depends(require_authenticated_actor),
) -> list[ExecutionApprovalResponse]:
    """List approval requests for an authorized investigation."""

    def _run() -> list[ExecutionApprovalResponse]:
        with session_scope() as db:
            return ApprovalService(db).list_approvals(
                investigation_id, actor, status_filter=status_filter
            )

    return await asyncio.to_thread(_run)


@router.get(
    "/investigations/{investigation_id}/approvals/{approval_id}",
    response_model=ExecutionApprovalResponse,
)
async def get_investigation_approval(
    investigation_id: uuid.UUID,
    approval_id: uuid.UUID,
    actor: AuthenticatedActor = Depends(require_authenticated_actor),
) -> ExecutionApprovalResponse:
    """Return one approval request and its sanitized review payload."""

    def _run() -> ExecutionApprovalResponse:
        with session_scope() as db:
            return ApprovalService(db).get_approval(investigation_id, approval_id, actor)

    return await asyncio.to_thread(_run)


@router.post(
    "/investigations/{investigation_id}/approvals/{approval_id}/approve",
    response_model=ApprovalDecisionResponse,
    status_code=status.HTTP_200_OK,
)
async def approve_investigation_execution(
    investigation_id: uuid.UUID,
    approval_id: uuid.UUID,
    body: ApproveExecutionRequest,
    actor: AuthenticatedActor = Depends(require_authenticated_actor),
) -> ApprovalDecisionResponse:
    """Approve a paused workflow execution and durably enqueue resumption."""

    def _commit_approval() -> tuple[ApprovalDecisionResponse, uuid.UUID]:
        with session_scope() as db:
            return ApprovalService(db).approve(investigation_id, approval_id, actor, body)

    decision_resp, outbox_id = await asyncio.to_thread(_commit_approval)

    from app.workers.worker import enqueue_approval_resume

    def _prepare_dispatch():
        with session_scope() as db:
            return prepare_outbox_dispatch(db, outbox_id)

    prepared = await asyncio.to_thread(_prepare_dispatch)
    if prepared.action != "dispatch":
        dispatch_status = prepared.action
    else:
        try:
            job_id = await enqueue_approval_resume(
                prepared.execution_id,
                prepared.approval_id,
            )
        except Exception as exc:
            err_type = type(exc).__name__

            def _record_err() -> None:
                with session_scope() as db:
                    finalize_outbox_dispatch_error(db, outbox_id, prepared, err_type=err_type)

            await asyncio.to_thread(_record_err)
            dispatch_status = "pending_retry"
        else:

            def _record_ok() -> None:
                with session_scope() as db:
                    finalize_outbox_dispatch_success(db, outbox_id, prepared, job_id=job_id)

            await asyncio.to_thread(_record_ok)
            dispatch_status = "dispatched"

    await _invalidate_investigation_cache(investigation_id)
    return decision_resp.model_copy(update={"dispatch_status": dispatch_status})


@router.post(
    "/investigations/{investigation_id}/approvals/{approval_id}/reject",
    response_model=ApprovalDecisionResponse,
    status_code=status.HTTP_200_OK,
)
async def reject_investigation_execution(
    investigation_id: uuid.UUID,
    approval_id: uuid.UUID,
    body: RejectExecutionRequest,
    actor: AuthenticatedActor = Depends(require_authenticated_actor),
) -> ApprovalDecisionResponse:
    """Reject a paused workflow execution with a structured reason."""

    def _commit_rejection() -> ApprovalDecisionResponse:
        with session_scope() as db:
            return ApprovalService(db).reject(investigation_id, approval_id, actor, body)

    decision_resp = await asyncio.to_thread(_commit_rejection)
    await _invalidate_investigation_cache(investigation_id)
    return decision_resp

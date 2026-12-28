"""Domain exceptions for execution ownership, leases, fencing, and transitions."""

from __future__ import annotations

import uuid


class ExecutionOwnershipError(RuntimeError):
    """Base exception for execution ownership and transition failures."""


class ExecutionAlreadyClaimedError(ExecutionOwnershipError):
    """Raised when a worker attempts to claim an execution already leased."""

    def __init__(self, execution_id: uuid.UUID, reason: str = "already_claimed") -> None:
        self.execution_id = execution_id
        self.reason = reason
        super().__init__(f"Execution {execution_id} cannot be claimed ({reason})")


class StaleOwnershipError(ExecutionOwnershipError):
    """Raised when a worker attempts a mutation with a stale owner token or fence."""

    def __init__(
        self,
        execution_id: uuid.UUID,
        *,
        owner_token: str | None = None,
        expected_version: int | None = None,
        actual_version: int | None = None,
        reason: str = "fencing_token_mismatch",
    ) -> None:
        self.execution_id = execution_id
        self.owner_token = owner_token
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.reason = reason
        super().__init__(
            f"Stale ownership for execution {execution_id}: {reason} "
            f"(expected_version={expected_version}, actual_version={actual_version})"
        )


class ExecutionCancelledError(ExecutionOwnershipError):
    """Raised when an execution is cancelled before or during pipeline execution."""

    def __init__(self, execution_id: uuid.UUID) -> None:
        self.execution_id = execution_id
        super().__init__(f"Execution {execution_id} was cancelled")


class InvalidExecutionTransitionError(ExecutionOwnershipError):
    """Raised when an execution state transition violates the state machine."""

    def __init__(
        self,
        execution_id: uuid.UUID,
        current_status: str,
        target_status: str,
    ) -> None:
        self.execution_id = execution_id
        self.current_status = current_status
        self.target_status = target_status
        super().__init__(
            f"Invalid execution status transition: {current_status} -> {target_status}"
        )

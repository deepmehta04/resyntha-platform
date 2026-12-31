"""Deterministic workflow identity mapping between Resyntha executions and LangGraph threads."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from app.modules.execution.ownership import ExecutionOwnershipContext

# LangGraph root graphs always normalize their internal checkpoint_ns to "".
# Non-empty namespaces are reserved for future subgraphs.
DEFAULT_CHECKPOINT_NS = ""
WORKFLOW_NAMESPACE = "research_v1"
GRAPH_VERSION = "research_v1.0"
SUPPORTED_GRAPH_VERSIONS = frozenset({GRAPH_VERSION})


def derive_thread_id(
    execution_id: uuid.UUID | None,
    *,
    investigation_id: uuid.UUID,
) -> str:
    """Derive a deterministic LangGraph ``thread_id`` for an execution.

    Mapping policy:
      - Tracked execution (``execution_id is not None``): ``resyntha:research:exec:<execution_id>``
        so worker restarts and recovery re-enqueues for the same logical execution always
        target the same checkpoint thread, while any new execution for the same investigation
        receives a distinct ``execution_id`` and never collides with historical checkpoints.
      - Ephemeral untracked run (``execution_id is None``):
        ``resyntha:research:inv:<id>:ephemeral:<uuid>`` for isolated unit runs
        outside an execution record.
    """
    if execution_id is not None:
        return f"resyntha:research:exec:{execution_id}"
    return f"resyntha:research:inv:{investigation_id}:ephemeral:{uuid.uuid4()}"


@dataclass(frozen=True)
class WorkflowIdentity:
    """Immutable identity tying a LangGraph run to an execution and ownership lease."""

    investigation_id: uuid.UUID
    execution_id: uuid.UUID | None
    thread_id: str
    checkpoint_ns: str = DEFAULT_CHECKPOINT_NS
    workflow_namespace: str = WORKFLOW_NAMESPACE
    graph_version: str = GRAPH_VERSION
    ownership: ExecutionOwnershipContext | None = None

    def to_runnable_config(self, *, recursion_limit: int) -> dict[str, Any]:
        """Build the LangGraph runnable config for graph execution."""
        return {
            "recursion_limit": recursion_limit,
            "configurable": {
                "thread_id": self.thread_id,
                "checkpoint_ns": self.checkpoint_ns,
            },
            "metadata": self.checkpoint_metadata(),
        }

    def checkpoint_metadata(self) -> dict[str, Any]:
        """Return compact, JSON-serializable audit metadata stamped onto checkpoints."""
        meta: dict[str, Any] = {
            "workflow_namespace": self.workflow_namespace,
            "graph_version": self.graph_version,
            "workflow_mode": "agentic",
            "investigation_id": str(self.investigation_id),
            "execution_id": str(self.execution_id) if self.execution_id else None,
            "thread_id": self.thread_id,
        }
        if self.ownership is not None:
            meta["owner_token"] = self.ownership.owner_token
            meta["ownership_version"] = self.ownership.ownership_version
            meta["attempt_number"] = self.ownership.attempt_number
        return meta


def build_workflow_identity(
    *,
    investigation_id: uuid.UUID,
    execution_id: uuid.UUID | None = None,
    ownership: ExecutionOwnershipContext | None = None,
    ownership_version: int = 0,
    owner_token: str | None = None,
    attempt_number: int = 1,
) -> WorkflowIdentity:
    """Construct a validated ``WorkflowIdentity`` for graph execution or inspection."""
    resolved_ownership = ownership
    if resolved_ownership is None and execution_id is not None and owner_token:
        resolved_ownership = ExecutionOwnershipContext(
            execution_id=execution_id,
            owner_token=owner_token,
            ownership_version=ownership_version,
            attempt_number=attempt_number,
        )
    return WorkflowIdentity(
        investigation_id=investigation_id,
        execution_id=execution_id,
        thread_id=derive_thread_id(execution_id, investigation_id=investigation_id),
        checkpoint_ns=DEFAULT_CHECKPOINT_NS,
        workflow_namespace=WORKFLOW_NAMESPACE,
        ownership=resolved_ownership,
    )

"""Foundational Pydantic v2 contracts for execution context, provenance, and errors."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

CONTRACT_SCHEMA_VERSION = "1.0.0"

ConfidenceScore = Annotated[float, Field(ge=0.0, le=1.0)]


class ContractComponentKind(StrEnum):
    """Architectural classification distinguishing agents from deterministic services."""

    AGENT = "agent"
    LLM_SERVICE = "llm_service"
    DETERMINISTIC_SERVICE = "deterministic_service"
    EXTERNAL_CLIENT = "external_client"
    PERSISTENCE_SERVICE = "persistence_service"
    ORCHESTRATOR = "orchestrator"


class StageOutcomeStatus(StrEnum):
    """Standardized outcome status for contract responses."""

    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    SKIPPED = "skipped"


class RetryOwnership(StrEnum):
    """Documents which architectural layer owns retries for a component."""

    PROVIDER = "provider"
    SERVICE = "service"
    PIPELINE = "pipeline"
    WORKER = "worker"
    NONE = "none"


class ExecutionContextContract(BaseModel):
    """Execution metadata and lease fence carried across contract boundaries."""

    model_config = ConfigDict(extra="forbid")

    investigation_id: uuid.UUID
    execution_id: uuid.UUID | None = None
    ownership_version: int = Field(default=0, ge=0)
    owner_token: str | None = Field(default=None, max_length=128)
    attempt_number: int = Field(default=1, ge=1)
    trace_id: str | None = Field(default=None, max_length=128)


class SourceProvenance(BaseModel):
    """Verifiable provenance pointer back to an ingested academic source."""

    model_config = ConfigDict(extra="forbid")

    paper_id: uuid.UUID | None = None
    provider: str = Field(..., min_length=1, max_length=64)
    provider_identifier: str | None = Field(default=None, max_length=512)
    doi: str | None = Field(default=None, max_length=255)
    url: str | None = Field(default=None, max_length=1000)
    title: str | None = Field(default=None, max_length=500)
    retrieved_at: datetime | None = None

    @model_validator(mode="after")
    def _require_identifier_or_title(self) -> SourceProvenance:
        if not any(
            [
                self.paper_id is not None,
                bool(self.provider_identifier and self.provider_identifier.strip()),
                bool(self.doi and self.doi.strip()),
                bool(self.url and self.url.strip()),
                bool(self.title and self.title.strip()),
            ]
        ):
            raise ValueError(
                "SourceProvenance requires at least one of paper_id, "
                "provider_identifier, doi, url, or title"
            )
        return self


class ContractError(BaseModel):
    """Structured error emitted across inter-stage and agent boundaries."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=1, max_length=64)
    message: str = Field(..., min_length=1, max_length=1000)
    retryable: bool = False
    stage: str | None = Field(default=None, max_length=64)
    detail: str | None = Field(default=None, max_length=2000)


class ContractOutputBase(BaseModel):
    """Common envelope shared by all stage/agent contract outputs."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=CONTRACT_SCHEMA_VERSION, min_length=1, max_length=32)
    status: StageOutcomeStatus = StageOutcomeStatus.SUCCESS
    partial_success: bool = False
    confidence: ConfidenceScore | None = None
    errors: list[ContractError] = Field(default_factory=list, max_length=200)

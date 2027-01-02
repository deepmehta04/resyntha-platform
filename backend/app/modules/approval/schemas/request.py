"""Request schemas for Human-in-the-Loop Approval APIs."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ApproveExecutionRequest(BaseModel):
    """Payload to approve a paused workflow execution."""

    model_config = ConfigDict(extra="forbid")

    note: str | None = Field(default=None, max_length=2000)


class RejectExecutionRequest(BaseModel):
    """Payload to reject a paused workflow execution with a structured reason."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(..., min_length=3, max_length=1000)
    note: str | None = Field(default=None, max_length=2000)

    @field_validator("reason")
    @classmethod
    def _strip_reason(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Rejection reason must contain at least 3 non-whitespace characters")
        return cleaned

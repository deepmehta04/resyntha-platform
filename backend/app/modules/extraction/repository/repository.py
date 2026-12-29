"""Repository for the ``extracted_knowledge`` table."""

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.modules.execution.ownership import (
    ExecutionOwnershipContext,
    verify_owned_execution_for_write,
)
from app.modules.extraction.domain.models import ExtractedKnowledge


class ExtractionRepository:
    """Data-access layer for ``ExtractedKnowledge`` records."""

    def __init__(
        self,
        session: Session,
        ownership: ExecutionOwnershipContext | None = None,
    ) -> None:
        self._session = session
        self._ownership = ownership

    def set_ownership(self, ownership: ExecutionOwnershipContext | None) -> None:
        """Bind or update the active worker ownership fence."""
        self._ownership = ownership

    def create(self, knowledge: ExtractedKnowledge) -> ExtractedKnowledge:
        self._session.add(knowledge)
        self._session.flush()
        return knowledge

    def get_by_paper_and_execution(
        self,
        paper_id: uuid.UUID,
        execution_id: uuid.UUID,
    ) -> ExtractedKnowledge | None:
        """Return the extraction for a paper within an execution, if any.

        Backed by the partial unique index
        ``ix_extracted_knowledge_paper_execution`` — the same key that
        guarantees a job retry cannot persist a duplicate.
        """
        stmt = select(ExtractedKnowledge).where(
            ExtractedKnowledge.paper_id == paper_id,
            ExtractedKnowledge.execution_id == execution_id,
        )
        return self._session.execute(stmt).scalar_one_or_none()

    def upsert(
        self,
        knowledge: ExtractedKnowledge,
        *,
        ownership: ExecutionOwnershipContext | None = None,
    ) -> ExtractedKnowledge:
        """Insert or update extraction knowledge idempotently.

        When a row already exists for ``(paper_id, execution_id)`` its
        fields are overwritten from *knowledge* instead of inserting a
        second row.  This makes the extraction stage safe to re-run after
        a worker retry that reuses the same ``execution_id``.
        """
        verify_owned_execution_for_write(self._session, ownership or self._ownership)
        existing: ExtractedKnowledge | None = None
        if knowledge.execution_id is not None:
            existing = self.get_by_paper_and_execution(
                knowledge.paper_id,
                knowledge.execution_id,
            )
        if existing is None:
            return self.create(knowledge)
        for column in ExtractedKnowledge.__table__.columns:
            if column.name in ("id", "created_at"):
                continue
            setattr(existing, column.key, getattr(knowledge, column.key))
        self._session.flush()
        return existing

    def get_by_id(self, knowledge_id: uuid.UUID) -> ExtractedKnowledge | None:
        stmt = select(ExtractedKnowledge).where(
            ExtractedKnowledge.id == knowledge_id,
        )
        result = self._session.execute(stmt)
        return result.scalar_one_or_none()

    def list_by_investigation(
        self,
        investigation_id: uuid.UUID,
    ) -> Sequence[ExtractedKnowledge]:
        stmt = (
            select(ExtractedKnowledge)
            .where(ExtractedKnowledge.investigation_id == investigation_id)
            .order_by(ExtractedKnowledge.created_at)
        )
        result = self._session.execute(stmt)
        return result.scalars().all()

    def list_by_paper(
        self,
        paper_id: uuid.UUID,
    ) -> Sequence[ExtractedKnowledge]:
        stmt = (
            select(ExtractedKnowledge)
            .where(ExtractedKnowledge.paper_id == paper_id)
            .order_by(ExtractedKnowledge.created_at.desc())
        )
        result = self._session.execute(stmt)
        return result.scalars().all()

    def list_by_execution(
        self,
        execution_id: uuid.UUID,
    ) -> Sequence[ExtractedKnowledge]:
        stmt = (
            select(ExtractedKnowledge)
            .where(ExtractedKnowledge.execution_id == execution_id)
            .order_by(ExtractedKnowledge.created_at)
        )
        result = self._session.execute(stmt)
        return result.scalars().all()

    def delete(self, knowledge_id: uuid.UUID) -> bool:
        stmt = select(ExtractedKnowledge).where(
            ExtractedKnowledge.id == knowledge_id,
        )
        result = self._session.execute(stmt)
        obj = result.scalar_one_or_none()
        if obj is None:
            return False
        self._session.delete(obj)
        return True

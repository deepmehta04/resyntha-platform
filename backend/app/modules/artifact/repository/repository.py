"""Artifact repository.

Provides persistence operations on the ``Artifact`` model.  The
repository is stateless with respect to business rules — it simply
maps between the ORM and the caller.
"""

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.modules.artifact.domain.models import Artifact, ArtifactStatus, ArtifactType
from app.modules.execution.ownership import (
    ExecutionOwnershipContext,
    verify_owned_execution_for_write,
)


class ArtifactRepository:
    """Persistence gateway for ``Artifact`` aggregates."""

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

    def _dialect_name(self) -> str | None:
        try:
            bind = self._session.get_bind()
        except Exception:
            bind = getattr(self._session, "bind", None)
        dialect = getattr(bind, "dialect", None)
        name = getattr(dialect, "name", None)
        return name if isinstance(name, str) else None

    def create(self, artifact: Artifact) -> Artifact:
        """Persist a new artifact and return it with its generated id."""
        self._session.add(artifact)
        self._session.flush()
        self._session.refresh(artifact)
        return artifact

    def get_by_id(self, artifact_id: uuid.UUID) -> Artifact | None:
        """Return an artifact by primary key, or ``None``."""
        return self._session.get(Artifact, artifact_id)

    def get_by_investigation_execution_type(
        self,
        investigation_id: uuid.UUID,
        execution_id: uuid.UUID | None,
        artifact_type: ArtifactType,
        subtype: str = "default",
    ) -> Artifact | None:
        """Return the artifact for an (investigation, execution, type, subtype) tuple.

        Used to make artifact generation idempotent across worker retries
        that reuse the same ``execution_id``.
        """
        stmt = (
            select(Artifact)
            .where(
                Artifact.investigation_id == investigation_id,
                Artifact.execution_id == execution_id,
                Artifact.artifact_type == artifact_type,
                Artifact.subtype == subtype,
            )
            .order_by(Artifact.created_at.desc())
        )
        return self._session.scalars(stmt).first()

    def get_max_version(
        self,
        investigation_id: uuid.UUID,
        artifact_type: ArtifactType,
        subtype: str = "default",
    ) -> int:
        """Return the highest existing version for ``(investigation, type, subtype)``."""
        stmt = select(func.coalesce(func.max(Artifact.version), 0)).where(
            Artifact.investigation_id == investigation_id,
            Artifact.artifact_type == artifact_type,
            Artifact.subtype == subtype,
        )
        return int(self._session.scalar(stmt) or 0)

    def upsert_for_execution(
        self,
        artifact: Artifact,
        *,
        ownership: ExecutionOwnershipContext | None = None,
    ) -> Artifact:
        """Idempotently persist or update an artifact for an execution.

        - Same ``(investigation_id, execution_id, artifact_type, subtype)``:
          updates ``payload`` and ``status`` in place while preserving ``id``
          and ``version`` (safe across concurrent stage/worker retries).
        - New execution (or ``execution_id is None``): assigns a monotonically
          increasing ``version`` for ``(investigation_id, artifact_type, subtype)``
          so re-runs create a new revision without overwriting earlier artifacts.

        When an ``ExecutionOwnershipContext`` is bound (via parameter or
        repository state), verifies row-level ownership (``FOR UPDATE``) inside
        the same transaction before mutating ``artifacts``.
        """
        effective_ownership = ownership or self._ownership
        verify_owned_execution_for_write(self._session, effective_ownership)

        subtype = artifact.subtype or "default"
        artifact.subtype = subtype
        status_value = artifact.status or ArtifactStatus.PENDING

        if self._dialect_name() == "postgresql":
            lock_key = (
                f"artifact:{artifact.investigation_id}:{artifact.artifact_type.value}:{subtype}"
            )
            self._session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:lock_key))"),
                {"lock_key": lock_key},
            )
            current_max = self.get_max_version(
                artifact.investigation_id,
                artifact.artifact_type,
                subtype=subtype,
            )
            requested_version = artifact.version or 1
            next_version = max(requested_version, current_max + 1)

            if artifact.execution_id is not None:
                stmt = (
                    pg_insert(Artifact)
                    .values(
                        id=artifact.id or uuid.uuid4(),
                        investigation_id=artifact.investigation_id,
                        execution_id=artifact.execution_id,
                        artifact_type=artifact.artifact_type,
                        subtype=subtype,
                        version=next_version,
                        status=status_value,
                        payload=artifact.payload,
                    )
                    .on_conflict_do_update(
                        index_elements=[
                            "investigation_id",
                            "execution_id",
                            "artifact_type",
                            "subtype",
                        ],
                        index_where=text("execution_id IS NOT NULL"),
                        set_={
                            "payload": artifact.payload,
                            "status": status_value,
                            "updated_at": func.now(),
                        },
                    )
                    .returning(Artifact.id)
                )
                row_id = self._session.execute(stmt).scalar_one()
                self._session.flush()
                persisted = self._session.scalars(
                    select(Artifact)
                    .where(Artifact.id == row_id)
                    .execution_options(populate_existing=True)
                ).one()
                self._session.refresh(persisted)
                return persisted

            artifact.version = next_version
            artifact.status = status_value
            return self.create(artifact)

        if artifact.execution_id is not None:
            existing = self.get_by_investigation_execution_type(
                artifact.investigation_id,
                artifact.execution_id,
                artifact.artifact_type,
                subtype=subtype,
            )
            if existing is not None:
                existing.payload = artifact.payload
                existing.status = status_value
                return self.update(existing)

        current_max = self.get_max_version(
            artifact.investigation_id,
            artifact.artifact_type,
            subtype=subtype,
        )
        requested_version = artifact.version or 1
        artifact.version = max(requested_version, current_max + 1)
        artifact.status = status_value

        if artifact.execution_id is not None:
            try:
                with self._session.begin_nested():
                    return self.create(artifact)
            except IntegrityError:
                existing = self.get_by_investigation_execution_type(
                    artifact.investigation_id,
                    artifact.execution_id,
                    artifact.artifact_type,
                    subtype=subtype,
                )
                if existing is None:
                    raise
                existing.payload = artifact.payload
                existing.status = status_value
                return self.update(existing)

        return self.create(artifact)

    def list_by_investigation(self, investigation_id: uuid.UUID) -> Sequence[Artifact]:
        """Return all artifacts for an investigation, newest first."""
        stmt = (
            select(Artifact)
            .where(Artifact.investigation_id == investigation_id)
            .order_by(Artifact.created_at.desc())
        )
        return self._session.scalars(stmt).all()

    def update(self, artifact: Artifact) -> Artifact:
        """Flush changes made to an already-attached artifact."""
        self._session.flush()
        self._session.refresh(artifact)
        return artifact

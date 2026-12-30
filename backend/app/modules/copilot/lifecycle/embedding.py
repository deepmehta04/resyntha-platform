"""Embedding lifecycle — generates and manages embeddings for an investigation."""

from __future__ import annotations

import time
import uuid

from sqlalchemy.orm import Session

from app.config import get_settings
from app.modules.artifact.domain.models import ArtifactType
from app.modules.artifact.repository.repository import ArtifactRepository
from app.modules.copilot.chunking.pipeline import ChunkingPipeline
from app.modules.copilot.embeddings.base import EmbeddingProvider
from app.modules.copilot.embeddings.factory import create_embedding_provider
from app.modules.copilot.vector.repository import VectorRepository
from app.observability.logger import get_logger

logger = get_logger(__name__)


class EmbeddingLifecycle:
    """Manages the creation and regeneration of embeddings for an investigation.

    Usage (to be called after investigation artifacts are ready)::

        lifecycle = EmbeddingLifecycle(session)
        lifecycle.generate_for_investigation(investigation_id)
    """

    _INTERESTING_TYPES = {
        ArtifactType.KNOWLEDGE_PACKAGE,
        ArtifactType.RESEARCH_LANDSCAPE,
        ArtifactType.RESEARCH_GAP_REPORT,
        ArtifactType.PAPER_COLLECTION,
        ArtifactType.VALIDATED_COLLECTION,
    }

    def __init__(
        self,
        session: Session,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self._artifact_repo = ArtifactRepository(session)
        self._vector_repo = VectorRepository(session)
        self._chunker = ChunkingPipeline()
        if embedder is not None:
            self._embedder = embedder
            self._enabled = True
        else:
            provider_name = get_settings().EMBEDDING_PROVIDER
            self._enabled = provider_name != "none"
            self._embedder = create_embedding_provider(provider_name)

    def generate_for_investigation(
        self,
        investigation_id: uuid.UUID,
    ) -> dict:
        """Generate embeddings for all ready artifacts in an investigation.

        Skips artifacts whose version is already embedded (version-aware).
        Clears stale embeddings for artifacts that have been re-generated.

        Returns a dict with timing/metadata about the operation.
        """
        start = time.perf_counter()
        stats: dict = {
            "investigation_id": str(investigation_id),
            "chunks_created": 0,
            "chunks_skipped": 0,
            "artifacts_processed": 0,
            "artifacts_skipped": 0,
            "duration_ms": 0.0,
            "errors": [],
        }

        if not self._enabled:
            stats["duration_ms"] = (time.perf_counter() - start) * 1000
            return stats

        artifacts = self._artifact_repo.list_by_investigation(investigation_id)
        ready_artifacts = [
            a
            for a in artifacts
            if a.artifact_type in self._INTERESTING_TYPES and a.status.value == "ready"
        ]

        if not ready_artifacts:
            stats["duration_ms"] = (time.perf_counter() - start) * 1000
            return stats

        # Check current max version
        current_max = self._vector_repo.get_max_version(investigation_id)

        # Group by (artifact_type, subtype) and select the latest ready revision
        # per key so re-runs replace stale embeddings from prior versions.
        grouped: dict[tuple[ArtifactType, str], list] = {}
        for artifact in ready_artifacts:
            subtype = getattr(artifact, "subtype", None) or "default"
            grouped.setdefault((artifact.artifact_type, subtype), []).append(artifact)

        latest_per_group: list = []
        superseded_by_group: dict[tuple[ArtifactType, str], list] = {}
        for key, group in grouped.items():
            ordered = sorted(group, key=lambda a: getattr(a, "version", 1) or 1, reverse=True)
            latest_per_group.append(ordered[0])
            superseded_by_group[key] = ordered[1:]

        # Chunk each latest artifact whose version exceeds embedded max
        all_chunks: list = []
        max_target_version = current_max
        for artifact in latest_per_group:
            art_version = getattr(artifact, "version", 1) or 1
            if art_version <= current_max:
                stats["artifacts_skipped"] += 1
                continue

            # Clear stale data for this artifact and any superseded revisions
            self._vector_repo.delete_artifact(investigation_id, artifact.id)
            subtype = getattr(artifact, "subtype", None) or "default"
            for old_artifact in superseded_by_group.get((artifact.artifact_type, subtype), []):
                self._vector_repo.delete_artifact(investigation_id, old_artifact.id)

            chunks = self._chunker.chunk_all(investigation_id, [artifact])
            all_chunks.extend(chunks)
            stats["artifacts_processed"] += 1
            max_target_version = max(max_target_version, art_version)

        if not all_chunks:
            stats["duration_ms"] = (time.perf_counter() - start) * 1000
            return stats

        # Generate embeddings in batches
        batch_size = 32
        version = max(current_max + 1, max_target_version)

        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i : i + batch_size]
            texts = [chunk.content for chunk in batch]
            try:
                embeddings = self._embedder.embed(texts)
                self._vector_repo.store_chunks(batch, embeddings, artifact_version=version)
                stats["chunks_created"] += len(batch)
            except Exception as exc:
                logger.error("embedding_generation_error", error=str(exc)[:500], batch_start=i)
                stats["errors"].append(str(exc)[:200])

        stats["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "embedding_lifecycle_complete",
            investigation_id=str(investigation_id),
            chunks_created=stats["chunks_created"],
            chunks_skipped=stats["chunks_skipped"],
            duration_ms=stats["duration_ms"],
        )
        return stats

    def clear_investigation(self, investigation_id: uuid.UUID) -> None:
        self._vector_repo.clear_investigation(investigation_id)
        logger.info("embedding_cleared", investigation_id=str(investigation_id))

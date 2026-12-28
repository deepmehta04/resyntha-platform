"""Tests for artifact idempotency, subtype separation, versioning, and embedding refresh."""

from __future__ import annotations

import os
import threading
import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker

from app.modules.analysis.artifact.builder import AnalysisArtifactBuilder
from app.modules.analysis.domain.landscape import ResearchLandscape
from app.modules.artifact.domain.models import Artifact, ArtifactStatus, ArtifactType
from app.modules.artifact.repository.repository import ArtifactRepository
from app.modules.artifact.schemas.request import CreateArtifactRequest
from app.modules.artifact.service.service import ArtifactService
from app.modules.copilot.embeddings.base import EmbeddingProvider
from app.modules.copilot.lifecycle.embedding import EmbeddingLifecycle
from app.modules.execution.domain.models import Execution, ExecutionStatus
from app.modules.extraction.domain.models import ExtractedKnowledge
from app.modules.extraction.service.artifact import ExtractionArtifactBuilder
from app.modules.gap_detection.artifact.builder import GapArtifactBuilder
from app.modules.gap_detection.domain.gap import GapSummary, ResearchGapReport
from app.modules.investigation.domain.models import Investigation, InvestigationStatus


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type, _compiler, **_kw):
    return "JSON"


def _sqlite_session() -> Session:
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    for table in (
        Investigation.__table__,
        Execution.__table__,
        Artifact.__table__,
    ):
        table.create(bind=engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    return factory()


def _seed_investigation(db: Session) -> tuple[Investigation, Execution, Execution]:
    inv = Investigation(
        id=uuid.uuid4(),
        title="Idempotency Test",
        topic="Multi-agent RAG",
        status=InvestigationStatus.CREATED,
        paper_limit=5,
    )
    exec1 = Execution(
        id=uuid.uuid4(),
        investigation_id=inv.id,
        status=ExecutionStatus.COMPLETED,
        trigger="manual",
    )
    exec2 = Execution(
        id=uuid.uuid4(),
        investigation_id=inv.id,
        status=ExecutionStatus.RUNNING,
        trigger="manual",
    )
    db.add_all([inv, exec1, exec2])
    db.commit()
    return inv, exec1, exec2


class TestArtifactIdempotencyAndVersioning:
    def test_replaying_same_stage_updates_in_place_without_duplicates(self) -> None:
        db = _sqlite_session()
        inv, exec1, _ = _seed_investigation(db)
        art_svc = ArtifactService(db)
        analysis_builder = AnalysisArtifactBuilder(db)
        gap_builder = GapArtifactBuilder(db)
        kp_builder = ExtractionArtifactBuilder(db)

        # Simulate first pass + retry of every artifact-producing component
        r1 = art_svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.PAPER_COLLECTION,
                execution_id=exec1.id,
                payload={"paper_count": 2},
            ),
            status=ArtifactStatus.READY,
        )
        r2 = art_svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.PAPER_COLLECTION,
                execution_id=exec1.id,
                payload={"paper_count": 3},
            ),
            status=ArtifactStatus.READY,
        )
        assert r1.id == r2.id
        assert r2.version == 1
        assert r2.payload == {"paper_count": 3}

        # Intelligence markdown + json + Analysis landscape all coexist in same execution
        md1 = art_svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.RESEARCH_LANDSCAPE,
                subtype="markdown",
                execution_id=exec1.id,
                payload={"format": "markdown", "content": "# v1"},
            ),
            status=ArtifactStatus.READY,
        )
        md2 = art_svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.RESEARCH_LANDSCAPE,
                subtype="markdown",
                execution_id=exec1.id,
                payload={"format": "markdown", "content": "# v1-retry"},
            ),
            status=ArtifactStatus.READY,
        )
        js = art_svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.RESEARCH_LANDSCAPE,
                subtype="json",
                execution_id=exec1.id,
                payload={"format": "json", "content": {"overview": {}}},
            ),
            status=ArtifactStatus.READY,
        )
        assert md1.id == md2.id
        assert md1.id != js.id

        # Builders also upsert cleanly across retries
        a1 = analysis_builder.create_landscape_artifact(
            inv.id, ResearchLandscape(paper_count=1), execution_id=exec1.id
        )
        a2 = analysis_builder.create_landscape_artifact(
            inv.id, ResearchLandscape(paper_count=2), execution_id=exec1.id
        )
        assert a1.id == a2.id
        assert a2.subtype == "analysis"

        g1 = gap_builder.create_gap_report_artifact(
            inv.id, ResearchGapReport(summary=GapSummary(total_gaps=1)), execution_id=exec1.id
        )
        g2 = gap_builder.create_gap_report_artifact(
            inv.id, ResearchGapReport(summary=GapSummary(total_gaps=4)), execution_id=exec1.id
        )
        assert g1.id == g2.id

        rec = ExtractedKnowledge(
            investigation_id=inv.id,
            paper_id=uuid.uuid4(),
            execution_id=exec1.id,
            paper_title="Paper 1",
            summary="Summary 1",
            model_used="test-model",
        )
        k1 = kp_builder.create_package(inv.id, [rec], execution_id=exec1.id)
        k2 = kp_builder.create_package(inv.id, [rec], execution_id=exec1.id)
        assert k1.id == k2.id
        db.commit()

        all_rows = db.scalars(select(Artifact).where(Artifact.investigation_id == inv.id)).all()
        assert len(all_rows) == 6  # paper, md, json, analysis, gap, kp — zero duplicates

    def test_db_unique_index_rejects_raw_duplicate_insert(self) -> None:
        db = _sqlite_session()
        inv, exec1, _ = _seed_investigation(db)
        repo = ArtifactRepository(db)

        repo.create(
            Artifact(
                investigation_id=inv.id,
                execution_id=exec1.id,
                artifact_type=ArtifactType.RESEARCH_GAP_REPORT,
                subtype="default",
                version=1,
                status=ArtifactStatus.READY,
                payload={},
            )
        )
        with pytest.raises(IntegrityError):
            repo.create(
                Artifact(
                    investigation_id=inv.id,
                    execution_id=exec1.id,
                    artifact_type=ArtifactType.RESEARCH_GAP_REPORT,
                    subtype="default",
                    version=2,
                    status=ArtifactStatus.READY,
                    payload={},
                )
            )
        db.rollback()

    def test_rerun_creates_new_version_and_failed_run_preserves_prior_artifacts(self) -> None:
        db = _sqlite_session()
        inv, exec1, exec2 = _seed_investigation(db)
        exec3 = Execution(
            id=uuid.uuid4(),
            investigation_id=inv.id,
            status=ExecutionStatus.FAILED,
            trigger="manual",
        )
        db.add(exec3)
        db.commit()

        svc = ArtifactService(db)
        v1 = svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.KNOWLEDGE_PACKAGE,
                execution_id=exec1.id,
                payload={"papers": [{"paper_title": "A"}]},
            ),
            status=ArtifactStatus.READY,
        )
        assert v1.version == 1

        # Simulate failed partial run (e.g. only PAPER_COLLECTION created, no KNOWLEDGE_PACKAGE)
        svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.PAPER_COLLECTION,
                execution_id=exec3.id,
                payload={"paper_count": 0},
            ),
            status=ArtifactStatus.FAILED,
        )
        # v1 KNOWLEDGE_PACKAGE remains intact and READY
        preserved = svc.get_artifact(v1.id)
        assert preserved is not None
        assert preserved.status == ArtifactStatus.READY
        assert preserved.payload == {"papers": [{"paper_title": "A"}]}

        # Subsequent re-run produces version 2
        v2 = svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.KNOWLEDGE_PACKAGE,
                execution_id=exec2.id,
                payload={"papers": [{"paper_title": "B"}]},
            ),
            status=ArtifactStatus.READY,
        )
        assert v2.id != v1.id
        assert v2.version == 2

    def test_embedding_lifecycle_regenerates_when_new_artifact_version_exists(self) -> None:
        db = _sqlite_session()
        inv, exec1, exec2 = _seed_investigation(db)
        svc = ArtifactService(db)

        v1 = svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.KNOWLEDGE_PACKAGE,
                execution_id=exec1.id,
                payload={
                    "papers": [
                        {
                            "paper_id": str(uuid.uuid4()),
                            "paper_title": "Old Paper",
                            "key_findings": ["Old finding"],
                        }
                    ]
                },
            ),
            status=ArtifactStatus.READY,
        )
        v2 = svc.create_artifact(
            inv.id,
            CreateArtifactRequest(
                artifact_type=ArtifactType.KNOWLEDGE_PACKAGE,
                execution_id=exec2.id,
                payload={
                    "papers": [
                        {
                            "paper_id": str(uuid.uuid4()),
                            "paper_title": "New Paper",
                            "key_findings": ["Updated finding"],
                        }
                    ]
                },
            ),
            status=ArtifactStatus.READY,
        )
        assert v1.version == 1
        assert v2.version == 2

        class FakeEmbedder(EmbeddingProvider):
            @property
            def dimension(self) -> int:
                return 4

            def embed(self, texts: list[str]) -> list[np.ndarray]:
                return [np.ones(4, dtype=np.float32) for _ in texts]

        lifecycle = EmbeddingLifecycle(db, embedder=FakeEmbedder())
        mock_vector_repo = MagicMock()
        mock_vector_repo.get_max_version.return_value = 1  # v1 was previously embedded
        lifecycle._vector_repo = mock_vector_repo

        stats = lifecycle.generate_for_investigation(inv.id)
        assert stats["artifacts_processed"] == 1
        assert stats["chunks_created"] == 1

        # Both v2 and superseded v1 artifact IDs were cleared before storing v2 chunks
        deleted_ids = [call.args[1] for call in mock_vector_repo.delete_artifact.call_args_list]
        assert v2.id in deleted_ids
        assert v1.id in deleted_ids

        stored_chunks = mock_vector_repo.store_chunks.call_args.args[0]
        assert len(stored_chunks) == 1
        assert "Updated finding" in stored_chunks[0].content
        assert mock_vector_repo.store_chunks.call_args.kwargs["artifact_version"] == 2

    def test_postgresql_concurrent_upsert_same_and_distinct_executions(self) -> None:
        pg_url = os.getenv("TEST_POSTGRES_URL")
        if not pg_url:
            pytest.skip("TEST_POSTGRES_URL not set; skipping real PostgreSQL concurrency test")

        engine = create_engine(pg_url, pool_size=4, max_overflow=2)
        factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)

        with factory() as setup_db:
            inv = Investigation(
                id=uuid.uuid4(),
                title="PG Concurrency Test",
                topic="Concurrent Upsert",
                status=InvestigationStatus.CREATED,
                paper_limit=5,
            )
            exec_same = Execution(
                id=uuid.uuid4(),
                investigation_id=inv.id,
                status=ExecutionStatus.RUNNING,
                trigger="manual",
            )
            exec_other = Execution(
                id=uuid.uuid4(),
                investigation_id=inv.id,
                status=ExecutionStatus.COMPLETED,
                trigger="manual",
            )
            setup_db.add(inv)
            setup_db.flush()
            setup_db.add_all([exec_same, exec_other])
            setup_db.commit()
            inv_id = inv.id
            exec_same_id = exec_same.id
            exec_other_id = exec_other.id

        # 1. Two concurrent PostgreSQL sessions racing on the SAME execution_id
        barrier = threading.Barrier(2)
        errors: list[Exception] = []
        ids: list[uuid.UUID] = []
        versions: list[int] = []
        lock = threading.Lock()

        def _worker_same(marker: int) -> None:
            with factory() as db:
                try:
                    repo = ArtifactRepository(db)
                    barrier.wait(timeout=10)
                    art = repo.upsert_for_execution(
                        Artifact(
                            investigation_id=inv_id,
                            execution_id=exec_same_id,
                            artifact_type=ArtifactType.RESEARCH_GAP_REPORT,
                            subtype="default",
                            status=ArtifactStatus.READY,
                            payload={"worker": marker},
                        )
                    )
                    db.commit()
                    with lock:
                        ids.append(art.id)
                        versions.append(art.version)
                except Exception as exc:
                    db.rollback()
                    with lock:
                        errors.append(exc)

        t1 = threading.Thread(target=_worker_same, args=(1,))
        t2 = threading.Thread(target=_worker_same, args=(2,))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        assert not errors
        assert len(ids) == 2
        assert ids[0] == ids[1]
        assert versions == [1, 1]

        # 2. Two concurrent PostgreSQL sessions racing on DISTINCT execution_ids
        barrier2 = threading.Barrier(2)
        exec_third_id = uuid.uuid4()
        with factory() as setup_db:
            setup_db.execute(
                text("UPDATE executions SET status = 'COMPLETED' WHERE id = :id"),
                {"id": exec_same_id},
            )
            setup_db.add(
                Execution(
                    id=exec_third_id,
                    investigation_id=inv_id,
                    status=ExecutionStatus.RUNNING,
                    trigger="manual",
                )
            )
            setup_db.commit()

        distinct_versions: list[int] = []

        def _worker_distinct(target_exec_id: uuid.UUID) -> None:
            with factory() as db:
                try:
                    repo = ArtifactRepository(db)
                    barrier2.wait(timeout=10)
                    art = repo.upsert_for_execution(
                        Artifact(
                            investigation_id=inv_id,
                            execution_id=target_exec_id,
                            artifact_type=ArtifactType.KNOWLEDGE_PACKAGE,
                            subtype="default",
                            status=ArtifactStatus.READY,
                            payload={"exec": str(target_exec_id)},
                        )
                    )
                    db.commit()
                    with lock:
                        distinct_versions.append(art.version)
                except Exception as exc:
                    db.rollback()
                    with lock:
                        errors.append(exc)

        t3 = threading.Thread(target=_worker_distinct, args=(exec_other_id,))
        t4 = threading.Thread(target=_worker_distinct, args=(exec_third_id,))
        t3.start()
        t4.start()
        t3.join(timeout=15)
        t4.join(timeout=15)

        assert not errors
        assert sorted(distinct_versions) == [1, 2]

        with factory() as verify_db:
            rows = verify_db.execute(
                text("SELECT count(*) FROM artifacts WHERE investigation_id = :inv_id"),
                {"inv_id": inv_id},
            ).scalar_one()
            assert rows == 3
        engine.dispose()

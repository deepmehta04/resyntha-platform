"""Production deployment hardening tests.

Covers:
  - Packaging and dependency reproducibility boundaries (``pyproject.toml`` vs
    ``constraints.txt``) so heavy CUDA/torch packages stay outside core API/worker
    dependencies.
  - Lazy embedding imports and ``EMBEDDING_PROVIDER=none`` graceful fallback.
  - Alembic schema readiness verification on SQLite databases.
  - Application lifespan startup and shutdown resource cleanup.
"""

from __future__ import annotations

import asyncio
import builtins
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from packaging.requirements import Requirement
from sqlalchemy import create_engine, text

from app.bootstrap.shutdown import shutdown_services
from app.config import Environment, Settings, validate_settings
from app.database import health as db_health
from app.modules.copilot.embeddings.factory import (
    NullEmbeddingProvider,
    create_embedding_provider,
)
from app.modules.copilot.embeddings.local import SentenceTransformerProvider

_BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


class TestDependencyReproducibility:
    def test_core_dependencies_exclude_ml_bloat(self) -> None:
        data = tomllib.loads((_BACKEND_ROOT / "pyproject.toml").read_text())
        core_names = {_norm(Requirement(dep).name) for dep in data["project"]["dependencies"]}
        emb_names = {
            _norm(Requirement(dep).name)
            for dep in data["project"]["optional-dependencies"]["embeddings"]
        }

        assert "sentence-transformers" not in core_names
        assert "torch" not in core_names
        assert "transformers" not in core_names
        assert "sentence-transformers" in emb_names

    def test_constraints_cover_all_declared_dependencies(self) -> None:
        data = tomllib.loads((_BACKEND_ROOT / "pyproject.toml").read_text())
        constraints_text = (_BACKEND_ROOT / "constraints.txt").read_text()

        pinned: set[str] = set()
        for raw in constraints_text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            pinned.add(_norm(Requirement(line).name))

        all_declared = (
            data["project"]["dependencies"]
            + data["project"]["optional-dependencies"]["embeddings"]
            + data["project"]["optional-dependencies"]["dev"]
        )
        for spec in all_declared:
            name = _norm(Requirement(spec).name)
            if name == "resyntha":
                continue
            assert name in pinned, f"Declared dependency {name!r} missing from constraints.txt"

        # Linux torch constraint must use CPU-only build; GPU/CUDA must stay absent.
        assert 'torch==2.16.0+cpu; platform_system == "Linux"' in constraints_text
        for forbidden in ("nvidia-", "cuda-toolkit", "triton"):
            assert forbidden not in constraints_text


class TestEmbeddingIsolation:
    def test_importing_embedding_modules_does_not_eagerly_import_sentence_transformers(
        self,
    ) -> None:
        code = (
            "import sys; "
            "import app.modules.copilot.embeddings.factory; "
            "assert 'sentence_transformers' not in sys.modules, 'eager import detected'"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_BACKEND_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr

    def test_missing_sentence_transformers_gives_actionable_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_import = builtins.__import__

        def _blocked_import(name, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[no-untyped-def]
            if name == "sentence_transformers":
                raise ImportError("No module named 'sentence_transformers'")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _blocked_import)
        provider = SentenceTransformerProvider()
        with pytest.raises(RuntimeError, match="resyntha\\[embeddings\\]"):
            provider.embed(["hello world"])

    def test_null_embedding_provider_selected_for_none(self) -> None:
        provider = create_embedding_provider("none")
        assert isinstance(provider, NullEmbeddingProvider)
        with pytest.raises(RuntimeError, match="EMBEDDING_PROVIDER=none"):
            provider.embed(["hello world"])

    def test_settings_accept_none_embedding_provider(self) -> None:
        settings = Settings(
            _env_file=None,
            ENVIRONMENT=Environment.TESTING,
            SECRET_KEY="x" * 32,
            DATABASE_URL="sqlite:///./test.db",
            REDIS_URL="redis://localhost:6379/0",
            EMBEDDING_PROVIDER="none",
        )
        validate_settings(settings)


class TestSchemaReadinessAndLifecycle:
    def test_schema_readiness_detects_mismatch_and_head(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "schema_test.db"
        test_engine = create_engine(f"sqlite:///{db_file}")
        monkeypatch.setattr(db_health, "engine", test_engine)

        # Without alembic_version on non-production SQLite, test harnesses stay compatible.
        ok, reason = db_health.check_database_schema()
        assert ok is True
        assert reason is None

        # With an alembic_version table pinned to an outdated revision, readiness fails.
        with test_engine.begin() as conn:
            conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
            conn.execute(text("INSERT INTO alembic_version (version_num) VALUES ('outdated_rev')"))

        ok, reason = db_health.check_database_schema()
        assert ok is False
        assert reason is not None
        assert "mismatch" in reason
        test_engine.dispose()

    def test_shutdown_services_releases_redis_and_db_pool(self) -> None:
        close_mock = AsyncMock()
        dispose_mock = patch("app.bootstrap.shutdown.engine.dispose")
        settings_mock = patch(
            "app.bootstrap.shutdown.get_settings",
            return_value=Settings(
                _env_file=None,
                ENVIRONMENT=Environment.TESTING,
                SECRET_KEY="x" * 32,
                DATABASE_URL="sqlite:///./test.db",
                REDIS_URL="redis://localhost:6379/0",
            ),
        )
        with (
            patch("app.bootstrap.shutdown.close_redis", close_mock),
            dispose_mock as mocked_dispose,
            settings_mock,
        ):
            asyncio.run(shutdown_services())
        close_mock.assert_awaited_once()
        mocked_dispose.assert_called_once()

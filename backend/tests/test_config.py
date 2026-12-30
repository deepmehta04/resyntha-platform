"""Tests for the configuration layer.

Covers settings loading, environment enum, configuration validation,
and startup lifecycle.  Tests construct Settings objects directly
with explicit kwargs to avoid depending on .env files or the cached
singleton.
"""

from __future__ import annotations

import os

import pytest

from app.config import (
    BUILD_TIME,
    PYTHON_VERSION,
    ConfigurationError,
    Environment,
    Settings,
    validate_settings,
)


def _settings(**kwargs: object) -> Settings:
    """Construct a Settings with safe defaults that bypass .env loading."""
    defaults: dict[str, object] = {
        "_env_file": None,
        "SECRET_KEY": "test-key-not-empty-1234567890123456",
        "DATABASE_URL": "sqlite:///./test.db",
        "REDIS_URL": "redis://localhost:6379/0",
        "LOG_LEVEL": "INFO",
        "LOG_FORMAT": "console",
        "CACHE_ENABLED": True,
        "RATE_LIMIT_BACKEND": "redis",
    }
    defaults.update(kwargs)
    removed = {
        k: os.environ.pop(k, None)
        for k in ("LOG_LEVEL", "LOG_FORMAT", "CACHE_ENABLED", "RATE_LIMIT_BACKEND")
    }
    try:
        return Settings(**defaults)  # type: ignore[arg-type]
    finally:
        for k, v in removed.items():
            if v is not None:
                os.environ[k] = v


class TestEnvironment:
    def test_development_value(self) -> None:
        assert Environment.DEVELOPMENT.value == "development"

    def test_testing_value(self) -> None:
        assert Environment.TESTING.value == "testing"

    def test_production_value(self) -> None:
        assert Environment.PRODUCTION.value == "production"

    def test_from_string_valid(self) -> None:
        assert Environment.from_string("development") is Environment.DEVELOPMENT
        assert Environment.from_string("production") is Environment.PRODUCTION
        assert Environment.from_string("testing") is Environment.TESTING

    def test_from_string_case_insensitive(self) -> None:
        assert Environment.from_string("DEVELOPMENT") is Environment.DEVELOPMENT
        assert Environment.from_string("Production") is Environment.PRODUCTION

    def test_from_string_invalid_defaults_to_development(self) -> None:
        assert Environment.from_string("staging") is Environment.DEVELOPMENT

    def test_is_development(self) -> None:
        assert Environment.DEVELOPMENT.is_development
        assert not Environment.PRODUCTION.is_development

    def test_is_testing(self) -> None:
        assert Environment.TESTING.is_testing
        assert not Environment.DEVELOPMENT.is_testing

    def test_is_production(self) -> None:
        assert Environment.PRODUCTION.is_production
        assert not Environment.TESTING.is_production


class TestSettings:
    def test_defaults(self) -> None:
        settings = _settings()
        assert settings.APP_NAME == "resyntha"
        assert settings.APP_VERSION == "1.0.0"
        assert settings.ENVIRONMENT is Environment.DEVELOPMENT
        assert settings.DEBUG is False
        assert settings.LOG_FORMAT == "console"
        assert settings.LOG_LEVEL == "INFO"

    def test_env_file_is_anchored_to_backend_root(self) -> None:
        """The .env path must not depend on the process working directory.

        Regression test: ``env_file=".env"`` resolved relative to CWD, so
        launching uvicorn from the repo root silently skipped backend/.env
        and left GROQ_API_KEY empty — producing ``Authorization: Bearer ``.
        """
        import os
        from pathlib import Path

        env_file = Settings.model_config["env_file"]
        assert isinstance(env_file, str)
        anchored = Path(env_file)
        assert anchored.is_absolute()
        assert anchored.name == ".env"
        assert anchored.parent.name == "backend"
        # If the dev .env exists, loading must work regardless of CWD.
        if anchored.exists():
            old_cwd = os.getcwd()
            os.chdir(anchored.parent.parent)  # repo root, no .env there
            try:
                loaded = Settings(  # type: ignore[call-arg]
                    SECRET_KEY="test-key-not-empty-1234567890123456",
                    DATABASE_URL="sqlite:///./test.db",
                    REDIS_URL="redis://localhost:6379/0",
                    RATE_LIMIT_BACKEND="memory",
                )
                assert len(loaded.GROQ_API_KEY) > 0
            finally:
                os.chdir(old_cwd)

    def test_environment_coercion_from_string(self) -> None:
        settings = _settings(ENVIRONMENT="production")
        assert settings.ENVIRONMENT is Environment.PRODUCTION

    def test_debug_coercion(self) -> None:
        settings = _settings(DEBUG="true")
        assert settings.DEBUG is True

    def test_cors_origin_list(self) -> None:
        settings = _settings(CORS_ORIGINS="http://a.com,http://b.com")
        assert settings.cors_origin_list == ["http://a.com", "http://b.com"]

    def test_cors_origin_list_handles_empty(self) -> None:
        settings = _settings(CORS_ORIGINS="")
        assert settings.cors_origin_list == []

    def test_trusted_host_list(self) -> None:
        settings = _settings(TRUSTED_HOSTS="api.example.com,localhost")
        assert settings.trusted_host_list == ["api.example.com", "localhost"]

    def test_trusted_host_list_empty(self) -> None:
        settings = _settings(TRUSTED_HOSTS="")
        assert settings.trusted_host_list == []

    def test_log_format_coercion(self) -> None:
        settings = _settings(LOG_FORMAT="JSON")
        assert settings.LOG_FORMAT == "json"

    def test_log_format_invalid_defaults_to_console(self) -> None:
        settings = _settings(LOG_FORMAT="xml")
        assert settings.LOG_FORMAT == "console"

    def test_log_level_coercion(self) -> None:
        settings = _settings(LOG_LEVEL="debug")
        assert settings.LOG_LEVEL == "DEBUG"

    def test_log_level_invalid_defaults_to_info(self) -> None:
        settings = _settings(LOG_LEVEL="trace")
        assert settings.LOG_LEVEL == "INFO"

    def test_build_time_is_set(self) -> None:
        assert BUILD_TIME != ""

    def test_python_version_is_set(self) -> None:
        assert PYTHON_VERSION != ""


class TestSettingsValidation:
    def test_valid_development_config_passes(self) -> None:
        settings = _settings()
        validate_settings(settings)

    def test_missing_database_url_raises(self) -> None:
        settings = _settings(DATABASE_URL="")
        with pytest.raises(ConfigurationError, match="DATABASE_URL"):
            validate_settings(settings)

    def test_invalid_database_scheme_raises(self) -> None:
        settings = _settings(DATABASE_URL="mysql://localhost:3306/db")
        with pytest.raises(ConfigurationError, match="DATABASE_URL"):
            validate_settings(settings)

    def test_missing_redis_url_allowed_non_production(self) -> None:
        settings = _settings(REDIS_URL="")
        # Empty Redis URL is allowed outside production — services gracefully degrade
        validate_settings(settings)

    def test_missing_redis_url_raises_in_production(self) -> None:
        settings = _settings(ENVIRONMENT="production", REDIS_URL="")
        with pytest.raises(ConfigurationError, match="REDIS_URL"):
            validate_settings(settings)

    def test_invalid_redis_scheme_raises(self) -> None:
        settings = _settings(REDIS_URL="mongodb://localhost:27017")
        with pytest.raises(ConfigurationError, match="REDIS_URL"):
            validate_settings(settings)

    def test_empty_secret_key_in_production_raises(self) -> None:
        settings = _settings(ENVIRONMENT="production", SECRET_KEY="")
        with pytest.raises(ConfigurationError, match="SECRET_KEY"):
            validate_settings(settings)

    def test_default_secret_key_in_production_raises(self) -> None:
        settings = _settings(
            ENVIRONMENT="production",
            SECRET_KEY="change-me-to-a-random-secret-key",
        )
        with pytest.raises(ConfigurationError, match="SECRET_KEY"):
            validate_settings(settings)

    def test_short_secret_key_in_production_raises(self) -> None:
        settings = _settings(ENVIRONMENT="production", SECRET_KEY="short")
        with pytest.raises(ConfigurationError, match="SECRET_KEY"):
            validate_settings(settings)

    def test_missing_groq_key_in_production_raises(self) -> None:
        settings = _settings(
            ENVIRONMENT="production",
            SECRET_KEY="a-32-char-secret-key-for-production!",
            DATABASE_URL="postgresql+psycopg://localhost:5432/db",
            LLM_PROVIDER="groq",
            GROQ_API_KEY="",
        )
        with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
            validate_settings(settings)

    def test_empty_trusted_hosts_in_production_raises(self) -> None:
        settings = _settings(
            ENVIRONMENT="production",
            SECRET_KEY="a-32-char-secret-key-for-production!",
            DATABASE_URL="postgresql+psycopg://localhost:5432/db",
            TRUSTED_HOSTS="",
        )
        with pytest.raises(ConfigurationError, match="TRUSTED_HOSTS"):
            validate_settings(settings)

    def test_wildcard_trusted_hosts_in_production_raises(self) -> None:
        settings = _settings(
            ENVIRONMENT="production",
            SECRET_KEY="a-32-char-secret-key-for-production!",
            DATABASE_URL="postgresql+psycopg://localhost:5432/db",
            TRUSTED_HOSTS="*",
        )
        with pytest.raises(ConfigurationError, match="TRUSTED_HOSTS"):
            validate_settings(settings)

    def test_unsupported_embedding_provider_raises(self) -> None:
        settings = _settings(EMBEDDING_PROVIDER="openai")
        with pytest.raises(ConfigurationError, match="EMBEDDING_PROVIDER"):
            validate_settings(settings)

    def test_valid_production_config_passes(self) -> None:
        settings = _settings(
            ENVIRONMENT="production",
            SECRET_KEY="a-32-char-secret-key-for-production!",
            DATABASE_URL="postgresql+psycopg://user:pass@host:5432/db",
            REDIS_URL="rediss://default:pass@host:6379",
            TRUSTED_HOSTS="api.example.com",
            GROQ_API_KEY="gsk_valid_key_for_production",
            CORS_ORIGINS="https://app.example.com",
        )
        validate_settings(settings)

    def test_sqlite_allowed_in_development(self) -> None:
        settings = _settings()
        validate_settings(settings)

    def test_database_url_without_scheme_raises(self) -> None:
        settings = _settings(DATABASE_URL="localhost:5432/db")
        with pytest.raises(ConfigurationError, match="DATABASE_URL"):
            validate_settings(settings)

    def test_database_url_without_host_raises(self) -> None:
        settings = _settings(DATABASE_URL="postgresql://")
        with pytest.raises(ConfigurationError, match="DATABASE_URL"):
            validate_settings(settings)

    def test_bare_postgresql_urls_normalize_to_psycopg(self) -> None:
        s1 = _settings(
            DATABASE_URL="postgresql://user:pass@ep-host.neon.tech/neondb?sslmode=require"
        )
        s2 = _settings(DATABASE_URL="postgres://user:pass@host:5432/db")
        s3 = _settings(DATABASE_URL="postgresql+psycopg://user:pass@host:5432/db")
        assert s1.DATABASE_URL.startswith("postgresql+psycopg://")
        assert s2.DATABASE_URL.startswith("postgresql+psycopg://")
        assert s3.DATABASE_URL == "postgresql+psycopg://user:pass@host:5432/db"

    def test_build_engine_kwargs_sqlite_vs_postgres(self) -> None:
        from app.database.session import build_engine_kwargs

        sqlite_kwargs = build_engine_kwargs(_settings(DATABASE_URL="sqlite:///./test.db"))
        assert sqlite_kwargs == {
            "connect_args": {"check_same_thread": False},
            "pool_pre_ping": True,
        }
        assert "pool_size" not in sqlite_kwargs
        assert "max_overflow" not in sqlite_kwargs

        pg_kwargs = build_engine_kwargs(
            _settings(DATABASE_URL="postgresql://user:pass@host:5432/db")
        )
        assert "pool_size" in pg_kwargs
        assert "max_overflow" in pg_kwargs
        assert pg_kwargs["pool_pre_ping"] is True
        assert pg_kwargs["connect_args"] == {"connect_timeout": 5}


class TestParseRetrievalProviders:
    def test_parse_comma_separated(self) -> None:
        from app.config.settings import parse_retrieval_providers

        result = parse_retrieval_providers("semantic_scholar,arxiv")
        assert result == ["semantic_scholar", "arxiv"]

    def test_parse_strips_whitespace(self) -> None:
        from app.config.settings import parse_retrieval_providers

        result = parse_retrieval_providers("  semantic_scholar , arxiv  ")
        assert result == ["semantic_scholar", "arxiv"]

    def test_parse_empty_returns_empty_list(self) -> None:
        from app.config.settings import parse_retrieval_providers

        result = parse_retrieval_providers("")
        assert result == []

    def test_parse_unknown_provider_logs_warning(self, capsys: pytest.CaptureFixture[str]) -> None:
        from app.config.settings import parse_retrieval_providers

        result = parse_retrieval_providers("unknown_provider")
        assert result == ["unknown_provider"]
        captured = capsys.readouterr()
        assert "unknown_retrieval_provider" in captured.out

    def test_pending_recovery_settings_validation(self) -> None:
        from app.config import get_settings
        from app.config.validation import ConfigurationError, validate_settings

        s = get_settings()
        assert s.PENDING_EXECUTION_RECOVERY_TIMEOUT_SECONDS == 120.0
        assert s.PENDING_EXECUTION_MAX_RECOVERY_ATTEMPTS == 3

        bad_timeout = s.model_copy(update={"PENDING_EXECUTION_RECOVERY_TIMEOUT_SECONDS": 0.0})
        with pytest.raises(ConfigurationError):
            validate_settings(bad_timeout)

        bad_attempts = s.model_copy(update={"PENDING_EXECUTION_MAX_RECOVERY_ATTEMPTS": 0})
        with pytest.raises(ConfigurationError):
            validate_settings(bad_attempts)

    def test_agentic_workflow_settings_validation(self) -> None:
        from app.config import get_settings
        from app.config.validation import ConfigurationError, validate_settings

        s = get_settings()
        assert s.RESEARCH_WORKFLOW_MODE == "legacy"
        assert s.AGENTIC_MAX_REFINEMENT_ITERATIONS == 2

        ok_agentic = s.model_copy(update={"RESEARCH_WORKFLOW_MODE": "agentic"})
        # Build from scratch so required non-dev secrets aren't blocking; test mode check
        assert ok_agentic.RESEARCH_WORKFLOW_MODE == "agentic"

        bad_mode = s.model_copy(update={"RESEARCH_WORKFLOW_MODE": "autonomous_unbounded"})
        with pytest.raises(ConfigurationError, match="RESEARCH_WORKFLOW_MODE"):
            validate_settings(bad_mode)

        bad_refinements = s.model_copy(update={"AGENTIC_MAX_REFINEMENT_ITERATIONS": 99})
        with pytest.raises(ConfigurationError, match="AGENTIC_MAX_REFINEMENT_ITERATIONS"):
            validate_settings(bad_refinements)

        bad_total = s.model_copy(
            update={"AGENTIC_MAX_PAPERS_PER_ITERATION": 20, "AGENTIC_MAX_TOTAL_PAPERS": 10}
        )
        with pytest.raises(ConfigurationError, match="AGENTIC_MAX_TOTAL_PAPERS"):
            validate_settings(bad_total)

from __future__ import annotations

from urllib.parse import urlparse

from app.config.settings import Settings
from app.observability.logger import get_logger

logger = get_logger(__name__)


class ConfigurationError(RuntimeError):
    """Raised when application configuration is invalid."""


def validate_url_field(
    value: str,
    field_name: str,
    *,
    allowed_schemes: set[str] | None = None,
    require_non_empty: bool = True,
) -> list[str]:
    errors: list[str] = []
    if not value.strip():
        if require_non_empty:
            errors.append(f"{field_name} must not be empty")
        return errors

    parsed = urlparse(value)
    if not parsed.scheme:
        errors.append(f"{field_name} must have a scheme (e.g. postgresql:// or redis://)")
    if allowed_schemes and parsed.scheme not in allowed_schemes:
        errors.append(
            f"{field_name} scheme '{parsed.scheme}' is not allowed; "
            f"allowed: {', '.join(sorted(allowed_schemes))}"
        )
    if not parsed.netloc and parsed.scheme not in ("sqlite", "sqlite+aiosqlite"):
        errors.append(f"{field_name} must have a host part")
    return errors


def validate_settings(settings: Settings) -> None:
    errors: list[str] = []

    # --- Database URL ---
    errors.extend(
        validate_url_field(
            settings.DATABASE_URL,
            "DATABASE_URL",
            allowed_schemes={
                "postgresql",
                "postgresql+psycopg",
                "postgresql+asyncpg",
                "sqlite",
                "sqlite+aiosqlite",
            },
        )
    )

    # --- Redis URL ---
    # Allow empty Redis URL in non-production (caching/queue gracefully degrade)
    if settings.REDIS_URL.strip():
        errors.extend(
            validate_url_field(
                settings.REDIS_URL,
                "REDIS_URL",
                allowed_schemes={"redis", "rediss"},
            )
        )
    elif settings.ENVIRONMENT.is_production:
        errors.append("REDIS_URL must not be empty in production")

    # --- Secret key ---
    if not settings.SECRET_KEY.strip():
        if settings.ENVIRONMENT.is_production:
            errors.append("SECRET_KEY must not be empty in production")
        else:
            logger.warning("SECRET_KEY is empty — this is unsafe for any non-ephemeral environment")
    elif settings.SECRET_KEY in ("change-me", "CHANGE-ME", "change-me-to-a-random-secret-key"):
        errors.append("SECRET_KEY must be changed from the default value")
    elif len(settings.SECRET_KEY) < 32 and settings.ENVIRONMENT.is_production:
        errors.append("SECRET_KEY must be at least 32 characters in production")

    # --- LLM provider ---
    if settings.ENVIRONMENT.is_production:
        if settings.LLM_PROVIDER == "groq" and not settings.GROQ_API_KEY.strip():
            errors.append("GROQ_API_KEY must be set when LLM_PROVIDER is 'groq' in production")
        if settings.LLM_PROVIDER == "openai" and not settings.OPENAI_API_KEY.strip():
            errors.append("OPENAI_API_KEY must be set when LLM_PROVIDER is 'openai' in production")

    # --- Embedding provider ---
    if settings.EMBEDDING_PROVIDER not in ("local", "none"):
        errors.append(
            f"EMBEDDING_PROVIDER '{settings.EMBEDDING_PROVIDER}' is not supported; "
            "supported: 'local', 'none'"
        )

    # --- Trusted hosts ---
    if settings.ENVIRONMENT.is_production:
        if not settings.TRUSTED_HOSTS.strip():
            errors.append("TRUSTED_HOSTS must not be empty in production")
        if settings.TRUSTED_HOSTS == "*":
            errors.append("TRUSTED_HOSTS must not be '*' in production")

    # --- CORS ---
    if settings.ENVIRONMENT.is_production:
        for origin in settings.cors_origin_list:
            if origin == "*":
                errors.append("CORS_ORIGINS must not contain '*' in production")
                break

    # --- Request timeouts ---
    if settings.REQUEST_TIMEOUT_SECONDS <= 0:
        errors.append("REQUEST_TIMEOUT_SECONDS must be greater than 0")
    if settings.HEALTH_CHECK_TIMEOUT_SECONDS <= 0:
        errors.append("HEALTH_CHECK_TIMEOUT_SECONDS must be greater than 0")
    if settings.STREAM_IDLE_TIMEOUT_SECONDS <= 0:
        errors.append("STREAM_IDLE_TIMEOUT_SECONDS must be greater than 0")
    if settings.STREAM_OVERALL_TIMEOUT_SECONDS <= 0:
        errors.append("STREAM_OVERALL_TIMEOUT_SECONDS must be greater than 0")

    # --- Worker lease & heartbeat ---
    if settings.WORKER_LEASE_TTL_SECONDS <= 0:
        errors.append("WORKER_LEASE_TTL_SECONDS must be greater than 0")
    if settings.WORKER_HEARTBEAT_INTERVAL_SECONDS <= 0:
        errors.append("WORKER_HEARTBEAT_INTERVAL_SECONDS must be greater than 0")
    if settings.WORKER_HEARTBEAT_INTERVAL_SECONDS >= settings.WORKER_LEASE_TTL_SECONDS:
        errors.append(
            "WORKER_HEARTBEAT_INTERVAL_SECONDS must be less than WORKER_LEASE_TTL_SECONDS"
        )
    if settings.PENDING_EXECUTION_RECOVERY_TIMEOUT_SECONDS <= 0:
        errors.append("PENDING_EXECUTION_RECOVERY_TIMEOUT_SECONDS must be greater than 0")
    if settings.PENDING_EXECUTION_MAX_RECOVERY_ATTEMPTS <= 0:
        errors.append("PENDING_EXECUTION_MAX_RECOVERY_ATTEMPTS must be greater than 0")

    # --- Research workflow settings ---
    if settings.RESEARCH_WORKFLOW_MODE not in ("legacy", "agentic"):
        errors.append(
            f"RESEARCH_WORKFLOW_MODE '{settings.RESEARCH_WORKFLOW_MODE}' is not supported; "
            "supported: 'legacy', 'agentic'"
        )
    if not (0 <= settings.AGENTIC_MAX_REFINEMENT_ITERATIONS <= 5):
        errors.append("AGENTIC_MAX_REFINEMENT_ITERATIONS must be between 0 and 5")
    if not (1 <= settings.AGENTIC_MAX_PAPERS_PER_ITERATION <= 100):
        errors.append("AGENTIC_MAX_PAPERS_PER_ITERATION must be between 1 and 100")
    if (
        settings.AGENTIC_MAX_TOTAL_PAPERS < settings.AGENTIC_MAX_PAPERS_PER_ITERATION
        or settings.AGENTIC_MAX_TOTAL_PAPERS > 200
    ):
        errors.append(
            "AGENTIC_MAX_TOTAL_PAPERS must be between AGENTIC_MAX_PAPERS_PER_ITERATION and 200"
        )
    if not (1 <= settings.AGENTIC_MAX_SEARCH_QUERIES <= 10):
        errors.append("AGENTIC_MAX_SEARCH_QUERIES must be between 1 and 10")
    if not (1 <= settings.AGENTIC_STRUCTURED_OUTPUT_RETRIES <= 5):
        errors.append("AGENTIC_STRUCTURED_OUTPUT_RETRIES must be between 1 and 5")
    if settings.AGENTIC_MODEL_TIMEOUT_SECONDS <= 0:
        errors.append("AGENTIC_MODEL_TIMEOUT_SECONDS must be greater than 0")
    if settings.AGENTIC_CHECKPOINT_POOL_MIN_SIZE < 0:
        errors.append("AGENTIC_CHECKPOINT_POOL_MIN_SIZE must be greater than or equal to 0")
    if settings.AGENTIC_CHECKPOINT_POOL_MAX_SIZE < 1:
        errors.append("AGENTIC_CHECKPOINT_POOL_MAX_SIZE must be greater than or equal to 1")
    if settings.AGENTIC_CHECKPOINT_POOL_MIN_SIZE > settings.AGENTIC_CHECKPOINT_POOL_MAX_SIZE:
        errors.append(
            "AGENTIC_CHECKPOINT_POOL_MIN_SIZE must be <= AGENTIC_CHECKPOINT_POOL_MAX_SIZE"
        )
    if settings.AGENTIC_CHECKPOINT_POOL_TIMEOUT <= 0:
        errors.append("AGENTIC_CHECKPOINT_POOL_TIMEOUT must be greater than 0")
    if settings.AGENTIC_CHECKPOINT_ENABLED:
        db_scheme = urlparse(settings.DATABASE_URL).scheme
        if db_scheme not in ("postgresql", "postgresql+psycopg", "postgresql+asyncpg"):
            errors.append("AGENTIC_CHECKPOINT_ENABLED requires a PostgreSQL DATABASE_URL")
    if settings.AGENTIC_HUMAN_APPROVAL_ENABLED and not settings.AGENTIC_CHECKPOINT_ENABLED:
        errors.append("AGENTIC_HUMAN_APPROVAL_ENABLED requires AGENTIC_CHECKPOINT_ENABLED=true")
    if settings.APPROVAL_DISPATCH_MAX_ATTEMPTS < 1:
        errors.append("APPROVAL_DISPATCH_MAX_ATTEMPTS must be at least 1")
    if settings.APPROVAL_DISPATCH_STALE_SECONDS <= 0:
        errors.append("APPROVAL_DISPATCH_STALE_SECONDS must be greater than 0")

    # --- Request size limits ---
    if settings.MAX_REQUEST_SIZE <= 0:
        errors.append("MAX_REQUEST_SIZE must be greater than 0")
    if settings.MAX_JSON_SIZE <= 0:
        errors.append("MAX_JSON_SIZE must be greater than 0")
    if settings.MAX_UPLOAD_SIZE <= 0:
        errors.append("MAX_UPLOAD_SIZE must be greater than 0")

    if errors:
        raise ConfigurationError("\n".join(errors))

"""Health-check service layer.

Each dependency exposes a check function that returns a
``ComponentHealth`` model.  ``check_readiness`` composes these
concurrently under a single overall deadline.
"""

from __future__ import annotations

import asyncio
import importlib.util
import time
from concurrent.futures import ThreadPoolExecutor

from app.config import get_settings
from app.database.health import check_database as _check_db
from app.database.health import check_database_schema as _check_schema
from app.infrastructure.redis.health import check_redis as _check_redis
from app.observability.logger import get_logger

from .models import ComponentHealth

logger = get_logger(__name__)

# Start time is set explicitly via ``record_startup_time()`` during the
# application lifespan.  Falls back to import time if not called.
_START_TIME: float | None = None
_PROBE_EXECUTOR: ThreadPoolExecutor | None = None


def _get_probe_executor() -> ThreadPoolExecutor:
    """Dedicated small executor so slow health probes never starve app workers or loop teardown."""
    global _PROBE_EXECUTOR  # noqa: PLW0603
    if _PROBE_EXECUTOR is None:
        _PROBE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="health-probe")
    return _PROBE_EXECUTOR


def shutdown_probe_executor() -> None:
    """Release health-probe executor threads during application shutdown."""
    global _PROBE_EXECUTOR  # noqa: PLW0603
    if _PROBE_EXECUTOR is not None:
        _PROBE_EXECUTOR.shutdown(wait=False, cancel_futures=True)
        _PROBE_EXECUTOR = None


def record_startup_time() -> None:
    """Record the current monotonic clock as the application start time."""
    global _START_TIME  # noqa: PLW0603
    _START_TIME = time.monotonic()


def get_startup_timestamp() -> float:
    """Return the monotonic clock value recorded at process start."""
    if _START_TIME is None:
        record_startup_time()
    return _START_TIME  # type: ignore[return-value]


def get_uptime() -> str:
    """Return a human-readable uptime string."""
    start = _START_TIME if _START_TIME is not None else time.monotonic()
    elapsed = time.monotonic() - start
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def _effective_timeout(timeout: float | None) -> float:
    configured = get_settings().HEALTH_CHECK_TIMEOUT_SECONDS
    if timeout is None:
        return configured
    return max(0.0, min(configured, timeout))


async def check_database(timeout: float | None = None) -> ComponentHealth:
    """Check PostgreSQL / SQLite connectivity within ``timeout`` seconds."""
    limit = _effective_timeout(timeout)
    if limit <= 0:
        return ComponentHealth(status="unhealthy", reason="database health check timed out")
    try:
        loop = asyncio.get_running_loop()
        ok = await asyncio.wait_for(
            loop.run_in_executor(_get_probe_executor(), _check_db),
            timeout=limit,
        )
        if ok:
            return ComponentHealth(status="healthy")
        return ComponentHealth(status="unhealthy", reason="database ping failed")
    except TimeoutError:
        logger.warning("health_database_timeout", timeout_seconds=limit)
        return ComponentHealth(status="unhealthy", reason="database health check timed out")
    except Exception as exc:
        logger.warning("health_database_failure", error=str(exc))
        return ComponentHealth(status="unhealthy", reason=str(exc))


async def check_schema(timeout: float | None = None) -> ComponentHealth:
    """Verify Alembic migration head matches the live database within ``timeout``."""
    limit = _effective_timeout(timeout)
    if limit <= 0:
        return ComponentHealth(status="unhealthy", reason="database schema check timed out")
    try:
        loop = asyncio.get_running_loop()
        ok, reason = await asyncio.wait_for(
            loop.run_in_executor(_get_probe_executor(), _check_schema),
            timeout=limit,
        )
        if ok:
            return ComponentHealth(status="healthy")
        return ComponentHealth(status="unhealthy", reason=reason or "schema mismatch")
    except TimeoutError:
        logger.warning("health_schema_timeout", timeout_seconds=limit)
        return ComponentHealth(status="unhealthy", reason="database schema check timed out")
    except Exception as exc:
        logger.warning("health_schema_failure", error=str(exc))
        return ComponentHealth(status="unhealthy", reason=str(exc))


async def check_redis(timeout: float | None = None) -> ComponentHealth:
    """Check Redis connectivity within ``timeout`` seconds."""
    limit = _effective_timeout(timeout)
    if limit <= 0:
        return ComponentHealth(status="unhealthy", reason="redis health check timed out")
    try:
        ok = await asyncio.wait_for(_check_redis(), timeout=limit)
        if ok:
            return ComponentHealth(status="healthy")
        return ComponentHealth(status="unhealthy", reason="redis ping failed")
    except TimeoutError:
        logger.warning("health_redis_timeout", timeout_seconds=limit)
        return ComponentHealth(status="unhealthy", reason="redis health check timed out")
    except Exception as exc:
        logger.warning("health_redis_failure", error=str(exc))
        return ComponentHealth(status="unhealthy", reason=str(exc))


async def check_llm() -> ComponentHealth:
    """Check LLM provider configuration (no live call)."""
    settings = get_settings()
    provider = settings.LLM_PROVIDER

    if provider == "groq" and not settings.GROQ_API_KEY:
        return ComponentHealth(
            status="unhealthy",
            reason="GROQ_API_KEY is not configured",
        )
    if provider == "openai" and not settings.OPENAI_API_KEY:
        return ComponentHealth(
            status="unhealthy",
            reason="OPENAI_API_KEY is not configured",
        )
    return ComponentHealth(status="configured")


async def check_embedding_provider() -> ComponentHealth:
    """Check embedding provider configuration and package availability (no model load)."""
    settings = get_settings()
    provider = settings.EMBEDDING_PROVIDER

    if provider == "none":
        return ComponentHealth(status="disabled", reason="local embeddings disabled")
    if provider != "local":
        return ComponentHealth(
            status="unhealthy",
            reason=f"embedding provider '{provider}' is not supported",
        )
    if importlib.util.find_spec("sentence_transformers") is None:
        return ComponentHealth(
            status="unhealthy",
            reason="sentence-transformers is not installed",
        )
    return ComponentHealth(status="healthy")


async def check_worker(redis_health: ComponentHealth | None = None) -> ComponentHealth:
    """Check worker availability using Redis connectivity (no redundant ping when provided)."""
    settings = get_settings()
    if not settings.REDIS_URL:
        return ComponentHealth(status="disabled", reason="no Redis URL configured")

    redis_ok = redis_health if redis_health is not None else await check_redis()
    if redis_ok.status == "healthy":
        return ComponentHealth(status="healthy")
    return ComponentHealth(status="unhealthy", reason="worker depends on Redis")


def is_component_acceptable(name: str, comp: ComponentHealth) -> bool:
    """Return True when a component health state satisfies readiness requirements."""
    if comp.status == "healthy":
        return True
    if name == "llm" and comp.status == "configured":
        return True
    if name in ("worker", "embedding") and comp.status == "disabled":
        return True
    return False


async def check_readiness() -> tuple[bool, dict[str, ComponentHealth]]:
    """Run all readiness checks concurrently under a single overall deadline.

    Returns ``(all_acceptable, components)`` guaranteeing that total execution
    time stays bounded by ``Settings.HEALTH_CHECK_TIMEOUT_SECONDS`` and no
    child tasks remain unawaited on timeout.
    """
    total_timeout = max(0.01, get_settings().HEALTH_CHECK_TIMEOUT_SECONDS)
    deadline = time.monotonic() + total_timeout

    db_state: list[ComponentHealth | None] = [None]

    async def _db_and_schema_branch() -> tuple[ComponentHealth, ComponentHealth]:
        db_health = await check_database(timeout=deadline - time.monotonic())
        db_state[0] = db_health
        if db_health.status != "healthy":
            return db_health, ComponentHealth(
                status="unhealthy",
                reason="database unavailable",
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return db_health, ComponentHealth(
                status="unhealthy",
                reason="database schema check timed out",
            )
        schema_health = await check_schema(timeout=remaining)
        return db_health, schema_health

    async def _redis_branch() -> ComponentHealth:
        return await check_redis(timeout=deadline - time.monotonic())

    db_task = asyncio.create_task(_db_and_schema_branch(), name="readiness-db-schema")
    redis_task = asyncio.create_task(_redis_branch(), name="readiness-redis")

    _, pending = await asyncio.wait(
        {db_task, redis_task},
        timeout=max(0.0, deadline - time.monotonic()),
    )

    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    if db_task in pending or db_task.cancelled():
        recorded_db = db_state[0]
        if recorded_db is None:
            db_health = ComponentHealth(
                status="unhealthy",
                reason="database health check timed out",
            )
            schema_health = ComponentHealth(
                status="unhealthy",
                reason="database unavailable",
            )
        else:
            db_health = recorded_db
            schema_health = ComponentHealth(
                status="unhealthy",
                reason="database schema check timed out"
                if db_health.status == "healthy"
                else "database unavailable",
            )
    elif db_task.exception() is not None:
        exc = db_task.exception()
        db_health = ComponentHealth(status="unhealthy", reason=str(exc))
        schema_health = ComponentHealth(status="unhealthy", reason="database unavailable")
    else:
        db_health, schema_health = db_task.result()

    if redis_task in pending or redis_task.cancelled():
        redis_health = ComponentHealth(
            status="unhealthy",
            reason="redis health check timed out",
        )
    elif redis_task.exception() is not None:
        redis_health = ComponentHealth(
            status="unhealthy",
            reason=str(redis_task.exception()),
        )
    else:
        redis_health = redis_task.result()

    llm_health = await check_llm()
    embedding_health = await check_embedding_provider()
    worker_health = await check_worker(redis_health=redis_health)

    components = {
        "database": db_health,
        "schema": schema_health,
        "redis": redis_health,
        "llm": llm_health,
        "embedding": embedding_health,
        "worker": worker_health,
    }
    all_healthy = all(is_component_acceptable(name, comp) for name, comp in components.items())
    return all_healthy, components

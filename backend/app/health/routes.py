"""Health-check, runtime-diagnostics, and metrics HTTP endpoints.

Provided under the ``/api/v1`` prefix:
  - ``GET /health``           — overall application health
  - ``GET /live``             — liveness probe (no deps)
  - ``GET /ready``            — readiness probe (all deps)
  - ``GET /metrics/info``     — static runtime information
  - ``GET /metrics``          — Prometheus-compatible metrics
"""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from app.config import BUILD_TIME, GIT_COMMIT, PYTHON_VERSION, get_settings
from app.metrics import get_metrics_service
from app.observability.logger import get_logger

from . import service as health_service
from .models import (
    HealthResponse,
    LivenessResponse,
    MetricsInfoResponse,
    ReadinessResponse,
)

router = APIRouter(tags=["health"])
logger = get_logger(__name__)


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return overall application health."""
    settings = get_settings()
    return HealthResponse(
        application=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT.value,
        uptime=health_service.get_uptime(),
        status="healthy",
    )


@router.get("/live", response_model=LivenessResponse)
async def liveness() -> LivenessResponse:
    """Return a simple liveness indication.

    This endpoint performs no dependency checks and is suitable for
    platform-level liveness probes.
    """
    return LivenessResponse()


@router.get("/ready", response_model=ReadinessResponse)
async def readiness(response: Response) -> ReadinessResponse:
    """Return readiness status for all application dependencies.

    Checks database connectivity, migration schema readiness, Redis, LLM
    configuration, embedding provider, and worker connectivity under a single
    bounded deadline. Returns HTTP 200 when all required dependencies are
    healthy, HTTP 503 otherwise.
    """
    all_healthy, components = await health_service.check_readiness()

    if all_healthy:
        return ReadinessResponse(status="ready", components=components)

    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    for name, comp in components.items():
        if not health_service.is_component_acceptable(name, comp):
            logger.warning(
                "readiness_failure",
                component=name,
                status=comp.status,
                reason=comp.reason,
            )

    return ReadinessResponse(status="not_ready", components=components)


@router.get("/metrics/info", response_model=MetricsInfoResponse)
async def metrics_info() -> MetricsInfoResponse:
    """Return static runtime information about the application."""
    settings = get_settings()
    return MetricsInfoResponse(
        application=settings.APP_NAME,
        version=settings.APP_VERSION,
        git_commit=GIT_COMMIT,
        build_time=BUILD_TIME,
        python_version=PYTHON_VERSION,
        environment=settings.ENVIRONMENT.value,
        debug=settings.DEBUG,
    )


@router.get("/metrics")
async def metrics() -> Response:
    """Return Prometheus-compatible metrics.

    When ``METRICS_ENABLED`` is ``False`` the response body will be
    empty (all zero-initialised metrics are still rendered because
    the registry always exists).
    """
    settings = get_settings()
    if not settings.METRICS_ENABLED:
        return Response(
            content="",
            media_type="text/plain; version=0.0.4",
            status_code=status.HTTP_200_OK,
        )
    svc = get_metrics_service()
    return Response(
        content=svc.render(),
        media_type="text/plain; version=0.0.4",
    )

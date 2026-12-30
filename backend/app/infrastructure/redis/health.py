"""Redis connectivity check."""

from __future__ import annotations

import asyncio

from app.config import get_settings
from app.infrastructure.redis.client import get_redis


async def check_redis(timeout: float | None = None) -> bool:
    """Return ``True`` when Redis responds to ``PING`` within configured timeout."""
    try:
        redis = await get_redis()

        if redis is None:
            return False

        default_timeout = get_settings().HEALTH_CHECK_TIMEOUT_SECONDS
        effective_timeout = (
            min(default_timeout, timeout) if timeout is not None else default_timeout
        )
        if effective_timeout <= 0:
            return False
        await asyncio.wait_for(redis.ping(), timeout=effective_timeout)
        return True

    except Exception:
        return False

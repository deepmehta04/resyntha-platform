"""Redis connectivity check."""

import asyncio

from app.config import get_settings
from app.infrastructure.redis.client import get_redis


async def check_redis() -> bool:
    """Return ``True`` when Redis responds to ``PING`` within configured timeout."""
    try:
        redis = await get_redis()

        if redis is None:
            return False

        timeout = get_settings().HEALTH_CHECK_TIMEOUT_SECONDS
        await asyncio.wait_for(redis.ping(), timeout=timeout)
        return True

    except Exception:
        return False

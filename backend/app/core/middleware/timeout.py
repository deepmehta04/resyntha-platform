"""Request timeout middleware.

Wraps the ASGI call chain in ``asyncio.wait_for`` and returns a
504 Gateway Timeout response when the configured threshold is
exceeded.  Catches the timeout exception so that the worker
process is never killed.
"""

from __future__ import annotations

import asyncio
import json

from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import get_settings
from app.observability.logger import get_logger

logger = get_logger(__name__)

GATEWAY_TIMEOUT_BODY = json.dumps(
    {
        "error": "gateway_timeout",
        "message": "Request timed out processing",
    }
).encode()


async def _send_504(send: Send) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 504,
            "headers": [
                (b"content-type", b"application/problem+json"),
            ],
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": GATEWAY_TIMEOUT_BODY,
        }
    )


def _is_streaming_path(path: str) -> bool:
    """Return True for SSE / long-lived streaming endpoints."""
    return path.rstrip("/").endswith("/chat/stream")


class TimeoutMiddleware:
    """ASGI middleware that enforces a per-request wall-clock timeout.

    SSE streaming routes receive ``STREAM_OVERALL_TIMEOUT_SECONDS`` instead
    of ``REQUEST_TIMEOUT_SECONDS`` so long-lived streams are still bounded
    by an explicit overall deadline without aborting at the 30s ordinary
    request limit.  If ``http.response.start`` has already been emitted when
    a timeout fires, no duplicate ``504`` response start is sent.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        settings = get_settings()
        timeout = (
            settings.STREAM_OVERALL_TIMEOUT_SECONDS
            if _is_streaming_path(path)
            else settings.REQUEST_TIMEOUT_SECONDS
        )
        response_started = False

        async def send_wrapper(message: dict) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await asyncio.wait_for(
                self.app(scope, receive, send_wrapper),
                timeout=timeout,
            )
        except TimeoutError:
            logger.warning(
                "request_timeout",
                path=path,
                method=scope.get("method", ""),
                timeout_seconds=timeout,
                response_started=response_started,
            )
            if not response_started:
                await _send_504(send)

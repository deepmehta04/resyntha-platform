"""Typed exceptions for bounded LangGraph workflow execution."""

from __future__ import annotations


class SourceDiscoveryProviderError(RuntimeError):
    """Raised when every search provider fails across discovery queries.

    Distinguishes upstream retrieval outages (retryable provider failures)
    from genuine zero-result searches (``insufficient_evidence``).
    """

    def __init__(self, message: str, *, failed_providers: list[str] | None = None) -> None:
        super().__init__(message)
        self.failed_providers = failed_providers or []

"""Embedding provider factory."""

from __future__ import annotations

import numpy as np

from app.config import get_settings
from app.modules.copilot.embeddings.base import EmbeddingProvider
from app.modules.copilot.embeddings.local import SentenceTransformerProvider


class NullEmbeddingProvider(EmbeddingProvider):
    """Sentinel provider used when local embeddings are disabled (``EMBEDDING_PROVIDER=none``)."""

    def __init__(self, dimension: int = 384) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        raise RuntimeError("Local embeddings are disabled (EMBEDDING_PROVIDER=none)")


def create_embedding_provider(provider: str | None = None) -> EmbeddingProvider:
    """Create an embedding provider based on configuration.

    Parameters
    ----------
    provider:
        Provider type string.  ``None`` reads ``Settings.EMBEDDING_PROVIDER``
        (default ``"local"``).  Supported values: ``"local"``, ``"none"``.
    """
    settings = get_settings()
    resolved = provider if provider is not None else settings.EMBEDDING_PROVIDER

    if resolved == "local":
        return SentenceTransformerProvider(model_name=settings.EMBEDDING_MODEL)
    if resolved == "none":
        return NullEmbeddingProvider(dimension=settings.EMBEDDING_DIMENSION)
    msg = f"Unknown embedding provider: {resolved}"
    raise ValueError(msg)

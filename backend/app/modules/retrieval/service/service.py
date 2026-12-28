"""Retrieval service — orchestrates the full paper-fetch pipeline.

Delegates to ``RetrievalCoordinator`` which runs all configured
providers concurrently, merges, deduplicates, and ranks.  Persistence
is handled by the caller (``RetrieveStage`` + ``PersistStage``).

Providers are obtained from ``RetrievalProviderRegistry`` instead of
being instantiated directly.
"""

from collections.abc import Sequence

from app.contracts import (
    ContractError,
    ProviderFetchSummary,
    SourceDiscoveryInput,
    SourceDiscoveryOutput,
    SourceProvenance,
    StageOutcomeStatus,
)
from app.core.retrieval import BaseRetrievalProvider, RetrievalProviderRegistry
from app.modules.retrieval.coordinator.coordinator import RetrievalCoordinator
from app.modules.retrieval.domain.paper import Paper
from app.observability.logger import get_logger

logger = get_logger(__name__)


class RetrievalService:
    """Search external providers, normalise, deduplicate, and rank papers.

    Parameters
    ----------
    providers:
        Optional pre-configured provider instances for dependency
        injection / testing.  When ``None``, providers are obtained
        from ``RetrievalProviderRegistry.create_active()``.
    redis:
        Optional Redis client for caching (passed to coordinator).
    cache_ttl:
        Cache TTL in seconds (default 3600).
    """

    def __init__(
        self,
        providers: Sequence[BaseRetrievalProvider] | None = None,
        redis: object | None = None,
        cache_ttl: int = 3600,
    ) -> None:
        if providers is None:
            provider_list = RetrievalProviderRegistry.create_active()
        else:
            provider_list = list(providers)

        self._coordinator = RetrievalCoordinator(
            providers=provider_list,
            redis=redis,
            cache_ttl=cache_ttl,
        )

    async def retrieve(
        self,
        query: str,
        paper_limit: int = 10,
    ) -> Sequence[Paper]:
        """Search providers, merge, deduplicate, and rank.

        Returns a score-descending list of canonical ``Paper`` objects
        without persisting them.
        """
        logger.info("retrieval_started", query=query, paper_limit=paper_limit)
        papers, metrics = await self._coordinator.retrieve(query, paper_limit)
        logger.info("retrieval_completed", total=len(papers), metrics=metrics)
        return papers

    async def aclose(self) -> None:
        """Release underlying HTTP clients owned by retrieval providers."""
        await self._coordinator.aclose()

    async def retrieve_with_metrics(
        self,
        query: str,
        paper_limit: int = 10,
    ) -> tuple[Sequence[Paper], dict]:
        """Like ``retrieve()`` but also returns coordinator metrics.

        Use this when the caller wants to persist metrics to the
        execution's metadata.
        """
        logger.info(
            "retrieval_with_metrics_started",
            query=query,
            paper_limit=paper_limit,
        )
        papers, metrics = await self._coordinator.retrieve(query, paper_limit)
        logger.info(
            "retrieval_with_metrics_completed",
            total=len(papers),
            metrics=metrics,
        )
        return papers, metrics

    async def retrieve_contract(
        self,
        request: SourceDiscoveryInput,
    ) -> SourceDiscoveryOutput:
        """Execute source discovery returning a typed ``SourceDiscoveryOutput``."""
        papers, metrics = await self.retrieve_with_metrics(
            request.query,
            request.paper_limit,
        )
        raw_providers = metrics.get("providers") or {}
        summaries: list[ProviderFetchSummary] = []
        errors: list[ContractError] = []
        for provider_name, info in raw_providers.items():
            succeeded = bool(info.get("success", False))
            err_msg = info.get("error")
            summaries.append(
                ProviderFetchSummary(
                    provider=str(provider_name),
                    fetched_count=int(info.get("papers_returned", 0) or 0),
                    succeeded=succeeded,
                    error_message=str(err_msg) if err_msg else None,
                )
            )
            if not succeeded and err_msg:
                errors.append(
                    ContractError(
                        code="provider_fetch_failed",
                        message=f"Provider '{provider_name}' failed: {err_msg}",
                        retryable=True,
                        stage="retrieve",
                    )
                )

        any_failed = any(not s.succeeded for s in summaries)
        any_succeeded = any(s.succeeded for s in summaries)
        if any_failed and any_succeeded:
            outcome_status = StageOutcomeStatus.PARTIAL_SUCCESS
        elif any_failed and not papers:
            outcome_status = StageOutcomeStatus.FAILED
        else:
            outcome_status = StageOutcomeStatus.SUCCESS

        provenance = [
            SourceProvenance(
                provider=p.source or "unknown",
                provider_identifier=p.doi or p.url or p.title,
                doi=p.doi,
                url=p.url,
                title=p.title,
            )
            for p in papers
        ]

        return SourceDiscoveryOutput(
            status=outcome_status,
            partial_success=outcome_status == StageOutcomeStatus.PARTIAL_SUCCESS,
            errors=errors,
            query=request.query,
            papers=list(papers),
            provenance=provenance,
            provider_summaries=summaries,
            papers_fetched=int(metrics.get("papers_fetched", 0) or 0),
            papers_unique=int(metrics.get("papers_unique", len(papers)) or 0),
            duplicates_removed=int(metrics.get("duplicates_removed", 0) or 0),
            average_score=float(metrics.get("average_score", 0.0) or 0.0),
        )

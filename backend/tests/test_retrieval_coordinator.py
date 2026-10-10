import asyncio
import pytest
from app.core.retrieval.base import BaseRetrievalProvider, ProviderMetadata, RetrievalResult
from app.core.retrieval.paper import Paper
from app.modules.retrieval.coordinator.coordinator import RetrievalCoordinator

def run_async(coro):
    return asyncio.run(coro)

class MockProvider(BaseRetrievalProvider):
    def __init__(self, name: str, papers: list[Paper], should_fail: bool = False, priority: int = 0):
        self._name = name
        self._papers = papers
        self._should_fail = should_fail
        self._priority = priority
        
    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(name=self._name, display_name=self._name.capitalize(), priority=self._priority)
        
    async def search(self, query: str, limit: int) -> RetrievalResult:
        if self._should_fail:
            raise Exception("Provider failed")
        
        return RetrievalResult(
            papers=self._papers,
            provider_name=self._name,
            papers_returned=len(self._papers),
            success=True
        )

    async def health_check(self) -> bool:
        return True

def make_paper(title: str, doi: str | None = None, score: float = 0.0) -> Paper:
    return Paper(title=title, doi=doi, source="test", score=score)

class TestRetrievalCoordinator:
    def test_one_provider_returns_more_than_limit(self):
        papers = [make_paper(f"Paper {i}") for i in range(5)]
        provider = MockProvider("test1", papers)
        coordinator = RetrievalCoordinator([provider])
        
        results, metrics = run_async(coordinator.retrieve("test", limit=2))
        assert len(results) == 2
        assert metrics["papers_unique"] == 2

    def test_multiple_providers_collectively_exceed_limit(self):
        papers1 = [make_paper(f"Paper A{i}") for i in range(2)]
        papers2 = [make_paper(f"Paper B{i}") for i in range(2)]
        provider1 = MockProvider("test1", papers1)
        provider2 = MockProvider("test2", papers2)
        coordinator = RetrievalCoordinator([provider1, provider2])
        
        results, metrics = run_async(coordinator.retrieve("test", limit=3))
        assert len(results) == 3
        assert metrics["papers_unique"] == 3

    def test_duplicate_papers_across_providers(self):
        p1 = make_paper("Same Paper", doi="10.1000/xyz")
        p2 = make_paper("Same Paper Different Source", doi="10.1000/xyz")
        p3 = make_paper("Unique Paper", doi="10.1001/abc")
        
        provider1 = MockProvider("test1", [p1])
        provider2 = MockProvider("test2", [p2, p3])
        coordinator = RetrievalCoordinator([provider1, provider2])
        
        results, metrics = run_async(coordinator.retrieve("test", limit=5))
        # 3 fetched, but duplicates resolved -> 2 unique
        assert len(results) == 2
        assert metrics["papers_unique"] == 2

    def test_provider_failures_and_partial_results(self):
        papers1 = [make_paper("P1")]
        provider1 = MockProvider("test1", papers1)
        provider2 = MockProvider("test2", [], should_fail=True)
        
        coordinator = RetrievalCoordinator([provider1, provider2])
        results, metrics = run_async(coordinator.retrieve("test", limit=5))
        
        assert len(results) == 1
        assert metrics["providers"]["test2"]["success"] is False

    def test_fewer_unique_papers_than_requested(self):
        papers = [make_paper("P1")]
        provider1 = MockProvider("test1", papers)
        
        coordinator = RetrievalCoordinator([provider1])
        results, metrics = run_async(coordinator.retrieve("test", limit=10))
        
        assert len(results) == 1

    def test_invalid_limits(self):
        papers = [make_paper(f"P{i}") for i in range(5)]
        provider = MockProvider("test1", papers)
        coordinator = RetrievalCoordinator([provider])
        
        results_zero, _ = run_async(coordinator.retrieve("test", limit=0))
        assert len(results_zero) == 0
        
        results_neg, _ = run_async(coordinator.retrieve("test", limit=-5))
        assert len(results_neg) == 0

    def test_pagination_and_subsequent_batches(self):
        # We ensure that requesting limit=2 always caps the final result to 2
        # even if a provider fetches multiple pages/batches internally.
        papers = [make_paper(f"P{i}") for i in range(10)]
        provider = MockProvider("test1", papers)
        coordinator = RetrievalCoordinator([provider])
        
        results, _ = run_async(coordinator.retrieve("test", limit=2))
        assert len(results) == 2

    def test_repeated_execution_and_duplicate_persistence(self):
        # Simulation of repeated execution retrieving the same set of papers
        papers = [make_paper("P1", doi="123")]
        provider = MockProvider("test1", papers)
        coordinator = RetrievalCoordinator([provider])
        
        results1, _ = run_async(coordinator.retrieve("test", limit=5))
        results2, _ = run_async(coordinator.retrieve("test", limit=5))
        assert len(results1) == 1
        assert len(results2) == 1
        assert results1[0].doi == results2[0].doi

    def test_preservation_of_existing_ranking(self):
        # We pass a pre-ranked list and expect the order to be maintained based on score
        p_low = make_paper("Low", doi="1", score=1.0)
        p_high = make_paper("High", doi="2", score=5.0)
        # Give p_high more citations so RankingEngine ranks it higher
        p_high.citation_count = 100
        
        provider = MockProvider("test1", [p_low, p_high])
        coordinator = RetrievalCoordinator([provider])
        results, _ = run_async(coordinator.retrieve("test", limit=2))
        
        # The ranking engine should sort descending by score
        assert results[0].score > results[1].score
        assert results[0].title == "High"

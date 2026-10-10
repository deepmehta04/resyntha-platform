import asyncio
import json
import uuid
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from groq import APIError, APITimeoutError, RateLimitError
from pydantic import ValidationError

from app.core.llm.base import LLMUsage
from app.core.llm.exceptions import LLMAPIError, LLMRateLimitError, LLMTimeoutError
from app.core.llm.groq import GroqProvider
from app.modules.extraction.domain.knowledge import ExtractionOutput
from app.modules.extraction.domain.results import FailureReason
from app.modules.extraction.service.service import ExtractionService
from app.modules.paper.domain.models import Paper
from app.config import get_settings


def run_async(coro):
    return asyncio.run(coro)


class MockResponse:
    def __init__(self, headers=None, status_code=200):
        self.headers = headers or {}
        self.status_code = status_code


class TestGroqProviderRetries:
    def test_successful_extraction(self):
        async def _test():
            provider = GroqProvider(api_key="test")
            provider._client = AsyncMock()
            mock_choice = MagicMock()
            mock_choice.finish_reason = "stop"
            mock_choice.message.content = '{"summary": "A long good summary of 20 chars minimum that is valid.", "research_questions": ["Q1"]}'
            
            mock_response = MagicMock()
            mock_response.choices = [mock_choice]
            mock_response.usage.prompt_tokens = 5
            mock_response.usage.completion_tokens = 5
            mock_response.usage.total_tokens = 10
            
            provider._client.chat.completions.create.return_value = mock_response
            
            output, usage = await provider.generate_structured("system", "user", ExtractionOutput, max_retries=3)
            assert output.research_questions == ["Q1"]
            assert provider._client.chat.completions.create.call_count == 1
        run_async(_test())

    def test_http_429_followed_by_success(self):
        async def _test():
            provider = GroqProvider(api_key="test")
            provider._client = AsyncMock()
            
            # First call raises 429
            err_response = httpx.Response(429, request=httpx.Request("POST", "url"), headers={"retry-after": "0.01"})
            err = RateLimitError("Rate limit", response=err_response, body=None)
            
            # Second call succeeds
            mock_choice = MagicMock()
            mock_choice.finish_reason = "stop"
            mock_choice.message.content = '{"summary": "A long good summary of 20 chars minimum that is valid.", "research_questions": ["Q1"]}'
            mock_response = MagicMock()
            mock_response.choices = [mock_choice]
            
            provider._client.chat.completions.create.side_effect = [err, mock_response]
            
            output, usage = await provider.generate_structured("system", "user", ExtractionOutput, max_retries=3)
            assert output.research_questions == ["Q1"]
            assert provider._client.chat.completions.create.call_count == 2
        run_async(_test())

    def test_repeated_429_exhaustion(self):
        async def _test():
            provider = GroqProvider(api_key="test")
            provider._client = AsyncMock()
            
            err_response = httpx.Response(429, request=httpx.Request("POST", "url"), headers={"retry-after": "0.01"})
            err = RateLimitError("Rate limit", response=err_response, body=None)
            provider._client.chat.completions.create.side_effect = err
            
            try:
                await provider.generate_structured("system", "user", ExtractionOutput, max_retries=3)
                assert False, "Should raise LLMRateLimitError"
            except LLMRateLimitError:
                pass
            assert provider._client.chat.completions.create.call_count == 3
        run_async(_test())

    def test_retryable_5xx_errors(self):
        async def _test():
            provider = GroqProvider(api_key="test")
            provider._client = AsyncMock()
            
            err = APIError("502 Bad Gateway", request=httpx.Request("POST", "url"), body=None)
            err.status_code = 502
            
            mock_choice = MagicMock()
            mock_choice.finish_reason = "stop"
            mock_choice.message.content = '{"summary": "A long good summary of 20 chars minimum that is valid.", "research_questions": ["Q1"]}'
            mock_response = MagicMock()
            mock_response.choices = [mock_choice]
            
            provider._client.chat.completions.create.side_effect = [err, mock_response]
            
            output, usage = await provider.generate_structured("system", "user", ExtractionOutput, max_retries=3)
            assert provider._client.chat.completions.create.call_count == 2
        run_async(_test())

    def test_permanent_client_errors(self):
        async def _test():
            provider = GroqProvider(api_key="test")
            provider._client = AsyncMock()
            
            err = APIError("400 Bad Request", request=httpx.Request("POST", "url"), body=None)
            err.status_code = 400
            provider._client.chat.completions.create.side_effect = err
            
            try:
                await provider.generate_structured("system", "user", ExtractionOutput, max_retries=3)
                assert False, "Should raise LLMAPIError immediately"
            except LLMAPIError as e:
                assert "Permanent" in str(e)
            
            # Ensure it failed on first attempt
            assert provider._client.chat.completions.create.call_count == 1
        run_async(_test())

    def test_timeouts(self):
        async def _test():
            provider = GroqProvider(api_key="test")
            provider._client = AsyncMock()
            
            err = APITimeoutError(request=httpx.Request("POST", "url"))
            provider._client.chat.completions.create.side_effect = err
            
            try:
                await provider.generate_structured("system", "user", ExtractionOutput, max_retries=3)
                assert False, "Should raise LLMTimeoutError"
            except LLMTimeoutError:
                pass
            assert provider._client.chat.completions.create.call_count == 3
        run_async(_test())

    def test_malformed_json_retries(self):
        async def _test():
            provider = GroqProvider(api_key="test")
            provider._client = AsyncMock()
            
            bad_choice = MagicMock()
            bad_choice.finish_reason = "stop"
            bad_choice.message.content = '{"summary": "Truncated JSON...'
            bad_response = MagicMock()
            bad_response.choices = [bad_choice]
            
            good_choice = MagicMock()
            good_choice.finish_reason = "stop"
            good_choice.message.content = '{"summary": "A long good summary of 20 chars minimum that is valid.", "research_questions": ["Q1"]}'
            good_response = MagicMock()
            good_response.choices = [good_choice]
            
            provider._client.chat.completions.create.side_effect = [bad_response, good_response]
            
            with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
                output, usage = await provider.generate_structured("system", "user", ExtractionOutput, max_retries=3)
                assert output.research_questions == ["Q1"]
                assert provider._client.chat.completions.create.call_count == 2
                assert mock_sleep.call_count == 1
        run_async(_test())


class MockRepository:
    def __init__(self):
        self.records = []
    
    def upsert(self, record):
        self.records.append(record)
        
    def list_by_execution(self, execution_id):
        return [r for r in self.records if r.execution_id == execution_id]


class MockPaperRepository:
    def __init__(self, papers):
        self.papers = papers
        
    def list_by_investigation(self, investigation_id):
        return self.papers


class TestExtractionServiceLogic:
    def test_empty_or_insufficient_paper_content(self):
        async def _test():
            paper = Paper(id=uuid.uuid4(), title="Test", abstract="")
            
            provider = AsyncMock()
            provider.provider_name = "mock"
            # Return low-quality content
            provider.generate_structured.return_value = (ExtractionOutput(summary="Short"), LLMUsage(total_tokens=10, model="mock"))
            
            service = ExtractionService(MagicMock(), provider)
            result = await service._extract_single(paper, uuid.uuid4(), uuid.uuid4())
            
            assert result.reason == FailureReason.LOW_QUALITY_CONTENT
        run_async(_test())

    def test_mixed_successful_and_failed_papers(self):
        async def _test():
            papers = [
                Paper(id=uuid.uuid4(), title="Paper 1"),
                Paper(id=uuid.uuid4(), title="Paper 2")
            ]
            
            provider = AsyncMock()
            provider.provider_name = "mock"
            # Paper 1 succeeds, Paper 2 fails with rate limit
            good_output = (ExtractionOutput(summary="A very long summary that is high quality 1234567890", research_questions=["Q1"]), LLMUsage(total_tokens=10, model="mock"))
            
            def mock_gen(*args, **kwargs):
                if "Paper 1" in kwargs.get("user_prompt", ""):
                    return good_output
                raise LLMRateLimitError("Rate limited")
            
            provider.generate_structured = AsyncMock(side_effect=mock_gen)
            
            session = MagicMock()
            service = ExtractionService(session, provider)
            service._paper_repository = MockPaperRepository(papers)
            service._repository = MockRepository()
            service._artifact_builder = MagicMock()
            
            batch_result = await service.extract_for_investigation(uuid.uuid4(), uuid.uuid4())
            
            assert len(batch_result.knowledge) == 1
            assert len(batch_result.failures) == 1
            assert batch_result.stats.successful == 1
            assert batch_result.stats.failed == 1
            assert batch_result.failures[0].reason == FailureReason.RATE_LIMIT
        run_async(_test())

    def test_database_uniqueness_conflicts_and_repeated_execution(self):
        async def _test():
            execution_id = uuid.uuid4()
            paper = Paper(id=uuid.uuid4(), title="Paper 1")
            
            provider = AsyncMock()
            provider.provider_name = "mock"
            
            session = MagicMock()
            service = ExtractionService(session, provider)
            service._paper_repository = MockPaperRepository([paper])
            repo = MockRepository()
            
            # Pretend it was already extracted for this execution
            mock_knowledge = MagicMock()
            mock_knowledge.paper_id = paper.id
            mock_knowledge.execution_id = execution_id
            repo.records.append(mock_knowledge)
            
            service._repository = repo
            service._artifact_builder = MagicMock()
            
            batch_result = await service.extract_for_investigation(uuid.uuid4(), execution_id)
            
            # Provider should not have been called because it's already extracted
            assert provider.generate_structured.call_count == 0
            assert len(batch_result.knowledge) == 1
        run_async(_test())

    def test_concurrency_staying_within_bound(self):
        async def _test():
            # Setup 10 papers
            papers = [Paper(id=uuid.uuid4(), title=f"Paper {i}") for i in range(10)]
            
            settings = get_settings()
            settings.LLM_EXTRACTION_CONCURRENCY = 2
            
            provider = AsyncMock()
            provider.provider_name = "mock"
            
            concurrent_calls = 0
            max_concurrent = 0
            
            async def mock_gen(*args, **kwargs):
                nonlocal concurrent_calls, max_concurrent
                concurrent_calls += 1
                max_concurrent = max(max_concurrent, concurrent_calls)
                await asyncio.sleep(0.01)
                concurrent_calls -= 1
                return (ExtractionOutput(summary="A very long summary that is high quality 1234567890", research_questions=["Q1"]), LLMUsage(total_tokens=10, model="mock"))
                
            provider.generate_structured = mock_gen
            
            session = MagicMock()
            service = ExtractionService(session, provider)
            service._paper_repository = MockPaperRepository(papers)
            service._repository = MockRepository()
            service._artifact_builder = MagicMock()
            
            await service.extract_for_investigation(uuid.uuid4(), uuid.uuid4())
            
            assert max_concurrent == 2
        run_async(_test())

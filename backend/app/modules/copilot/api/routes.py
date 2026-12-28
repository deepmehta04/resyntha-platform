import asyncio
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.core.llm.factory import ProviderFactory
from app.modules.copilot.schemas.request import ChatRequest
from app.modules.copilot.schemas.response import (
    ChatResponse,
    CopilotMessageResponse,
    StreamDone,
    StreamError,
    StreamToken,
)
from app.modules.copilot.service.service import CopilotService
from app.observability.logger import get_logger

router = APIRouter(prefix="/investigations/{investigation_id}/copilot", tags=["copilot"])
logger = get_logger(__name__)


def _get_service() -> CopilotService:
    provider = ProviderFactory.create(get_settings().LLM_PROVIDER)
    return CopilotService(session=None, llm_provider=provider)


@router.get("/messages", response_model=list[CopilotMessageResponse])
def messages(
    investigation_id: uuid.UUID,
    service: CopilotService = Depends(_get_service),
) -> list[CopilotMessageResponse]:
    try:
        result = service.get_history(investigation_id)
        logger.info(
            "copilot_history",
            investigation_id=str(investigation_id),
            message_count=len(result),
        )
        return result
    except Exception as exc:
        logger.error("copilot_history_error", error=str(exc)[:500])
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load copilot history",
        ) from exc


@router.post("/chat", response_model=ChatResponse)
async def chat(
    investigation_id: uuid.UUID,
    body: ChatRequest,
    service: CopilotService = Depends(_get_service),
) -> ChatResponse:
    try:
        result = await service.chat(investigation_id, body.question)
        logger.info(
            "copilot_chat",
            investigation_id=str(investigation_id),
            question_length=len(body.question),
        )
        return result
    except Exception as exc:
        logger.error("copilot_chat_error", error=str(exc)[:500])
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process chat request",
        ) from exc


@router.post("/chat/stream")
async def chat_stream(
    investigation_id: uuid.UUID,
    body: ChatRequest,
    request: Request,
    service: CopilotService = Depends(_get_service),
) -> StreamingResponse:
    settings = get_settings()

    async def event_generator():
        stream = service.chat_stream(investigation_id, body.question)
        try:
            async for event in stream:
                if await request.is_disconnected():
                    logger.info(
                        "copilot_stream_client_disconnected",
                        investigation_id=str(investigation_id),
                    )
                    break
                if isinstance(event, (StreamToken, StreamDone, StreamError)):
                    yield f"data: {event.model_dump_json()}\n\n"
        except asyncio.CancelledError:
            logger.info(
                "copilot_stream_request_cancelled",
                investigation_id=str(investigation_id),
            )
            raise
        except Exception as exc:
            logger.error("copilot_stream_unhandled_error", error=str(exc)[:500])
            err = StreamError(message="An unexpected streaming error occurred.")
            yield f"data: {err.model_dump_json()}\n\n"
        finally:
            await stream.aclose()

    return StreamingResponse(
        _with_timeout(
            event_generator(),
            idle_timeout=settings.STREAM_IDLE_TIMEOUT_SECONDS,
            overall_timeout=settings.STREAM_OVERALL_TIMEOUT_SECONDS,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _with_timeout(
    agen,
    idle_timeout: float = 120.0,
    overall_timeout: float = 300.0,
):
    """Wrap an async generator with idle + overall deadlines and clean teardown."""
    deadline = time.monotonic() + overall_timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                yield f"data: {StreamError(message='Stream timed out').model_dump_json()}\n\n"
                return
            wait_seconds = min(idle_timeout, remaining)
            try:
                item = await asyncio.wait_for(agen.__anext__(), timeout=wait_seconds)
                yield item
            except StopAsyncIteration:
                return
    except TimeoutError:
        yield f"data: {StreamError(message='Stream timed out').model_dump_json()}\n\n"
    finally:
        await agen.aclose()

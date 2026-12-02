"""Chat endpoint backed by LangGraph RAG agent."""

import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.agent.graph import run_chat, stream_chat
from app.api.rate_limit import enforce_chat_rate_limit
from app.config import get_settings
from app.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    _: None = Depends(enforce_chat_rate_limit),
) -> ChatResponse:
    try:
        history = [m.model_dump() for m in request.history]
        reply, sources = run_chat(request.message, history)
        return ChatResponse(reply=reply, sources=sources)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        logger.exception("Chat failed")
        raise HTTPException(
            status_code=500,
            detail="Something went wrong generating a reply. Please try again.",
        ) from None


@router.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    _: None = Depends(enforce_chat_rate_limit),
):
    """Send the answer in small pieces (SSE). The UI can show words as they arrive."""
    history = [m.model_dump() for m in request.history]

    def events():
        try:
            for item in stream_chat(request.message, history):
                yield f"data: {json.dumps(item)}\n\n"
        except Exception as exc:
            logger.exception("Streaming chat failed")
            payload = {
                "event": "error",
                "error": "Something went wrong generating a reply.",
            }
            if get_settings().debug:
                payload["error"] = f"{type(exc).__name__}: {exc}"
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

"""Chat endpoint backed by LangGraph RAG agent."""

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.agent.graph import run_chat, stream_chat
from app.api.rate_limit import enforce_chat_rate_limit
from app.config import get_settings
from app.feedback.store import list_chat_history, save_chat_history
from app.schemas.chat import ChatHistoryItem, ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


@router.get("/chat/history", response_model=list[ChatHistoryItem])
def chat_history(limit: int = Query(default=20, ge=1, le=100)) -> list[ChatHistoryItem]:
    """Recent chat turns, newest first."""
    try:
        return list_chat_history(limit=limit)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        logger.exception("Chat history failed")
        raise HTTPException(status_code=500, detail="Could not load chat history.") from None


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    _: None = Depends(enforce_chat_rate_limit),
) -> ChatResponse:
    try:
        history = [m.model_dump() for m in request.history]
        reply, sources, routes, specialist_replies = run_chat(request.message, history)
        save_chat_history(
            question=request.message,
            routes=routes,
            specialist_replies=specialist_replies,
            final_answer=reply,
            sources=sources,
        )
        return ChatResponse(reply=reply, sources=sources, routes=routes)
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
    """Stream answer tokens over SSE. The UI appends each piece as it arrives."""
    history = [m.model_dump() for m in request.history]
    record: dict = {}

    def events():
        try:
            for item in stream_chat(request.message, history, record=record):
                yield f"data: {json.dumps(item)}\n\n"
            save_chat_history(
                question=request.message,
                routes=list(record.get("routes") or []),
                specialist_replies=dict(record.get("specialist_replies") or {}),
                final_answer=str(record.get("answer") or ""),
                sources=list(record.get("sources") or []),
            )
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

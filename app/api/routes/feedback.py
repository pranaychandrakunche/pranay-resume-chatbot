"""Save thumbs-up / thumbs-down on an assistant reply."""

import logging

from fastapi import APIRouter, HTTPException

from app.feedback.store import save_feedback
from app.schemas.feedback import FeedbackRequest, FeedbackResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["feedback"])

# Same string as the React welcome bubble. It is not a model answer.
WELCOME_MESSAGE = (
    "Hi — I'm Pranay. Ask me about my AI engineering experience, skills, projects, or education."
)


@router.post("/feedback", response_model=FeedbackResponse)
def feedback(body: FeedbackRequest) -> FeedbackResponse:
    if body.answer.strip() == WELCOME_MESSAGE:
        raise HTTPException(
            status_code=400,
            detail="The welcome message is not something you can rate.",
        )
    try:
        saved = save_feedback(
            rating=body.rating,
            question=body.question,
            answer=body.answer,
            sources=body.sources,
            routes=body.routes,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        logger.exception("Feedback save failed")
        raise HTTPException(status_code=500, detail="Could not save feedback.") from None
    return FeedbackResponse(
        id=saved["id"],
        rating=body.rating,
        created_at=str(saved["created_at"]),
    )

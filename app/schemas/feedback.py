"""Feedback request and response shapes."""

from typing import Literal

from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    rating: Literal["up", "down"]
    question: str = Field(..., min_length=1, max_length=4000)
    answer: str = Field(..., min_length=1, max_length=20000)
    sources: list[str] = Field(default_factory=list)
    routes: list[str] = Field(default_factory=list)


class FeedbackResponse(BaseModel):
    id: int
    rating: str
    created_at: str

"""Chat API request and response shapes."""

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., description="Either 'user' or 'assistant'")
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    sources: list[str] = Field(default_factory=list)
    routes: list[str] = Field(default_factory=list)


class ChatHistoryItem(BaseModel):
    id: int
    question: str
    routes: list[str] = Field(default_factory=list)
    final_answer: str
    sources: list[str] = Field(default_factory=list)
    created_at: str

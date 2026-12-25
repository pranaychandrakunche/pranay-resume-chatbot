"""Pytest setup.

Sets dummy env before the app is imported so tests never need a real API key,
and so values in .env are not used for Azure, LangSmith, or Postgres.
"""

from __future__ import annotations

import os

os.environ["OPENAI_API_KEY"] = "test-not-a-real-key"
os.environ["DATABASE_URL"] = ""
os.environ["AZURE_OPENAI_API_KEY"] = ""
os.environ["AZURE_OPENAI_ENDPOINT"] = ""
os.environ["AZURE_SEARCH_API_KEY"] = ""
os.environ["AZURE_SEARCH_ENDPOINT"] = ""
os.environ["LANGSMITH_API_KEY"] = ""
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_PROJECT"] = ""
os.environ["CHAT_RATE_LIMIT"] = "1000"
os.environ.pop("APPLICATIONINSIGHTS_CONNECTION_STRING", None)

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _flatten_messages(messages) -> str:
    parts: list[str] = []
    for message in messages or []:
        content = getattr(message, "content", message)
        if isinstance(content, list):
            parts.append(
                "".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )
            )
        else:
            parts.append("" if content is None else str(content))
    return "\n".join(parts)


class CountingChatModel(FakeListChatModel):
    """Fake chat model that records how many times the agent called it.

    Router prompts get router_json. Other calls use replies_by_marker when a
    marker is present, otherwise the next canned response.
    """

    calls: int = 0
    router_json: str = '{"routes":["education"]}'
    replies_by_marker: dict = {}

    def _next_text(self, messages) -> str:
        text = _flatten_messages(messages)
        if "Return JSON only" in text:
            return self.router_json
        for marker, reply in (self.replies_by_marker or {}).items():
            if marker in text:
                return reply
        if self.responses:
            response = self.responses[self.i]
            self.i = (self.i + 1) % len(self.responses)
            return response if isinstance(response, str) else str(response)
        return "I studied at CMR Institute of Technology."

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        content = self._next_text(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        self.calls += 1
        content = self._next_text(messages)
        parts = content.split(" ")
        for index, part in enumerate(parts):
            token = part if index == 0 else f" {part}"
            yield ChatGenerationChunk(message=AIMessageChunk(content=token))


_FAKE_CHUNKS = (
    (("skill",), "## Technical Skills\nPython, SQL", "Technical Skills"),
    (("work", "infosys", "experience", "job"), "## Work Experience\nInfosys", "Work Experience"),
    (("project",), "## Personal Projects\nText-to-SQL", "Personal Projects"),
    (
        ("college", "educat", "study", "studied"),
        "## Education\nCMR Institute of Technology",
        "Education",
    ),
    (("certif",), "## Certifications\nAI-102", "Certifications"),
    (("accomplish", "award", "kabaddi"), "## Accomplishments\nKabaddi", "Accomplishments"),
)


def _fake_retrieve_docs(query: str, settings=None) -> list[Document]:
    text = (query or "").lower()
    docs: list[Document] = []
    for keywords, content, section in _FAKE_CHUNKS:
        if any(keyword in text for keyword in keywords):
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": "resume.md", "section": section},
                )
            )
    if not docs:
        docs.append(
            Document(
                page_content="## Education\nCMR Institute of Technology",
                metadata={"source": "resume.md", "section": "Education"},
            )
        )
    return docs


class FakeCrossEncoder:
    """Offline stand-in for cross-encoder/ms-marco-MiniLM-L-6-v2."""

    def predict(self, pairs):
        scores = []
        for query, text in pairs:
            query_terms = {term for term in (query or "").lower().split() if term}
            haystack = (text or "").lower()
            scores.append(float(sum(1 for term in query_terms if term in haystack)))
        return scores


@pytest.fixture(autouse=True)
def fake_cross_encoder(monkeypatch):
    """Keep pytest offline: never download or load the real MiniLM cross-encoder."""
    monkeypatch.setattr("app.rag.retrieve.get_cross_encoder", lambda: FakeCrossEncoder())


@pytest.fixture
def api(monkeypatch):
    import app.agent.graph as graph_mod
    import app.agent.orchestrator as orchestrator_mod
    from fastapi.testclient import TestClient

    from app.config import get_settings
    from app.main import app

    get_settings.cache_clear()
    llm = CountingChatModel(responses=["I studied at CMR Institute of Technology."])
    retrieve_calls = {"n": 0}

    def counting_retrieve(query, settings=None):
        retrieve_calls["n"] += 1
        return _fake_retrieve_docs(query, settings)

    monkeypatch.setattr(graph_mod, "_make_llm", lambda settings: llm)
    monkeypatch.setattr(orchestrator_mod, "retrieve_docs", counting_retrieve)
    graph_mod.reset_graph()

    with TestClient(app) as client:
        yield {"client": client, "llm": llm, "retrieve_calls": retrieve_calls}

    graph_mod.reset_graph()
    get_settings.cache_clear()

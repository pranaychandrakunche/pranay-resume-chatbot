"""Hybrid retrieve + cross-encoder rerank. Search and the encoder are fakes."""

from langchain_core.documents import Document

from app.config import Settings
from app.rag.retrieve import _search, rerank_docs
import app.rag.retrieve as retrieve_mod


def _doc(text: str, section: str = "Technical Skills") -> Document:
    return Document(page_content=text, metadata={"source": "resume.md", "section": section})


class _Store:
    def __init__(self, docs):
        self.docs = docs
        self.calls = []

    def similarity_search(self, query, k=4):
        self.calls.append((query, k))
        return list(self.docs[:k])


def test_rerank_sorts_by_cross_encoder_score_and_keeps_k():
    docs = [
        _doc("unrelated hobbies"),
        _doc("Python and SQL skills"),
        _doc("college education"),
    ]
    ranked = rerank_docs("python skills", docs, k=2)
    assert [doc.page_content for doc in ranked] == [
        "Python and SQL skills",
        "unrelated hobbies",
    ]


def test_search_fetches_more_than_k_then_reranks(monkeypatch):
    settings = Settings(
        openai_api_key="test-not-a-real-key",
        retrieval_k=2,
        retrieval_fetch_k=4,
        database_url=None,
    )
    store = _Store(
        [
            _doc("college education", "Education"),
            _doc("Python and SQL skills"),
            _doc("Infosys work", "Work Experience"),
            _doc("side project", "Personal Projects"),
        ]
    )
    monkeypatch.setattr(retrieve_mod, "load_vectorstore", lambda settings: store)
    monkeypatch.setattr(retrieve_mod, "_use_postgres", lambda settings: False)

    results = _search("python skills", settings)
    assert store.calls == [("python skills", 4)]
    assert [doc.page_content for doc in results] == [
        "Python and SQL skills",
        "college education",
    ]


def test_postgres_hybrid_search_merges_then_reranks(monkeypatch):
    settings = Settings(
        openai_api_key="test-not-a-real-key",
        retrieval_k=2,
        retrieval_fetch_k=3,
        database_url="postgresql+psycopg://example",
    )
    store = _Store(
        [
            _doc("college education", "Education"),
            _doc("Infosys work", "Work Experience"),
            _doc("side project", "Personal Projects"),
        ]
    )
    keyword_docs = [_doc("Python and SQL skills")]
    monkeypatch.setattr(retrieve_mod, "load_vectorstore", lambda settings: store)
    monkeypatch.setattr(retrieve_mod, "_use_postgres", lambda settings: True)
    monkeypatch.setattr(retrieve_mod, "keyword_search", lambda settings, query, k: keyword_docs)

    results = _search("python skills", settings)
    assert store.calls == [("python skills", 3)]
    assert results[0].page_content == "Python and SQL skills"
    assert len(results) == 2

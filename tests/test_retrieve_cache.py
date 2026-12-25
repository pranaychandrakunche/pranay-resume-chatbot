"""In-memory retrieval cache. The vector search is mocked."""

from langchain_core.documents import Document

from app.rag.retrieve import clear_retrieval_cache, retrieve_docs
import app.rag.retrieve as retrieve_mod


def _doc(text: str) -> Document:
    return Document(page_content=text, metadata={"source": "resume.md", "section": "Technical Skills"})


def test_same_question_hits_the_search_once(monkeypatch):
    clear_retrieval_cache()
    calls = {"n": 0}

    def fake_search(query, settings):
        calls["n"] += 1
        return [_doc(f"chunk for {query}")]

    monkeypatch.setattr(retrieve_mod, "_search", fake_search)
    first = retrieve_docs("  What   Are Your SKILLS? ")
    second = retrieve_docs("what are your skills?")
    assert calls["n"] == 1
    assert first[0].page_content == second[0].page_content
    assert first[0] is not second[0]


def test_different_questions_are_not_shared(monkeypatch):
    clear_retrieval_cache()
    calls = {"n": 0}

    def fake_search(query, settings):
        calls["n"] += 1
        return [_doc(query)]

    monkeypatch.setattr(retrieve_mod, "_search", fake_search)
    retrieve_docs("college")
    retrieve_docs("projects")
    assert calls["n"] == 2


def test_cache_drops_the_oldest_question(monkeypatch):
    clear_retrieval_cache()
    monkeypatch.setattr(retrieve_mod, "CACHE_MAXSIZE", 2)
    calls = {"n": 0}

    def fake_search(query, settings):
        calls["n"] += 1
        return [_doc(query)]

    monkeypatch.setattr(retrieve_mod, "_search", fake_search)
    retrieve_docs("one")
    retrieve_docs("two")
    retrieve_docs("three")
    retrieve_docs("one")
    assert calls["n"] == 4
    clear_retrieval_cache()

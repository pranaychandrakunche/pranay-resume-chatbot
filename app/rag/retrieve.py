"""Hybrid retrieve: HNSW/vector search + keyword search, RRF merge, then cross-encoder rerank.

Retrieved chunks are cached in this process by the normalized question.
The LLM answer is not cached, so chat history still reaches the model.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

from langchain_core.documents import Document

from app.config import Settings, get_settings
from app.rag.ingest import load_vectorstore, _use_postgres
from app.rag.postgres_store import keyword_search

logger = logging.getLogger(__name__)

# Same-process only. Restarts drop the cache. About 128 distinct questions.
CACHE_MAXSIZE = 128
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_cache: OrderedDict[str, list[Document]] = OrderedDict()
_cache_lock = threading.Lock()
_cross_encoder = None
_cross_encoder_lock = threading.Lock()


def normalize_query(query: str) -> str:
    return " ".join(query.casefold().split())


def clear_retrieval_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _copy_docs(docs: list[Document]) -> list[Document]:
    return [
        Document(page_content=doc.page_content, metadata=dict(doc.metadata or {}))
        for doc in docs
    ]


def _rrf(ranked_lists: list[list[Document]], rrf_k: int = 60) -> list[Document]:
    scores: dict[str, float] = {}
    chosen: dict[str, Document] = {}
    for docs in ranked_lists:
        for rank, doc in enumerate(docs, start=1):
            key = doc.page_content[:240]
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            chosen[key] = doc
    return [chosen[key] for key, _ in sorted(scores.items(), key=lambda item: -item[1])]


def get_cross_encoder():
    """Load the local MiniLM cross-encoder once and reuse it."""
    global _cross_encoder
    if _cross_encoder is not None:
        return _cross_encoder
    with _cross_encoder_lock:
        if _cross_encoder is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder %s", CROSS_ENCODER_MODEL)
            _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        return _cross_encoder


def rerank_docs(query: str, docs: list[Document], k: int) -> list[Document]:
    """Score (question, chunk) pairs and keep the top k by descending score."""
    if not docs:
        return []
    model = get_cross_encoder()
    pairs = [(query, doc.page_content or "") for doc in docs]
    raw_scores = model.predict(pairs)
    scored = sorted(
        zip(docs, raw_scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [doc for doc, _score in scored[: max(k, 0)]]


def _search(query: str, settings: Settings) -> list[Document]:
    store = load_vectorstore(settings)
    fetch_k = max(settings.retrieval_k, settings.retrieval_fetch_k)
    vector_docs = store.similarity_search(query, k=fetch_k)

    keyword_docs: list[Document] = []
    if _use_postgres(settings):
        keyword_docs = keyword_search(settings, query, k=fetch_k)

    if keyword_docs:
        candidates = _rrf([vector_docs, keyword_docs])[:fetch_k]
    else:
        candidates = vector_docs[:fetch_k]
    return rerank_docs(query, candidates, settings.retrieval_k)


def retrieve_docs(query: str, settings: Settings | None = None) -> list[Document]:
    """Return resume chunks for this question, reusing a recent result when we can."""
    settings = settings or get_settings()
    key = normalize_query(query)
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            logger.info("Retrieval cache hit")
            return _copy_docs(cached)

    logger.info("Retrieval cache miss")
    docs = _search(query, settings)
    stored = _copy_docs(docs)
    with _cache_lock:
        _cache[key] = stored
        _cache.move_to_end(key)
        while len(_cache) > CACHE_MAXSIZE:
            _cache.popitem(last=False)
    return _copy_docs(stored)

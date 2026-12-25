"""Load resume text and store chunks in Azure AI Search (or FAISS locally)."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings
from app.rag.postgres_store import attach_metadata, load_pg_store, postgres_ready, upsert_pg_store

logger = logging.getLogger(__name__)


def _load_documents(settings: Settings):
    docs = []
    md_path = Path(settings.resume_md_path)
    pdf_path = Path(settings.resume_pdf_path)

    if md_path.exists():
        loaded = TextLoader(str(md_path), encoding="utf-8").load()
        for d in loaded:
            d.metadata["source"] = "resume.md"
        docs.extend(loaded)
        logger.info("Loaded markdown resume: %s", md_path)
    elif pdf_path.exists():
        loaded = PyPDFLoader(str(pdf_path)).load()
        for d in loaded:
            d.metadata["source"] = "resume.pdf"
        docs.extend(loaded)
        logger.info("Loaded PDF resume: %s", pdf_path)
    else:
        raise FileNotFoundError(
            f"No resume found at {md_path} or {pdf_path}. Place resume.md or resume.pdf in data/."
        )

    return docs


def _embeddings(settings: Settings):
    if settings.azure_openai_endpoint and settings.azure_openai_api_key:
        return AzureOpenAIEmbeddings(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_deployment=settings.azure_openai_embedding_deployment,
        )
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )


def _use_postgres(settings: Settings) -> bool:
    return bool(settings.database_url)


def _use_azure_search(settings: Settings) -> bool:
    if _use_postgres(settings):
        return False
    return bool(settings.azure_search_endpoint and settings.azure_search_api_key)


def _split(settings: Settings):
    docs = _load_documents(settings)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    full_text = "\n\n".join(d.page_content for d in docs)
    chunks = attach_metadata(chunks, full_text)
    logger.info("Split resume into %d chunks", len(chunks))
    return chunks


def _azure_search_store(settings: Settings, embeddings):
    from langchain_community.vectorstores.azuresearch import AzureSearch

    return AzureSearch(
        azure_search_endpoint=settings.azure_search_endpoint,
        azure_search_key=settings.azure_search_api_key,
        index_name=settings.azure_search_index_name,
        embedding_function=embeddings.embed_query,
        search_type="similarity",
    )


def _delete_azure_index(settings: Settings) -> None:
    from azure.core.credentials import AzureKeyCredential
    from azure.core.exceptions import ResourceNotFoundError
    from azure.search.documents.indexes import SearchIndexClient

    client = SearchIndexClient(
        settings.azure_search_endpoint,
        AzureKeyCredential(settings.azure_search_api_key),
    )
    try:
        client.delete_index(settings.azure_search_index_name)
        logger.info("Deleted Azure Search index %s", settings.azure_search_index_name)
    except ResourceNotFoundError:
        logger.info("Azure Search index %s did not exist yet", settings.azure_search_index_name)


def azure_search_ready(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    if _use_postgres(settings):
        return postgres_ready(settings)
    if not _use_azure_search(settings):
        return (Path(settings.vectorstore_path) / "index.faiss").exists()
    try:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient

        client = SearchClient(
            settings.azure_search_endpoint,
            settings.azure_search_index_name,
            AzureKeyCredential(settings.azure_search_api_key),
        )
        return client.get_document_count() > 0
    except Exception:
        logger.exception("Azure Search health check failed")
        return False


def build_vectorstore(settings: Settings | None = None):
    """Ingest job only. Chat serving must call load_vectorstore, not this."""
    settings = settings or get_settings()
    chunks = _split(settings)
    embeddings = _embeddings(settings)

    if _use_postgres(settings):
        return upsert_pg_store(settings, embeddings, chunks)

    if _use_azure_search(settings):
        _delete_azure_index(settings)
        store = _azure_search_store(settings, embeddings)
        store.add_documents(chunks)
        logger.info("Saved %d chunks to Azure AI Search", len(chunks))
        return store

    store = FAISS.from_documents(chunks, embeddings)
    out = Path(settings.vectorstore_path)
    out.mkdir(parents=True, exist_ok=True)
    store.save_local(str(out))
    logger.info("Saved FAISS index to %s", out)
    return store


def load_vectorstore(settings: Settings | None = None):
    """Serving path: connect only. Never delete or rebuild the index."""
    settings = settings or get_settings()
    embeddings = _embeddings(settings)

    if _use_postgres(settings):
        return load_pg_store(settings, embeddings)

    if _use_azure_search(settings):
        return _azure_search_store(settings, embeddings)

    path = Path(settings.vectorstore_path)
    index_file = path / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError(
            "Vector store is empty. Run python -m scripts.ingest before chatting."
        )
    return FAISS.load_local(
        str(path),
        embeddings,
        allow_dangerous_deserialization=True,
    )

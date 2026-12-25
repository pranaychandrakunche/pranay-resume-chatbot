"""Health check."""

from fastapi import APIRouter

from app.config import get_settings
from app.rag.ingest import _use_azure_search, _use_postgres, azure_search_ready

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    settings = get_settings()
    if _use_postgres(settings):
        backend = "pgvector"
    elif _use_azure_search(settings):
        backend = "azure_search"
    else:
        backend = "faiss"
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
        "candidate": settings.candidate_full_name,
        "search_backend": backend,
        "vectorstore_ready": azure_search_ready(settings),
    }

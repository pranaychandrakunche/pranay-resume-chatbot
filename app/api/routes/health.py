"""Health check."""

from fastapi import APIRouter

from app.config import get_settings
from app.rag.ingest import azure_search_ready

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    settings = get_settings()
    using_search = bool(settings.azure_search_endpoint and settings.azure_search_api_key)
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
        "candidate": settings.candidate_full_name,
        "search_backend": "azure_search" if using_search else "faiss",
        "vectorstore_ready": azure_search_ready(settings),
    }

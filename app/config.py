"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "pranay-resume-chatbot"
    app_env: str = "local"
    debug: bool = True

    openai_api_key: str
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = "gpt-4.1-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"

    azure_search_endpoint: str | None = None
    azure_search_api_key: str | None = None
    azure_search_index_name: str = "resume-chunks"

    # Postgres + pgvector (preferred when set). Example:
    # postgresql+psycopg://pranay:pranay@127.0.0.1:5432/resume
    database_url: str | None = None
    pg_collection_prefix: str = "resume_chunks"

    # Profile
    candidate_name: str = "Pranay"
    candidate_full_name: str = "Kunche Pranay Chandra"

    # RAG paths
    resume_md_path: str = str(ROOT_DIR / "data" / "resume.md")
    resume_pdf_path: str = str(ROOT_DIR / "data" / "resume.pdf")
    vectorstore_path: str = str(ROOT_DIR / "data" / "vectorstore")

    # Retrieval
    retrieval_k: int = 4
    retrieval_fetch_k: int = 10
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Chat rate limit: max questions per IP in the window (both /chat and /chat/stream)
    chat_rate_limit: int = 20
    chat_rate_window_seconds: int = 600

    # Prompt file: prompts/<version>/system.txt
    prompt_version: str = "v1"

    # LangSmith. Tracing stays off unless LANGSMITH_API_KEY is set.
    # LANGSMITH_TRACING is a string so an empty value in .env does not crash startup.
    langsmith_tracing: str | None = None
    langsmith_api_key: str | None = None
    langsmith_project: str | None = None

    # CORS — comma-separated origins; "*" allowed for local
    cors_origins: str = "*"

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

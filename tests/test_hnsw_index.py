"""HNSW index SQL is issued on ingest. Postgres is faked."""

from app.rag.postgres_store import HNSW_INDEX_NAME, ensure_hnsw_index, upsert_pg_store


class _Settings:
    database_url = "postgresql+psycopg://pranay:pranay@127.0.0.1:5432/resume"
    app_env = "local"
    pg_collection_prefix = "resume_chunks"


def test_ensure_hnsw_index_drops_recreates_cosine_index(monkeypatch):
    statements: list[str] = []

    class Cursor:
        def execute(self, sql, params=None):
            statements.append(str(sql))
            self._sql = str(sql)

        def fetchone(self):
            sql = getattr(self, "_sql", "")
            if "to_regclass" in sql:
                return ("langchain_pg_embedding",)
            if "vector_dims" in sql:
                return (1536,)
            if "format_type" in sql:
                return ("vector",)
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Connection:
        def cursor(self):
            return Cursor()

        def commit(self):
            statements.append("COMMIT")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("psycopg.connect", lambda dsn: Connection())
    ensure_hnsw_index(_Settings())

    joined = "\n".join(statements)
    assert f"DROP INDEX IF EXISTS" in joined
    assert HNSW_INDEX_NAME in joined
    assert "ALTER COLUMN embedding TYPE vector(1536)" in joined
    assert "USING hnsw (embedding vector_cosine_ops)" in joined
    assert "COMMIT" in statements


def test_upsert_pg_store_creates_hnsw_after_chunks(monkeypatch):
    created = {"n": 0}

    class Store:
        def add_documents(self, chunks, ids=None):
            return ids

    monkeypatch.setattr("app.rag.postgres_store._pg_store", lambda settings, embeddings: Store())
    monkeypatch.setattr("app.rag.postgres_store.delete_by_source", lambda settings, source: None)
    monkeypatch.setattr(
        "app.rag.postgres_store.ensure_hnsw_index",
        lambda settings: created.__setitem__("n", created["n"] + 1),
    )

    from langchain_core.documents import Document

    upsert_pg_store(
        _Settings(),
        embeddings=object(),
        chunks=[Document(page_content="Python", metadata={"source": "resume.md", "section": "Skills"})],
    )
    assert created["n"] == 1

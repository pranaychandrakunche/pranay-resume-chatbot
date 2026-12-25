"""Postgres + pgvector backend. Serving only connects; ingest upserts."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from hashlib import sha256

from langchain_core.documents import Document

from app.config import Settings

logger = logging.getLogger(__name__)


def collection_name(settings: Settings) -> str:
    env = (settings.app_env or "local").lower().replace("-", "_")
    return f"{settings.pg_collection_prefix}_{env}"


def _psycopg_dsn(settings: Settings) -> str:
    return settings.database_url.replace("postgresql+psycopg://", "postgresql://", 1)


HNSW_INDEX_NAME = "langchain_pg_embedding_hnsw_cosine"


def _pg_store(settings: Settings, embeddings):
    from langchain_postgres import PGVector
    from langchain_postgres.vectorstores import DistanceStrategy

    # Default is already COSINE; set it so similarity_search uses <=> and can hit the HNSW index.
    return PGVector(
        embeddings=embeddings,
        collection_name=collection_name(settings),
        connection=settings.database_url,
        use_jsonb=True,
        distance_strategy=DistanceStrategy.COSINE,
    )


def chunk_id(doc: Document) -> str:
    raw = f"{doc.metadata.get('source')}|{doc.metadata.get('section')}|{doc.page_content}"
    return sha256(raw.encode("utf-8")).hexdigest()[:32]


def attach_metadata(chunks: list[Document], full_text: str) -> list[Document]:
    now = datetime.now(timezone.utc).isoformat()
    for chunk in chunks:
        chunk.metadata["section"] = _section_for(full_text, chunk.page_content)
        chunk.metadata["department"] = "public"
        chunk.metadata["visibility"] = "public"
        chunk.metadata["ingested_at"] = now
        if "source" not in chunk.metadata:
            chunk.metadata["source"] = "resume.md"
    return chunks


def _section_for(full_text: str, chunk: str) -> str:
    """Use the first heading inside the chunk. If it has none, use the heading above it."""
    for line in chunk.splitlines():
        if line.startswith("## "):
            return line[3:].strip()

    needle = chunk.strip()[:80]
    idx = full_text.find(needle) if needle else -1
    head = full_text[:idx] if idx >= 0 else full_text
    section = "General"
    for line in head.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
    return section


def postgres_ready(settings: Settings) -> bool:
    try:
        import psycopg

        with psycopg.connect(_psycopg_dsn(settings)) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM langchain_pg_embedding e
                    JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                    WHERE c.name = %s
                    """,
                    (collection_name(settings),),
                )
                row = cur.fetchone()
                return bool(row and row[0] > 0)
    except Exception:
        logger.exception("Postgres health check failed")
        return False


def delete_by_source(settings: Settings, source: str) -> None:
    import psycopg
    from psycopg import errors

    try:
        with psycopg.connect(_psycopg_dsn(settings)) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM langchain_pg_embedding e
                    USING langchain_pg_collection c
                    WHERE e.collection_id = c.uuid
                      AND c.name = %s
                      AND e.cmetadata->>'source' = %s
                    """,
                    (collection_name(settings), source),
                )
            conn.commit()
        logger.info("Removed old Postgres chunks for source=%s", source)
    except errors.UndefinedTable:
        logger.info("Postgres embedding tables do not exist yet — first ingest")


def load_pg_store(settings: Settings, embeddings):
    return _pg_store(settings, embeddings)


def _embedding_dimension(cur) -> int | None:
    cur.execute(
        """
        SELECT vector_dims(embedding)
        FROM langchain_pg_embedding
        WHERE embedding IS NOT NULL
        LIMIT 1
        """
    )
    row = cur.fetchone()
    if not row or row[0] is None:
        return None
    return int(row[0])


def _embedding_column_type(cur) -> str | None:
    cur.execute(
        """
        SELECT format_type(a.atttypid, a.atttypmod)
        FROM pg_attribute a
        JOIN pg_class c ON a.attrelid = c.oid
        JOIN pg_namespace n ON c.relnamespace = n.oid
        WHERE c.relname = 'langchain_pg_embedding'
          AND a.attname = 'embedding'
          AND a.attnum > 0
          AND NOT a.attisdropped
          AND n.nspname = current_schema()
        """
    )
    row = cur.fetchone()
    return str(row[0]) if row and row[0] else None


def ensure_hnsw_index(settings: Settings) -> None:
    """Create a cosine HNSW index on langchain_pg_embedding. Ingest write path only."""
    import psycopg
    from psycopg import errors, sql

    try:
        with psycopg.connect(_psycopg_dsn(settings)) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('langchain_pg_embedding')")
                table = cur.fetchone()
                if not table or table[0] is None:
                    logger.info("Postgres embedding table is missing; skip HNSW index")
                    return

                dim = _embedding_dimension(cur)
                if dim is None:
                    logger.info("No stored embeddings yet; skip HNSW index")
                    return

                # Drop first so a re-run can change opclass or column type.
                cur.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(HNSW_INDEX_NAME)))

                column_type = _embedding_column_type(cur) or ""
                expected = f"vector({dim})"
                if column_type.replace(" ", "") != expected:
                    # pgvector HNSW needs a typed vector column. langchain-postgres
                    # leaves the column dimensionless unless embedding_length is set.
                    dim_int = int(dim)
                    cur.execute(
                        "ALTER TABLE langchain_pg_embedding "
                        f"ALTER COLUMN embedding TYPE vector({dim_int})"
                    )
                    logger.info("Set langchain_pg_embedding.embedding to %s", expected)

                cur.execute(
                    sql.SQL(
                        "CREATE INDEX {} ON langchain_pg_embedding "
                        "USING hnsw (embedding vector_cosine_ops)"
                    ).format(sql.Identifier(HNSW_INDEX_NAME))
                )
            conn.commit()
        logger.info("Created HNSW index %s with vector_cosine_ops", HNSW_INDEX_NAME)
    except errors.UndefinedTable:
        logger.info("Postgres embedding tables do not exist yet — skip HNSW index")
    except Exception:
        logger.exception("Failed to create HNSW index")
        raise


def upsert_pg_store(settings: Settings, embeddings, chunks: list[Document]):
    store = _pg_store(settings, embeddings)
    source = "resume.md"
    if chunks:
        source = str(chunks[0].metadata.get("source") or "resume.md")
    delete_by_source(settings, source)
    ids = [chunk_id(c) for c in chunks]
    store.add_documents(chunks, ids=ids)
    logger.info("Upserted %d chunks into Postgres collection %s", len(chunks), collection_name(settings))
    ensure_hnsw_index(settings)
    return store


def keyword_search(settings: Settings, query: str, k: int) -> list[Document]:
    import psycopg
    from psycopg import errors

    docs: list[Document] = []
    like = f"%{query.strip()}%"
    try:
        with psycopg.connect(_psycopg_dsn(settings)) as conn:
            with conn.cursor() as cur:
                try:
                    cur.execute(
                        """
                        SELECT e.document, e.cmetadata
                        FROM langchain_pg_embedding e
                        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                        WHERE c.name = %s
                          AND (
                            to_tsvector('english', coalesce(e.document, ''))
                            @@ plainto_tsquery('english', %s)
                            OR e.document ILIKE %s
                          )
                        LIMIT %s
                        """,
                        (collection_name(settings), query, like, k),
                    )
                except Exception:
                    conn.rollback()
                    cur.execute(
                        """
                        SELECT e.document, e.cmetadata
                        FROM langchain_pg_embedding e
                        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                        WHERE c.name = %s AND e.document ILIKE %s
                        LIMIT %s
                        """,
                        (collection_name(settings), like, k),
                    )
                for document, metadata in cur.fetchall():
                    docs.append(
                        Document(page_content=document or "", metadata=metadata or {})
                    )
    except errors.UndefinedTable:
        return []
    except Exception:
        logger.exception("Postgres keyword search failed")
        return []
    return docs

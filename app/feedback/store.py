"""Create chat_feedback if needed and insert one rating."""

from __future__ import annotations

import logging
from datetime import datetime

from psycopg.types.json import Json

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

CREATE_FEEDBACK_TABLE = """
CREATE TABLE IF NOT EXISTS chat_feedback (
    id BIGSERIAL PRIMARY KEY,
    rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
    routes JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""

# Existing databases already have chat_feedback without routes.
ADD_ROUTES_COLUMN = """
ALTER TABLE chat_feedback
ADD COLUMN IF NOT EXISTS routes JSONB NOT NULL DEFAULT '[]'::jsonb
"""

INSERT_FEEDBACK = """
INSERT INTO chat_feedback (rating, question, answer, sources, routes)
VALUES (%s, %s, %s, %s, %s)
RETURNING id, created_at
"""

CREATE_HISTORY_TABLE = """
CREATE TABLE IF NOT EXISTS chat_history (
    id BIGSERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    routes JSONB NOT NULL DEFAULT '[]'::jsonb,
    specialist_replies JSONB NOT NULL DEFAULT '{}'::jsonb,
    final_answer TEXT NOT NULL,
    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""

INSERT_HISTORY = """
INSERT INTO chat_history (question, routes, specialist_replies, final_answer, sources)
VALUES (%s, %s, %s, %s, %s)
RETURNING id, created_at
"""


def _psycopg_dsn(settings: Settings) -> str:
    return settings.database_url.replace("postgresql+psycopg://", "postgresql://", 1)


def save_feedback(
    *,
    rating: str,
    question: str,
    answer: str,
    sources: list[str],
    routes: list[str] | None = None,
    settings: Settings | None = None,
) -> dict:
    """Insert one row. Creates the table on first use. Raises RuntimeError if no database."""
    settings = settings or get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set")

    import psycopg

    with psycopg.connect(_psycopg_dsn(settings)) as conn:
        with conn.cursor() as cur:
            cur.execute(CREATE_FEEDBACK_TABLE)
            cur.execute(ADD_ROUTES_COLUMN)
            cur.execute(
                INSERT_FEEDBACK,
                (
                    rating,
                    question,
                    answer,
                    Json(list(sources)),
                    Json(list(routes or [])),
                ),
            )
            row = cur.fetchone()
        conn.commit()

    feedback_id, created_at = row
    if isinstance(created_at, datetime):
        created_at = created_at.isoformat()
    logger.info("Saved feedback id=%s rating=%s", feedback_id, rating)
    return {"id": feedback_id, "created_at": created_at}


def save_chat_history(
    *,
    question: str,
    routes: list[str] | None,
    specialist_replies: dict | None,
    final_answer: str,
    sources: list[str] | None,
    settings: Settings | None = None,
) -> dict | None:
    """Insert one completed chat turn. Skips when no database is configured."""
    settings = settings or get_settings()
    if not settings.database_url:
        return None

    import psycopg

    try:
        with psycopg.connect(_psycopg_dsn(settings)) as conn:
            with conn.cursor() as cur:
                cur.execute(CREATE_HISTORY_TABLE)
                cur.execute(
                    INSERT_HISTORY,
                    (
                        question,
                        Json(list(routes or [])),
                        Json(dict(specialist_replies or {})),
                        final_answer,
                        Json(list(sources or [])),
                    ),
                )
                row = cur.fetchone()
            conn.commit()
    except Exception:
        logger.exception("Chat history save failed")
        return None

    history_id, created_at = row
    if isinstance(created_at, datetime):
        created_at = created_at.isoformat()
    logger.info("Saved chat history id=%s", history_id)
    return {"id": history_id, "created_at": created_at}


def list_chat_history(*, limit: int = 20, settings: Settings | None = None) -> list[dict]:
    """Return recent chat turns, newest first. Raises RuntimeError if no database."""
    settings = settings or get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set")

    capped = max(1, min(int(limit), 100))
    import psycopg

    with psycopg.connect(_psycopg_dsn(settings)) as conn:
        with conn.cursor() as cur:
            cur.execute(CREATE_HISTORY_TABLE)
            cur.execute(
                """
                SELECT id, question, routes, final_answer, sources, created_at
                FROM chat_history
                ORDER BY id DESC
                LIMIT %s
                """,
                (capped,),
            )
            rows = cur.fetchall()

    items = []
    for history_id, question, routes, final_answer, sources, created_at in rows:
        if isinstance(created_at, datetime):
            created_at = created_at.isoformat()
        items.append(
            {
                "id": history_id,
                "question": question,
                "routes": list(routes or []),
                "final_answer": final_answer,
                "sources": list(sources or []),
                "created_at": created_at,
            }
        )
    return items

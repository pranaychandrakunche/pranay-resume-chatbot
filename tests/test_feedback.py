"""Feedback API tests. Postgres is faked so CI does not need a database."""

from datetime import datetime, timezone

from app.api.routes.feedback import WELCOME_MESSAGE


def test_feedback_requires_database(api):
    response = api["client"].post(
        "/feedback",
        json={
            "rating": "up",
            "question": "Where did you go to college?",
            "answer": "I studied at CMR Institute of Technology.",
            "sources": ["resume.md / Education"],
        },
    )
    assert response.status_code == 503


def test_feedback_rejects_welcome_message(api, monkeypatch):
    called = {"n": 0}

    def explode(*args, **kwargs):
        called["n"] += 1
        raise AssertionError("welcome feedback must not touch the database")

    monkeypatch.setattr("psycopg.connect", explode)
    response = api["client"].post(
        "/feedback",
        json={
            "rating": "down",
            "question": "hi",
            "answer": WELCOME_MESSAGE,
            "sources": [],
        },
    )
    assert response.status_code == 400
    assert called["n"] == 0


def test_feedback_rejects_unknown_rating(api):
    response = api["client"].post(
        "/feedback",
        json={
            "rating": "maybe",
            "question": "Skills?",
            "answer": "Python and SQL.",
        },
    )
    assert response.status_code == 422


def test_feedback_inserts_rating_question_answer_and_sources(api, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://pranay:pranay@127.0.0.1:5432/resume",
    )

    class Cursor:
        def __init__(self):
            self.statements = []

        def execute(self, sql, params=None):
            self.statements.append((sql, params))

        def fetchone(self):
            return (3, datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    cursor = Cursor()

    class Connection:
        def cursor(self):
            return cursor

        def commit(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("psycopg.connect", lambda dsn: Connection())

    response = api["client"].post(
        "/feedback",
        json={
            "rating": "down",
            "question": "Where did you go to college?",
            "answer": "I studied at CMR Institute of Technology.",
            "sources": ["resume.md / Education"],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == 3
    assert body["rating"] == "down"
    assert body["created_at"].startswith("2026-12-17")

    created = [sql for sql, _params in cursor.statements if "CREATE TABLE" in sql]
    assert created and "chat_feedback" in created[0]
    altered = [sql for sql, _params in cursor.statements if "ADD COLUMN IF NOT EXISTS routes" in sql]
    assert altered

    inserts = [params for sql, params in cursor.statements if "INSERT INTO chat_feedback" in sql]
    rating, question, answer, sources, routes = inserts[0]
    assert rating == "down"
    assert question == "Where did you go to college?"
    assert "CMR Institute of Technology" in answer
    assert sources.obj == ["resume.md / Education"]
    assert routes.obj == []


def test_feedback_stores_the_orchestrator_route_list(api, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://pranay:pranay@127.0.0.1:5432/resume",
    )

    class Cursor:
        def __init__(self):
            self.statements = []

        def execute(self, sql, params=None):
            self.statements.append((sql, params))

        def fetchone(self):
            return (4, datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    cursor = Cursor()

    class Connection:
        def cursor(self):
            return cursor

        def commit(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("psycopg.connect", lambda dsn: Connection())

    response = api["client"].post(
        "/feedback",
        json={
            "rating": "up",
            "question": "Where did you study and which certifications do you have?",
            "answer": "I studied at CMR. I hold AI-102.",
            "sources": ["resume.md / Education", "resume.md / Certifications"],
            "routes": ["education", "certifications"],
        },
    )
    assert response.status_code == 200
    inserts = [params for sql, params in cursor.statements if "INSERT INTO chat_feedback" in sql]
    _rating, _question, _answer, _sources, routes = inserts[0]
    assert routes.obj == ["education", "certifications"]

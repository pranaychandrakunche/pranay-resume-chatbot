"""Every completed chat turn is stored. Postgres is faked."""

from datetime import datetime, timezone


def _fake_db(monkeypatch):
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
            return (7, datetime(2026, 12, 18, 13, 0, tzinfo=timezone.utc))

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
    return cursor


def test_chat_inserts_routes_and_specialist_replies(api, monkeypatch):
    cursor = _fake_db(monkeypatch)
    api["llm"].router_json = '{"routes":["education","certifications"]}'
    api["llm"].responses = [
        "I studied at CMR Institute of Technology. I hold Azure AI Engineer Associate (AI-102)."
    ]
    api["llm"].i = 0

    response = api["client"].post(
        "/chat",
        json={"message": "Where did you study and which certifications do you have?"},
    )
    assert response.status_code == 200

    created = [sql for sql, _params in cursor.statements if "CREATE TABLE" in sql]
    assert created and "chat_history" in created[0]
    inserts = [params for sql, params in cursor.statements if "INSERT INTO chat_history" in sql]
    question, routes, replies, final_answer, sources = inserts[0]
    assert "certifications" in question
    assert routes.obj == ["education", "certifications"]
    assert "CMR Institute of Technology" in replies.obj["education"]
    assert "AI-102" in replies.obj["certifications"]
    assert "CMR Institute of Technology" in final_answer
    assert "AI-102" in final_answer
    assert sources.obj == ["resume.md / Education", "resume.md / Certifications"]


def test_stream_inserts_a_history_row(api, monkeypatch):
    cursor = _fake_db(monkeypatch)
    api["llm"].router_json = '{"routes":["general"]}'
    api["llm"].responses = ["Hello — I can answer questions about my resume."]
    api["llm"].i = 0

    response = api["client"].post("/chat/stream", json={"message": "Hello"})
    assert response.status_code == 200
    assert "Hello" in response.text

    inserts = [params for sql, params in cursor.statements if "INSERT INTO chat_history" in sql]
    question, routes, replies, final_answer, _sources = inserts[0]
    assert question == "Hello"
    assert routes.obj == ["general"]
    assert "Hello" in replies.obj["general"]
    assert "Hello" in final_answer


def test_chat_history_lists_recent_rows(api, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://pranay:pranay@127.0.0.1:5432/resume",
    )
    created = datetime(2026, 12, 18, 13, 5, tzinfo=timezone.utc)

    class Cursor:
        def __init__(self):
            self.statements = []

        def execute(self, sql, params=None):
            self.statements.append((sql, params))

        def fetchall(self):
            return [
                (
                    2,
                    "tell me about his projects",
                    ["projects"],
                    "I built an AI-Powered Financial Assistant.",
                    ["resume.md / Personal Projects"],
                    created,
                )
            ]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    cursor = Cursor()

    class Connection:
        def cursor(self):
            return cursor

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("psycopg.connect", lambda dsn: Connection())

    response = api["client"].get("/chat/history")
    assert response.status_code == 200
    payload = response.json()
    assert payload[0]["question"] == "tell me about his projects"
    assert payload[0]["routes"] == ["projects"]
    assert payload[0]["final_answer"] == "I built an AI-Powered Financial Assistant."
    assert payload[0]["sources"] == ["resume.md / Personal Projects"]
    assert payload[0]["created_at"] == created.isoformat()
    selects = [params for sql, params in cursor.statements if "SELECT" in sql]
    assert selects[0] == (20,)


def test_chat_history_requires_database(api):
    response = api["client"].get("/chat/history?limit=5")
    assert response.status_code == 503

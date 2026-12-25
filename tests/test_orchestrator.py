"""Orchestrator helpers. No model and no database."""

from langchain_core.documents import Document

from app.agent.orchestrator import docs_for_routes, format_retrieved_context, parse_routes, sources_from_docs
from app.agent.sections import load_resume_text, split_resume_sections


def test_parse_routes_accepts_one_or_more_specialists():
    assert parse_routes('{"routes":["education"]}') == ["education"]
    assert parse_routes('{"routes":["certifications","education"]}') == [
        "education",
        "certifications",
    ]


def test_parse_routes_falls_back_on_invalid_json_or_unknown_route():
    assert parse_routes("not-json") == ["general"]
    assert parse_routes('{"routes":["salary"]}') == ["general"]
    assert parse_routes('{"routes":[]}') == ["general"]


def test_resume_headings_map_to_specialist_routes():
    sections = split_resume_sections(load_resume_text())
    assert set(sections) == {
        "skills",
        "work",
        "projects",
        "education",
        "certifications",
        "accomplishments",
    }
    assert "Python" in sections["skills"]
    assert "Infosys" in sections["work"]
    assert "Text-to-SQL" in sections["projects"]
    assert "CMR Institute of Technology" in sections["education"]
    assert "AI-102" in sections["certifications"]
    assert "Kabaddi" in sections["accomplishments"]
    assert "Professional Summary" not in sections["skills"]
    whole = load_resume_text()
    assert "## Professional Summary" in whole


def test_retrieved_chunks_become_context_and_sources():
    docs = [
        Document(
            page_content="## Education\nCMR Institute of Technology",
            metadata={"source": "resume.md", "section": "Education"},
        ),
        Document(
            page_content="## Certifications\nAI-102",
            metadata={"source": "resume.md", "section": "Certifications"},
        ),
    ]
    context = format_retrieved_context(docs)
    assert "## Education" in context
    assert "AI-102" in context
    assert sources_from_docs(docs) == [
        "resume.md / Education",
        "resume.md / Certifications",
    ]
    kept = docs_for_routes(docs, ["education"])
    assert [doc.metadata["section"] for doc in kept] == ["Education"]

"""Slice data/resume.md by markdown ## headings for specialist prompts."""

from __future__ import annotations

import re
from pathlib import Path

from app.config import Settings, get_settings

# Real headings in data/resume.md mapped to orchestrator route names.
# Professional Summary stays in the whole-file text for the general agent only.
HEADING_TO_ROUTE: dict[str, str] = {
    "technical skills": "skills",
    "work experience": "work",
    "personal projects": "projects",
    "certifications": "certifications",
    "education": "education",
    "accomplishments": "accomplishments",
}

ROUTE_SOURCE_LABELS: dict[str, str] = {
    "skills": "resume.md / Technical Skills",
    "work": "resume.md / Work Experience",
    "projects": "resume.md / Personal Projects",
    "education": "resume.md / Education",
    "certifications": "resume.md / Certifications",
    "accomplishments": "resume.md / Accomplishments",
}

_HEADING = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def resume_path(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return Path(settings.resume_md_path)


def load_resume_text(settings: Settings | None = None) -> str:
    path = resume_path(settings)
    if not path.is_file():
        raise FileNotFoundError(f"Resume markdown not found at {path}")
    return path.read_text(encoding="utf-8")


def split_resume_sections(markdown: str) -> dict[str, str]:
    """Return route -> section text, including the ## heading line."""
    matches = list(_HEADING.finditer(markdown))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        title = match.group(1).strip().lower()
        route = HEADING_TO_ROUTE.get(title)
        if not route:
            continue
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        sections[route] = markdown[start:end].strip()
    return sections


def section_text(route: str, settings: Settings | None = None) -> str:
    sections = split_resume_sections(load_resume_text(settings))
    return sections.get(route) or f"## {route}\nThis section is not on the resume."

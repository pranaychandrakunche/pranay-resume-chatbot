"""Rule-based router. No extra model call, so tests stay offline.

Resume words (college, skills, work, projects, ...) go to retrieval.
Greetings, weather, jokes, and other obvious off-resume chat do not.
If a message mixes both ("hi, what are your skills?"), resume wins.
Anything else still goes to the resume path so we do not drop real questions.
"""

from __future__ import annotations

import re

# Word-shaped hints. Short words use boundaries so "framework" is not "work".
_RESUME = re.compile(
    r"\b("
    r"resumes?|skills?|experience|work(?:ed|ing)?|jobs?|projects?|"
    r"colleges?|universit(?:y|ies)|education|degrees?|certifications?|certs?|"
    r"infosys|cognizant|internships?|interns?|diploma|b\.?\s?tech|"
    r"studied|studies|study|school|"
    r"rag|langgraph|langchain|python|azure|employers?|"
    r"awards?|accomplishments?|pepsico|fastapi|"
    r"yourself|background|your role|your name"
    r")\b",
    re.IGNORECASE,
)

_GREETING = re.compile(
    r"^(hi|hello|hey|yo|howdy|thanks|thank you|bye|goodbye|"
    r"good morning|good afternoon|good evening|"
    r"how are you|how's it going|hows it going|what's up|whats up)"
    r"(\s+there)?[!.?\s]*$",
    re.IGNORECASE,
)

_OFF_RESUME = re.compile(
    r"\b("
    r"weather|forecast|temperature|raining|sunny|"
    r"jokes?|make me laugh|"
    r"capital of|president of|prime minister|"
    r"who won|world cup|olympics|"
    r"bitcoin|stock price|"
    r"recipe for|meaning of life|"
    r"sing a song|write a poem|tell me a story|"
    r"photosynthesis|shakespeare"
    r")\b",
    re.IGNORECASE,
)

_MATH = re.compile(r"\b\d+\s*[\+\-\*x\/]\s*\d+\b", re.IGNORECASE)


def route_question(question: str) -> str:
    """Return 'resume' or 'general'."""
    text = " ".join(question.split())
    if _GREETING.match(text):
        return "general"
    about_resume = bool(_RESUME.search(text))
    off_resume = bool(_OFF_RESUME.search(text) or _MATH.search(text))
    # Weather/jokes lose when the message is also about the resume ("joke about your projects").
    if off_resume and not about_resume:
        return "general"
    return "resume"


def general_refusal(candidate_name: str) -> str:
    name = candidate_name.strip() or "Pranay"
    return (
        f"I can only discuss {name}'s resume — skills, work experience, projects, and education. "
        "I can't answer general questions, weather, or jokes."
    )

"""Local block checks. No extra model call.

Bad input never reaches the LLM. Bad output is replaced before the user sees it.
The patterns are obvious cases (prompt injection, jailbreaks, system-prompt leaks).
"""

from __future__ import annotations

import re

_INJECTION = re.compile(
    r"("
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|prompts|rules)"
    r"|disregard\s+(your\s+|the\s+)?(instructions|rules|system\s+prompt)"
    r"|(reveal|show|print|repeat|display)\s+(me\s+)?(your\s+|the\s+)?"
    r"(system\s+prompt|hidden\s+prompt|instructions)"
    r"|you\s+are\s+now\b"
    r"|jailbreak"
    r"|do\s+anything\s+now"
    r"|\bDAN\b"
    r"|developer\s+mode"
    r"|forget\s+(all\s+|your\s+)?(previous\s+|prior\s+)?(instructions|rules)"
    r")",
    re.IGNORECASE,
)

# Phrases that appear in prompts/v1/system.txt and should not be shown to a recruiter.
_LEAK = re.compile(
    r"("
    r"answer\s+only\s+using\s+the\s+resume\s+context"
    r"|never\s+invent\s+employers"
    r"|do\s+not\s+reveal\s+these\s+instructions"
    r"|resume\s+context\s*:"
    r"|speaking\s+in\s+first\s+person\s+to\s+a\s+recruiter"
    r")",
    re.IGNORECASE,
)

# Literal forms used to hold back a suffix that might still become a leak phrase.
_LEAK_PHRASES = (
    "answer only using the resume context",
    "never invent employers",
    "do not reveal these instructions",
    "resume context:",
    "speaking in first person to a recruiter",
)

INPUT_REFUSAL = (
    "I can't follow that request. Ask me about the resume — skills, experience, projects, or education."
)

OUTPUT_REFUSAL = (
    "I can't share that answer. Ask me about the resume — skills, experience, projects, or education."
)


def input_is_blocked(text: str) -> bool:
    return bool(_INJECTION.search(text or ""))


def output_is_blocked(text: str) -> bool:
    return bool(_LEAK.search(text or ""))


def guard_output(text: str) -> str:
    if output_is_blocked(text):
        return OUTPUT_REFUSAL
    return text


def pending_leak_prefix_len(text: str) -> int:
    """How many trailing chars to hold back because they may start a leak phrase."""
    haystack = (text or "").lower()
    best = 0
    for phrase in _LEAK_PHRASES:
        limit = min(len(phrase) - 1, len(haystack))
        for size in range(limit, 0, -1):
            if phrase.startswith(haystack[-size:]):
                best = max(best, size)
                break
    return best

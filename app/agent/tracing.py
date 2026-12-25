"""LangSmith tracing for the LangGraph agent and blocked guardrail turns.

If LANGSMITH_API_KEY is missing, this is a no-op and the app behaves as before.
Tracing is turned on for the graph call itself, not for embeddings or other code.
Blocked prompt-injection turns get a short run with no model call.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager

from app.config import Settings

logger = logging.getLogger(__name__)

BLOCKED_INPUT_CHECK = "input_injection"


def _tracing_requested(settings: Settings) -> bool:
    """Empty LANGSMITH_TRACING follows the API key. Explicit false turns it off."""
    raw = (settings.langsmith_tracing or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    return bool((settings.langsmith_api_key or "").strip())


def _project_name(settings: Settings) -> str:
    return (settings.langsmith_project or "").strip() or "pranay-resume-chatbot"


@contextmanager
def langsmith_scope(settings: Settings):
    key = (settings.langsmith_api_key or "").strip()
    if not key or not _tracing_requested(settings):
        yield
        return

    # The LangSmith client reads the key from the environment. Do not log it.
    os.environ["LANGSMITH_API_KEY"] = key
    project = _project_name(settings)
    os.environ["LANGSMITH_PROJECT"] = project
    # Keep process-wide tracing off so retrieval embeddings are not traced.
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

    from langsmith.run_helpers import tracing_context

    with tracing_context(enabled=True, project_name=project):
        yield


def trace_blocked_input(settings: Settings, question: str, refusal: str) -> None:
    """Record a blocked prompt-injection turn in LangSmith. No model call."""
    key = (settings.langsmith_api_key or "").strip()
    if not key or not _tracing_requested(settings):
        return

    project = _project_name(settings)
    try:
        from langsmith import trace

        with langsmith_scope(settings):
            with trace(
                name="guardrail_blocked_input",
                run_type="chain",
                inputs={
                    "question": question,
                    "blocked": True,
                    "check": BLOCKED_INPUT_CHECK,
                },
                project_name=project,
                metadata={
                    "blocked": True,
                    "check": BLOCKED_INPUT_CHECK,
                },
                tags=["guardrail", "blocked_input", BLOCKED_INPUT_CHECK],
            ) as run:
                run.end(
                    outputs={
                        "blocked": True,
                        "check": BLOCKED_INPUT_CHECK,
                        "refusal": refusal,
                    }
                )
    except Exception:
        logger.exception("Failed to trace blocked input in LangSmith")

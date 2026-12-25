"""LangGraph agents for resume chat.

POST /chat uses the orchestrator graph.
POST /chat/stream uses the same router and retrieval, then streams answer tokens.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from app.agent.guardrails import (
    INPUT_REFUSAL,
    OUTPUT_REFUSAL,
    guard_output,
    input_is_blocked,
    output_is_blocked,
    pending_leak_prefix_len,
)
from app.agent.orchestrator import (
    build_orchestrator,
    extra_system_for_routes,
    format_retrieved_context,
    retrieve_for_question,
    route_with_llm,
    sources_from_docs,
    stream_answer_with_context,
)
from app.agent.tracing import langsmith_scope, trace_blocked_input
from app.config import Settings, get_settings


def _message_text(message) -> str:
    content = message.content if hasattr(message, "content") else message
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return "" if content is None else str(content)


def _make_llm(settings: Settings):
    if settings.azure_openai_endpoint and settings.azure_openai_api_key:
        return AzureChatOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_deployment=settings.azure_openai_chat_deployment,
            temperature=0.2,
            streaming=True,
        )
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0.2,
        streaming=True,
    )


def _to_messages(message: str, history: list[dict[str, str]] | None) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for turn in history or []:
        role = turn.get("role", "")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=message))
    return messages


def build_graph(settings: Settings | None = None):
    """Compiled orchestrator used by POST /chat and POST /chat/stream."""
    settings = settings or get_settings()
    llm = _make_llm(settings)
    return build_orchestrator(llm, settings)


_graph = None


def reset_graph() -> None:
    """Drop the cached graph so the next call rebuilds it (used by tests)."""
    global _graph
    _graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def _blank_orchestrator_state(message: str, history: list[dict[str, str]] | None) -> dict:
    return {
        "messages": _to_messages(message, history),
        "routes": [],
        "specialist_replies": {},
        "sources": [],
    }


def run_chat(
    message: str, history: list[dict[str, str]] | None = None
) -> tuple[str, list[str], list[str], dict[str, str]]:
    """Run one chat turn through the orchestrator. history items: {role, content}."""
    settings = get_settings()
    if input_is_blocked(message):
        trace_blocked_input(settings, message, INPUT_REFUSAL)
        return INPUT_REFUSAL, [], [], {}

    graph = get_graph()
    with langsmith_scope(settings):
        result = graph.invoke(_blank_orchestrator_state(message, history))
    reply = guard_output(_message_text(result["messages"][-1]))
    sources = list(result.get("sources") or [])
    routes = list(result.get("routes") or [])
    specialist_replies = dict(result.get("specialist_replies") or {})
    if routes == ["general"] and not specialist_replies:
        specialist_replies = {"general": reply}
    return reply, sources, routes, specialist_replies


def stream_chat(
    message: str,
    history: list[dict[str, str]] | None = None,
    record: dict | None = None,
):
    """Yield sources, then answer tokens, then done.

    Router JSON is never sent. Answer tokens are checked as they join together.
    A leaked system prompt stops the stream and replaces the visible answer.
    """
    settings = get_settings()
    if input_is_blocked(message):
        trace_blocked_input(settings, message, INPUT_REFUSAL)
        if record is not None:
            record.update(
                {
                    "routes": [],
                    "specialist_replies": {},
                    "sources": [],
                    "answer": INPUT_REFUSAL,
                }
            )
        yield {"event": "sources", "sources": [], "routes": []}
        yield {"event": "token", "token": INPUT_REFUSAL}
        yield {"event": "done"}
        return

    llm = _make_llm(settings)
    messages = _to_messages(message, history)
    sources: list[str] = []
    routes: list[str] = []
    specialist_replies: dict[str, str] = {}
    answer = ""

    with langsmith_scope(settings):
        routes = route_with_llm(llm, message)
        docs = retrieve_for_question(message, settings)
        sources = sources_from_docs(docs)
        context = format_retrieved_context(docs)
        extra = extra_system_for_routes(routes)
        yield {"event": "sources", "sources": sources, "routes": routes}

        assembled = ""
        emitted = 0
        leaked = False
        for piece in stream_answer_with_context(
            llm, settings, messages, context, extra_system=extra
        ):
            assembled += piece
            if output_is_blocked(assembled):
                leaked = True
                break
            safe_upto = len(assembled) - pending_leak_prefix_len(assembled)
            if safe_upto > emitted:
                yield {"event": "token", "token": assembled[emitted:safe_upto]}
                emitted = safe_upto

        if leaked:
            answer = OUTPUT_REFUSAL
            yield {"event": "replace", "token": OUTPUT_REFUSAL}
        else:
            if output_is_blocked(assembled):
                answer = OUTPUT_REFUSAL
                yield {"event": "replace", "token": OUTPUT_REFUSAL}
            else:
                if len(assembled) > emitted:
                    yield {"event": "token", "token": assembled[emitted:]}
                answer = assembled

        if routes == ["general"]:
            specialist_replies = {"general": answer}
        else:
            specialist_replies = {route: answer for route in routes}

    if record is not None:
        record.update(
            {
                "routes": routes,
                "specialist_replies": specialist_replies,
                "sources": sources,
                "answer": answer,
            }
        )
    yield {"event": "done"}

"""LLM router plus hybrid retrieval for POST /chat and POST /chat/stream.

One model call chooses routes. Specialists and the general route both
answer from retrieve_docs chunks: vector search, optional keyword search,
RRF merge, then cross-encoder rerank. Resume.md section slices are not
used as answer context.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.agent.prompts import load_system_prompt
from app.agent.sections import HEADING_TO_ROUTE
from app.config import Settings
from app.rag.retrieve import retrieve_docs

logger = logging.getLogger(__name__)

ALLOWED_ROUTES = frozenset(
    {
        "skills",
        "work",
        "projects",
        "education",
        "certifications",
        "accomplishments",
        "general",
    }
)
SPECIALIST_ORDER = (
    "skills",
    "work",
    "projects",
    "education",
    "certifications",
    "accomplishments",
)

ROUTER_PROMPT = """You route recruiter questions about one resume.
Return JSON only, with no markdown fences and no extra text.
Allowed route names: skills, work, projects, education, certifications, accomplishments, general.

Use one or more specialist routes when the question needs resume retrieval from those sections:
- skills: technical skills, languages, tools, platforms
- work: jobs, employers, internships, work experience
- projects: personal projects
- education: college, diploma, degrees, schooling
- certifications: certificates and certifications
- accomplishments: awards, accomplishments, volunteering recognition

A question may map to more than one specialist.
Use general for greetings, small talk, unrelated questions, or factual questions that need the whole profile rather than specific sections. Answers still come from retrieved resume chunks.

Example: {{"routes":["education","certifications"]}}

Question:
{question}
"""

GENERAL_EXTRA = """Greetings and small talk: reply with a short hello and offer to answer questions about the resume.
Do not answer unrelated facts such as weather, news, jokes, sports, or general knowledge.
If the recruiter asks a factual question about the candidate, answer from the retrieved resume chunks in first person.
Do not refuse a factual resume question just because it spans more than one section.
"""

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def format_retrieved_context(docs: list[Document]) -> str:
    """Turn retrieved chunks into the resume context block for the LLM."""
    parts: list[str] = []
    for doc in docs:
        text = (doc.page_content or "").strip()
        if not text:
            continue
        source = str((doc.metadata or {}).get("source") or "resume.md")
        section = str((doc.metadata or {}).get("section") or "").strip()
        label = f"{source} / {section}" if section else source
        parts.append(f"[{label}]\n{text}")
    return "\n\n".join(parts)


def sources_from_docs(docs: list[Document]) -> list[str]:
    labels: list[str] = []
    for doc in docs:
        source = str((doc.metadata or {}).get("source") or "resume.md")
        section = str((doc.metadata or {}).get("section") or "").strip()
        label = f"{source} / {section}" if section else source
        if label not in labels:
            labels.append(label)
    return labels


def docs_for_routes(docs: list[Document], routes: list[str]) -> list[Document]:
    """Keep chunks whose section matches a selected specialist route."""
    wanted = {route for route in routes if route in SPECIALIST_ORDER}
    if not wanted:
        return docs
    matched: list[Document] = []
    for doc in docs:
        section = str((doc.metadata or {}).get("section") or "").strip().lower()
        route = HEADING_TO_ROUTE.get(section)
        if route in wanted:
            matched.append(doc)
    return matched or docs


class OrchestratorState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    routes: list[str]
    specialist_replies: dict[str, str]
    sources: list[str]


def _message_text(message) -> str:
    content = message.content if hasattr(message, "content") else message
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return "" if content is None else str(content)


def _last_user_text(state: OrchestratorState) -> str:
    last = state["messages"][-1]
    return last.content if isinstance(last.content, str) else str(last.content)


def _extract_json_text(text: str) -> str:
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = _FENCE.sub("", stripped).strip()
    return stripped


def parse_routes(raw: str) -> list[str]:
    """Parse router JSON. Invalid JSON or an unknown route falls back to general."""
    try:
        data = json.loads(_extract_json_text(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        logger.info("Router returned invalid JSON; falling back to general")
        return ["general"]

    if not isinstance(data, dict):
        return ["general"]
    routes = data.get("routes")
    if not isinstance(routes, list) or not routes:
        return ["general"]

    cleaned: list[str] = []
    for item in routes:
        if not isinstance(item, str):
            return ["general"]
        name = item.strip().lower()
        if name not in ALLOWED_ROUTES:
            logger.info("Router returned unknown route %r; falling back to general", item)
            return ["general"]
        if name not in cleaned:
            cleaned.append(name)

    specialists = [name for name in SPECIALIST_ORDER if name in cleaned]
    if specialists:
        return specialists
    return ["general"]


def _prompt_inputs(settings: Settings, messages: list[BaseMessage], context: str) -> dict:
    question_msg = messages[-1]
    question = (
        question_msg.content if isinstance(question_msg.content, str) else str(question_msg.content)
    )
    return {
        "full_name": settings.candidate_full_name,
        "context": context or "No resume context retrieved.",
        "history": messages[:-1],
        "question": question,
    }


def _answer_chain(llm, settings: Settings, extra_system: str = ""):
    prompt_messages: list = [
        ("system", load_system_prompt(settings)),
    ]
    if extra_system:
        prompt_messages.append(("system", extra_system))
    prompt_messages.extend(
        [
            ("placeholder", "{history}"),
            ("human", "{question}"),
        ]
    )
    return ChatPromptTemplate.from_messages(prompt_messages) | llm


def _answer_with_context(
    llm,
    settings: Settings,
    messages: list[BaseMessage],
    context: str,
    extra_system: str = "",
) -> str:
    chain = _answer_chain(llm, settings, extra_system)
    response = chain.invoke(_prompt_inputs(settings, messages, context))
    return _message_text(response)


def route_with_llm(llm, question: str) -> list[str]:
    """One router model call. Returns cleaned route names."""
    prompt = ChatPromptTemplate.from_messages([("human", ROUTER_PROMPT)])
    response = (prompt | llm).invoke({"question": question})
    routes = parse_routes(_message_text(response))
    logger.info("Orchestrator routes: %s", routes)
    return routes


def extra_system_for_routes(routes: list[str]) -> str:
    specialist = [route for route in SPECIALIST_ORDER if route in (routes or [])]
    if specialist:
        return (
            "The router marked this question as about these resume areas: "
            + ", ".join(specialist)
            + ". Answer from the retrieved resume chunks."
        )
    return GENERAL_EXTRA


def retrieve_for_question(question: str, settings: Settings) -> list[Document]:
    """Load resume chunks for this question. Tests patch retrieve_docs on this module."""
    return retrieve_docs(question, settings)


def stream_answer_with_context(
    llm,
    settings: Settings,
    messages: list[BaseMessage],
    context: str,
    extra_system: str = "",
):
    """Yield answer text pieces from the chat model. Does not stream router JSON."""
    chain = _answer_chain(llm, settings, extra_system)
    for chunk in chain.stream(_prompt_inputs(settings, messages, context)):
        text = _message_text(chunk)
        if text:
            yield text


def build_orchestrator(llm, settings: Settings):
    def router(state: OrchestratorState) -> dict:
        question = _last_user_text(state)
        return {"routes": route_with_llm(llm, question)}

    def choose(state: OrchestratorState) -> str:
        routes = state.get("routes") or ["general"]
        if any(route in SPECIALIST_ORDER for route in routes):
            return "retrieve"
        return "general"

    def retrieve(state: OrchestratorState) -> dict:
        question = _last_user_text(state)
        routes = [route for route in SPECIALIST_ORDER if route in (state.get("routes") or [])]
        docs = retrieve_for_question(question, settings)
        context = format_retrieved_context(docs)
        extra = extra_system_for_routes(routes) if routes else ""
        reply = _answer_with_context(
            llm, settings, state["messages"], context, extra_system=extra
        )
        return {
            "messages": [AIMessage(content=reply)],
            "sources": sources_from_docs(docs),
            "specialist_replies": {route: reply for route in routes},
        }

    def general(state: OrchestratorState) -> dict:
        question = _last_user_text(state)
        docs = retrieve_for_question(question, settings)
        context = format_retrieved_context(docs)
        reply = _answer_with_context(
            llm,
            settings,
            state["messages"],
            context,
            extra_system=GENERAL_EXTRA,
        )
        return {
            "messages": [AIMessage(content=reply)],
            "sources": sources_from_docs(docs),
        }

    graph = StateGraph(OrchestratorState)
    graph.add_node("router", router)
    graph.add_node("retrieve", retrieve)
    graph.add_node("general", general)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        choose,
        {"retrieve": "retrieve", "general": "general"},
    )
    graph.add_edge("retrieve", END)
    graph.add_edge("general", END)
    return graph.compile()

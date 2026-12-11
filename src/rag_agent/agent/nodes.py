"""LangGraph node implementations.

Flow::

    router ──► retrieve ─┐
          ├──► web_search ┼──► answer ──► grounding_check ──► END
          └──────────────┘        ▲              │ (not grounded & retries left)
                                  └──────────────┘
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from rag_agent.agent.state import AgentState, Route
from rag_agent.observability import (
    GROUNDING_RESULTS,
    NODE_LATENCY,
    RETRIEVAL_HITS,
    ROUTE_COUNT,
    record_token_usage,
)
from rag_agent.prompts import PromptRegistry
from rag_agent.retrieval.types import Retriever

logger = logging.getLogger(__name__)

WebSearchFn = Callable[[str], list[dict[str, Any]]]
ROUTES: tuple[Route, ...] = ("retrieve", "web", "both", "direct")
NO_ANSWER = "주어진 정보로는 답변할 수 없습니다."


def timed(node: str) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    def deco(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                NODE_LATENCY.labels(node=node).observe(time.perf_counter() - start)

        return wrapper

    return deco


def parse_route(raw: str, available: Sequence[Route]) -> Route:
    """Parse the router output robustly and fall back to an available route."""
    text = raw.strip().lower()
    for route in ("both", "retrieve", "web", "direct"):  # "both" first: it may co-occur
        if re.search(rf"\b{route}\b", text) and route in available:
            return route  # type: ignore[return-value]
    if "retrieve" in available:
        return "retrieve"
    return "direct"


def parse_verdict(raw: str) -> tuple[bool, str]:
    """Parse ``{"grounded": bool, "reason": str}``; tolerate code fences / extra text."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            grounded = data.get("grounded")
            if isinstance(grounded, str):
                grounded = grounded.strip().lower() in {"true", "yes", "1"}
            return bool(grounded), str(data.get("reason", ""))
        except json.JSONDecodeError:
            pass
    lowered = raw.lower()
    if "false" in lowered or "not grounded" in lowered:
        return False, raw.strip()[:200]
    return True, raw.strip()[:200]


def format_context(retrieved: Sequence[dict[str, Any]], web: Sequence[dict[str, Any]]) -> str:
    blocks: list[str] = []
    n = 1
    for chunk in retrieved:
        blocks.append(f"[{n}] (내부문서: {chunk.get('source', 'unknown')})\n{chunk.get('content', '')}")
        n += 1
    for item in web:
        blocks.append(f"[{n}] (웹: {item.get('title', '')} {item.get('url', '')})\n{item.get('content', '')}")
        n += 1
    return "\n\n".join(blocks)


def split_turn(messages: Sequence[AnyMessage]) -> tuple[list[AnyMessage], HumanMessage | None]:
    """Return (history before the current question, current HumanMessage)."""
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            return list(messages[:idx]), messages[idx]  # type: ignore[return-value]
    return list(messages), None


def format_history(history: Sequence[AnyMessage], turns: int) -> str:
    if turns <= 0 or not history:
        return "(없음)"
    lines = []
    for msg in history[-turns * 2 :]:
        role = "사용자" if isinstance(msg, HumanMessage) else "어시스턴트"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


class AgentNodes:
    def __init__(
        self,
        llm: BaseChatModel,
        prompts: PromptRegistry,
        *,
        retriever: Retriever | None = None,
        web_search: WebSearchFn | None = None,
        top_k: int = 4,
        max_retries: int = 1,
        history_turns: int = 3,
        default_prompt_version: str | None = None,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.retriever = retriever
        self.web_search_fn = web_search
        self.top_k = top_k
        self.max_retries = max_retries
        self.history_turns = history_turns
        self.default_prompt_version = default_prompt_version

    # ------------------------------------------------------------ helpers
    @property
    def available_routes(self) -> list[Route]:
        routes: list[Route] = ["direct"]
        if self.retriever is not None:
            routes.append("retrieve")
        if self.web_search_fn is not None:
            routes.append("web")
        if self.retriever is not None and self.web_search_fn is not None:
            routes.append("both")
        return routes

    def _invoke(self, node: str, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        record_token_usage(node, getattr(response, "usage_metadata", None))
        content = response.content
        return content if isinstance(content, str) else str(content)

    # ------------------------------------------------------------ nodes
    @timed("router")
    def router(self, state: AgentState) -> dict[str, Any]:
        available = self.available_routes
        if available == ["direct"]:
            route: Route = "direct"
        else:
            raw = self._invoke("router", self.prompts.get("router").render(question=state["question"]))
            route = parse_route(raw, available)
        ROUTE_COUNT.labels(route=route).inc()
        logger.info("route selected", extra={"route": route})
        # reset per-turn fields (the checkpointer keeps values from the previous turn)
        return {"route": route, "retrieved": [], "web_results": [], "feedback": "", "retries": 0}

    def route_edges(self, state: AgentState) -> list[str]:
        """Conditional fan-out: 'both' runs retrieve and web_search in parallel."""
        return {
            "retrieve": ["retrieve"],
            "web": ["web_search"],
            "both": ["retrieve", "web_search"],
            "direct": ["answer"],
        }[state.get("route", "direct")]

    @timed("retrieve")
    def retrieve(self, state: AgentState) -> dict[str, Any]:
        if self.retriever is None:
            return {"retrieved": []}
        chunks = self.retriever.retrieve(state["question"], k=self.top_k)
        RETRIEVAL_HITS.observe(len(chunks))
        return {"retrieved": [c.to_dict() for c in chunks]}

    @timed("web_search")
    def web_search(self, state: AgentState) -> dict[str, Any]:
        if self.web_search_fn is None:
            return {"web_results": []}
        try:
            results = self.web_search_fn(state["question"])
        except Exception:  # network tools must never break the whole graph
            logger.exception("web search failed")
            results = []
        return {"web_results": results}

    @timed("answer")
    def answer(self, state: AgentState) -> dict[str, Any]:
        history, current = split_turn(state.get("messages", []))
        context = format_context(state.get("retrieved", []), state.get("web_results", []))
        version = state.get("prompt_version") or self.default_prompt_version
        spec = self.prompts.get("rag_answer", version)
        prompt = spec.render(
            question=state["question"],
            context=context or "(검색 없이 일반 지식으로 답변)",
            history=format_history(history, self.history_turns),
            feedback=state.get("feedback") or "(없음)",
        )
        text = self._invoke("answer", prompt)
        # Stable id per turn -> a retried answer *replaces* the rejected one in memory.
        msg_id = f"ai-{current.id}" if current is not None and current.id else None
        return {"answer": text, "messages": [AIMessage(content=text, id=msg_id)]}

    @timed("grounding_check")
    def grounding_check(self, state: AgentState) -> dict[str, Any]:
        context = format_context(state.get("retrieved", []), state.get("web_results", []))
        if not context:  # direct answers have nothing to be grounded on
            return {"grounded": True}
        raw = self._invoke(
            "grounding_check",
            self.prompts.get("grounding_check").render(context=context, answer=state.get("answer", "")),
        )
        grounded, reason = parse_verdict(raw)
        GROUNDING_RESULTS.labels(grounded=str(grounded).lower()).inc()
        if grounded:
            return {"grounded": True, "feedback": ""}
        logger.warning("answer not grounded", extra={"reason": reason})
        return {
            "grounded": False,
            "feedback": f"이전 답변이 컨텍스트에 근거하지 않음: {reason}. 컨텍스트에 있는 내용만 사용하라.",
            "retries": state.get("retries", 0) + 1,
        }

    def after_grounding(self, state: AgentState) -> str:
        if state.get("grounded", True) or state.get("retries", 0) > self.max_retries:
            return "end"
        return "retry"

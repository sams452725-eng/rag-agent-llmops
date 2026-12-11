"""LangGraph state schema."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Route = Literal["retrieve", "web", "both", "direct"]


class AgentState(TypedDict, total=False):
    # conversation memory (persisted per thread_id by the checkpointer)
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    prompt_version: str | None
    # filled by nodes
    route: Route
    retrieved: list[dict[str, Any]]
    web_results: list[dict[str, Any]]
    answer: str
    grounded: bool
    feedback: str
    retries: int

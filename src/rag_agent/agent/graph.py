"""LangGraph StateGraph assembly."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from rag_agent.agent.nodes import AgentNodes
from rag_agent.agent.state import AgentState


def build_graph(nodes: AgentNodes, checkpointer: Any | None = None) -> Any:
    graph = StateGraph(AgentState)
    graph.add_node("router", nodes.router)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("web_search", nodes.web_search)
    graph.add_node("answer", nodes.answer)
    graph.add_node("grounding_check", nodes.grounding_check)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", nodes.route_edges, ["retrieve", "web_search", "answer"])
    # fan-in: when both branches run in the same super-step, `answer` waits for both
    graph.add_edge("retrieve", "answer")
    graph.add_edge("web_search", "answer")
    graph.add_edge("answer", "grounding_check")
    graph.add_conditional_edges("grounding_check", nodes.after_grounding, {"retry": "answer", "end": END})
    # InMemorySaver keeps per-thread conversation state (swap for SqliteSaver/PostgresSaver in prod)
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())

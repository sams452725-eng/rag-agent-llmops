"""End-to-end LangGraph tests with a fake LLM (no network)."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from rag_agent.agent import AgentNodes, build_graph
from rag_agent.agent.nodes import parse_route, parse_verdict
from rag_agent.retrieval.types import RetrievedChunk


class FakeRetriever:
    def retrieve(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                content="RRF는 1/(k+r)을 합산한다.", source="rag_overview.txt", chunk_id="c1", score=0.03
            )
        ]


def run(graph, question, thread="t1"):
    return graph.invoke(
        {"messages": [HumanMessage(content=question)], "question": question},
        {"configurable": {"thread_id": thread}},
    )


def test_retrieve_route_answers_with_sources(prompts):
    llm = FakeListChatModel(
        responses=["retrieve", "1/(k+r)을 합산합니다 [1]", '{"grounded": true, "reason": "ok"}']
    )
    graph = build_graph(AgentNodes(llm, prompts, retriever=FakeRetriever()))
    state = run(graph, "RRF 계산법?")
    assert state["route"] == "retrieve"
    assert state["grounded"] is True
    assert state["retrieved"][0]["source"] == "rag_overview.txt"
    assert state["answer"].startswith("1/(k+r)")


def test_grounding_failure_triggers_single_retry_and_replaces_answer(prompts):
    llm = FakeListChatModel(
        responses=[
            "retrieve",
            "환각 답변",
            '{"grounded": false, "reason": "컨텍스트에 없음"}',
            "근거 있는 답변 [1]",
            '{"grounded": true, "reason": "ok"}',
        ]
    )
    graph = build_graph(AgentNodes(llm, prompts, retriever=FakeRetriever(), max_retries=1))
    state = run(graph, "RRF 계산법?")
    assert state["answer"] == "근거 있는 답변 [1]"
    assert state["retries"] == 1
    ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
    assert [m.content for m in ai_messages] == ["근거 있는 답변 [1]"]


def test_direct_route_and_thread_memory(prompts):
    llm = FakeListChatModel(responses=["안녕하세요!"])
    graph = build_graph(AgentNodes(llm, prompts))  # no retriever / web -> always direct
    run(graph, "안녕")
    state = run(graph, "반가워")
    assert state["route"] == "direct"
    assert len(state["messages"]) == 4  # 2 turns persisted by InMemorySaver
    other = run(graph, "안녕", thread="t2")
    assert len(other["messages"]) == 2


def test_parsers():
    assert parse_route(" Both ", ["direct", "retrieve", "web", "both"]) == "both"
    assert parse_route("web", ["direct", "retrieve"]) == "retrieve"  # unavailable -> fallback
    assert parse_verdict('```json\n{"grounded": false, "reason": "x"}\n```') == (False, "x")
    assert parse_verdict('{"grounded": "true"}')[0] is True

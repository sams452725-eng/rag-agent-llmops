import pytest
from langchain_core.documents import Document

from rag_agent.retrieval.fusion import reciprocal_rank_fusion
from rag_agent.retrieval.tokenizer import tokenize_ko


def doc(cid: str) -> Document:
    return Document(page_content=f"content {cid}", metadata={"chunk_id": cid})


def ids(results):
    return [r.document.metadata["chunk_id"] for r in results]


def test_rrf_rewards_documents_found_by_both_retrievers():
    fused = reciprocal_rank_fusion(
        {"bm25": [doc("A"), doc("B"), doc("C")], "dense": [doc("B"), doc("C"), doc("D")]}
    )
    assert ids(fused) == ["B", "C", "A", "D"]
    b = fused[0]
    assert b.ranks == {"bm25": 2, "dense": 1}
    assert b.score == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_weights_change_order():
    lists = {"bm25": [doc("A")], "dense": [doc("B")]}
    assert ids(reciprocal_rank_fusion(lists, weights={"bm25": 1.0, "dense": 2.0}))[0] == "B"
    assert ids(reciprocal_rank_fusion(lists, weights={"bm25": 2.0, "dense": 1.0}))[0] == "A"


def test_rrf_dedupes_within_a_list_and_truncates():
    fused = reciprocal_rank_fusion({"bm25": [doc("A"), doc("A"), doc("B")]}, top_n=1)
    assert ids(fused) == ["A"]
    assert fused[0].ranks == {"bm25": 1}


def test_rrf_falls_back_to_content_hash_without_chunk_id():
    a1, a2 = Document(page_content="same"), Document(page_content="same")
    fused = reciprocal_rank_fusion({"x": [a1], "y": [a2]})
    assert len(fused) == 1


def test_rrf_validates_arguments():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"a": []}, k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"a": []}, weights={"b": 1.0})


def test_korean_tokenizer_shares_terms_across_particles():
    a, b = set(tokenize_ko("삼성전자의 반도체")), set(tokenize_ko("삼성전자는 반도체를"))
    assert {"삼성", "성전", "전자", "반도"} <= a & b

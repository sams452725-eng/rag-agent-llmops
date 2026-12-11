import pytest
from langchain_core.documents import Document

from rag_agent.ingestion import dedupe_chunks, load_chunks, save_chunks, split_documents


@pytest.fixture
def docs():
    text = " ".join(f"이것은 {i}번째 문장이다." for i in range(200))
    return [
        Document(page_content=text, metadata={"source": "a.txt"}),
        Document(page_content=text[:300], metadata={"source": "b.txt"}),
    ]


def test_chunks_respect_size_and_have_ids(docs):
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 5
    assert all(len(c.page_content) <= 200 for c in chunks)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    a_idx = [c.metadata["chunk_index"] for c in chunks if c.metadata["source"] == "a.txt"]
    assert a_idx == list(range(len(a_idx)))


def test_chunk_ids_are_deterministic(docs):
    first = [c.metadata["chunk_id"] for c in split_documents(docs, 200, 20)]
    second = [c.metadata["chunk_id"] for c in split_documents(docs, 200, 20)]
    assert first == second


def test_invalid_overlap(docs):
    with pytest.raises(ValueError):
        split_documents(docs, chunk_size=100, chunk_overlap=100)


def test_jsonl_roundtrip_and_dedupe(tmp_path, docs):
    chunks = split_documents(docs, 200, 20)
    path = tmp_path / "chunks.jsonl"
    save_chunks(chunks, path)
    loaded = load_chunks(path)
    assert [c.page_content for c in loaded] == [c.page_content for c in chunks]
    assert len(dedupe_chunks([*loaded, *chunks])) == len(chunks)

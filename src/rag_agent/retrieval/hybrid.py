"""BM25 (sparse) + dense vector hybrid retriever with RRF and optional reranking."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from rag_agent.retrieval.fusion import reciprocal_rank_fusion
from rag_agent.retrieval.tokenizer import tokenize_ko
from rag_agent.retrieval.types import RetrievedChunk

if TYPE_CHECKING:
    from langchain_core.vectorstores import VectorStore

    from rag_agent.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[Document],
        vector_store: VectorStore,
        *,
        bm25_k: int = 10,
        dense_k: int = 10,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        reranker: CrossEncoderReranker | None = None,
        rerank_candidates: int = 20,
    ) -> None:
        from langchain_community.retrievers import BM25Retriever

        if not chunks:
            raise ValueError("HybridRetriever requires at least one chunk")
        self._bm25 = BM25Retriever.from_documents(list(chunks), preprocess_func=tokenize_ko)
        self._bm25.k = bm25_k
        self._vector_store = vector_store
        self.dense_k = dense_k
        self.rrf_k = rrf_k
        self.weights = {"bm25": bm25_weight, "dense": dense_weight}
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates

    def retrieve(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        bm25_docs = self._bm25.invoke(query)
        dense_docs = self._vector_store.similarity_search(query, k=self.dense_k)
        fused = reciprocal_rank_fusion(
            {"bm25": bm25_docs, "dense": dense_docs}, k=self.rrf_k, weights=self.weights
        )
        logger.debug(
            "hybrid retrieval",
            extra={"bm25": len(bm25_docs), "dense": len(dense_docs), "fused": len(fused)},
        )

        if self.reranker is not None:
            candidates = fused[: self.rerank_candidates]
            by_doc = {id(f.document): f for f in candidates}
            reranked = self.reranker.rerank(query, [f.document for f in candidates], top_n=k)
            return [
                RetrievedChunk.from_document(doc, score, (*sorted(by_doc[id(doc)].ranks), "rerank"))
                for doc, score in reranked
            ]

        return [RetrievedChunk.from_document(f.document, f.score, tuple(sorted(f.ranks))) for f in fused[:k]]

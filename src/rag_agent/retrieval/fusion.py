"""Reciprocal Rank Fusion (Cormack et al., SIGIR 2009) implemented from scratch.

    RRF(d) = sum_i  w_i / (k + rank_i(d))

RRF only uses ranks, so it fuses BM25 scores and cosine similarities without any
score normalisation.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from langchain_core.documents import Document


def default_doc_key(doc: Document) -> str:
    chunk_id = doc.metadata.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    return hashlib.sha1(doc.page_content.encode("utf-8")).hexdigest()


@dataclass
class FusedResult:
    document: Document
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # retriever name -> 1-based rank

    @property
    def best_rank(self) -> int:
        return min(self.ranks.values())


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[Document]],
    *,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
    top_n: int | None = None,
    key: Callable[[Document], str] = default_doc_key,
) -> list[FusedResult]:
    """Fuse several ranked lists of documents.

    Args:
        ranked_lists: ``{"bm25": [...], "dense": [...]}`` - each list best-first.
        k: smoothing constant; larger k flattens the contribution of top ranks.
        weights: optional per-retriever weight (default 1.0).
        top_n: truncate the fused list.
        key: function identifying duplicates across lists.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    weights = weights or {}
    unknown = set(weights) - set(ranked_lists)
    if unknown:
        raise ValueError(f"weights given for unknown retrievers: {sorted(unknown)}")

    results: dict[str, FusedResult] = {}
    order: dict[str, int] = {}
    for name, docs in ranked_lists.items():
        w = float(weights.get(name, 1.0))
        for rank, doc in enumerate(docs, start=1):
            doc_key = key(doc)
            fused = results.get(doc_key)
            if fused is None:
                fused = FusedResult(document=doc, score=0.0)
                results[doc_key] = fused
                order[doc_key] = len(order)
            if name in fused.ranks:  # duplicate inside one list: keep the best rank only
                continue
            fused.ranks[name] = rank
            fused.score += w / (k + rank)

    ranked = sorted(results.items(), key=lambda kv: (-kv[1].score, kv[1].best_rank, order[kv[0]]))
    fused_list = [r for _, r in ranked]
    return fused_list[:top_n] if top_n is not None else fused_list

"""Optional cross-encoder reranking stage (e.g. BAAI/bge-reranker-v2-m3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(self, query: str, docs: Sequence[Document], top_n: int) -> list[tuple[Document, float]]:
        if not docs:
            return []
        model = self._load()
        scores = model.predict([(query, d.page_content) for d in docs])
        paired = sorted(zip(docs, (float(s) for s in scores), strict=True), key=lambda x: -x[1])
        return paired[:top_n]

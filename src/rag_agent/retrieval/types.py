"""Lightweight retrieval data types shared by the agent and the API."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from langchain_core.documents import Document


@dataclass(frozen=True)
class RetrievedChunk:
    content: str
    source: str
    chunk_id: str
    score: float
    retrievers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_document(cls, doc: Document, score: float, retrievers: tuple[str, ...] = ()) -> RetrievedChunk:
        return cls(
            content=doc.page_content,
            source=str(doc.metadata.get("source", "unknown")),
            chunk_id=str(doc.metadata.get("chunk_id", "")),
            score=float(score),
            retrievers=retrievers,
            metadata=dict(doc.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["retrievers"] = list(self.retrievers)
        return data


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 4) -> list[RetrievedChunk]: ...

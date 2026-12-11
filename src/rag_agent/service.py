"""Service layer wiring index, retriever, LangGraph agent and semantic cache together."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessageChunk, HumanMessage

from rag_agent.agent import AgentNodes, build_graph
from rag_agent.cache import SemanticCache
from rag_agent.config import Settings
from rag_agent.ingestion import (
    IngestResult,
    build_vector_store,
    dedupe_chunks,
    iter_files,
    load_chunks,
    load_documents,
    load_vector_store,
    save_chunks,
    split_documents,
)
from rag_agent.llm import build_chat_model, build_embeddings, build_web_search
from rag_agent.observability import CACHE_LOOKUPS
from rag_agent.prompts import PromptRegistry
from rag_agent.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)


@dataclass
class ChatResult:
    answer: str
    route: str | None
    grounded: bool | None
    sources: list[dict[str, Any]] = field(default_factory=list)
    cached: bool = False
    latency_ms: float = 0.0


def _sources(state: dict[str, Any]) -> list[dict[str, Any]]:
    out = [
        {"type": "doc", "source": c["source"], "chunk_id": c["chunk_id"], "score": round(c["score"], 4)}
        for c in state.get("retrieved", [])
    ]
    out += [
        {"type": "web", "title": w.get("title"), "url": w.get("url")} for w in state.get("web_results", [])
    ]
    return out


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.prompts = PromptRegistry(settings.prompt_dir)
        self.llm = build_chat_model(settings)
        self.web_search = build_web_search(settings)
        self._embeddings: Any | None = None
        self._lock = threading.Lock()
        self.chunks = load_chunks(settings.chunks_path)
        self.retriever: HybridRetriever | None = None
        self.cache: SemanticCache | None = None
        self.graph: Any = None
        self._build()

    # ------------------------------------------------------------ wiring
    @property
    def embeddings(self) -> Any:
        if self._embeddings is None:
            self._embeddings = build_embeddings(self.settings)
        return self._embeddings

    def _make_retriever(self, vector_store: Any) -> HybridRetriever:
        reranker = None
        if self.settings.use_reranker:
            from rag_agent.retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker(self.settings.reranker_model, self.settings.embedding_device)
        s = self.settings
        return HybridRetriever(
            self.chunks,
            vector_store,
            bm25_k=s.bm25_k,
            dense_k=s.dense_k,
            rrf_k=s.rrf_k,
            bm25_weight=s.bm25_weight,
            dense_weight=s.dense_weight,
            reranker=reranker,
        )

    def _build(self) -> None:
        if self.chunks:
            store = load_vector_store(self.embeddings, self.settings.vector_backend, self.settings.index_dir)
            if store is not None:
                self.retriever = self._make_retriever(store)
        if self.settings.cache_enabled:
            self.cache = SemanticCache(
                self.embeddings.embed_query,
                threshold=self.settings.cache_threshold,
                max_size=self.settings.cache_max_size,
                ttl_seconds=self.settings.cache_ttl_seconds,
            )
        self._rebuild_graph()

    def _rebuild_graph(self) -> None:
        nodes = AgentNodes(
            self.llm,
            self.prompts,
            retriever=self.retriever,
            web_search=self.web_search,
            top_k=self.settings.top_k,
            max_retries=self.settings.max_grounding_retries,
            history_turns=self.settings.history_turns,
            default_prompt_version=self.settings.default_prompt_version,
        )
        # keep the same checkpointer so conversation memory survives re-indexing
        checkpointer = getattr(self.graph, "checkpointer", None)
        self.graph = build_graph(nodes, checkpointer=checkpointer)

    @property
    def index_ready(self) -> bool:
        return self.retriever is not None

    # ------------------------------------------------------------ ingestion
    def ingest(self, paths: Iterable[str | Path]) -> IngestResult:
        files = iter_files(paths)
        docs = load_documents(files)
        new_chunks = split_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        with self._lock:
            self.chunks = dedupe_chunks([*self.chunks, *new_chunks])
            store = build_vector_store(
                self.chunks, self.embeddings, self.settings.vector_backend, self.settings.index_dir
            )
            save_chunks(self.chunks, self.settings.chunks_path)
            self.retriever = self._make_retriever(store)
            self._rebuild_graph()
            if self.cache is not None:
                self.cache.clear()  # answers may change once the corpus changes
        logger.info("ingest done", extra={"files": len(files), "chunks": len(new_chunks)})
        return IngestResult(
            num_files=len(files),
            num_documents=len(docs),
            num_chunks=len(new_chunks),
            total_chunks=len(self.chunks),
            backend=self.settings.vector_backend,
        )

    # ------------------------------------------------------------ chat
    def _config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def _is_first_turn(self, thread_id: str) -> bool:
        snapshot = self.graph.get_state(self._config(thread_id))
        return not snapshot.values.get("messages")

    def _namespace(self, prompt_version: str | None) -> str:
        return f"{self.settings.llm_model}:{prompt_version or 'default'}"

    def ask(self, question: str, thread_id: str = "default", prompt_version: str | None = None) -> ChatResult:
        start = time.perf_counter()
        # cache only stand-alone (first-turn) questions; follow-ups depend on history
        use_cache = self.cache is not None and self._is_first_turn(thread_id)
        if use_cache:
            hit = self.cache.lookup(question, self._namespace(prompt_version))  # type: ignore[union-attr]
            CACHE_LOOKUPS.labels(result="hit" if hit else "miss").inc()
            if hit is not None:
                return ChatResult(
                    answer=hit.answer,
                    route=hit.metadata.get("route"),
                    grounded=hit.metadata.get("grounded"),
                    sources=hit.metadata.get("sources", []),
                    cached=True,
                    latency_ms=(time.perf_counter() - start) * 1000,
                )

        state = self.graph.invoke(
            {
                "messages": [HumanMessage(content=question)],
                "question": question,
                "prompt_version": prompt_version,
            },
            self._config(thread_id),
        )
        result = ChatResult(
            answer=state.get("answer", ""),
            route=state.get("route"),
            grounded=state.get("grounded"),
            sources=_sources(state),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        if use_cache and result.grounded:
            self.cache.store(  # type: ignore[union-attr]
                question,
                result.answer,
                self._namespace(prompt_version),
                {"route": result.route, "grounded": result.grounded, "sources": result.sources},
            )
        return result

    async def astream(
        self, question: str, thread_id: str = "default", prompt_version: str | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield ``token`` events from the answer node, then a ``final`` event.

        If the grounding check triggers a retry, a ``retry`` event is emitted and
        tokens of the regenerated answer follow; the ``final`` event is authoritative.
        """
        config = self._config(thread_id)
        inputs = {
            "messages": [HumanMessage(content=question)],
            "question": question,
            "prompt_version": prompt_version,
        }
        answer_runs: set[str] = set()
        async for chunk, meta in self.graph.astream(inputs, config, stream_mode="messages"):
            if meta.get("langgraph_node") != "answer" or not isinstance(chunk, AIMessageChunk):
                continue
            run_key = str(meta.get("langgraph_checkpoint_ns", ""))
            if run_key not in answer_runs:
                if answer_runs:
                    yield {"type": "retry"}
                answer_runs.add(run_key)
            if chunk.content:
                yield {"type": "token", "content": chunk.content}
        state = (await self.graph.aget_state(config)).values
        yield {
            "type": "final",
            "answer": state.get("answer", ""),
            "route": state.get("route"),
            "grounded": state.get("grounded"),
            "sources": _sources(state),
        }

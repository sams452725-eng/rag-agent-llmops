"""Factories for chat models, embeddings and web-search tools."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models import BaseChatModel

    from rag_agent.config import Settings

WebSearchFn = Callable[[str], list[dict[str, Any]]]


def build_chat_model(settings: Settings) -> BaseChatModel:
    """ChatOpenAI pointed at any OpenAI-compatible ``base_url`` (vLLM, Ollama, LiteLLM ...)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
        streaming=True,
        stream_usage=True,
    )


def build_embeddings(settings: Settings) -> Embeddings:
    """Local HuggingFace embeddings (default: BAAI/bge-m3, 1024-dim, multilingual)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_web_search(settings: Settings, max_results: int = 5) -> WebSearchFn | None:
    """Return a ``query -> [{title, url, content}]`` callable or ``None`` when disabled."""
    provider = settings.web_search_provider
    if provider == "none":
        return None

    if provider == "tavily":
        from langchain_tavily import TavilySearch

        kwargs: dict[str, Any] = {"max_results": max_results}
        if settings.tavily_api_key is not None:
            kwargs["tavily_api_key"] = settings.tavily_api_key.get_secret_value()
        tavily = TavilySearch(**kwargs)

        def _tavily(query: str) -> list[dict[str, Any]]:
            raw = tavily.invoke({"query": query})
            results = raw.get("results", []) if isinstance(raw, dict) else []
            return [
                {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")}
                for r in results
            ]

        return _tavily

    from langchain_community.tools import DuckDuckGoSearchResults

    ddg = DuckDuckGoSearchResults(output_format="list", num_results=max_results)

    def _ddg(query: str) -> list[dict[str, Any]]:
        raw = ddg.invoke(query)
        results = raw if isinstance(raw, list) else []
        return [
            {"title": r.get("title", ""), "url": r.get("link", ""), "content": r.get("snippet", "")}
            for r in results
        ]

    return _ddg

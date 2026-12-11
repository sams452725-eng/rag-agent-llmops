"""Application settings loaded from environment variables / .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Every field can be overridden with an upper-case env var (e.g. ``LLM_MODEL``)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM (any OpenAI-compatible endpoint: OpenAI, vLLM, Ollama, LiteLLM, router ...) ---
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_timeout: float = 60.0

    # --- Embedding / reranker ---
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    use_reranker: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # --- Indexing ---
    vector_backend: Literal["faiss", "chroma"] = "faiss"
    index_dir: Path = Path("./_db")
    upload_dir: Path = Path("./data/uploads")
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)

    # --- Retrieval ---
    top_k: int = Field(default=4, gt=0)
    bm25_k: int = Field(default=10, gt=0)
    dense_k: int = Field(default=10, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    bm25_weight: float = 1.0
    dense_weight: float = 1.0

    # --- Agent ---
    web_search_provider: Literal["duckduckgo", "tavily", "none"] = "duckduckgo"
    tavily_api_key: SecretStr | None = None
    max_grounding_retries: int = Field(default=1, ge=0)
    history_turns: int = Field(default=3, ge=0)

    # --- Prompts ---
    prompt_dir: Path = PACKAGE_DIR / "prompts" / "templates"
    default_prompt_version: str | None = None

    # --- Semantic cache ---
    cache_enabled: bool = True
    cache_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    cache_max_size: int = Field(default=1000, gt=0)
    cache_ttl_seconds: float | None = 3600.0

    # --- Observability ---
    log_level: str = "INFO"
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "rag-agent-llmops"

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.jsonl"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

"""Structured JSON logging, request-id propagation and Prometheus metrics."""

from __future__ import annotations

import contextvars
import json
import logging
import os
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from prometheus_client import Counter, Histogram

if TYPE_CHECKING:
    from rag_agent.config import Settings

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

# ---------------------------------------------------------------- metrics
REQUEST_COUNT = Counter("rag_requests_total", "HTTP requests", ["endpoint", "method", "status"])
REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "End-to-end request latency",
    ["endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
NODE_LATENCY = Histogram("rag_agent_node_latency_seconds", "LangGraph node latency", ["node"])
LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM token usage", ["node", "kind"])
RETRIEVAL_HITS = Histogram(
    "rag_retrieval_hits", "Number of chunks returned per retrieval", buckets=(0, 1, 2, 4, 8, 16)
)
CACHE_LOOKUPS = Counter("rag_semantic_cache_lookups_total", "Semantic cache lookups", ["result"])
GROUNDING_RESULTS = Counter(
    "rag_grounding_checks_total", "Grounding (hallucination) check results", ["grounded"]
)
ROUTE_COUNT = Counter("rag_router_decisions_total", "Router decisions", ["route"])


def record_token_usage(node: str, usage: dict[str, Any] | None) -> None:
    if not usage:
        return
    LLM_TOKENS.labels(node=node, kind="input").inc(int(usage.get("input_tokens", 0)))
    LLM_TOKENS.labels(node=node, kind="output").inc(int(usage.get("output_tokens", 0)))


# ---------------------------------------------------------------- logging
_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        payload.update({k: v for k, v in record.__dict__.items() if k not in _RESERVED})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


def configure_langsmith(settings: Settings) -> bool:
    """Enable LangSmith tracing of every LangChain/LangGraph run when configured."""
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        os.environ.setdefault("LANGSMITH_TRACING", "false")
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return True

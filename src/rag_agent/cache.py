"""Embedding-similarity semantic cache.

Paraphrased questions ("휴가 며칠이야?" vs "연차는 몇 일인가요?") hit the same entry
when the cosine similarity of their embeddings exceeds ``threshold``. This cuts LLM
cost/latency for repeated FAQ-style traffic.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

EmbedFn = Callable[[str], Sequence[float]]


@dataclass
class CacheEntry:
    query: str
    answer: str
    vector: np.ndarray
    created_at: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheHit:
    query: str
    answer: str
    similarity: float
    metadata: dict[str, Any]


class SemanticCache:
    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        threshold: float = 0.92,
        max_size: int = 1000,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self._embed = embed_fn
        self.threshold = threshold
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _normalize(vec: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr

    def _key(self, query: str, namespace: str) -> str:
        return f"{namespace}::{query.strip()}"

    def _evict_expired(self) -> None:
        if self.ttl_seconds is None:
            return
        now = self._clock()
        expired = [k for k, e in self._entries.items() if now - e.created_at > self.ttl_seconds]
        for k in expired:
            del self._entries[k]

    def lookup(self, query: str, namespace: str = "default") -> CacheHit | None:
        vec = self._normalize(self._embed(query))
        prefix = f"{namespace}::"
        with self._lock:
            self._evict_expired()
            best_key, best_sim = None, -1.0
            for key, entry in self._entries.items():
                if not key.startswith(prefix):
                    continue
                sim = float(np.dot(vec, entry.vector))
                if sim > best_sim:
                    best_key, best_sim = key, sim
            if best_key is None or best_sim < self.threshold:
                self.misses += 1
                return None
            self._entries.move_to_end(best_key)  # LRU touch
            entry = self._entries[best_key]
            self.hits += 1
            return CacheHit(entry.query, entry.answer, best_sim, dict(entry.metadata))

    def store(
        self,
        query: str,
        answer: str,
        namespace: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        vec = self._normalize(self._embed(query))
        key = self._key(query, namespace)
        with self._lock:
            self._entries[key] = CacheEntry(query, answer, vec, self._clock(), metadata or {})
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

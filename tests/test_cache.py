import numpy as np
import pytest

from rag_agent.cache import SemanticCache


def fake_embed(text: str) -> list[float]:
    """Deterministic bag-of-characters embedding (no model download)."""
    vec = np.zeros(64, dtype=np.float32)
    for ch in text.replace(" ", ""):
        vec[ord(ch) % 64] += 1.0
    return vec.tolist()


def test_exact_and_similar_queries_hit():
    cache = SemanticCache(fake_embed, threshold=0.9)
    cache.store("연차 휴가는 며칠인가요", "15일입니다")
    hit = cache.lookup("연차 휴가는 며칠인가요")
    assert hit is not None and hit.answer == "15일입니다"
    assert hit.similarity == pytest.approx(1.0, abs=1e-5)
    assert cache.lookup("연차휴가는 며칠인가요?") is not None


def test_dissimilar_query_misses_and_stats():
    cache = SemanticCache(fake_embed, threshold=0.9)
    cache.store("연차 휴가는 며칠인가요", "15일")
    assert cache.lookup("GPU 서버 예약 방법") is None
    assert cache.hits == 0 and cache.misses == 1
    assert cache.hit_rate == 0.0


def test_namespaces_are_isolated():
    cache = SemanticCache(fake_embed, threshold=0.9)
    cache.store("질문", "v1 답", namespace="v1")
    assert cache.lookup("질문", namespace="v2") is None
    assert cache.lookup("질문", namespace="v1") is not None


def test_lru_eviction():
    cache = SemanticCache(fake_embed, threshold=0.99, max_size=2)
    cache.store("aaa", "1")
    cache.store("bbb", "2")
    cache.lookup("aaa")  # touch -> bbb becomes LRU
    cache.store("ccc", "3")
    assert len(cache) == 2
    assert cache.lookup("bbb") is None
    assert cache.lookup("aaa") is not None


def test_ttl_expiry():
    now = [0.0]
    cache = SemanticCache(fake_embed, threshold=0.9, ttl_seconds=10, clock=lambda: now[0])
    cache.store("질문", "답")
    now[0] = 5
    assert cache.lookup("질문") is not None
    now[0] = 16
    assert cache.lookup("질문") is None


def test_invalid_threshold():
    with pytest.raises(ValueError):
        SemanticCache(fake_embed, threshold=1.5)

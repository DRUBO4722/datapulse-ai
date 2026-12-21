import time
from src.ai.cache import TTLQueryCache


def test_cache_hit_and_normalization():
    cache = TTLQueryCache(ttl_seconds=10.0)
    cache.set(1, "  Total   Revenue? ", {"summary": "100"})
    res = cache.get(1, "total revenue?")
    assert res == {"summary": "100"}
    assert cache.stats()["hits"] == 1
    assert cache.stats()["misses"] == 0


def test_cache_expiration():
    cache = TTLQueryCache(ttl_seconds=0.05)
    cache.set(1, "pending orders", {"summary": "5"})
    time.sleep(0.08)
    assert cache.get(1, "pending orders") is None
    assert cache.stats()["misses"] == 1


def test_cache_workspace_isolation_and_invalidation():
    cache = TTLQueryCache(ttl_seconds=10.0)
    cache.set(1, "revenue", {"summary": "100"})
    cache.set(2, "revenue", {"summary": "200"})
    assert cache.get(1, "revenue")["summary"] == "100"
    assert cache.get(2, "revenue")["summary"] == "200"

    removed = cache.invalidate_workspace(1)
    assert removed == 1
    assert cache.get(1, "revenue") is None
    assert cache.get(2, "revenue")["summary"] == "200"


def test_cache_eviction_on_max_size():
    cache = TTLQueryCache(ttl_seconds=10.0, max_size=2)
    cache.set(1, "q1", {"summary": "1"})
    cache.set(1, "q2", {"summary": "2"})
    cache.set(1, "q3", {"summary": "3"})
    assert cache.stats()["size"] == 2
    assert cache.get(1, "q3") == {"summary": "3"}

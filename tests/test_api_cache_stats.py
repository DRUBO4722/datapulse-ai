from fastapi.testclient import TestClient
from src.api.main import app, engine
from src.ai.cache import TTLQueryCache


def test_cache_stats_endpoint():
    engine.cache = TTLQueryCache(ttl_seconds=60.0)
    engine.cache.set(1, "revenue", {"summary": "100"})
    assert engine.cache.get(1, "revenue") is not None

    client = TestClient(app)
    resp = client.get("/api/cache/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["enabled"] is True
    assert data["hits"] >= 1
    assert data["size"] >= 1

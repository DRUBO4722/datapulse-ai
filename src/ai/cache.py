import threading
import time
from typing import Any


class TTLQueryCache:
    """Thread-safe in-memory TTL cache for analytical query results."""

    def __init__(self, ttl_seconds: float = 300.0, max_size: int = 256):
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._store: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _make_key(self, workspace_id: int, question: str) -> str:
        normalized = " ".join(question.strip().lower().split())
        return f"{workspace_id}:{normalized}"

    def get(self, workspace_id: int, question: str) -> dict[str, Any] | None:
        key = self._make_key(workspace_id, question)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, payload = entry
            if now >= expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self.hits += 1
            return dict(payload)

    def set(self, workspace_id: int, question: str, payload: dict[str, Any]) -> None:
        key = self._make_key(workspace_id, question)
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            if len(self._store) >= self.max_size and key not in self._store:
                oldest_key = min(self._store, key=lambda k: self._store[k][0])
                del self._store[oldest_key]
            self._store[key] = (expires_at, dict(payload))

    def invalidate_workspace(self, workspace_id: int) -> int:
        prefix = f"{workspace_id}:"
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                del self._store[k]
            return len(keys)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }

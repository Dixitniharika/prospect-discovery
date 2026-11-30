import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any

from app.utils import metrics


class TTLCache:
    """Tiny in-process TTL cache. Same get/set/get_or_set surface as a Redis adapter would expose."""

    def __init__(self, ttl: int = 3600, max_items: int = 2000):
        self.ttl, self.max_items = ttl, max_items
        self._data: dict[str, tuple[float, Any]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    @staticmethod
    def key(*parts: Any) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, k: str) -> Any:
        item = self._data.get(k)
        if item and item[0] > time.time():
            return item[1]
        self._data.pop(k, None)
        return None

    def set(self, k: str, v: Any) -> None:
        if len(self._data) >= self.max_items:
            self._data.pop(next(iter(self._data)))
        self._data[k] = (time.time() + self.ttl, v)

    async def get_or_set(self, k: str, fn: Callable[[], Awaitable[Any]]) -> Any:
        hit = self.get(k)
        if hit is not None:
            metrics.current().cache_hits += 1
            return hit
        lock = self._locks.setdefault(k, asyncio.Lock())
        try:
            async with lock:  # collapse concurrent identical calls
                hit = self.get(k)
                if hit is not None:
                    return hit
                v = await fn()
                if v is not None:
                    self.set(k, v)
                return v
        finally:
            if not lock.locked() and self._locks.get(k) is lock:
                self._locks.pop(k, None)  # bounded memory: drop idle locks


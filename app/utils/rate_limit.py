"""In-process sliding-window rate limiter (per client key). Use Redis for multi-instance deployments."""
import time
from collections import deque


class RateLimiter:
    def __init__(self, max_clients: int = 50_000):
        self._hits: dict[str, deque[float]] = {}
        self.max_clients = max_clients

    def check(self, client: str, per_minute: int, per_day: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) and record the hit if allowed."""
        now = time.time()
        q = self._hits.get(client)
        if q is None:
            if len(self._hits) >= self.max_clients:  # bounded memory
                self._evict(now)
            q = self._hits[client] = deque()
        while q and q[0] <= now - 86_400:
            q.popleft()
        last_min = sum(1 for t in q if t > now - 60)
        if per_minute and last_min >= per_minute:
            oldest = next(t for t in q if t > now - 60)
            return False, int(oldest + 60 - now) + 1
        if per_day and len(q) >= per_day:
            return False, int(q[0] + 86_400 - now) + 1
        q.append(now)
        return True, 0

    def _evict(self, now: float) -> None:
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - 86_400]:
            del self._hits[k]
        while len(self._hits) >= self.max_clients:
            self._hits.pop(next(iter(self._hits)))

    def reset(self) -> None:
        self._hits.clear()


limiter = RateLimiter()

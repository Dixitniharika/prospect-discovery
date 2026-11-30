"""FastAPI dependencies: container access, authentication, rate limiting, concurrency admission."""
import asyncio
import hashlib
import secrets
from collections.abc import AsyncIterator

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from app.container import Container

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)  # shows 'Authorize' in /docs


class ApiError(Exception):
    def __init__(self, status: int, message: str, headers: dict | None = None):
        self.status, self.message, self.headers = status, message, headers


def get_container(request: Request) -> Container:
    return request.app.state.container


def client_identity(request: Request, container: Container = Depends(get_container),
                    supplied: str | None = Depends(api_key_header)) -> str:
    """Authenticate (when API_KEYS is set) and return a stable identity for rate limiting."""
    keys = container.settings.api_key_set
    if keys:
        supplied = supplied or ""
        if not any(secrets.compare_digest(supplied, k) for k in keys):
            raise ApiError(401, "missing or invalid X-API-Key")
        return "key:" + hashlib.sha256(supplied.encode()).hexdigest()[:16]
    # behind a proxy run uvicorn with --proxy-headers --forwarded-allow-ips=<proxy> so this is the real IP
    return "ip:" + (request.client.host if request.client else "unknown")


def rate_limited(identity: str = Depends(client_identity), container: Container = Depends(get_container)) -> str:
    s = container.settings
    ok, retry = container.limiter.check(identity, s.rate_limit_per_minute, s.rate_limit_per_day)
    if not ok:
        raise ApiError(429, "rate limit exceeded", {"Retry-After": str(retry)})
    return identity


async def discovery_slot(container: Container = Depends(get_container)) -> AsyncIterator[None]:
    """Global concurrency cap (load shedding) – protects upstream quotas and memory."""
    try:
        await asyncio.wait_for(container.slots.acquire(), timeout=5)
    except TimeoutError:
        raise ApiError(503, "server busy, retry shortly", {"Retry-After": "10"}) from None
    try:
        yield
    finally:
        container.slots.release()

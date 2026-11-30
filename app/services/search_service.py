"""Search facade: caching, request-level de-duplication and metering on top of a SearchProvider."""
import logging

from app.providers.search import SearchProvider, SearchResult
from app.services.http import UpstreamError
from app.utils import metrics
from app.utils.cache import TTLCache
from app.utils.validators import region_for_country

log = logging.getLogger(__name__)

__all__ = ["SearchService", "SearchResult"]


class SearchService:
    def __init__(self, provider: SearchProvider | None, cache: TTLCache, default_num: int = 10):
        self.provider, self.cache, self.default_num = provider, cache, default_num

    @property
    def available(self) -> bool:
        return self.provider is not None

    async def search(self, q: str, country: str | None = None, num: int | None = None) -> list[SearchResult]:
        if self.provider is None:
            raise UpstreamError("search provider not configured")
        num = num or self.default_num
        gl = (region_for_country(country) or "").lower() or None

        async def _do():
            metrics.current().search_calls += 1
            return [r.to_dict() for r in await self.provider.search(q, gl, num)]

        rows = await self.cache.get_or_set(self.cache.key("search", self.provider.name, q, gl, num), _do)
        return [SearchResult(**r) for r in rows]

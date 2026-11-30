"""Composition root: the only place where concrete implementations are chosen and wired together."""
import asyncio
from dataclasses import dataclass, field

import httpx

from app.config import Settings
from app.platforms.base import Platform
from app.platforms.registry import enabled_platforms
from app.providers.llm import LLMProvider, build_chain
from app.providers.search import SearchProvider, build_search_provider
from app.services.http import build_ssl_context
from app.services.llm_service import LLMService
from app.services.prospect_service import ProspectDiscoveryService
from app.services.query_service import QueryUnderstandingService
from app.services.search_service import SearchService
from app.utils.cache import TTLCache
from app.utils.rate_limit import RateLimiter

_UNSET = object()


@dataclass
class Container:
    settings: Settings
    client: httpx.AsyncClient
    cache: TTLCache
    limiter: RateLimiter
    discovery: ProspectDiscoveryService
    intent_llm: LLMService
    relevance_llm: LLMService
    platforms: list[Platform]
    slots: asyncio.Semaphore = field(init=False)
    readiness: dict = field(init=False, default_factory=dict)

    def __post_init__(self):
        self.slots = asyncio.Semaphore(self.settings.max_concurrent_discoveries)

    async def aclose(self) -> None:
        await self.client.aclose()

    async def preflight(self) -> dict:
        """Token-free readiness checks: every configured LLM provider's key + model availability, and whether a
        search provider is configured. Results are kept on the container for /health/ready."""
        llm: dict[str, dict] = {}
        seen = set()
        for p in self.intent_llm.providers + self.relevance_llm.providers:
            key = f"{p.name}:{id(p)}"
            if key in seen:
                continue
            seen.add(key)
            try:
                ok, detail = await asyncio.wait_for(p.preflight(), timeout=15)
            except Exception as e:  # noqa: BLE001 - report, never crash startup
                ok, detail = False, e.__class__.__name__
            llm[p.name] = {"ok": ok, "model" if ok else "error": detail}
        search = self.discovery.search.provider
        self.readiness = {
            "llm": llm,
            "llm_ready": any(v["ok"] for v in llm.values()),
            "search": {"provider": search.name if search else None, "configured": search is not None},
        }
        return self.readiness


def build_container(settings: Settings, *, client: httpx.AsyncClient | None = None,
                    search_provider: SearchProvider | None | object = _UNSET,
                    llm_providers: list[LLMProvider] | None = None,
                    relevance_providers: list[LLMProvider] | None = None) -> Container:
    """Keyword overrides exist for tests / alternative deployments (e.g. fake providers, shared client)."""
    client = client or httpx.AsyncClient(
        timeout=settings.http_timeout_seconds, limits=httpx.Limits(max_connections=20),
        verify=build_ssl_context(settings.ca_bundle, settings.use_system_trust_store))
    cache = TTLCache(ttl=settings.cache_ttl_seconds)
    sp = build_search_provider(client, settings) if search_provider is _UNSET else search_provider
    search = SearchService(sp, cache, settings.results_per_platform)

    intent_llm = LLMService(llm_providers if llm_providers is not None else build_chain(client, settings),
                            settings.llm_timeout_seconds)
    if relevance_providers is not None:
        relevance_llm = LLMService(relevance_providers, settings.llm_timeout_seconds)
    elif settings.relevance_model:  # smaller/cheaper model for the simpler classification step
        relevance_llm = LLMService(build_chain(client, settings, primary_model=settings.relevance_model),
                                   settings.llm_timeout_seconds)
    else:
        relevance_llm = intent_llm

    platforms = enabled_platforms(settings.enabled_platforms)
    discovery = ProspectDiscoveryService(
        settings=settings, client=client, cache=cache,
        query_service=QueryUnderstandingService(intent_llm, cache),
        search=search, relevance_llm=relevance_llm, platforms=platforms)
    return Container(settings=settings, client=client, cache=cache, limiter=RateLimiter(), discovery=discovery,
                     intent_llm=intent_llm, relevance_llm=relevance_llm, platforms=platforms)

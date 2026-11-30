"""Pluggable platform discovery modules.

To add a platform: subclass `Platform` (or `SiteSearchPlatform`), decorate it with `@register`, and import the
module in `app/platforms/registry.py`. It can then be toggled with `ENABLED_PLATFORMS`.
"""
import logging
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.schemas import QueryIntent, RawProfile
from app.services.profile_extractor import profile_from_result
from app.services.search_service import SearchService
from app.utils.cache import TTLCache

log = logging.getLogger(__name__)

PLATFORM_REGISTRY: dict[str, type["Platform"]] = {}


def register(cls: type["Platform"]) -> type["Platform"]:
    if cls.name in PLATFORM_REGISTRY:
        raise ValueError(f"duplicate platform {cls.name}")
    PLATFORM_REGISTRY[cls.name] = cls
    return cls


@dataclass
class DiscoveryContext:
    """Everything a platform may use. Platforms never read global state."""
    intent: QueryIntent
    search: SearchService
    client: httpx.AsyncClient
    settings: Settings
    cache: TTLCache

    @property
    def via(self) -> str:
        return self.search.provider.name if self.search.provider else "none"


class Platform:
    name: str = "base"

    def is_available(self, ctx: DiscoveryContext) -> tuple[bool, str | None]:
        return (ctx.search.available, None if ctx.search.available else "search API key not configured")

    async def discover(self, ctx: DiscoveryContext) -> list[RawProfile]:
        raise NotImplementedError


def loc_phrase(intent: QueryIntent) -> str:
    loc = intent.location
    city = f'"{loc.city}"' if loc.city else ""
    return " ".join(p for p in [city, loc.country or ""] if p)


class SiteSearchPlatform(Platform):
    """Discovery through Google `site:` search restricted to public profile paths
    (authorized SERP API – the platform itself is never scraped)."""
    site: str = ""
    profile_hint: str = ""  # extra operators, e.g. '-inurl:status'
    max_queries: int = 2

    def sites(self, intent: QueryIntent) -> list[str]:
        return [self.site]

    def build_queries(self, intent: QueryIntent) -> list[str]:
        loc = loc_phrase(intent)
        terms = [intent.audience, intent.interest]
        if intent.keywords:
            terms.append(" OR ".join(intent.keywords[:3]))
        qs = [" ".join(f"site:{site} {self.profile_hint} {t} {loc}".split())
              for site in self.sites(intent) for t in dict.fromkeys(terms)]
        # interleave sites so the query budget is shared fairly when there are several
        per_site = len(dict.fromkeys(terms))
        ordered = [qs[s * per_site + t] for t in range(per_site) for s in range(len(self.sites(intent)))]
        return ordered[: self.max_queries]

    async def discover(self, ctx: DiscoveryContext) -> list[RawProfile]:
        out: dict[str, RawProfile] = {}
        for q in self.build_queries(ctx.intent):
            for r in await ctx.search.search(q, ctx.intent.location.country):
                p = profile_from_result(r, ctx.intent, ctx.via, self.name)
                if p and p.url not in out:
                    out[p.url] = p
        return list(out.values())

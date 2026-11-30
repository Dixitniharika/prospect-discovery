"""Prospect discovery pipeline (Suggested Processing Flow steps 3-12).

Each stage is a small method with explicit inputs/outputs so it can be tested, timed and replaced
independently. All collaborators are injected (see `app/container.py`); nothing here reads global state.

    understand -> discover (parallel, isolated) -> enrich -> consolidate -> score -> verify (LLM) -> build

Note: consolidation runs *before* relevance scoring (the brief lists it after). Scoring a merged identity
uses the evidence from all its profiles, which is more accurate and cheaper (fewer LLM candidates).
"""
import asyncio
import logging
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.platforms.base import DiscoveryContext, Platform
from app.schemas import DiscoveryResponse, PlatformStatus, Prospect, QueryIntent, RawProfile, ResponseMeta
from app.services.deduplication_service import best_name, consolidate
from app.services.http import UpstreamError
from app.services.llm_service import LLMService
from app.services.profile_extractor import enrich_many
from app.services.query_service import QueryUnderstandingService
from app.services.relevance_service import combine, llm_verify, score_group, verification_level
from app.services.response_builder import build_prospect
from app.services.search_service import SearchService
from app.utils import metrics
from app.utils.cache import TTLCache
from app.utils.normalizers import normalize_url

log = logging.getLogger(__name__)

PRE_FILTER_SCORE = 0.2  # below this a candidate is not worth an LLM token


@dataclass
class Candidate:
    name: str
    group: list[RawProfile]
    score: float
    evidence: list[str]


class ProspectDiscoveryService:
    def __init__(self, settings: Settings, client: httpx.AsyncClient, cache: TTLCache,
                 query_service: QueryUnderstandingService, search: SearchService,
                 relevance_llm: LLMService, platforms: list[Platform]):
        self.s, self.client, self.cache = settings, client, cache
        self.query_service, self.search, self.relevance_llm = query_service, search, relevance_llm
        self.platforms = platforms

    # ------------------------------------------------------------------ public API
    async def discover(self, query: str) -> DiscoveryResponse:
        m = metrics.current()
        with m.stage("understand"):
            intent = await self.query_service.understand(query)

        with m.stage("discover"):
            statuses, raw = await self._discover_all(intent)
        if not raw and all(s.status != "ok" for s in statuses):
            return self._response(query, intent, [], statuses, raw, success=False,
                                  error="All discovery sources failed or are not configured")

        with m.stage("enrich"):
            if self._budget_left() > self.s.enrich_timeout_seconds:
                await self._enrich(raw, intent)
            else:
                m.degraded.append("enrich_skipped_budget")
        with m.stage("consolidate_score"):
            candidates = self._score(consolidate(raw), intent)
        with m.stage("verify"):
            prospects = await self._verify(candidates, intent)

        log.info("discovery done", extra={"query": query, "prospects": len(prospects), "raw": len(raw)})
        return self._response(query, intent, prospects, statuses, raw)

    def _budget_left(self) -> float:
        return self.s.request_budget_seconds - metrics.current().elapsed_s

    # ------------------------------------------------------------------ stages
    async def _discover_all(self, intent: QueryIntent) -> tuple[list[PlatformStatus], list[RawProfile]]:
        ctx = DiscoveryContext(intent=intent, search=self.search, client=self.client, settings=self.s,
                               cache=self.cache)
        results = await asyncio.gather(*(self._run_platform(p, ctx) for p in self.platforms))
        return [s for s, _ in results], [r for _, rs in results for r in rs]

    async def _run_platform(self, p: Platform, ctx: DiscoveryContext) -> tuple[PlatformStatus, list[RawProfile]]:
        """Bulkhead: one platform's failure/timeout never affects the others."""
        ok, why = p.is_available(ctx)
        if not ok:
            return PlatformStatus(platform=p.name, status="skipped", detail=why), []
        try:
            res = await asyncio.wait_for(p.discover(ctx), timeout=self.s.platform_timeout_seconds)
            return PlatformStatus(platform=p.name, status="ok", results=len(res)), res
        except TimeoutError:
            return PlatformStatus(platform=p.name, status="error", detail="timeout"), []
        except UpstreamError as e:
            log.warning("platform %s failed: %s", p.name, e)
            return PlatformStatus(platform=p.name, status="error", detail=str(e)[:80]), []
        except Exception:  # never expose internals
            log.exception("platform %s failed", p.name)
            return PlatformStatus(platform=p.name, status="error", detail="internal error"), []

    async def _enrich(self, raw: list[RawProfile], intent: QueryIntent) -> None:
        if self.s.fetch_websites_for_contacts:
            sites = [p for p in raw if p.platform == "Website"]
            await enrich_many(self.client, self.cache, sites, intent, self.s.max_website_fetches,
                              deadline=self.s.enrich_timeout_seconds)

    def _score(self, groups: list[list[RawProfile]], intent: QueryIntent) -> list[Candidate]:
        out = []
        for g in groups:
            name = best_name(g)
            if not name:
                continue  # name is required by the contract; never invent one
            score, ev = score_group(g, intent)
            if score >= PRE_FILTER_SCORE:
                out.append(Candidate(name, g, score, ev))
        out.sort(key=lambda c: -c.score)
        return out[: self.s.max_llm_candidates]

    async def _verify(self, candidates: list[Candidate], intent: QueryIntent) -> list[Prospect]:
        verdicts: dict[int, dict] = {}
        m = metrics.current()
        if self.s.llm_relevance_check and candidates and self.relevance_llm.available:
            if self._budget_left() > self.s.llm_timeout_seconds:
                verdicts = await llm_verify([(i, c.name, c.group) for i, c in enumerate(candidates)], intent,
                                            self.relevance_llm)
                if not verdicts:
                    m.degraded.append("llm_relevance_unavailable")
            else:
                m.degraded.append("llm_relevance_skipped_budget")
        # profile URLs owned by each candidate group – used so a link is never attributed to two prospects
        owned = {i: frozenset(normalize_url(p.url) for p in c.group) for i, c in enumerate(candidates)}
        all_owned = frozenset().union(*owned.values()) if owned else frozenset()
        prospects = []
        for i, c in enumerate(candidates):
            merged = combine(c.score, c.evidence, verdicts.get(i))
            if merged is None:
                continue
            score, ev = merged
            if score < self.s.min_relevance_score:
                continue
            prospects.append(build_prospect(c.name, c.group, score, ev, verification_level(ev),
                                            claimed=all_owned - owned[i]))
        prospects.sort(key=lambda p: (-p.relevance_score, -len(p.social_link)))
        return prospects

    # ------------------------------------------------------------------ response
    @staticmethod
    def _response(query: str, intent: QueryIntent, prospects: list[Prospect], statuses: list[PlatformStatus],
                  raw: list[RawProfile], success: bool = True, error: str | None = None) -> DiscoveryResponse:
        m = metrics.current()
        meta = ResponseMeta(
            request_id=m.request_id, latency_ms=m.elapsed_ms, stages_ms=m.stages_ms, search_calls=m.search_calls,
            cache_hits=m.cache_hits, llm_calls=m.llm_calls, llm_models=m.llm_models,
            llm_input_tokens=m.llm_input_tokens, llm_output_tokens=m.llm_output_tokens,
            llm_cost_usd=round(m.llm_cost_usd, 6), raw_profiles=len(raw),
            degraded=m.degraded)
        return DiscoveryResponse(success=success, query=query, total_prospects=len(prospects),
                                 understanding=intent, prospects=prospects, platforms=statuses, meta=meta,
                                 error=error)

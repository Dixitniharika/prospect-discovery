"""Tests for architectural seams: provider fallback, registry, scoring policy, response contract."""
import asyncio

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.container import build_container
from app.platforms.linkedin import LinkedInPlatform
from app.platforms.registry import enabled_platforms
from app.schemas import DiscoveryResponse, Location, QueryIntent, SocialLink
from app.services.llm_service import LLMService
from app.services.query_service import QueryUnderstandingService
from app.services.relevance_service import combine, verification_level
from app.utils import metrics
from app.utils.cache import TTLCache
from tests.conftest import FakeLLM, FakeSearchProvider, make_settings

INTENT_JSON = {"interest": "Cricket", "audience": "Cricket lovers",
               "location": {"city": "Ahmedabad", "state": "Gujarat", "country": "India"},
               "target_type": "individual", "keywords": ["cricket", "ipl"], "location_aliases": ["amdavad"],
               "search_queries": ["cricket fans Ahmedabad"]}


def test_llm_fallback_chain_and_metering():
    primary, fallback = FakeLLM("openai", fail=True), FakeLLM("gemini", [{"ok": True}], model="gemini-3.5-flash-lite")
    svc = LLMService([primary, fallback])
    m = metrics.start_request()
    assert asyncio.run(svc.json_completion("s", "u")) == {"ok": True}
    assert primary.calls == 1 and fallback.calls == 1
    assert m.llm_calls == 1 and m.llm_models == ["gemini-3.5-flash-lite"] and m.llm_cost_usd > 0


def test_all_llms_down_degrades_to_heuristic():
    qs = QueryUnderstandingService(LLMService([FakeLLM(fail=True)]), TTLCache())
    intent = asyncio.run(qs.understand("Cricket lovers in Ahmedabad India"))
    assert intent.source == "heuristic" and intent.location.city == "Ahmedabad"


def test_intent_cached_and_isolated():
    llm = FakeLLM(responses=[INTENT_JSON])
    qs = QueryUnderstandingService(LLMService([llm]), TTLCache())
    a = asyncio.run(qs.understand("Cricket lovers in Ahmedabad India"))
    a.keywords.append("mutated")
    b = asyncio.run(qs.understand("cricket  lovers in ahmedabad india"))  # normalised cache key
    assert llm.calls == 1 and b.location.state == "Gujarat" and "mutated" not in b.keywords


def test_registry_allow_list():
    assert [p.name for p in enabled_platforms("linkedin, YouTube")] == ["LinkedIn", "YouTube"]
    assert len(enabled_platforms("")) == 9


def test_linkedin_business_queries_without_state_mutation():
    p = LinkedInPlatform()
    biz = QueryIntent(interest="Restaurant", audience="Restaurant owners", target_type="business",
                      location=Location(city="Dubai", country="UAE"))
    qs = p.build_queries(biz)
    assert any("linkedin.com/company" in q for q in qs) and any("linkedin.com/in" in q for q in qs)
    assert p.site == "" and p.sites(biz.model_copy(update={"target_type": "individual"})) == ["linkedin.com/in"]


def test_relevance_policy():
    assert combine(0.5, ["interest: x"], {"relevant": False, "score": 1}) is None
    s, _ = combine(0.3, [], {"relevant": True, "score": 1.0})
    assert s == 0.45  # LLM boost capped at +0.15
    assert verification_level(["interest: a", "location: b"]) == "verified"
    assert verification_level(["interest: a"]) == "inferred"


def test_response_contract_enforced():
    with pytest.raises(ValidationError):
        SocialLink(platform="TikTok", link="https://tiktok.com/@x")
    with pytest.raises(ValidationError):
        SocialLink(platform="X", link="javascript:alert(1)")
    with pytest.raises(ValidationError):
        DiscoveryResponse(success=True, query="q", total_prospects=3, prospects=[])


def test_relevance_model_wiring():
    s = Settings(llm_provider="openai", openai_api_key="k", llm_fallback_providers="", relevance_model="gpt-4.1-nano",
                 _env_file=None)
    c = build_container(s, search_provider=FakeSearchProvider())
    assert c.intent_llm.describe.startswith("openai:gpt-4o-mini") and c.relevance_llm.describe == "openai:gpt-4.1-nano"
    asyncio.run(c.aclose())


def test_container_no_llm():
    c = build_container(make_settings(), search_provider=None)
    assert not c.intent_llm.available and not c.discovery.search.available
    asyncio.run(c.aclose())
